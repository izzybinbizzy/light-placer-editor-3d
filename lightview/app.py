"""
The 3D viewer window: glfw + moderngl, one process beside the editor.

The editor talks to it with JSON lines on stdin:
  {"cmd": "dataset", "files": {path: [...]}}           every loaded Light Placer file
  {"cmd": "file", "path": p, "data": [...] | null}     one file changed (an edit)
  {"cmd": "show", "path": p, "entry": i, "light": j}   show that entry (j may be null)
  {"cmd": "source", "mo2_ini": ..., "mo2_profile": ..., "data_dir": ...}
  {"cmd": "raise"} / {"cmd": "quit"}
and it answers with JSON lines on stdout:
  {"event": "ready"}, {"event": "status", "text": ...},
  {"event": "picked", "path": p, "entry": i, "light": j}  (a light clicked in 3D)

Heavy work (reading the load order, meshes, placing lights, decoding textures)
runs on worker threads; the window thread only uploads finished data and draws,
and only when something changed.
"""
from __future__ import annotations

import json
import math
import os
import collections
import copy
import queue
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import dds, esp, gfx, hud, placer, scene, vfs

WORLD_RADIUS = 2048          # how far around the placement the surroundings reach (game units)
WORLD_LIMIT = 600            # at most this many objects, nearest first
TEXTURE_UPLOAD_S = 0.004     # texture uploads per frame stop after this long (the rest: next frame)
HUD_TEXTURE_COUNT_S = 0.25   # while textures stream in, the HUD's count is redrawn this often

KEYS_HELP = [
    "Left drag: orbit   Right / middle drag: pan   Wheel or Ctrl+right drag: zoom   Click a light: select it (Esc: none)",
    "Click an object: show it and open its entry in the editor   Double-click: zoom in on that spot   Middle click: center on that spot",
    "Right click: menu   Back / Forward buttons: previous / next entry of the file",
    "F frame model   L frame light   Tab next light   S solo light   A all groups for this object",
    "R radius rings   M markers   N node points   G grid   H fill light   P shadows   T textures",
    "C surroundings: the objects placed around it in the game   , / . previous / next placement   White dots: click to switch to that lit object",
    "U clean view   Y sun and sky (morning, noon, evening, night)   I the room's lighting template and imagespace   J the room's placed lights",
    "K play flicker   O the saved file   F12 picture",
    "Ctrl + left drag a light: move it (written into the file)   Ctrl+Z / Ctrl+Y: undo / redo",
    "1 lit   2 unlit   3 normals   4 grey clay   5 reach map   W wireframe   B two-sided   +/- exposure   [ / ] ambient",
    "Up / Down: previous / next entry of the file   PgUp / PgDn: next model / form of this entry   F5 reload   F1 hide help",
]


texture_rel = scene.texture_rel


_OUT = None          # the pipe to the editor (fd 1 opened directly: a windowed build has no sys.stdout)


def _emit(obj):
    out = _OUT
    if out is None:
        out = sys.stdout
        if out is None:
            return
        try:
            out.write(json.dumps(obj) + "\n")
            out.flush()
        except (OSError, ValueError):
            pass
        return
    try:
        out.write((json.dumps(obj) + "\n").encode("utf-8"))
        out.flush()
    except (OSError, ValueError):
        pass


class Viewer:
    def __init__(self, width=1280, height=800, visible=True, standalone=False):
        import moderngl

        if os.name == "nt":
            from . import win32window as glfw     # GLFW's API on plain Windows calls (no DLL)
        else:
            import glfw                           # Linux: the GLFW package (its own libglfw)
        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("could not start GLFW (no OpenGL driver?)")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.VISIBLE, bool(visible))
        self.win = glfw.create_window(width, height, "Light Placer 3D Viewer", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not open an OpenGL 3.3 window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.rend = gfx.Renderer(self.ctx)
        self.standalone = standalone
        self.world = scene.World()
        self.settings = {}
        self.cmd_q: queue.Queue = queue.Queue()
        self.result_q: queue.Queue = queue.Queue()
        # textures decode on every core but one (Pillow and numpy release the GIL while decoding)
        self.tex_pool = ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) - 1)))
        self.tex_pending: set = set()
        self.tex_ready = collections.deque()   # loaded, waiting for their upload
        self._hud_tex_t = 0.0
        self.tex_failed: dict = {}
        self.tex_decode_only: set = set()      # textures the driver would not take compressed
        self._tex_paths: dict = {}
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()
        self.view = None
        self.request = None             # (path, entry, light)
        self.targets = []
        self.target_index = 0
        self.show_all = False
        self.selected = None
        self.dirty = True
        self.hud_dirty = True
        self.status = "Waiting for the editor..."
        self.status_color = hud.DIM
        self.opts = {"mode": 0, "textures": True, "shadows": True, "markers": True, "rings": 1,
                     "nodes": False, "grid": True, "headlight": False, "solo": False,
                     "exposure": 1.0, "ambient_level": 1, "wireframe": False, "two_sided": False,
                     "help": True, "world": True, "world_which": 0, "clean": False, "sun": 0,
                     "animate": False, "saved": False, "cell_light": True, "room_lights": True}
        self.collapsed = {}             # panel key ("info", "light", "keys") -> folded to its header
        self.ambients = [(0.0, 0.0, 0.0), (0.035, 0.035, 0.045), (0.09, 0.09, 0.1), (0.22, 0.22, 0.24)]
        # camera
        self.target = np.zeros(3)
        self.yaw = math.radians(-60)
        self.pitch = math.radians(22)
        self.dist = 200.0
        self.model_radius = 64.0
        self.drag = None
        self.mouse = (0.0, 0.0)
        self.press_pos = None
        self.press_button = None
        self.last_click = (0.0, 0.0, 0.0)  # time, x, y of the last left click (double-click)
        self.menu = None                   # the right-click menu: {"x", "y", "items", "hover"}
        self.menu_at = (0.0, 0.0)
        self.pending_click = None          # a single click on an object, run once no second click came
        self.pending_ref_key = None        # the placement a clicked object should be shown at
        self.hover_node = ""
        self.node_points = []
        glfw.set_cursor_pos_callback(self.win, self._on_move)
        glfw.set_mouse_button_callback(self.win, self._on_button)
        glfw.set_scroll_callback(self.win, self._on_scroll)
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_framebuffer_size_callback(self.win, lambda *_: self._mark(True))
        glfw.set_window_refresh_callback(self.win, lambda *_: self._mark(False))
        self.running = True

    # ------------------------------------------------------------------ threads

    def _mark(self, hud_too=True):
        self.dirty = True
        if hud_too:
            self.hud_dirty = True

    def _wake(self):
        try:
            self.glfw.post_empty_event()
        except Exception:
            pass

    def submit(self, kind, *args):
        self.cmd_q.put((kind, args))

    def _worker(self):
        while True:
            kind, args = self.cmd_q.get()
            try:
                if kind == "source":
                    self._do_source(*args)
                elif kind == "build":
                    self._do_build(*args)
            except Exception as e:      # never let a bad mesh or file stop the viewer
                self.result_q.put(("status", "Error: %s" % e, "err"))
                self.result_q.put(("log", traceback.format_exc()))
            self._wake()

    def _progress(self, text):
        self.result_q.put(("status", text, "dim"))
        self._wake()

    def _do_source(self, settings, json_path, gen):
        try:
            src = vfs.auto_source(json_path, settings)
        except (OSError, ValueError) as e:
            src = None
            self.result_q.put(("status", "Could not read the game data setup: %s" % e, "err"))
        if src is None:
            self.result_q.put(("status", "No game data found: open the viewer from a file inside an MO2 "
                                         "mods folder or a Data folder, or pick one in the editor's 3D settings.",
                               "err"))
            self.result_q.put(("source_failed", gen))
            return
        self._progress("Data: %s - %d plugins, %d mod folders" % (src.label, len(src.plugins), len(src.loose_roots)))
        self.world.set_source(src, progress=self._progress)
        threading.Thread(target=src.preload_archives, daemon=True).start()
        self.world.warm_placements()
        r = self.world.records
        msg = "Load order read: %d records from %d plugins" % (len(r.records), len(src.plugins))
        if r.missing:
            msg += " (%d plugins not found)" % len(r.missing)
        self.result_q.put(("status", msg, "ok"))
        self.result_q.put(("source_ready", gen))

    def _do_build(self, target, only, keep_camera):
        if self.world.records is None:
            return
        t0 = time.time()
        ctx = None
        if self.opts.get("world"):
            # the placement first: a scaled reference changes how IgnoreScale lights are drawn
            t = self.world.resolve(scene.Target(target.kind, target.text, model=target.model))
            try:
                if t.model is None and t.form_key is None:
                    ctx = {"count": 0, "where": "not shown - %s" % (t.note or "no object to place"),
                           "groups": [], "ground": [], "which": 0, "objects": 0, "scale": 1.0}
                else:
                    white, black = set(), set()
                    if self.request is not None:
                        white, black = self.world.filter_forms(*self.request[:3])
                    prefer, self.pending_ref_key = self.pending_ref_key, None
                    ctx = self.world.surroundings(t, self.opts.get("world_which", 0),
                                                  WORLD_RADIUS, WORLD_LIMIT, progress=self._progress,
                                                  white=white, black=black, prefer_key=prefer)
            except Exception as e:          # the object itself is still shown without them
                ctx = {"count": 0, "where": "could not be read (%s)" % e, "groups": [], "ground": [],
                       "which": 0, "objects": 0, "scale": 1.0}
                self.result_q.put(("log", traceback.format_exc()))
        scale = ctx["scale"] if ctx else 1.0
        v = self.world.build_view(target, only=only, ignore_scale=1.0 / scale)
        v.context = ctx
        v.own_count = len(v.lights)
        if ctx and self.opts.get("room_lights", True):
            v.lights = list(v.lights) + list(ctx.get("room_lights") or [])
        v.build_ms = (time.time() - t0) * 1000
        self.result_q.put(("view", v, keep_camera))

    # ------------------------------------------------------------------ requests

    def ensure_source(self, json_path=None):
        if getattr(self, "_source_state", None) in ("loading", "ready"):
            return
        self._source_state = "loading"
        self._source_gen = getattr(self, "_source_gen", 0) + 1     # a newer setup outdates older loads
        self.submit("source", dict(self.settings), json_path, self._source_gen)

    def show(self, path, entry, light, keep_camera=False, target_index=None):
        if self.request is not None and (tuple(self.request[:2]) != (path, entry)
                                         or (target_index is not None and target_index != self.target_index)):
            self.opts["world_which"] = 0     # another object: its first placement
        self.request = (path, entry, light)
        self.targets = self.world.dataset.targets_of(path, entry)
        if target_index is not None:
            self.target_index = target_index
        elif not keep_camera:
            self.target_index = 0
        self.target_index = min(self.target_index, max(len(self.targets) - 1, 0))
        if not self.targets:
            self.status = "This entry has no models or formIDs to show."
            self.status_color = hud.WARN
            self._mark()
            return
        self.ensure_source(path)
        if getattr(self, "_source_state", None) != "ready":
            self._pending_show = (path, entry, light, keep_camera, self.target_index)
            return
        t = self.targets[self.target_index]
        t = scene.Target(t.kind, t.text, model=t.model)
        only = None if self.show_all else [(path, entry, None)]
        self.status = "Loading %s ..." % t.text
        self.status_color = hud.DIM
        self._mark()
        self.submit("build", t, only, keep_camera)

    def refresh(self):
        if self.request:
            self.show(*self.request, keep_camera=True, target_index=self.target_index)

    # ------------------------------------------------------------------ results

    def _drain(self):
        changed = False
        hud_changed = False
        while True:
            try:
                item = self.result_q.get_nowait()
            except queue.Empty:
                break
            changed = True
            kind = item[0]
            if kind != "texture":
                hud_changed = True
            if kind == "status":
                self.status = item[1]
                self.status_color = {"err": hud.ERR, "ok": hud.OK, "warn": hud.WARN}.get(item[2], hud.DIM)
                _emit({"event": "status", "text": item[1]})
            elif kind == "log":
                if sys.stderr is not None:
                    try:
                        sys.stderr.write(item[1])
                        sys.stderr.flush()
                    except (OSError, ValueError):
                        pass
            elif kind == "source_ready":
                if item[1] != getattr(self, "_source_gen", 0):
                    continue                     # an older setup finished after a newer was asked for
                self._source_state = "ready"
                ps = getattr(self, "_pending_show", None)
                self._pending_show = None
                if ps:
                    self.show(*ps)
            elif kind == "source_failed":
                if item[1] == getattr(self, "_source_gen", 0):
                    self._source_state = "failed"
            elif kind == "view":
                self._apply_view(item[1], item[2])
            elif kind == "texture":
                self.tex_ready.append((item[1], item[2]))
        if self.tex_ready:
            # a big room's textures arrive together: upload for a few ms a frame, the rest next frame
            t0 = time.perf_counter()
            while self.tex_ready and time.perf_counter() - t0 < TEXTURE_UPLOAD_S:
                key, payload = self.tex_ready.popleft()
                self.tex_pending.discard(key)
                if isinstance(payload, tuple):
                    if not self.rend.upload_compressed(key, *payload):
                        self.tex_decode_only.add(key)      # the driver refused it: decoded instead
                        self._texture_request_key(key)
                elif payload is not None:
                    self.rend.upload_texture(key, payload)
            changed = True
        if changed and not hud_changed:
            # only textures came: the scene redraws at once; the HUD's "loading N textures" count
            # (a ~20 ms rebuild) a few times a second, and once more when the last one is in
            now = time.perf_counter()
            if (not self.tex_ready and not self.tex_pending) or now - self._hud_tex_t > HUD_TEXTURE_COUNT_S:
                self._hud_tex_t = now
                hud_changed = True
        if changed:
            self._mark(hud_changed)

    def _texture_request_key(self, key):
        path = self._tex_paths.get(key)
        if path is not None:
            self._texture_request(path)

    def _texture_request(self, path):
        p = texture_rel(path)
        key = path.lower()
        self._tex_paths[key] = path
        if key in self.rend.textures or key in self.tex_pending or key in self.tex_failed:
            return
        self.tex_pending.add(key)
        src = self.world.source

        decode_only = key in self.tex_decode_only

        def job():
            payload = None
            try:
                data, _o = src.read(p)
                if data is None:
                    self.tex_failed[key] = "not found"
                else:
                    # the file's own compressed mips when the driver takes them, else decoded here
                    payload = None if decode_only else dds.compressed_levels(data, 1024)
                    if payload is None:
                        payload, _info = dds.load_dds(data, 1024)
            except Exception as e:
                self.tex_failed[key] = str(e)
            self.result_q.put(("texture", key, payload))
            self._wake()

        self.tex_pool.submit(job)

    def _apply_view(self, v, keep_camera):
        self.view = v
        self.rend.build_scene(v.nif, self._texture_request, self.world.texture_plan)
        ctx = getattr(v, "context", None)
        if ctx:
            self.opts["world_which"] = ctx["which"]
            for nf, mats, infos in ctx["groups"]:
                self.rend.add_instances(nf, mats, self._texture_request, self.world.texture_plan, infos)
            for g in ctx.get("ground") or []:
                self.rend.add_ground(*g)
        if len(self.rend.textures) > 160:            # keep video memory in check over a long session
            self.rend.drop_textures({p.lower() for m in self.rend.meshes for p in m.textures.values()})
        center, radius, lo, hi = self.rend.bounds(solid_only=True)
        self.model_radius = radius
        # the light asked for; else the one selected before (same view); else the entry's first
        sel = None
        if self.request:
            path, ei, li = self.request
            if li is not None:
                sel = next((i for i, L in enumerate(v.lights) if L.group == (path, ei, li)), None)
            if sel is None and keep_camera and self.selected is not None and self.selected < len(v.lights):
                sel = self.selected
            if sel is None:
                sel = next((i for i, L in enumerate(v.lights) if L.group[:2] == (path, ei)), None)
        self.selected = sel
        carry, self._carry = getattr(self, "_carry", None), None
        if carry is not None and ctx and "world" in ctx:
            # the same room from the same spot: old object's space -> world -> new object's space
            to_new = np.linalg.inv(ctx["world"]) @ carry[0]
            tgt = (to_new @ np.r_[carry[1], 1.0])[:3]
            eye = (to_new @ np.r_[carry[2], 1.0])[:3]
            off = eye - tgt
            self.target = tgt
            self.dist = max(float(np.linalg.norm(off)), 1.0)
            self.yaw = math.atan2(off[1], off[0])
            self.pitch = math.asin(float(np.clip(off[2] / self.dist, -1.0, 1.0)))
        elif not keep_camera:
            self.frame_model(face_light=True)
        self.room_lit = self.rend.lit_objects() if ctx else []
        self._apply_sun()
        self.node_points = []
        if v.nif is not None and v.nif.root is not None:
            for o in v.nif.root.walk():
                if o.is_node and o.parent is not None and o.name:
                    self.node_points.append((o.name, o.world().trans.copy()))
        self.update_lights()
        tgt = v.target
        n_drop = sum(1 for r in v.reports if r.status != "placed")
        msg = "%s: %d light%s placed" % (tgt.text, len(v.lights), "" if len(v.lights) == 1 else "s")
        if n_drop:
            msg += ", %d group%s not placed" % (n_drop, "" if n_drop == 1 else "s")
        self.status = msg + "   (%.0f ms)" % getattr(v, "build_ms", 0)
        _emit({"event": "status", "text": msg, "view": True,
               "problems": list(v.problems) + [r.reason for r in v.reports if r.status != "placed"]})
        self.status_color = hud.ERR if (v.problems and v.nif is None) else (hud.WARN if n_drop or v.problems else hud.OK)
        self.glfw.set_window_title(self.win, "Light Placer 3D Viewer - %s" % tgt.text)

    def update_lights(self, keep_shadows=False):
        """keep_shadows: a light being dragged - its shadow maps are redrawn once it is let go."""
        v = self.view
        lights = v.lights if v else []
        mask = []
        for i, L in enumerate(lights):
            if self.opts["solo"] and self.selected is not None:
                mask.append(1.0 if i == self.selected else 0.0)
            else:
                mask.append(1.0)
        self.rend.set_lights(lights, mask, shadows_on=self.opts["shadows"], keep_shadows=keep_shadows)
        self._rebuild_overlays()
        self._mark()

    def _rebuild_overlays(self):
        v = self.view
        lights = v.lights if v else []
        r = max(self.model_radius, 16.0)
        ms = float(np.clip(r * 0.016, 0.6, 10.0))
        inst = []
        rings = []
        xray = []
        for i, L in enumerate(lights[:gfx.MAX_LIGHTS]):
            c = np.abs(np.array(L.color, float))
            c = c / max(c.max(), 1e-6) if c.max() > 0 else np.array([0.6, 0.6, 0.6])
            sel = (i == self.selected)
            col = (0.45, 0.45, 0.45) if L.hidden_reason else tuple(c)
            inst.append([*L.position, ms * (1.7 if sel else 1.0), *col, 1.0])
            if self.opts["rings"] == 2 or (self.opts["rings"] == 1 and sel) or (self.opts["rings"] == 1 and self.selected is None):
                rings.append(gfx.circle_lines(L.position, L.radius, (*col, 0.85 if sel else 0.35)))
            if sel:
                # the light node's axes (its rotation) and a ring at the marker
                rot = np.asarray(L.rotation)
                for k, axc in enumerate(((1, 0.25, 0.25, 1), (0.25, 1, 0.25, 1), (0.35, 0.55, 1, 1))):
                    a = L.position
                    b = L.position + rot[:, k] * ms * 4.0
                    xray += [[*a, *axc], [*b, *axc]]
                xray.append(gfx.circle_lines(L.position, ms * 2.6, (1, 1, 1, 0.95), 32))
        self.rend.set_markers(np.array(inst, "f4") if inst else None)
        room = getattr(self, "room_lit", None) or [] if self.opts.get("world") else []
        if room:
            pts = np.array([[p[0], p[1], p[2] + ms * 1.5] for p, _i in room], "f4")
            self._room_dots = (pts, [i for _p, i in room])
            self.rend.set_lines("room_rim", np.c_[pts, np.tile([0.05, 0.05, 0.07, 0.9], (len(pts), 1))].astype("f4"))
            self.rend.set_lines("room_dot", np.c_[pts, np.tile([0.95, 0.96, 1.0, 1.0], (len(pts), 1))].astype("f4"))
        else:
            self._room_dots = None
            self.rend.set_lines("room_rim", None)
            self.rend.set_lines("room_dot", None)
        parts = [np.asarray(x, "f4").reshape(-1, 7) for x in rings + xray if len(x)]
        self.rend.set_lines("xray", np.vstack(parts) if parts else None)
        scene_lines = []
        if self.opts["grid"]:
            scene_lines.append(self._grid())
        # origin axes (the reference's position)
        ax = ms * 6
        for d, col in (((ax, 0, 0), (0.9, 0.3, 0.3, 0.9)), ((0, ax, 0), (0.3, 0.9, 0.3, 0.9)),
                       ((0, 0, ax), (0.35, 0.55, 1.0, 0.9))):
            scene_lines.append(np.array([[0, 0, 0, *col], [*d, *col]], "f4"))
        self.rend.set_lines("scene", np.vstack(scene_lines) if scene_lines else None)
        if self.opts["nodes"] and self.node_points:
            pts = np.array([[*p, 1.0, 0.85, 0.2, 0.95] for _n, p in self.node_points], "f4")
            self.rend.set_lines("points", pts)
        else:
            self.rend.set_lines("points", None)

    def _grid(self):
        r = max(self.model_radius, 16.0)
        step = 10 ** math.floor(math.log10(r / 4)) if r > 4 else 1.0
        if r / step > 40:
            step *= 5
        n = int(math.ceil(r * 1.6 / step))
        ext = n * step
        out = []
        for k in range(-n, n + 1):
            a = 0.28 if k % 5 == 0 else 0.12
            col = (0.6, 0.62, 0.7, a)
            out += [[k * step, -ext, 0, *col], [k * step, ext, 0, *col],
                    [-ext, k * step, 0, *col], [ext, k * step, 0, *col]]
        self.grid_step = step
        return np.array(out, "f4")

    # ------------------------------------------------------------------ camera

    def eye(self):
        cp = math.cos(self.pitch)
        return self.target + self.dist * np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw),
                                                   math.sin(self.pitch)])

    def matrices(self, size):
        w, h = size
        eye = self.eye()
        view = gfx.look_at(eye, self.target, (0, 0, 1))
        near = max(self.dist * 0.01, 0.5)
        far = self.dist + self.model_radius * 8 + 20000
        proj = gfx.perspective(45.0, w / max(h, 1), near, far)
        return view, proj, eye

    def frame_model(self, face_light=False):
        """Fit the object's solid surfaces and the lights near them in view."""
        center, radius, lo, hi = self.rend.bounds(solid_only=True)
        v = self.view
        if v and v.lights:
            pts = np.array([L.position for L in v.lights], float)
            near = pts[np.linalg.norm(pts - center, axis=1) <= radius * 3.0]
            if len(near):
                lo = np.minimum(lo, near.min(0))
                hi = np.maximum(hi, near.max(0))
                center = (lo + hi) * 0.5
                radius = max(radius, float(np.linalg.norm(hi - lo)) * 0.5)
        self.target = center
        self.dist = radius / math.tan(math.radians(22.5)) * 1.15
        if face_light and v and self.selected is not None and self.selected < len(v.lights):
            # look from the side the selected light is on, so it is not hidden behind the model
            off = np.asarray(v.lights[self.selected].position, float) - center
            if math.hypot(off[0], off[1]) > radius * 0.1:
                self.yaw = math.atan2(off[1], off[0]) - math.radians(25)
        self._mark()

    def frame_light(self):
        if self.view and self.selected is not None:
            L = self.view.lights[self.selected]
            self.target = np.array(L.position, float)
            self.dist = max(min(L.radius * 1.2, self.model_radius * 3), 30.0)
            self._mark()

    # ------------------------------------------------------------------ input

    def _on_move(self, win, x, y):
        dx, dy = x - self.mouse[0], y - self.mouse[1]
        self.mouse = (x, y)
        if self.menu is not None:
            hit = self._menu_hit(x, y)
            if hit != self.menu["hover"]:
                self.menu["hover"] = hit
                self._mark()
            return
        if self.drag == "move":
            self._drag_light(x, y)
            return
        if self.drag == "zoom":
            self.dist = float(np.clip(self.dist * (1.01 ** dy), 1.0, 500000.0))
            self._mark(False)
        elif self.drag == "orbit":
            self.yaw -= dx * 0.008
            self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.55, 1.55))
            self._mark(False)
        elif self.drag == "pan":
            _w, h = self.glfw.get_window_size(win)
            scale = 2 * self.dist * math.tan(math.radians(22.5)) / max(h, 1)
            eye = self.eye()
            f = self.target - eye
            f /= np.linalg.norm(f)
            right = np.cross(f, (0, 0, 1))
            if np.linalg.norm(right) < 1e-6:
                right = np.array([1.0, 0, 0])
            right /= np.linalg.norm(right)
            up = np.cross(right, f)
            self.target = self.target - right * dx * scale + up * dy * scale
            self._mark(False)
        elif self.opts["nodes"] and self.node_points:
            name = self._pick_node(x, y)
            if name != self.hover_node:
                self.hover_node = name
                self._mark()

    def _on_button(self, win, button, action, mods):
        g = self.glfw
        left, mid, right = g.MOUSE_BUTTON_LEFT, g.MOUSE_BUTTON_MIDDLE, g.MOUSE_BUTTON_RIGHT
        if button not in (left, mid, right):
            back, fwd = getattr(g, "MOUSE_BUTTON_4", 3), getattr(g, "MOUSE_BUTTON_5", 4)
            if action == g.PRESS and button in (back, fwd):  # back / forward: the file's entries
                self.step_entry(-1 if button == back else 1)
            return
        if self.menu is not None:
            # a menu is open: a click picks from it or closes it, and does nothing else
            if action == g.RELEASE:
                hit = self._menu_hit(*self.mouse)
                item = self.menu["items"][hit] if hit is not None else None
                self.menu = None
                self._mark()
                if item is not None and button == left:
                    item[1]()
            self.press_button = None
            self.drag = None
            return
        if action == g.PRESS:
            if self.drag is not None:                    # a second button during a drag: ignored
                return
            self.press_pos = self.mouse
            self.press_button = button
            alt, ctrl, shift = mods & g.MOD_ALT, mods & g.MOD_CONTROL, mods & g.MOD_SHIFT
            hit = self._light_at(*self.mouse) if (button == left and ctrl and not alt) else None
            if hit is not None and self.view is not None and self.view.lights[hit].edit_kind:
                self.select(hit, tell_editor=True)
                L = self.view.lights[hit]
                self.drag = "move"
                self._move = {"i": hit, "start": np.array(L.position, float), "now": np.array(L.position, float)}
                return
            if button == right and (alt or ctrl):
                self.drag = "zoom"                       # Maya: Alt + right drag dollies
            elif button == left and not shift:
                self.drag = "orbit"
            else:
                self.drag = "pan"
        elif action == g.RELEASE:
            if self.drag == "move":
                self.drag = None
                self.press_button = None
                self._finish_move()
                return
            if button != self.press_button:
                return
            moved = (self.press_pos is None or abs(self.mouse[0] - self.press_pos[0]) +
                     abs(self.mouse[1] - self.press_pos[1]) > 4)
            self.drag = None
            self.press_button = None
            if moved:
                return
            x, y = self.mouse
            if button == left and (key := self._header_at(x, y)) is not None:
                self.collapsed[key] = not self.collapsed.get(key, False)    # a click on a panel's header folds / opens it
                self.last_click = (0.0, 0.0, 0.0)
                self._mark()
                return
            if button == left:
                t0, lx, ly = self.last_click
                now = time.time()
                if now - t0 < self.DOUBLE_CLICK_S and abs(x - lx) + abs(y - ly) < 8:
                    self.last_click = (0.0, 0.0, 0.0)
                    self.pending_click = None
                    self._focus_at(x, y, zoom=0.5)       # double-click: in on that spot
                else:
                    self.last_click = (now, x, y)
                    if not self._click(x, y):             # not a light: maybe a placed object, once no
                        self.pending_click = (now, x, y)  # second click makes it a double-click
            elif button == mid:
                self._focus_at(x, y, zoom=1.0)           # middle click: center on that spot
            elif button == right:
                self._open_menu(x, y)

    def _on_scroll(self, win, dx, dy):
        self.dist = float(np.clip(self.dist * (0.87 ** dy), 1.0, 500000.0))
        self._mark(False)

    def _project(self, pts):
        w, h = self.glfw.get_window_size(self.win)
        view, proj, _eye = self.matrices((w, h))
        vp = proj @ view
        p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ vp.T
        ok = p[:, 3] > 1e-6
        ndc = p[:, :3] / np.where(ok, p[:, 3], 1.0)[:, None]
        sx = (ndc[:, 0] * 0.5 + 0.5) * w
        sy = (1 - (ndc[:, 1] * 0.5 + 0.5)) * h
        return sx, sy, ok

    def _light_at(self, x, y):
        """The light whose marker is drawn within 16 pixels of (x, y), nearest first."""
        v = self.view
        if not v or not v.lights:
            return None
        sx, sy, ok = self._project([L.position for L in v.lights])
        d = np.hypot(sx - x, sy - y)
        d[~ok] = 1e9
        i = int(np.argmin(d))
        return i if d[i] <= 16 else None

    DOUBLE_CLICK_S = 0.4

    def _ray(self, x, y):
        """The eye and the unit direction through window point (x, y)."""
        w, h = self.glfw.get_window_size(self.win)
        view, proj, eye = self.matrices((w, h))
        inv = np.linalg.inv(proj @ view)
        nx, ny = 2.0 * x / max(w, 1) - 1.0, 1.0 - 2.0 * y / max(h, 1)
        far = inv @ np.array([nx, ny, 1.0, 1.0])
        far = far[:3] / far[3]
        d = far - eye
        return eye, d / max(np.linalg.norm(d), 1e-9)

    def _drag_light(self, x, y):
        """The dragged light follows the cursor in the plane facing the camera through where it was."""
        mv = getattr(self, "_move", None)
        if mv is None or self.view is None or mv["i"] >= len(self.view.lights):
            return
        eye, d = self._ray(x, y)
        n = self.target - self.eye()
        n /= max(np.linalg.norm(n), 1e-9)
        denom = float(np.dot(d, n))
        if abs(denom) < 1e-6:
            return
        s = float(np.dot(mv["start"] - eye, n)) / denom
        if s <= 0:
            return
        mv["now"] = eye + d * s
        self.view.lights[mv["i"]].position = mv["now"].copy()
        self.update_lights(keep_shadows=True)   # 6 shadow faces per move would make the drag stutter
        moved = mv["now"] - mv["start"]
        self.status = "moving: %+.1f, %+.1f, %+.1f   (release to write it into the file; Ctrl+Z undoes it)" % tuple(moved)
        self.status_color = hud.ACCENT
        self._mark()

    def _finish_move(self):
        mv, self._move = getattr(self, "_move", None), None
        if mv is None or self.view is None or mv["i"] >= len(self.view.lights):
            return
        L = self.view.lights[mv["i"]]
        self.update_lights()                    # its shadow from where it was let go
        delta = mv["now"] - mv["start"]
        if float(np.linalg.norm(delta)) < 1e-3:
            return
        try:
            local = np.linalg.solve(np.asarray(L.edit_frame, float), delta)
        except np.linalg.LinAlgError:
            local = delta
        value = [round(float(a + b), 2) for a, b in zip(L.edit_value, local)]
        path, entry, light = L.group
        _emit({"event": "moved", "path": path, "entry": entry, "light": light, "kind": L.edit_kind,
               "slot": L.slot, "value": value})
        if self.standalone:
            self.status = "moved (the editor writes it into the file)"
        else:
            self.status = "moved: %s = %s - written by the editor (Ctrl+Z undoes it)" % (
                "point %d" % L.slot if L.edit_kind == "point" else "offset", ", ".join("%g" % v for v in value))
        self.status_color = hud.OK
        self._mark()

    # ---------------------------------------------------------------- the sun, flicker, the saved file

    SUN_STEPS = [None,
                 ("morning", 95.0, 14.0, (1.0, 0.76, 0.56), 2.2, (0.16, 0.15, 0.15)),
                 ("noon", 180.0, 62.0, (1.0, 0.96, 0.9), 3.0, (0.28, 0.30, 0.34)),
                 ("evening", 265.0, 12.0, (1.0, 0.55, 0.34), 2.0, (0.15, 0.11, 0.10)),
                 ("night (moon)", 200.0, 40.0, (0.42, 0.52, 0.78), 0.30, (0.025, 0.03, 0.055))]

    def _apply_sun(self):
        step = self.SUN_STEPS[self.opts["sun"] % len(self.SUN_STEPS)]
        if step is None:
            self.rend.set_sun(None, None)
            return
        _name, az, el, col, power, _amb = step
        # Skyrim: +X east, +Y north; the sun's azimuth from north, clockwise
        a, e = math.radians(az), math.radians(el)
        d_world = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        ctx = getattr(self.view, "context", None) if self.view is not None else None
        if ctx and "world" in ctx:
            rot = np.asarray(ctx["world"], float)[:3, :3]
            d = np.linalg.solve(rot, d_world)          # into the shown object's own space
        else:
            d = d_world
        d = d / max(np.linalg.norm(d), 1e-9)
        self.rend.set_sun(d, tuple(c * power for c in col))

    def cell_uniforms(self):
        """The shown interior's own lighting for the renderer (celllight.resolve's values), or None when
        it is switched off (I), the surroundings are off, the place is an exterior or its lighting is not
        known. Colors are scaled as the placed lights' are (bytes / 255); the directional ambient is
        reordered so slot k is what a normal facing +X, -X, +Y, -Y, +Z, -Z receives (celllight.py)."""
        ctx = getattr(self.view, "context", None) if self.view is not None else None
        L = ctx.get("cell_light") if ctx else None
        if not L or not self.opts.get("cell_light", True) or not self.opts.get("world"):
            return None
        scale = float(ctx.get("scale", 1.0)) or 1.0
        rot = np.asarray(ctx["world"], float)[:3, :3] / scale       # the shown object's turn in the world
        d = np.linalg.solve(rot, np.asarray(L["direction"], float))
        d = d / max(np.linalg.norm(d), 1e-9)
        c = L["cube"]
        out = {"cube": [c[1], c[0], c[3], c[2], c[5], c[4]], "to_world": rot,
               "dir": d, "dir_color": tuple(x * max(L["fade"], 0.0) for x in L["directional"]), "scale": scale}
        if L["fog_far"] > L["fog_near"] and L["fog_far"] > 0:
            # measured from the point the camera orbits, not the camera: the orbit camera often stands
            # outside the room, where no player stands, and the whole room would read as fog from there
            out["fog"] = {"params": (L["fog_near"], L["fog_far"], L["fog_power"], min(max(L["fog_max"], 0.0), 1.0)),
                          "near_color": L["fog_near_color"], "far_color": L["fog_far_color"],
                          "eye": tuple(float(x) for x in self.target)}
        if L["imagespace"]:
            amount, r, g, b = L["tint"]
            out["imagespace"] = {"cinematic": L["cinematic"], "tint": (r, g, b, min(max(amount, 0.0), 1.0))}
        return out

    def _animated_lights(self, t):
        """The LIGH record's flicker / pulse at time t: brightness and a small movement per light (the game's
        own noise is not public; this follows the record's period and amplitudes)."""
        out = []
        for k, L in enumerate(self.view.lights):
            flags, period, iamp, mamp = L.flicker
            fl = flags & (esp.LF_FLICKER | esp.LF_FLICKER_SLOW | esp.LF_PULSE | esp.LF_PULSE_SLOW)
            if not fl:
                out.append(L)
                continue
            per = period if period > 1e-3 else 0.5
            if flags & (esp.LF_FLICKER_SLOW | esp.LF_PULSE_SLOW):
                per *= 2.0
            ph = k * 1.7
            w = 2.0 * math.pi / per
            if flags & (esp.LF_PULSE | esp.LF_PULSE_SLOW):
                n = math.sin(t * w + ph)
                move = np.zeros(3)
            else:
                n = (math.sin(t * w + ph) * 0.5 + math.sin(t * w * 2.31 + ph * 2.0) * 0.3
                     + math.sin(t * w * 4.73 + ph * 3.0) * 0.2)
                move = np.array([math.sin(t * w * 1.37 + ph), math.sin(t * w * 1.91 + ph * 1.3),
                                 math.sin(t * w * 2.17 + ph * 0.7)]) * (mamp if mamp > 0 else 0.0)
            amp = iamp if iamp > 0 else 0.2
            A = copy.copy(L)
            A.fade = L.fade * max(0.0, 1.0 + amp * n)
            A.position = np.asarray(L.position, float) + move
            out.append(A)
        return out

    def _toggle_saved(self):
        """O: the file as saved on disk in place of the edits (and back)."""
        if not self.request:
            return
        path = self.request[0]
        if not self.opts["saved"]:
            try:
                with open(path, "r", encoding="utf-8-sig") as f:
                    disk = json.load(f)
            except (OSError, ValueError) as e:
                self.status = "Could not read the saved file: %s" % e
                self.status_color = hud.ERR
                return
            self._edited_copy = (path, self.world.dataset.files.get(path))
            self.world.dataset.set_file(path, disk)
            self.opts["saved"] = True
        else:
            p, data = getattr(self, "_edited_copy", (None, None))
            if p is not None:
                self.world.dataset.set_file(p, data)
            self._edited_copy = None
            self.opts["saved"] = False
        self.refresh()

    def save_picture(self):
        """F12: the view as it is on screen, into Pictures\\Light Placer Editor."""
        pics = os.path.join(os.path.expanduser("~"), "Pictures", "Light Placer Editor")
        os.makedirs(pics, exist_ok=True)
        name = (self.view.target.text if self.view is not None else "view").replace("\\", " ").replace("/", " ")
        name = "".join(c for c in name if c.isalnum() or c in " -.")[:60].strip() or "view"
        path = os.path.join(pics, "%s %s.png" % (name, time.strftime("%Y-%m-%d %H%M%S")))
        size = tuple(self.glfw.get_framebuffer_size(self.win))
        self.screenshot(path, size if size[0] > 0 and size[1] > 0 else (1280, 800))
        self.status = "Picture saved: %s" % path
        self.status_color = hud.OK
        _emit({"event": "status", "text": "Picture saved: %s" % path})

    def _click(self, x, y) -> bool:
        # a click on empty space keeps the selection (its panel stays; Escape clears it), so the
        # first click of a double-click never throws it away
        i = self._light_at(x, y)
        if i is not None:
            self.select(i, tell_editor=True)
            return True
        info = self._room_marker_at(x, y)
        if info is not None:
            self._open_object(info, carry=True)
            return True
        return False

    def _room_marker_at(self, x, y):
        """The surrounding lit object whose dot is drawn within 14 pixels of (x, y)."""
        dots = getattr(self, "_room_dots", None)
        if not dots or not getattr(self, "room_lit", None) or not self.opts.get("world") or self.opts.get("clean"):
            return None
        pts, infos = dots
        sx, sy, ok = self._project(pts)
        d = np.hypot(sx - x, sy - y)
        d[~ok] = 1e9
        k = int(np.argmin(d))
        return infos[k] if d[k] <= 14 else None

    def _run_pending_click(self):
        if self.pending_click is None or time.time() - self.pending_click[0] < self.DOUBLE_CLICK_S:
            return
        _t, x, y = self.pending_click
        self.pending_click = None
        self.open_object_at(x, y)

    def open_object_at(self, x, y) -> bool:
        """A surrounding object clicked: show it (at that placement) and open its entry in the editor."""
        try:
            info = self.rend.object_at(self._spot_at(x, y))
        except Exception:
            self.result_q.put(("log", traceback.format_exc()))
            return False
        if info is None:
            return False
        return self._open_object(info, carry=False)

    def _open_object(self, info, carry):
        """Show a surrounding object (that placement) and open its entry in the editor; `carry` keeps
        the room and the camera exactly where they are."""
        ref_key, base_key, model = info[:3]
        groups = self.world.entries_for_object(base_key, model)
        name = model.replace("/", "\\").rsplit("\\", 1)[-1] if model else "object"
        if not groups:
            self.status = "%s: no Light Placer entry for it in the loaded files" % name
            self.status_color = hud.WARN
            self._mark()
            return False
        path, ei, li = groups[0]
        targets = self.world.dataset.targets_of(path, ei)
        index = 0
        for k, tg in enumerate(targets):
            if tg.kind == "model" and model and scene.model_key(tg.text) == scene.model_key(model):
                index = k
                break
            if tg.kind == "form" and base_key is not None and self.world.records is not None and \
                    self.world.records.key_from_string(tg.text) == base_key:
                index = k
                break
        self.pending_ref_key = ref_key
        self.opts["world_which"] = 0
        ctx = getattr(self.view, "context", None) if self.view is not None else None
        self._carry = (ctx["world"], self.target.copy(), self.eye()) if (carry and ctx and "world" in ctx) else None
        self.show(path, ei, li, keep_camera=False, target_index=index)
        _emit({"event": "picked", "path": path, "entry": ei, "light": li, "open": True})
        if len(groups) > 1:
            self.status = "%s: %d Light Placer groups use it; showing %s entry %d" % (
                name, len(groups), os.path.basename(path), ei)
        return True

    def _spot_at(self, x, y):
        """The world point under the cursor: a light's marker, else the surface drawn there."""
        i = self._light_at(x, y)
        if i is not None:
            return np.array(self.view.lights[i].position, float)
        w, h = self.glfw.get_window_size(self.win)
        fw, fh = self.glfw.get_framebuffer_size(self.win)
        if w <= 0 or h <= 0 or fw <= 0 or fh <= 0:
            return None
        view, proj, _eye = self.matrices((fw, fh))
        try:
            return self.rend.pick_depth(proj @ view, (fw, fh), int(x * fw / w), int(y * fh / h))
        except Exception:                                # no spot rather than a broken view
            self.result_q.put(("log", traceback.format_exc()))
            return None

    def _focus_at(self, x, y, zoom=1.0):
        """Make the spot under the cursor the centre of the view and of orbiting, the angle kept;
        zoom < 1 moves in toward it. Over empty space nothing moves."""
        p = self._spot_at(x, y)
        if p is None or not np.all(np.isfinite(p)):
            return
        eye = self.eye()
        self.target = np.asarray(p, float)
        self.dist = float(np.clip(min(self.dist, float(np.linalg.norm(eye - self.target))) * zoom,
                                  4.0, 500000.0))
        self._mark()

    # -- the right-click menu ----------------------------------------------------

    MENU_WIDTH = 320
    MENU_SIZE = 14

    def _menu_items(self):
        """(label, action) rows; None is a gap. Each action is the key that does the same, so
        the menu and the keys can never drift apart."""
        g, o = self.glfw, self.opts

        def key(k):
            return lambda: self._on_key(self.win, k, 0, g.PRESS, 0)

        def tick(on, text):
            return ("[x]  " if on else "[  ]  ") + text
        has_light = self.view is not None and self.selected is not None
        mx, my = self.menu_at
        rows = [("Frame the object   (F)", key(g.KEY_F))]
        if has_light:
            rows.append(("Frame the selected light   (L)", key(g.KEY_L)))
        rows.append(("Center on this spot   (middle click)", lambda: self._focus_at(mx, my, 1.0)))
        rows.append(("Zoom in on this spot   (double-click)", lambda: self._focus_at(mx, my, 0.5)))
        rows.append(None)
        rows.append((tick(o["world"], "Surroundings   (C)"), key(g.KEY_C)))
        if o["world"]:
            rows.append(("Next placement   (.)", key(g.KEY_PERIOD)))
            rows.append(("Previous placement   (,)", key(g.KEY_COMMA)))
        rows.append((tick(o["shadows"], "Shadows   (P)"), key(g.KEY_P)))
        if has_light:
            rows.append((tick(o["solo"], "Only the selected light   (S)"), key(g.KEY_S)))
        rows.append((tick(self.show_all, "Every loaded file's lights   (A)"), key(g.KEY_A)))
        rows.append((tick(o["textures"], "Textures   (T)"), key(g.KEY_T)))
        rows.append((tick(o["grid"], "Grid   (G)"), key(g.KEY_G)))
        rows.append((tick(o["headlight"], "Fill light   (H)"), key(g.KEY_H)))
        rows.append((tick(o["wireframe"], "Wireframe   (W)"), key(g.KEY_W)))
        rows.append(("Reach rings: %s   (R)" % ["off", "selected", "all"][o["rings"]], key(g.KEY_R)))
        rows.append(None)
        for n, (k, text) in enumerate(((g.KEY_1, "Lit"), (g.KEY_2, "Unlit"), (g.KEY_3, "Normals"),
                                       (g.KEY_4, "Grey clay"), (g.KEY_5, "Reach map"))):
            rows.append((tick(o["mode"] == n, "%s   (%d)" % (text, n + 1)), key(k)))
        rows.append(None)
        rows.append((tick(o["help"], "Key list on screen   (F1)"), key(g.KEY_F1)))
        rows.append((tick(o.get("clean", False), "Clean view: only the scene   (U)"), key(g.KEY_U)))
        sun = self.SUN_STEPS[o["sun"] % len(self.SUN_STEPS)]
        rows.append(("Sun and sky: %s   (Y)" % (sun[0] if sun else "off"), key(g.KEY_Y)))
        rows.append((tick(o.get("cell_light", True), "The room's lighting template and imagespace   (I)"), key(g.KEY_I)))
        rows.append((tick(o.get("room_lights", True), "The room's placed lights   (J)"), key(g.KEY_J)))
        rows.append((tick(o["animate"], "Flicker and pulse playing   (K)"), key(g.KEY_K)))
        rows.append((tick(o["saved"], "The saved file, not the edits   (O)"), key(g.KEY_O)))
        rows.append(("Save a picture   (F12)", key(g.KEY_F12)))
        rows.append(("Reload   (F5)", key(g.KEY_F5)))
        return rows

    def _open_menu(self, x, y):
        self.menu_at = (x, y)
        self.menu = {"x": x, "y": y, "items": self._menu_items(), "hover": None}
        self._mark()

    def _menu_scale(self):
        w, _h = self.glfw.get_window_size(self.win)
        fw, _fh = self.glfw.get_framebuffer_size(self.win)
        return (fw / w) if w > 0 and fw > 0 else 1.0

    def _menu_box(self):
        """The menu's top-left corner, row height and width in WINDOW pixels, placed as
        hud.render places it (kept on screen)."""
        s = self._menu_scale()
        fw, fh = self.glfw.get_framebuffer_size(self.win)
        ph = 12 + len(self.menu["items"]) * (self.MENU_SIZE + 5)
        fx = min(max(self.menu["x"] * s, 0), max(fw - self.MENU_WIDTH, 0))
        fy = min(max(self.menu["y"] * s, 0), max(fh - ph, 0))
        return int(fx) / s, int(fy) / s, (self.MENU_SIZE + 5) / s, self.MENU_WIDTH / s, s

    def _menu_hit(self, x, y):
        if self.menu is None:
            return None
        mx, my, lh, mw, s = self._menu_box()
        if not (mx <= x < mx + mw) or y < my + 7 / s:
            return None
        i = int((y - my - 7 / s) // lh)
        items = self.menu["items"]
        return i if 0 <= i < len(items) and items[i] is not None else None

    def _pick_node(self, x, y):
        sx, sy, ok = self._project([p for _n, p in self.node_points])
        d = np.hypot(sx - x, sy - y)
        d[~ok] = 1e9
        i = int(np.argmin(d))
        return self.node_points[i][0] if d[i] <= 9 else ""

    def step_entry(self, step):
        """Show the next / previous entry of the file on screen that has something to show."""
        if not self.request:
            files = sorted(self.world.dataset.files)
            if not files:
                return
            path, ei = files[0], -1 if step > 0 else 0
        else:
            path, ei = self.request[0], self.request[1]
        data = self.world.dataset.files.get(path) or []
        n = len(data)
        for k in range(1, n + 1):
            j = (ei + step * k) % n
            if self.world.dataset.targets_of(path, j) and isinstance(data[j], dict) and data[j].get("lights"):
                self.show(path, j, 0)
                _emit({"event": "picked", "path": path, "entry": j, "light": 0})
                return

    def select(self, i, tell_editor=False):
        self.selected = i
        if self.view is not None and i is not None and self.request:
            g = self.view.lights[i].group
            if g[:2] == self.request[:2]:            # same entry: it is now the light asked for
                self.request = g
        self.update_lights()
        if tell_editor and self.view is not None and i is not None:
            g = self.view.lights[i].group
            if g[0] in self.world.dataset.files:          # a placed light reference has no entry in the editor
                _emit({"event": "picked", "path": g[0], "entry": g[1], "light": g[2]})

    def _on_key(self, win, key, sc, action, mods):
        if action not in (self.glfw.PRESS, self.glfw.REPEAT):
            return
        g = self.glfw
        if self.menu is not None and key != g.KEY_ESCAPE:
            self.menu = None                             # a key closes the menu and does its own job
        o = self.opts
        relight = False
        if key == g.KEY_F:
            self.frame_model()
        elif key == g.KEY_L:
            self.frame_light()
        elif key == g.KEY_TAB:
            n = len(self.view.lights) if self.view else 0
            if n:
                step = -1 if mods & g.MOD_SHIFT else 1
                self.select(((self.selected if self.selected is not None else -1) + step) % n, tell_editor=True)
        elif key == g.KEY_ESCAPE:
            if self.menu is not None:
                self.menu = None
            else:
                self.select(None)
        elif key == g.KEY_S:
            o["solo"] = not o["solo"]
            relight = True
        elif key == g.KEY_A:
            self.show_all = not self.show_all
            self.refresh()
        elif key == g.KEY_R:
            o["rings"] = (o["rings"] + 1) % 3
            self._rebuild_overlays()
        elif key == g.KEY_M:
            o["markers"] = not o["markers"]
        elif key == g.KEY_N:
            o["nodes"] = not o["nodes"]
            self._rebuild_overlays()
        elif key == g.KEY_G:
            o["grid"] = not o["grid"]
            self._rebuild_overlays()
        elif key == g.KEY_H:
            o["headlight"] = not o["headlight"]
        elif key == g.KEY_P:
            o["shadows"] = not o["shadows"]
            relight = True
        elif key == g.KEY_T:
            o["textures"] = not o["textures"]
        elif key in (g.KEY_1, g.KEY_2, g.KEY_3, g.KEY_4, g.KEY_5):
            o["mode"] = {g.KEY_1: 0, g.KEY_2: 1, g.KEY_3: 2, g.KEY_4: 3, g.KEY_5: 4}[key]
        elif key == g.KEY_W:
            o["wireframe"] = not o["wireframe"]
        elif key == g.KEY_B:
            o["two_sided"] = not o["two_sided"]
        elif key in (g.KEY_EQUAL, g.KEY_KP_ADD):
            o["exposure"] = min(o["exposure"] * 1.25, 32.0)
        elif key in (g.KEY_MINUS, g.KEY_KP_SUBTRACT):
            o["exposure"] = max(o["exposure"] / 1.25, 1 / 32)
        elif key == g.KEY_RIGHT_BRACKET:
            o["ambient_level"] = min(o["ambient_level"] + 1, len(self.ambients) - 1)
        elif key == g.KEY_LEFT_BRACKET:
            o["ambient_level"] = max(o["ambient_level"] - 1, 0)
        elif key in (g.KEY_UP, g.KEY_DOWN):
            self.step_entry(1 if key == g.KEY_DOWN else -1)
        elif key in (g.KEY_PAGE_DOWN, g.KEY_PAGE_UP):
            if self.targets and self.request:
                step = 1 if key == g.KEY_PAGE_DOWN else -1
                self.target_index = (self.target_index + step) % len(self.targets)
                self.opts["world_which"] = 0          # another model / form: its first placement
                self.show(*self.request, keep_camera=False, target_index=self.target_index)
        elif key == g.KEY_F5:
            self.world.clear_cache()
            self.tex_failed.clear()
            self.refresh()
        elif key == g.KEY_F1:
            o["help"] = not o["help"]
        elif key == g.KEY_U:
            o["clean"] = not o.get("clean", False)
        elif key == g.KEY_Z and mods & g.MOD_CONTROL:
            _emit({"event": "redo" if mods & g.MOD_SHIFT else "undo"})
        elif key == g.KEY_Y and mods & g.MOD_CONTROL:
            _emit({"event": "redo"})
        elif key == g.KEY_Y:
            o["sun"] = (o["sun"] + 1) % len(self.SUN_STEPS)
            self._apply_sun()
        elif key == g.KEY_I:
            o["cell_light"] = not o.get("cell_light", True)
        elif key == g.KEY_J:
            o["room_lights"] = not o.get("room_lights", True)
            self.refresh()
        elif key == g.KEY_K:
            o["animate"] = not o["animate"]
            self._anim_t0 = time.perf_counter()
            if not o["animate"]:
                relight = True
        elif key == g.KEY_O:
            self._toggle_saved()
        elif key == g.KEY_F12:
            self.save_picture()
        elif key == g.KEY_C:
            o["world"] = not o["world"]
            self.refresh()
        elif key in (g.KEY_COMMA, g.KEY_PERIOD) and o["world"]:
            o["world_which"] = o["world_which"] + (1 if key == g.KEY_PERIOD else -1)
            self.refresh()
        if relight:
            self.update_lights()
        self._mark()

    # ------------------------------------------------------------------ HUD

    def _hud(self, size):
        w, h = size
        left = hud.Panel(min(560, max(int(w * 0.42), 280)))
        v = self.view
        if v is None:
            left.add("Light Placer 3D Viewer", hud.ACCENT, bold=True)
            if self.world.dataset.files:
                left.add("Press Down to show the first entry of the loaded file, or pick a search "
                         "result in the editor and press 'View in 3D' (F3).", hud.TEXT)
            else:
                left.add("Load a Light Placer file or folder in the editor; its entries show here.", hud.TEXT)
        else:
            t = v.target
            head = "%s  %s" % ("Model" if t.kind == "model" else "Form", t.text)
            if len(self.targets) > 1:
                head += "   (%d of %d - PgUp/PgDn)" % (self.target_index + 1, len(self.targets))
            left.add(head, hud.ACCENT, bold=True)
            if t.kind == "form" and t.form_desc:
                left.add(t.form_desc, hud.DIM)
            if t.model:
                left.add("mesh: %s" % scene.mesh_path(t.model), hud.DIM)
            if v.mesh_origin:
                left.add("from: %s" % v.mesh_origin, hud.DIM)
            if t.note:
                left.add(t.note, hud.WARN)
            for p in v.problems:
                left.add(p, hud.ERR if v.nif is None else hud.WARN)
            scope = ("every loaded file's groups for this object (A)" if self.show_all
                     else "this entry only (A: every loaded file)")
            own = getattr(v, "own_count", len(v.lights))
            left.add("Showing %s: %d group%s, %d light%s" % (scope, len(v.reports), "" if len(v.reports) == 1 else "s",
                                                            own, "" if own == 1 else "s"), hud.TEXT)
            if self.opts.get("world"):
                room_n = len(v.lights) - own
                left.add("   room lights (J): %s" % (("%d placed around it (light references and the loaded files' Light "
                                                       "Placer lights on other objects)" % room_n) if self.opts.get("room_lights", True)
                                                      else "off"), hud.DIM)
            ctx = getattr(v, "context", None)
            if self.opts["world"]:
                if ctx is None:
                    left.add("Surroundings: loading...", hud.DIM)
                elif not ctx["count"]:
                    left.add("Surroundings: %s" % ctx["where"], hud.WARN)
                else:
                    left.add("Surroundings: placement %d of %d (, / .) - %s - %d objects within %d units" % (
                        ctx["which"] + 1, ctx["count"], ctx["where"], ctx["objects"], WORLD_RADIUS), hud.TEXT)
                    cl = ctx.get("cell_light")
                    if cl and self.opts.get("cell_light", True):
                        parts = ([cl["source"]] if cl.get("source") else []) + ([cl["room"]] if cl.get("room") else []) + [
                                 "template %s" % cl["template"] if cl["template"] else "the cell's own lighting",
                                 "imagespace %s" % cl["imagespace"] if cl["imagespace"] else "no imagespace"]
                        left.add("   room lighting (I): %s" % ", ".join(parts + cl.get("notes", [])), hud.DIM)
                    elif cl:
                        left.add("   room lighting off (I): the viewer's own ambient light", hud.DIM)
                    elif ctx.get("exterior"):
                        left.add("   outdoors: the game lights it by its weather (Y steps a sun and sky)", hud.DIM)
                    if ctx.get("removed"):
                        pass                                  # the where line already says the game shows nothing
                    elif ctx.get("white"):
                        if ctx["which"] < ctx.get("listed", 0):
                            left.add("   a place the whiteList names (%d of the %d)" % (ctx["listed"], ctx["count"]), hud.OK)
                        else:
                            left.add("   not named in the whiteList - Light Placer puts no light here in game", hud.WARN)
            if self.opts["solo"]:
                left.add("SOLO: only the selected light shines (S)", hud.WARN, bold=True)
            left.gap()
            shown = 0
            own = getattr(v, "own_count", len(v.lights))
            for i, L in enumerate(v.lights):
                if i >= own and i != self.selected:
                    continue                              # the room's lights are counted above, listed only when selected
                if shown >= 16:
                    left.add("... %d more (Tab to step through)" % (own - shown), hud.DIM)
                    break
                c = np.abs(np.array(L.color, float))
                sw = tuple(np.clip(c / max(c.max(), 1e-6) * 255, 0, 255)) if c.max() > 0 else (90, 90, 90)
                mark = ">" if i == self.selected else " "
                txt = "%s %s  %s  r %.0f  fade %.2f%s%s" % (
                    mark, L.light_edid, L.attach, L.radius, L.json_fade,
                    "  shadow" if L.shadow else "", "  ISL" if L.isl else "")
                col = hud.DIM if L.hidden_reason else (hud.TEXT if i == self.selected else hud.DIM)
                if i == self.selected:
                    col = hud.ACCENT
                left.add(txt, col, bold=(i == self.selected), swatch=sw)
                shown += 1
            if len(v.lights) > gfx.MAX_LIGHTS:
                left.add("Only the first %d lights shine in this preview." % gfx.MAX_LIGHTS, hud.WARN)
            bad = [r for r in v.reports if r.status != "placed"]
            for r in bad[:6]:
                left.add("%s: %s" % (r.light_field or "(no light)", r.reason or r.status), hud.ERR)
            for r in v.reports:
                for e in r.extras:
                    if e.startswith("KEY "):
                        left.add("%s entry %d lights[%d]: %s" % (os.path.basename(r.group[0]), r.group[1],
                                                                r.group[2], e), hud.ERR)
        left.key = "info"
        panels = [(left, "tl")]
        if v is not None and self.selected is not None and self.selected < len(v.lights):
            detail = self._detail_panel(v, v.lights[self.selected], w)
            detail.key = "light"
            panels.append((detail, "tr"))
        bottom = hud.Panel(min(w - 20, 760), size=13, key="keys")
        bottom.add("Keys and view", hud.ACCENT, bold=True)
        if self.opts["help"]:
            for line in KEYS_HELP:
                bottom.add(line, hud.DIM)
        mode = {0: "lit", 1: "unlit", 2: "normals", 3: "grey clay",
                4: "reach map of the selected light"}.get(self.opts["mode"], "lit")
        bottom.add("view: %s   exposure %.2f   ambient %d/3   rings %s   %s%s" % (
            mode, self.opts["exposure"], self.opts["ambient_level"], ["off", "selected", "all"][self.opts["rings"]],
            "shadows on" if self.opts["shadows"] else "shadows off",
            ("   grid %g units" % getattr(self, "grid_step", 0)) if self.opts["grid"] else ""), hud.TEXT)
        sun = self.SUN_STEPS[self.opts["sun"] % len(self.SUN_STEPS)]
        tags = []
        if sun:
            tags.append("sun: " + sun[0])
        if self.opts["animate"]:
            tags.append("flicker playing")
        if self.opts["saved"]:
            tags.append("SHOWING THE SAVED FILE, NOT YOUR EDITS (O)")
        if tags:
            bottom.add("   ".join(tags), hud.WARN if self.opts["saved"] else hud.ACCENT)
        if self.hover_node:
            bottom.add("node: %s" % self.hover_node, hud.ACCENT, bold=True)
        if self.tex_pending:
            bottom.add("loading %d texture%s..." % (len(self.tex_pending), "" if len(self.tex_pending) == 1 else "s"), hud.DIM)
        bottom.add(self.status, self.status_color)
        panels.append((bottom, "bl"))
        for p, _a in panels:
            self._fold(p)
        # the top-left panel never runs under the bottom one: it stops where that one starts
        left.max_h = max(h - 30 - (12 + len(bottom.lines) * (bottom.size + 5) + 8 * (bottom.size + 5)), 80)
        # the panels under the menu are kept while only the menu changes (moving over its rows)
        key = repr((tuple(size), [(p.width, a, p.lines) for p, a in panels]))   # lines hold arrays: compared as text
        if getattr(self, "_hud_base_key", None) != key:
            self._hud_base = hud.render((w, h), panels)
            self._hud_base_key = key
        if self.menu is not None:
            m = hud.Panel(self.MENU_WIDTH, size=self.MENU_SIZE, bg=(26, 27, 36, 250), border=(93, 179, 240, 255))
            for i, it in enumerate(self.menu["items"]):
                if it is None:
                    m.gap()
                elif i == self.menu["hover"]:
                    m.add(it[0], hud.ACCENT, bold=True)
                else:
                    m.add(it[0], hud.TEXT)
            s = self._menu_scale()
            return hud.render_onto(self._hud_base, [(m, (self.menu["x"] * s, self.menu["y"] * s))])
        return self._hud_base

    def _fold(self, p):
        """A panel's header carries [-] (click folds it) or [+] (click opens it); a folded panel keeps only its header
        (the keys panel also its status line, so a load or an error still shows)."""
        if p.key is None or not p.lines:
            return
        folded = self.collapsed.get(p.key, False)
        text, color, bold, swatch, indent = p.lines[0]
        head = ("[+] " if folded else "[-] ") + text
        if folded:
            keep = [p.lines[-1]] if p.key == "keys" and len(p.lines) > 1 else []
            p.lines = [(head, color, bold, swatch, indent)] + keep
        else:
            p.lines[0] = (head, color, bold, swatch, indent)

    def _header_at(self, x, y):
        """The keyed panel whose header row is under the window point (x, y), or None."""
        s = self._menu_scale()
        fx, fy = x * s, y * s
        for key, (x0, y0, x1, y1) in hud.HEADERS.items():
            if x0 <= fx < x1 and y0 <= fy < y1:
                return key
        return None

    def _detail_panel(self, v, L, w):
        p = hud.Panel(min(430, max(int(w * 0.34), 250)))
        p.add(L.light_edid, hud.ACCENT, bold=True)
        p.add(L.light_desc, hud.DIM)
        p.add("group: %s  entry %d  lights[%d]" % (os.path.basename(L.group[0]), L.group[1], L.group[2]), hud.DIM)
        p.add("attach: %s" % L.attach)
        p.add("position: %.1f, %.1f, %.1f" % tuple(L.position))
        c = L.color
        p.add("color: %.3f %.3f %.3f  (%s)" % (c[0], c[1], c[2], L.color_from),
              swatch=tuple(np.clip(np.abs(np.array(c)) / max(max(abs(x) for x in c), 1e-6) * 255, 0, 255)))
        if L.isl:
            p.add("inverse square (CS): fade %.3f, shader brightness %.3f" % (L.json_fade, L.fade))
            p.add("reach %.1f (from brightness, size %.3f, cutoff %.3f)" % (L.radius, L.size, L.cutoff))
            p.add("Light Placer radius %.1f is not used by inverse-square lights" % L.lp_radius, hud.DIM)
        else:
            p.add("radius %.1f   fade %.3f" % (L.radius, L.fade))
        if L.shadow:
            p.add("shadow caster  depth bias %g  %s" % (L.shadow_bias, "" if L.fov_deg >= 360 else
                                                       "(%g deg; drawn as omni here)" % L.fov_deg))
        if L.portal_strict:
            p.add("portal strict", hud.DIM)
        if L.lp_flags:
            p.add("flags: %s" % "|".join(L.lp_flags), hud.DIM)
        if L.ligh_flags:
            p.add("LIGH flags: %s" % ", ".join(L.ligh_flags), hud.DIM)
        if L.hidden_reason:
            p.add("hidden in game: %s" % L.hidden_reason, hud.WARN)
        rep = next((r for r in v.reports if r.group == L.group), None)
        if rep:
            for f in rep.filters:
                p.add(f, hud.WARN)
            for e in rep.extras:
                p.add(e, hud.ERR if e.startswith("KEY ") else hud.DIM)
        p.add("brightness at 50%% reach: %.0f%%" % (100 * L.intensity_at(L.radius * 0.5) /
                                                   max(L.intensity_at(0.0), 1e-9)), hud.DIM)
        self._curve(p, L)
        return p

    @staticmethod
    def _curve(p, L):
        """The light's falloff over its reach: inverse square (CS) or the game's own curve, each
        shown against the other, both scaled to 1 at a tenth of the reach."""
        r = max(float(L.radius), 1.0)
        ds = np.linspace(0.1 * r, r, 96)
        own = np.array([L.intensity_at(d) for d in ds])
        own = own / max(own[0], 1e-9)
        vanilla = 1.0 - (ds / r) ** 2
        vanilla = vanilla / max(vanilla[0], 1e-9)
        isl_col, van_col = (255, 196, 92, 255), (120, 170, 255, 255)
        if L.isl:
            p.add("falloff: inverse square (orange) - the game's own curve for the same reach (blue)", hud.DIM)
            p.graph([(vanilla, van_col), (own, isl_col)])
        else:
            sb = placer.SCALED_UNITS_SQ * 0.5
            fz = 1.0 / (r * min(max(placer.FADE_ZONE_BASE / r, 0.0), 1.0))
            t = np.clip((r - ds) * fz, 0.0, 1.0)
            isl = placer.SCALED_UNITS_SQ / (ds * ds + sb) * (t * t * (3 - 2 * t))
            isl = isl / max(isl[0], 1e-9)
            p.add("falloff: the game's own curve (blue) - inverse square at the same reach (orange)", hud.DIM)
            p.graph([(isl, isl_col), (own, van_col)])
        p.add("x: %.0f to %.0f units   y: brightness, 1 at %.0f units" % (0.1 * r, r, 0.1 * r), hud.DIM)

    # ------------------------------------------------------------------ loop

    def draw(self, fbo=None, size=None):
        if size is None:
            size = self.glfw.get_framebuffer_size(self.win)
        if size[0] <= 0 or size[1] <= 0:
            return
        if self.hud_dirty or getattr(self, "_hud_size", None) != size:
            self.rend.set_hud(self._hud(size))
            self._hud_size = size
            self.hud_dirty = False
        view, proj, eye = self.matrices(size)
        o = dict(self.opts)
        o["cell"] = self.cell_uniforms()
        o["ambient"] = self.ambients[self.opts["ambient_level"]]
        sun = self.SUN_STEPS[self.opts["sun"] % len(self.SUN_STEPS)]
        if sun:
            o["ambient"] = tuple(max(a, b) for a, b in zip(o["ambient"], sun[5]))
        o["reach_light"] = self.selected if self.selected is not None else -1
        if fbo is not None:
            self.rend.render(fbo, size, view, proj, eye, o)
            return
        # the window: drawn 4x multisampled off screen, then resolved onto it
        size = tuple(size)
        if getattr(self, "_msaa_size", None) != size:
            for b in getattr(self, "_msaa_bufs", []):
                b.release()
            if getattr(self, "_msaa", None) is not None:
                self._msaa.release()
            self._msaa_bufs = [self.ctx.renderbuffer(size, 4, samples=4),
                               self.ctx.depth_renderbuffer(size, samples=4)]
            self._msaa = self.ctx.framebuffer(color_attachments=[self._msaa_bufs[0]],
                                              depth_attachment=self._msaa_bufs[1])
            self._msaa_size = size
        self.rend.render(self._msaa, size, view, proj, eye, o)
        self.ctx.copy_framebuffer(self.ctx.screen, self._msaa)

    def handle_ipc(self, msg):
        cmd = msg.get("cmd")
        if cmd == "dataset":
            files = msg.get("files") or {}
            if self.opts.get("saved"):          # the saved-file view was of the old data
                self.opts["saved"] = False
                self._edited_copy = None
            self.world.dataset.set_all(files)
            self.refresh()
            if files and not self.request:       # a warm start: read the load order before it is shown
                self.ensure_source(next(iter(files)))
        elif cmd == "file":
            ec = getattr(self, "_edited_copy", None)
            if self.opts.get("saved") and ec and ec[0] == msg.get("path"):
                self._edited_copy = (ec[0], msg.get("data"))
                return
            self.world.dataset.set_file(msg.get("path"), msg.get("data"))
            if self.request and (msg.get("path") == self.request[0] or self.show_all):
                self.refresh()
        elif cmd == "show":
            path, entry, light = msg.get("path"), int(msg.get("entry", 0)), msg.get("light")
            same = (self.request is not None and self.view is not None
                    and tuple(self.request[:2]) == (path, entry))
            # another light of the entry on screen: keep the camera and the model / form shown
            self.show(path, entry, light, keep_camera=same,
                      target_index=self.target_index if same else None)
            self.raise_window()
        elif cmd == "source":
            new = {k: msg.get(k) for k in ("mo2_ini", "mo2_profile", "data_dir") if msg.get(k)}
            if new == self.settings and getattr(self, "_source_state", None) in ("loading", "ready"):
                return                       # nothing changed
            self.settings = new
            self._source_state = None
            self.world.clear_cache()
            self.rend.drop_textures()        # the same path can be another file in another setup
            self.tex_failed.clear()
            for key, _rgba in self.tex_ready:
                self.tex_pending.discard(key)
            self.tex_ready.clear()
            if self.request:
                self.ensure_source(self.request[0])
                self._pending_show = (*self.request, True, self.target_index)
        elif cmd == "raise":
            self.raise_window()
        elif cmd == "clear":
            self.request = None
            self.targets = []
            self.view = None
            self.selected = None
            self.rend.clear_scene()
            self.rend.set_lights([], [])
            self._rebuild_overlays()
            self.status = "The entry shown before was removed or moved by an edit - pick it again."
            self.status_color = hud.WARN
            self.glfw.set_window_title(self.win, "Light Placer 3D Viewer")
        elif cmd == "select":
            i = msg.get("index")
            if self.view is not None and isinstance(i, int) and 0 <= i < len(self.view.lights):
                self.select(i, tell_editor=bool(msg.get("tell")))
        elif cmd == "shot":
            # a picture of the current view (used by tests and for sharing a setup)
            size = tuple(msg.get("size") or (1280, 800))
            self.screenshot(msg["path"], size)
            v = self.view
            _emit({"event": "shot", "path": msg["path"], "status": self.status,
                   "lights": [{"light": L.light_edid, "attach": L.attach, "radius": round(L.radius, 2),
                               "fade": round(L.json_fade, 3),
                               "position": [round(float(x), 2) for x in L.position]}
                              for L in (v.lights if v else [])]})
        elif cmd == "quit":
            self.running = False

    def raise_window(self):
        g = self.glfw
        if os.environ.get("LIGHTVIEW_HIDDEN") == "1":       # test runs keep the window hidden
            return
        try:
            g.restore_window(self.win)
            g.show_window(self.win)
            g.focus_window(self.win)
        except Exception:
            pass

    def run(self, ipc_q: queue.Queue | None = None):
        g = self.glfw
        _emit({"event": "ready"})
        while self.running:
            if g.window_should_close(self.win):
                if ipc_q is None:
                    break
                # beside the editor, closing only hides: Open 3D Viewer brings it back at once
                g.set_window_should_close(self.win, False)
                g.hide_window(self.win)
                _emit({"event": "hidden"})
            if self.dirty:
                g.poll_events()
            else:
                g.wait_events_timeout(0.05 if self.pending_click is not None else 0.25)
            self._run_pending_click()
            if ipc_q is not None:
                while True:
                    try:
                        msg = ipc_q.get_nowait()
                    except queue.Empty:
                        break
                    if msg is None:
                        self.running = False
                        break
                    self.handle_ipc(msg)
            self._drain()
            if self.opts["animate"] and self.view is not None and self.view.lights:
                t = time.perf_counter() - getattr(self, "_anim_t0", 0.0)
                lights = self._animated_lights(t)
                mask = [1.0 if not (self.opts["solo"] and self.selected is not None) or i == self.selected else 0.0
                        for i in range(len(lights))]
                self.rend.set_lights(lights, mask, shadows_on=self.opts["shadows"], keep_shadows=True)
                self.dirty = True
            if self.dirty:
                self.dirty = False
                self.draw()
                g.swap_buffers(self.win)
        self.tex_pool.shutdown(wait=False, cancel_futures=True)
        g.terminate()

    def screenshot(self, path, size=(1280, 800)):
        from PIL import Image
        bufs = [self.ctx.renderbuffer(size, 4, samples=4), self.ctx.depth_renderbuffer(size, samples=4),
                self.ctx.renderbuffer(size, 4)]
        fbo = self.ctx.framebuffer(color_attachments=[bufs[0]], depth_attachment=bufs[1])
        out = self.ctx.framebuffer(color_attachments=[bufs[2]])
        try:
            self.hud_dirty = True
            self.draw(fbo, size)
            self.ctx.copy_framebuffer(out, fbo)
            data = out.read(components=3)
            img = Image.frombytes("RGB", size, data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            from PIL import PngImagePlugin  # noqa: F401 - registers PNG where the packed program skipped Pillow's plugin scan
            img.save(path, format="PNG")
        finally:
            fbo.release()
            out.release()
            for b in bufs:
                b.release()
            self.hud_dirty = True
            self._mark()


def _stdin_reader(q: queue.Queue, wake):
    try:
        src = open(0, "rb", closefd=False)
    except OSError:
        q.put(None)
        wake()
        return
    for line in src:
        line = line.strip()
        if not line:
            continue
        try:
            q.put(json.loads(line.decode("utf-8", "replace")))
        except ValueError:
            continue
        wake()
    q.put(None)       # the editor went away
    wake()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Light Placer 3D Viewer")
    ap.add_argument("--json", help="open this Light Placer file (standalone)")
    ap.add_argument("--entry", type=int, default=0)
    ap.add_argument("--light", type=int, default=None)
    ap.add_argument("--target", type=int, default=0, help="which model / form of the entry")
    ap.add_argument("--mo2-ini")
    ap.add_argument("--mo2-profile")
    ap.add_argument("--data-dir")
    ap.add_argument("--fold", default="", help="picture tests: panels shown folded, info,light,keys")
    ap.add_argument("--extra-mod", help="picture tests: one more mod folder on top of the load order")
    ap.add_argument("--extra-plugins", help="picture tests: that mod's plugins, a.esp|b.esp")
    ap.add_argument("--all", action="store_true", help="show every loaded file's groups for the object")
    ap.add_argument("--shot", help="render one picture to this PNG and exit")
    ap.add_argument("--shot-size", default="1280x800")
    ap.add_argument("--yaw", type=float)
    ap.add_argument("--pitch", type=float)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--mode", type=int)
    ap.add_argument("--solo", action="store_true")
    ap.add_argument("--select", type=int)
    ap.add_argument("--ipc", action="store_true", help="take commands on stdin (from the editor)")
    ap.add_argument("--start-hidden", action="store_true",
                    help="start with the window hidden (the editor's warm start); shown on raise / show")
    ap.add_argument("--opt", action="append", default=[], help="view option key=value (picture tests)")
    args, _rest = ap.parse_known_args(argv)
    # a windowed (packed) program has no sys.stderr: send errors to the pipe the editor
    # gave as stderr (its log file), so a failure is never silent
    if sys.stderr is None:
        try:
            sys.stderr = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
        except OSError:
            try:
                from .link import log_path
                sys.stderr = open(log_path(), "a", encoding="utf-8", errors="replace", buffering=1)
            except OSError:
                pass

    shot = bool(args.shot)
    hidden = shot or args.start_hidden or os.environ.get("LIGHTVIEW_HIDDEN") == "1"
    global _OUT
    if args.ipc:
        try:
            _OUT = open(1, "wb", buffering=0, closefd=False)
        except OSError:
            _OUT = None
    v = Viewer(visible=not hidden, standalone=not args.ipc)
    for k in ("mo2_ini", "mo2_profile", "data_dir", "extra_mod", "extra_plugins"):
        if getattr(args, k):
            v.settings[k] = getattr(args, k)
    if args.all:
        v.show_all = True
    ipc_q = None
    if args.ipc:
        ipc_q = queue.Queue()
        threading.Thread(target=_stdin_reader, args=(ipc_q, v._wake), daemon=True).start()
    for kv in args.opt:                 # options that shape the build (surroundings) go in first
        k, _, val = kv.partition("=")
        if k in ("world", "world_which", "room_lights") and k in v.opts:
            cur = v.opts[k]
            v.opts[k] = (val.lower() in ("1", "true", "on", "yes")) if isinstance(cur, bool) else type(cur)(val)
    if args.json:
        folder_files = {}
        p = os.path.abspath(args.json)
        with open(p, "rb") as f:
            folder_files[p] = json.loads(f.read().decode("utf-8-sig"))
        v.world.dataset.set_all(folder_files)
        v.show(p, args.entry, args.light, target_index=args.target)
    if not shot:
        v.run(ipc_q)
        return 0
    # picture mode: wait for the view and its textures, then draw once
    deadline = time.time() + 600
    while time.time() < deadline:
        v.glfw.poll_events()
        v._drain()
        if v.view is not None and not v.tex_pending and getattr(v, "_source_state", "") == "ready":
            break
        if getattr(v, "_source_state", "") == "failed":
            break
        time.sleep(0.05)
    if args.yaw is not None:
        v.yaw = math.radians(args.yaw)
    if args.pitch is not None:
        v.pitch = math.radians(args.pitch)
    v.dist *= args.zoom
    if args.mode is not None:
        v.opts["mode"] = args.mode
    if args.select is not None and v.view and args.select < len(v.view.lights):
        v.selected = args.select
    if args.solo:
        v.opts["solo"] = True
    for k in [s.strip() for s in args.fold.split(",") if s.strip()]:
        v.collapsed[k] = True
    for kv in args.opt:
        k, _, val = kv.partition("=")
        if k in v.opts:
            cur = v.opts[k]
            v.opts[k] = (val.lower() in ("1", "true", "on", "yes")) if isinstance(cur, bool) else type(cur)(val)
    v.update_lights()
    w, h = (int(x) for x in args.shot_size.lower().split("x"))
    v.screenshot(args.shot, (w, h))
    print(json.dumps({"shot": args.shot, "status": v.status,
                      "lights": [(L.light_edid, L.attach, [round(float(x), 2) for x in L.position])
                                 for L in (v.view.lights if v.view else [])],
                      "textures_failed": v.tex_failed}))
    v.glfw.terminate()
    return 0
