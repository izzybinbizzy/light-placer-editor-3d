"""
What the viewer shows: the editor's loaded Light Placer files, Light Placer's two
lookup tables built from them exactly as the plugin builds them (models by path,
forms by ID - Manager.cpp ProcessConfigs), and one "target" at a time: a model
path or a form, with every light group in every loaded file that would attach to
a placed object of it.
"""
from __future__ import annotations

import configparser
import json
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import celllight, dds, esp, nif, placer, refs, vfs


def texture_rel(path: str) -> str:
    """A texture path as the game looks it up: from its 'textures\\' folder on. Many meshes carry
    their author's full build path ('skyrimhd\\build\\pc\\data\\textures\\...'); the game drops
    everything before 'textures\\'."""
    p = path.replace("/", "\\").strip().lstrip("\\")
    low = p.lower()
    if low.startswith("textures\\"):
        return p
    k = low.find("\\textures\\")
    if k >= 0:
        return p[k + 1:]
    if low.startswith("data\\"):
        p = p[5:]
        if p.lower().startswith("textures\\"):
            return p
    return "textures\\" + p


def model_key(s: str) -> str:
    return str(s).strip().lower()


def mesh_path(model: str) -> str:
    """A record / Light Placer model path is relative to Data\\Meshes."""
    p = str(model).replace("/", "\\").strip().lstrip("\\")
    if p.lower().startswith("meshes\\"):
        return p
    return "meshes\\" + p


@dataclass
class Target:
    kind: str                     # "model" | "form"
    text: str                     # as written in the JSON
    model: str | None = None      # model path (relative to meshes)
    form_key: tuple | None = None
    form_desc: str = ""
    note: str = ""
    follow_switch: bool = False


@dataclass
class View:
    target: Target
    nif: nif.NifFile | None
    mesh_origin: str
    lights: list
    reports: list
    problems: list = field(default_factory=list)
    groups: list = field(default_factory=list)       # (path, ei, li) applied


class Dataset:
    def __init__(self):
        self.files: dict[str, list] = {}
        self.lock = threading.RLock()
        self._models = None
        self._forms_raw = None
        self._forms_keyed = None          # (records, {form key: groups}) - the texts resolved once

    def set_all(self, files: dict):
        with self.lock:
            self.files = {p: d for p, d in files.items() if isinstance(d, list)}
            self._models = None
            self._forms_raw = None
            self._forms_keyed = None

    def set_file(self, path: str, data):
        with self.lock:
            if isinstance(data, list):
                self.files[path] = data
            else:
                self.files.pop(path, None)
            self._models = None
            self._forms_raw = None
            self._forms_keyed = None

    def _build(self):
        models, forms = {}, {}
        for path, data in self.files.items():
            for ei, entry in enumerate(data):
                if not isinstance(entry, dict):
                    continue
                lights = entry.get("lights")
                if not isinstance(lights, list):
                    continue
                ids_m = entry.get("models") if isinstance(entry.get("models"), list) else []
                ids_f = []
                for k in ("formIDs", "visualEffects"):
                    if isinstance(entry.get(k), list):
                        ids_f.extend(entry[k])
                for li, le in enumerate(lights):
                    if not isinstance(le, dict):
                        continue
                    for m in ids_m:
                        models.setdefault(model_key(m), []).append((path, ei, li))
                    for f in ids_f:
                        forms.setdefault(str(f).strip(), []).append((path, ei, li))
        self._models, self._forms_raw = models, forms

    def groups_for_model(self, model: str):
        with self.lock:
            if self._models is None:
                self._build()
            return list(self._models.get(model_key(model), []))

    def groups_for_form(self, key, records):
        with self.lock:
            if self._forms_raw is None:
                self._build()
            if self._forms_keyed is None or self._forms_keyed[0] is not records:
                keyed = {}
                for text, groups in self._forms_raw.items():
                    k = records.key_from_string(text)
                    if k is not None:
                        keyed.setdefault(k, []).extend(groups)
                self._forms_keyed = (records, keyed)
            return list(self._forms_keyed[1].get(key, []))

    def entry(self, path, ei):
        with self.lock:
            data = self.files.get(path)
            if data is None or not (0 <= ei < len(data)) or not isinstance(data[ei], dict):
                return None
            return data[ei]

    def lights_entry(self, path, ei, li):
        e = self.entry(path, ei)
        if e is None:
            return None
        lights = e.get("lights")
        if isinstance(lights, list) and 0 <= li < len(lights) and isinstance(lights[li], dict):
            return lights[li]
        return None

    def targets_of(self, path, ei):
        e = self.entry(path, ei)
        if e is None:
            return []
        out = []
        for m in e.get("models") or []:
            out.append(Target("model", str(m), model=str(m)))
        for k in ("formIDs", "visualEffects"):
            for f in e.get(k) or []:
                out.append(Target("form", str(f)))
        return out


def read_lp_settings(source: vfs.DataSource) -> placer.Settings:
    """po3_LightPlacer.ini then every Data\\LightPlacer\\**\\*.ini, later files winning
    (Settings.cpp)."""
    s = placer.Settings()
    inis = []
    o = source.find_loose("SKSE\\Plugins\\po3_LightPlacer.ini")
    if o:
        inis.append(o.full)
    seen = {}
    for name, root in reversed(source.loose_roots):
        base = os.path.join(root, "LightPlacer")
        if not os.path.isdir(base):
            for d in (os.listdir(root) if os.path.isdir(root) else []):
                if d.lower() == "lightplacer":
                    base = os.path.join(root, d)
                    break
        if not os.path.isdir(base):
            continue
        for dp, _dn, fns in os.walk(base):
            for fn in fns:
                if fn.lower().endswith(".ini"):
                    rel = os.path.relpath(os.path.join(dp, fn), base).lower()
                    seen[rel] = os.path.join(dp, fn)
    inis.extend(seen[k] for k in sorted(seen))
    for ip in inis:
        cp = configparser.ConfigParser(strict=False, interpolation=None, allow_no_value=True)
        try:
            cp.read(ip, encoding="utf-8-sig")
        except (configparser.Error, UnicodeDecodeError, OSError):
            continue
        for sec in cp.sections():
            if sec.lower() != "settings":
                continue
            for k, v in cp.items(sec):
                try:
                    if k.lower() == "fgloballightradiusmult":
                        s.radius_mult = float(v.split(";")[0])
                    elif k.lower() == "fgloballightfademult":
                        s.fade_mult = float(v.split(";")[0])
                except ValueError:
                    pass
    s.ini_files = inis
    return s


def read_pbr_patcher(source: vfs.DataSource) -> dict:
    """PBR NIF Patcher entries (Data\\PBRNifPatcher\\**\\*.json): the runtime patcher
    swaps a shape's textures for its textures\\pbr\\ set. -> {texture key: entry}"""
    files = {}
    for _name, root in reversed(source.loose_roots):
        base = None
        try:
            for d in os.listdir(root):
                if d.lower() == "pbrnifpatcher":
                    base = os.path.join(root, d)
                    break
        except OSError:
            continue
        if not base:
            continue
        for dp, _dn, fns in os.walk(base):
            for fn in fns:
                if fn.lower().endswith(".json"):
                    files[os.path.relpath(os.path.join(dp, fn), base).lower()] = os.path.join(dp, fn)
    out = {}
    for k in sorted(files):
        try:
            with open(files[k], "rb") as f:
                data = json.loads(f.read().decode("utf-8-sig"))
        except (OSError, ValueError):
            continue
        for e in data if isinstance(data, list) else []:
            if isinstance(e, dict) and e.get("texture"):
                key = str(e["texture"]).replace("/", "\\").lower().strip("\\")
                if key.endswith(".dds"):
                    key = key[:-4]
                out[key] = e
    return out


class World:
    """Data source + records + dataset; builds Views. Thread-safe enough for one
    worker building while the UI thread reads finished Views."""

    def __init__(self):
        self.source: vfs.DataSource | None = None
        self.records: esp.Records | None = None
        self.lp_settings = placer.Settings()
        self.dataset = Dataset()
        self.nif_cache: dict[str, tuple] = {}
        self._cache_lock = threading.Lock()
        self.pbr: dict = {}
        self.status = ""

    def set_source(self, source: vfs.DataSource, progress=None):
        self.source = source
        self.records = None
        self.clear_cache()
        self.__dict__.pop("_land_images", None)       # a new load order paints its own ground
        self.__dict__.pop("_land_cache", None)
        if progress:
            progress("Reading the load order (%d plugins)..." % len(source.plugins))
        self.records = esp.Records(source, progress=progress)
        self.lp_settings = read_lp_settings(source)
        self.pbr = read_pbr_patcher(source)

    def texture_plan(self, shape) -> dict:
        """Which texture files a shape shows in game: its own slots, or the PBR NIF
        Patcher's textures\\pbr\\ set when an entry names its diffuse texture."""
        sh = shape.shader
        plan = {}
        if sh is None:
            return plan
        slots = list(sh.textures or [])
        if sh.kind != "lighting":
            if slots and slots[0]:
                plan["diffuse"] = slots[0]
            if len(slots) > 1 and slots[1] and sh.flags1 & nif.SF1_GREYSCALE_COLOR:
                plan["palette"] = slots[1]
            return plan
        if slots and slots[0]:
            plan["diffuse"] = slots[0]
        if len(slots) > 1 and slots[1] and not (sh.flags1 & nif.SF1_MODEL_SPACE_NORMALS):
            plan["normal"] = slots[1]
        if len(slots) > 2 and slots[2] and (sh.flags2 & nif.SF2_GLOW_MAP or sh.shader_type == 2):
            plan["glow"] = slots[2]
        d = plan.get("diffuse", "")
        if d and self.pbr:
            rel = d.replace("/", "\\").lower().strip("\\")
            if rel.startswith("textures\\"):
                rel = rel[9:]
            if rel.startswith("pbr\\"):
                return plan
            stem = rel[:-4] if rel.endswith(".dds") else rel
            e = self.pbr.get(stem) or self.pbr.get(stem.rsplit("\\", 1)[-1])
            if e is None:                       # an entry naming the path's last folders + file
                parts = stem.split("\\")
                for i in range(1, len(parts) - 1):
                    e = self.pbr.get("\\".join(parts[i:]))
                    if e is not None:
                        break
            if e is not None:
                base = "textures\\pbr\\" + stem
                plan["diffuse"] = base + ".dds"
                plan["normal"] = base + "_n.dds"
                plan.pop("glow", None)
                if e.get("emissive"):
                    plan["glow"] = base + "_g.dds"
                    ec = e.get("emissive_color") or [1, 1, 1, 1]
                    sc = float(e.get("emissive_scale", 1.0) or 1.0)
                    try:
                        plan["emissive"] = (float(ec[0]) * sc, float(ec[1]) * sc, float(ec[2]) * sc)
                    except (TypeError, ValueError, IndexError):
                        pass
                plan["pbr"] = True
        return plan

    def clear_cache(self):
        with self._cache_lock:
            self.nif_cache.clear()

    def load_nif(self, model: str):
        mp = mesh_path(model)
        key = mp.lower()
        with self._cache_lock:
            if key in self.nif_cache:
                return self.nif_cache[key]
        data, origin = self.source.read(mp)
        if data is None:
            res = (None, "", "mesh not found: %s" % mp)
        else:
            try:
                parsed = nif.read_nif(data, mp)
                from . import gfx                      # vertex buffers built here, on the worker
                gfx.prepare_vertex_data(parsed)
                res = (parsed, "%s (%s)" % (origin.where, origin.kind), "")
            except (nif.NifError, Exception) as e:     # a broken mesh must not stop the viewer
                res = (None, origin.where, "could not read %s: %s" % (mp, e))
        with self._cache_lock:
            if len(self.nif_cache) >= 256:               # oldest first (dicts keep insertion order)
                self.nif_cache.pop(next(iter(self.nif_cache)))
            self.nif_cache[key] = res
        return res

    def resolve(self, t: Target) -> Target:
        if t.kind == "form":
            key = self.records.key_from_string(t.text) if self.records else None
            t.form_key = key
            if key is None:
                t.note = "no form %r in the load order" % t.text
                return t
            model, rec, note = self.records.model_for(key)
            t.model = model
            t.form_desc = self.records.describe(key)
            t.note = note
            t.follow_switch = self.records.has_produce(key)
        return t

    _placements_lock = threading.Lock()

    def placements(self, progress=None):
        """The placed-object index of the load order, built once: a second caller (the background
        warm-up and a build) waits for the first instead of reading it twice."""
        with self._placements_lock:
            src, rec = self.source, self.records         # one load order, read and stored as one
            pl = getattr(self, "_placements", None)
            if pl is None or getattr(self, "_placements_src", None) is not src:
                pl = refs.Placements(src, rec, progress=progress)
                self._placements, self._placements_src = pl, src
            return pl

    def warm_placements(self):
        """Read the placed objects in the background once the load order is in, so pressing C
        later finds them ready."""
        src = self.source

        def job():
            try:
                if self.source is src:
                    self.placements()
            except Exception:           # a warm-up failure is retried when C asks for it
                pass

        threading.Thread(target=job, daemon=True, name="placements warm-up").start()

    LAND_TILES = 3              # a landscape texture repeats 3 times across a quarter cell
    LAND_PIXELS = 256           # each quarter cell is painted 256 pixels square
    DEFAULT_LAND = "textures\\landscape\\dirt02.dds"     # the game's own default land texture

    def _land_texture(self, form_key) -> np.ndarray:
        """A landscape texture's colors (h, w, 3 float 0..1), loaded once."""
        path = self.records.land_texture(form_key) if form_key else None
        rel = texture_rel(path) if path else self.DEFAULT_LAND
        cache = self.__dict__.setdefault("_land_cache", {})
        key = rel.lower()
        if key not in cache:
            img = None
            data, _o = self.source.read(rel)
            if data is not None:
                try:
                    img = dds.load_dds(data, 256)[0][:, :, :3].astype(np.float32) / 255.0
                except Exception:          # a broken texture paints the plain earth tone instead
                    img = None
            if img is None:
                img = np.full((4, 4, 3), (0.38, 0.35, 0.29), np.float32)
            cache[key] = img
        return cache[key]

    def _tiled(self, img: np.ndarray) -> np.ndarray:
        n = self.LAND_PIXELS
        h, w = img.shape[:2]
        ys = (np.arange(n) * h * self.LAND_TILES // n) % h
        xs = (np.arange(n) * w * self.LAND_TILES // n) % w
        return img[ys][:, xs]

    @staticmethod
    def _up(a: np.ndarray, n: int) -> np.ndarray:
        """Bilinear resample of a square grid of samples (edges on the first / last pixel)."""
        k = a.shape[0]
        t = np.linspace(0, k - 1, n)
        i0 = np.clip(np.floor(t).astype(int), 0, k - 2)
        f = (t - i0).astype(np.float32)
        a = a.astype(np.float32)
        extra = (1,) * (a.ndim - 2)               # trailing channels, if any
        fr = f.reshape((n, 1) + extra)
        fc = f.reshape((1, n) + extra)
        rows = a[i0] * (1 - fr) + a[i0 + 1] * fr
        return rows[:, i0] * (1 - fc) + rows[:, i0 + 1] * fc

    def land_image(self, land: dict) -> np.ndarray:
        """A cell's ground painted as the game layers it: each quarter's base texture, its
        alpha layers in order by their 17 x 17 opacities, times the cell's vertex colors.
        Row 0 is the cell's south edge (uv v = 0)."""
        n = self.LAND_PIXELS
        img = np.zeros((2 * n, 2 * n, 3), np.float32)
        res = land.get("resolve") or (lambda raw: None)
        for q in range(4):
            qx, qy = q % 2, q // 2
            col = self._tiled(self._land_texture(res(land["base"][q]))).copy()
            for quad, _lay, tex, op in land["layers"]:
                if quad != q:
                    continue
                a = self._up(np.clip(op, 0.0, 1.0), n)[:, :, None]
                col = col * (1 - a) + self._tiled(self._land_texture(res(tex))) * a
            img[qy * n:(qy + 1) * n, qx * n:(qx + 1) * n] = col
        if land.get("colors") is not None:
            img *= self._up(land["colors"].astype(np.float32) / 255.0, 2 * n)
        rgba = np.empty((2 * n, 2 * n, 4), np.uint8)
        rgba[:, :, :3] = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = 255
        return rgba

    def entries_for_object(self, base_key, model) -> list:
        """The loaded Light Placer groups that attach to a placed object: by its form, then by its model."""
        groups = []
        if base_key is not None and self.records is not None:
            groups.extend(self.dataset.groups_for_form(base_key, self.records))
        if model:
            groups.extend(self.dataset.groups_for_model(model))
        seen, out = set(), []
        for g in groups:
            if g not in seen:
                seen.add(g)
                out.append(g)
        return out

    def filter_forms(self, path, ei, li=None) -> tuple:
        """The whiteList / blackList forms of an entry's lights (one light when li is given),
        as form keys."""
        e = self.dataset.entry(path, ei)
        white, black = set(), set()
        if not isinstance(e, dict) or self.records is None:
            return white, black
        lights = e.get("lights") or []
        if li is not None and 0 <= li < len(lights):
            lights = [lights[li]]
        for le in lights:
            if not isinstance(le, dict):
                continue
            for name, dst in (("whiteList", white), ("blackList", black)):
                for s in le.get(name) or []:
                    k = self.records.key_from_string(str(s))
                    if k is not None:
                        dst.add(k)
        return white, black

    def surroundings(self, t: Target, which: int, radius: float, limit: int, progress=None,
                     white=(), black=(), prefer_key=None) -> dict:
        """What stands around placement `which` of the target in the game world, in the target's
        own space (the target at the origin, as the viewer draws it). Placements the light's
        whiteList names (the reference, its cell or its worldspace) come first, blacklisted
        ones last - the light is placed only where the filter lets it."""
        pl = self.placements(progress)
        # a form entry lights that form only; a model entry every form using the model
        hits = pl.find(t.form_key, None) if t.kind == "form" else pl.find(None, t.model)
        listed = 0
        if len(hits) and (white or black):
            def mark(keys):
                ints = [v for v in (pl.form_int(k) for k in keys) if v is not None]
                if not ints:
                    return np.zeros(len(hits), bool)
                a = np.array(ints, np.int64)
                return np.isin(hits["key"], a) | np.isin(hits["cell"], a) | np.isin(hits["world"], a)
            w, b = mark(white), mark(black)
            removed = refs._is_udr(hits)
            # the places the whiteList names come first even when a plugin removed them (the HUD says so);
            # only the ones still in the game count as getting the light
            rank = np.where(w & ~b, 0, np.where(b | removed, 2, 1 if white else 0))
            hits = hits[np.argsort(rank, kind="stable")]
            listed = int((w & ~b & ~removed).sum()) if white else 0
        out = {"count": len(hits), "which": 0, "groups": [], "where": "", "objects": 0, "ground": [],
               "scale": 1.0, "listed": listed, "white": bool(white)}
        if not len(hits):
            out["where"] = "not placed anywhere in the load order"
            return out
        if prefer_key is not None:                    # a placement clicked in the viewer: exactly that one
            at = np.nonzero(hits["key"] == prefer_key)[0]
            if len(at):
                which = int(at[0])
        which %= len(hits)
        out["which"] = which
        ref = hits[which]
        gone = pl.removed_by(ref)
        if gone is not None:
            by, prior = gone
            out["removed"] = by
            if prior is not None:
                ref = prior                            # where it stood before the removal
        scale = float(ref["scale"])
        if not np.isfinite(scale) or scale <= 1e-4:     # a damaged or zero scale: drawn at 1
            scale = 1.0
        out["scale"] = scale
        world = refs.ref_matrix(ref["pos"], ref["rot"], scale)
        out["world"] = world                          # the target's placement: carries the camera between objects
        inv = np.linalg.inv(world)
        near = pl.around(ref, radius, limit)
        lit_cache = {}                                # per call: the loaded files can change between builds
        by_model: dict[str, list] = {}
        for r in near:
            bk = pl.form_key(int(r["base"]))
            model, _rec, _note = self.records.model_for(bk) if bk else (None, None, "")
            if not model or "marker" in model.lower():
                continue
            entry = by_model.setdefault(model, ([], []))
            entry[0].append(inv @ refs.ref_matrix(r["pos"], r["rot"], r["scale"]))
            lit = lit_cache.get((bk, model))
            if lit is None:
                lit = lit_cache[(bk, model)] = bool(self.entries_for_object(bk, model))
            entry[1].append((int(r["key"]), bk, model, lit))   # what a click on this copy names
        n = 0
        nifs = {}
        for model, (mats, infos) in by_model.items():
            nf, _origin, err = self.load_nif(model)
            if nf is not None:
                out["groups"].append((nf, mats, infos))
                nifs[model] = nf
                n += len(mats)
        out["objects"] = n
        out["room_lights"] = self.room_lights(pl, ref, near, inv, scale, by_model, nifs, t)
        out["ground"] = []
        for c in refs.ground_cells(pl, ref, radius):
            key = "__land__%d_%d_%d" % c["key"]
            cache = self.__dict__.setdefault("_land_images", {})
            img = cache.get(key)
            if img is None:
                img = self.land_image(c["land"])
                if len(cache) >= 36:                   # oldest first
                    cache.pop(next(iter(cache)))
                cache[key] = img
            out["ground"].append((c["pos"], c["nrm"], c["uv"], c["idx"], inv, key, img))
        note = ""
        if gone is not None:
            def shown(low):                            # the plugin's own file name, as the load order spells it
                return self.records.plugin_info.get(low, {}).get("name", low) if self.records else low
            note = (" - REMOVED in game by %s (disabled and moved under the world, xEdit's way of deleting): the game "
                    "draws nothing here and Light Placer places no light; shown where %s placed it" % (
                        shown(gone[0]), shown(pl.order[int(ref["src"])]) if gone[1] is not None else "the removal left it"))
        elif int(ref["flags"]) & refs.FLAG_DISABLED:
            note = " - starts disabled (a quest turns it on)"
        out["where"] = "cell %s at (%.0f, %.0f, %.0f)%s" % (pl.describe_cell(ref), *(float(x) for x in ref["pos"]), note)
        # an interior's own lighting: its template's and imagespace's parts too (an exterior's is its weather's)
        out["cell_light"] = celllight.resolve(pl, self.records, int(ref["cell"]), ref) if int(ref["world"]) < 0 else None
        out["exterior"] = int(ref["world"]) >= 0
        return out

    def room_lights(self, pl, ref, near, inv, scale, by_model, nifs, target) -> list:
        """The lights the game places around the shown object, in its own space: every light reference (a placed LIGH,
        with its own radius and XLIG fade / fov / shadow bias overrides) and every Light Placer light of the loaded files on
        the other placed objects, each kept to its whiteList / blackList. Nearest first; the shown object's own lights are
        the view's, not these."""
        out = []
        rec = self.records
        tscale = scale if scale > 1e-4 else 1.0
        # placed light references
        for r in near:
            bk = pl.form_key(int(r["base"]))
            lrec = rec.get(bk) if bk else None
            if not lrec or lrec.get("sig") != "LIGH" or "light" not in lrec:
                continue
            L = lrec["light"]
            if L["flags"] & esp.LF_OFF_BY_DEFAULT:
                continue                                  # starts off in game
            rad_o, fov_o, fade_o, bias = pl.lightx.get(int(r["key"]), (0.0, 0.0, 0.0, 0.0)) if hasattr(pl, "lightx") else (0.0,) * 4
            m = inv @ refs.ref_matrix(r["pos"], r["rot"], 1.0)
            # XRDS on a light reference is an offset to the record's radius (Skyrim.esm: 7,227 of 25,346 are negative)
            out.append(placer.placed_reference_light(lrec, bk, rec, m, max(float(L["radius"]) + rad_o, 0.0) / tscale,
                                                     float(lrec.get("fade", 1.0)) + fade_o, fov_o, bias,
                                                     "room light %s" % rec.describe(bk), int(r["key"])))
        # Light Placer lights of the loaded files on the other placed objects
        near_by_key = {int(k): i for i, k in enumerate(near["key"].tolist())}
        for model, (mats, infos) in by_model.items():
            nf = nifs.get(model)
            if nf is None:
                continue
            for mat, (key, bk, _m, lit) in zip(mats, infos):
                if not lit or (target.form_key is not None and bk == target.form_key) or \
                        (target.kind == "model" and target.model and model.lower() == target.model.lower()):
                    continue                              # the shown object's own lights are the view's
                if key not in near_by_key:
                    continue
                rr = near[near_by_key[key]]
                sc = float(rr["scale"]) if np.isfinite(rr["scale"]) and rr["scale"] > 1e-4 else 1.0
                settings = placer.Settings(self.lp_settings.radius_mult, self.lp_settings.fade_mult, sc / tscale, 1.0 / tscale)
                unscale = refs.ref_matrix((0, 0, 0), (0, 0, 0), 1.0 / sc)
                for g in self.entries_for_object(bk, model):
                    white, black = self.filter_forms(*g)
                    ints = lambda keys: {v for v in (pl.form_int(k) for k in keys) if v is not None}
                    w_i, b_i = ints(white), ints(black)
                    here = {int(rr["key"]), int(rr["base"]), int(rr["cell"]), int(rr["world"])}
                    if (w_i and not (w_i & here)) or (b_i & here):
                        continue
                    le = self.dataset.lights_entry(*g)
                    if le is None:
                        continue
                    lights, _rep = placer.place_group(nf, g, le, rec, settings, follow_switch=rec.has_produce(bk))
                    for L in lights:
                        p = mat @ np.r_[L.position, 1.0]
                        L.position = p[:3]
                        rot = (mat @ unscale)[:3, :3]
                        rot = rot / max(np.linalg.norm(rot[:, 0]), 1e-9)
                        L.rotation = rot @ L.rotation
                        L.attach = "room: %s on %s" % (L.attach, model.split("\\")[-1])
                        L.edit_kind = ""                  # moved in its own entry's view, not here
                        out.append(L)
        out.sort(key=lambda L: float(np.linalg.norm(L.position)))
        return out

    def build_view(self, t: Target, ref_scale: float = 1.0, only: list | None = None,
                   ignore_scale: float = 1.0) -> View:
        """`only`: limit to these groups ((path, entry, light) or (path, entry, None) for a
        whole block); None = every group in every loaded file that attaches to it."""
        t = self.resolve(t)
        problems = []
        if t.model is None:
            return View(t, None, "", [], [], [t.note or "nothing to show"])
        if "/" in t.model or t.model.lower().startswith("meshes\\"):
            if t.kind == "model":
                problems.append("Light Placer compares this text with the record's model path as "
                                "written (no 'meshes\\', backslashes) - check it matches")
        scene_nif, origin, err = self.load_nif(t.model)
        if err:
            problems.append(err)
        if only:
            for o in only:
                if "\\lightplacer\\" not in str(o[0]).replace("/", "\\").lower():
                    problems.append("Light Placer only reads files inside a Data\\LightPlacer folder; "
                                    "this file is not in one")
                    break
        groups = []
        if t.kind == "form" and t.form_key is not None:
            groups.extend(self.dataset.groups_for_form(t.form_key, self.records))
        groups.extend(self.dataset.groups_for_model(t.model))
        seen = set()
        uniq = []
        for g in groups:
            if g not in seen:
                seen.add(g)
                uniq.append(g)
        if only is not None:
            allowed = set()
            blocks = set()
            for o in only:
                if o[2] is None:
                    blocks.add((o[0], o[1]))
                else:
                    allowed.add(tuple(o))
            uniq = [g for g in uniq if g in allowed or (g[0], g[1]) in blocks]
        lights, reports = [], []
        settings = placer.Settings(self.lp_settings.radius_mult, self.lp_settings.fade_mult, ref_scale,
                                   ignore_scale)
        if scene_nif is not None:
            for g in uniq:
                le = self.dataset.lights_entry(*g)
                if le is None:
                    continue
                pl, rep = placer.place_group(scene_nif, g, le, self.records, settings,
                                             follow_switch=t.follow_switch)
                lights.extend(pl)
                reports.append(rep)
        return View(t, scene_nif, origin, lights, reports, problems, uniq)
