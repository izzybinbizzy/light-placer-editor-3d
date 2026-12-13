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

from . import esp, nif, placer, refs, vfs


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

    def set_all(self, files: dict):
        with self.lock:
            self.files = {p: d for p, d in files.items() if isinstance(d, list)}
            self._models = None
            self._forms_raw = None

    def set_file(self, path: str, data):
        with self.lock:
            if isinstance(data, list):
                self.files[path] = data
            else:
                self.files.pop(path, None)
            self._models = None
            self._forms_raw = None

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
            out = []
            for text, groups in self._forms_raw.items():
                if records.key_from_string(text) == key:
                    out.extend(groups)
            return out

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
            if e is None:
                for k, v in self.pbr.items():
                    if stem.endswith("\\" + k):
                        e = v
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
                res = (nif.read_nif(data, mp), "%s (%s)" % (origin.where, origin.kind), "")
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

    def placements(self, progress=None):
        """The placed-object index of the load order, read the first time it is asked for."""
        with self._cache_lock:
            pl = getattr(self, "_placements", None)
            src = getattr(self, "_placements_src", None)
        if pl is None or src is not self.source:
            pl = refs.Placements(self.source, self.records, progress=progress)
            with self._cache_lock:
                self._placements, self._placements_src = pl, self.source
        return pl

    def surroundings(self, t: Target, which: int, radius: float, limit: int, progress=None) -> dict:
        """What stands around placement `which` of the target in the game world, in the target's
        own space (the target at the origin, as the viewer draws it)."""
        pl = self.placements(progress)
        hits = pl.find(t.form_key if t.kind == "form" else None, t.model)
        out = {"count": len(hits), "which": 0, "groups": [], "where": "", "objects": 0, "ground": None}
        if not len(hits):
            out["where"] = "not placed anywhere in the load order"
            return out
        which %= len(hits)
        out["which"] = which
        ref = hits[which]
        inv = np.linalg.inv(refs.ref_matrix(ref["pos"], ref["rot"], ref["scale"]))
        near = pl.around(ref, radius, limit)
        by_model: dict[str, list] = {}
        for r in near:
            bk = pl.form_key(int(r["base"]))
            model, _rec, _note = self.records.model_for(bk) if bk else (None, None, "")
            if not model or "marker" in model.lower():
                continue
            by_model.setdefault(model, []).append(inv @ refs.ref_matrix(r["pos"], r["rot"], r["scale"]))
        n = 0
        for model, mats in by_model.items():
            nf, _origin, err = self.load_nif(model)
            if nf is not None:
                out["groups"].append((nf, mats))
                n += len(mats)
        out["objects"] = n
        g = refs.ground_mesh(pl, ref, radius)
        if g is not None:
            out["ground"] = (g[0], g[1], g[2], inv)
        out["where"] = "cell %s at (%.0f, %.0f, %.0f)" % (pl.describe_cell(ref), *(float(x) for x in ref["pos"]))
        return out

    def build_view(self, t: Target, ref_scale: float = 1.0, only: list | None = None) -> View:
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
        settings = placer.Settings(self.lp_settings.radius_mult, self.lp_settings.fade_mult, ref_scale)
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
