"""
Luma Utility (Minizbot2012/LumaUtil, read 2026-12-14): JSON files that change forms after the game loads them.

How the game finds them (LumaUtil include/Config.h LoadConfig, run from each form's InitItem hook):
- only plugins whose description holds "[Luma]" are owners, taken in load order (TESDataHandler::files);
- for each owner: Data/Luma/<kind>/<owner>/<the form's own plugin (GetFile(0))>/<local id, 6 hex>.json;
- every owner's file that exists is applied in that order, each field only where the file has it (every field is
  optional), so a later owner's field wins and a field it leaves out keeps the earlier value;
- a file that does not parse as the kind's layout is skipped whole (the log names it).
Kinds read here: Cell (Config/Cell.h), LightingTemplates (Config/Templates.h), ImageSpaces (Config/ImageSpace.h),
Light (Config/Lights.h), ObjectReference (Config/ObjectRef.h, room bounds). A form link is "<local id hex>:<plugin>",
an editor ID, or "null" (Config/LiteForm.h); one that finds no form of the right type changes nothing.
"""
from __future__ import annotations

import json
import os

LIGHT_BITS = {"Dynamic": 0, "CanCarry": 1, "Negative": 2, "Flicker": 3, "DeepCopy": 4, "OffByDefault": 5,
              "FlickerSlow": 6, "Pulse": 7, "PulseSlow": 8, "Spotlight": 9, "SpotShadow": 10, "HemiShadow": 11,
              "OmniShadow": 12, "PortalStrict": 13, "InverseSquare": 14, "Linear": 15}
INHERIT_BITS = {"AmbientColor": 0x001, "DirectionalColor": 0x002, "FogColor": 0x004, "FogNear": 0x008, "FogFar": 0x010,
                "DirectionalRotation": 0x020, "DirectionalFade": 0x040, "ClipDistance": 0x080, "FogPower": 0x100,
                "FogMax": 0x200, "LightFadeDistance": 0x400}


class Bad(ValueError):
    """A value the kind's layout does not take: Luma skips the whole file."""


def _u(v, hi):
    if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > hi:
        raise Bad("%r is not a whole number 0..%d" % (v, hi))
    return v


def _i32(v):
    if isinstance(v, bool) or not isinstance(v, int) or not -2 ** 31 <= v < 2 ** 31:
        raise Bad("%r is not a whole number" % (v,))
    return v


def _f(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise Bad("%r is not a number" % (v,))
    return float(v)


def _b(v):
    if not isinstance(v, bool):
        raise Bad("%r is not true / false" % (v,))
    return v


def _obj(v):
    if not isinstance(v, dict):
        raise Bad("%r is not an object" % (v,))
    return v


def _str(v):
    if not isinstance(v, str):
        raise Bad("%r is not text" % (v,))
    return v


def color8(c, base):
    """Common.h Color (uint8 channels; alpha kept apart): base (r, g, b) 0..1 with the file's channels over it."""
    c = _obj(c)
    out = list(base)
    for i, k in enumerate(("red", "green", "blue")):
        if k in c:
            out[i] = _u(c[k], 255) / 255.0
    if "alpha" in c:
        _u(c["alpha"], 255)
    return tuple(out)


def nicolor(c, base):
    """Common.h NiColor (uint32 channels / 255)."""
    c = _obj(c)
    out = list(base)
    for i, k in enumerate(("red", "green", "blue")):
        if k in c:
            out[i] = _u(c[k], 2 ** 32 - 1) / 255.0
    return tuple(out)


# ---------------------------------------------------------------- finding the files

class Index:
    """Where every Luma file of one load order stands: owners in load order, per kind."""

    def __init__(self, source, records):
        self.source = source
        self.records = records
        self.owners = [name for name in source.plugins
                       if records.plugin_info.get(name.lower(), {}).get("luma")]
        self._dirs = {}
        self.skipped = []            # (path, why) of files Luma would skip

    def _files(self, kind: str, owner: str, plugin: str) -> dict:
        key = (kind, owner.lower(), plugin.lower())
        hit = self._dirs.get(key)
        if hit is None:
            hit = {}
            if hasattr(self.source, "list_loose"):
                for n, (_rn, full) in self.source.list_loose("Luma\\%s\\%s\\%s" % (kind, owner, plugin)).items():
                    if n.endswith(".json"):
                        try:
                            hit[int(n[:-5], 16)] = full
                        except ValueError:
                            pass
            self._dirs[key] = hit
        return hit

    def plugins_of(self, kind: str, owner: str) -> list:
        if not hasattr(self.source, "list_loose"):
            return []
        return [real for _n, (real, _f2) in self.source.list_loose("Luma\\%s\\%s" % (kind, owner)).items()]

    def files_for(self, kind: str, key) -> list:
        """[(owner, path)] in the order Luma applies them, for the form `key` = (its plugin, local id)."""
        if key is None:
            return []
        out = []
        for owner in self.owners:
            p = self._files(kind, owner, key[0]).get(key[1])
            if p:
                out.append((owner, p))
        return out

    def load(self, path: str):
        try:
            with open(path, "rb") as f:
                d = json.loads(f.read().decode("utf-8-sig"))
            return _obj(d)
        except (OSError, ValueError, UnicodeDecodeError) as e:
            self.skipped.append((path, str(e)))
            return None

    def link(self, text, sig: str):
        """A LiteForm: the form key when it finds a record of `sig`, else None (Luma then changes nothing)."""
        text = _str(text)
        if text == "null":
            return None
        if ":" in text:
            a, b = text.split(":", 1)
            try:
                key = (b.strip().lower(), int(a.strip(), 16) & 0xFFFFFF)
            except ValueError:
                return None
        else:
            key = self.records.edids.get(text.lower())
        rec = self.records.records.get(key) if key else None
        return key if rec is not None and rec.get("sig") == sig else None


# ---------------------------------------------------------------- the lighting block (Templates.h INTERIOR_DATA)

def apply_interior(fields: dict, flags: int, js: dict, cube_key: str = "cube") -> int:
    """INTERIOR_DATA::Apply over `fields` (celllight's layout); returns the new inherit flags. The block's own
    directionalAmbientLightingColors go to fields[cube_key] (a cell's own cube; a template keeps its DALC apart)."""
    js = _obj(js)
    for k, f in (("ambient", "ambient"), ("directional", "directional"), ("fogColorNear", "fog_near_color"),
                 ("fogColorFar", "fog_far_color")):
        if k in js:
            fields[f] = color8(js[k], fields[f])
    for k, f in (("fogNear", "fog_near"), ("fogFar", "fog_far"), ("fogMax", "fog_max"), ("directionalFade", "fade"),
                 ("clipDist", "clip"), ("fogPower", "fog_power")):
        if k in js:
            fields[f] = _f(js[k])
    for k, f in (("directionalXY", "rot_xy"), ("directionalZ", "rot_z")):
        if k in js:
            fields[f] = _u(js[k], 2 ** 32 - 1)
    for k in ("lightFadeStart", "lightFadeEnd"):
        if k in js:
            _f(js[k])
    if "directionalAmbientLightingColors" in js:
        fields[cube_key] = apply_dalc(fields[cube_key], js["directionalAmbientLightingColors"])
    if "inherit" in js:
        inh = _obj(js["inherit"])
        for name, bit in INHERIT_BITS.items():
            if name in inh:
                flags = (flags | bit) if _b(inh[name]) else (flags & ~bit)
    return flags


def apply_dalc(cube: list, js) -> list:
    """DirectionalAmbientLightingColor::Apply: x / y / z, each max (the + side) and min (the - side)."""
    js = _obj(js)
    cube = list(cube)
    if "directional" in js:
        d = _obj(js["directional"])
        for i, axis in enumerate(("x", "y", "z")):
            if axis in d:
                ax = _obj(d[axis])
                if "max" in ax:
                    cube[2 * i] = color8(ax["max"], cube[2 * i])
                if "min" in ax:
                    cube[2 * i + 1] = color8(ax["min"], cube[2 * i + 1])
    if "specular" in js:
        color8(js["specular"], (0.0, 0.0, 0.0))
    if "scale" in js:
        _f(js["scale"])
    return cube


# ---------------------------------------------------------------- forms changed once, after the plugins load

def apply_forms(records, source) -> Index:
    """Luma's Light, LightingTemplates and ImageSpaces files applied to the records they name (each record a copy,
    so the plugin cache keeps the plugins' own values). Returns the index the cells and room bounds use later."""
    from . import celllight          # the template / imagespace field layouts live there
    idx = Index(source, records)
    for kind, sig in (("Light", "LIGH"), ("LightingTemplates", "LGTM"), ("ImageSpaces", "IMGS")):
        for owner in idx.owners:
            for plugin in idx.plugins_of(kind, owner):
                for local, path in sorted(idx._files(kind, owner, plugin).items()):
                    key = (plugin.lower(), local)
                    rec = records.records.get(key)
                    if rec is None or rec.get("sig") != sig:
                        continue
                    js = idx.load(path)
                    if js is None:
                        continue
                    new = dict(rec)
                    try:
                        if sig == "LIGH":
                            _apply_light(new, js)
                        elif sig == "LGTM":
                            _apply_template(new, js, celllight)
                        else:
                            _apply_imagespace(new, js)
                    except Bad as e:
                        idx.skipped.append((path, str(e)))
                        continue
                    new["luma"] = new.get("luma", []) + [path]
                    records.records[key] = new
    return idx


def _apply_light(rec: dict, js: dict):
    if "data" in js:
        d = _obj(js["data"])
        L = dict(rec.get("light") or {"time": 0, "radius": 0, "color": (0, 0, 0), "flags": 0, "falloff": 1.0, "fov": 90.0,
                                       "near": 0.0, "flicker_period": 0.0, "flicker_intensity": 0.0, "flicker_movement": 0.0})
        if "time" in d:
            L["time"] = _i32(d["time"])
        if "radius" in d:
            L["radius"] = _u(d["radius"], 2 ** 32 - 1)
        if "color" in d:
            c = color8(d["color"], tuple(x / 255.0 for x in L["color"]))
            L["color"] = tuple(int(round(x * 255)) for x in c)
        if "flags" in d:
            fl = _obj(d["flags"])
            bits = L["flags"]
            for name, bit in LIGHT_BITS.items():
                if name in fl:
                    bits = (bits | (1 << bit)) if _b(fl[name]) else (bits & ~(1 << bit))
            L["flags"] = bits
        for k, f in (("fallofExponent", "falloff"), ("fov", "fov"), ("nearDistance", "near"),
                     ("flickerIntensityAmplitude", "flicker_intensity"), ("flickerMovementAmplitude", "flicker_movement")):
            if k in d:
                L[f] = _f(d[k])
        if "flickerPeriodRecip" in d:
            L["flicker_period"] = _f(d["flickerPeriodRecip"]) * 100      # Lights.h: the file's value x 100
        rec["light"] = L
    if "fade" in js:
        rec["fade"] = _f(js["fade"])
    if "emittanceColor" in js:
        nicolor(js["emittanceColor"], (0.0, 0.0, 0.0))


def _apply_template(rec: dict, js: dict, celllight):
    fields = rec.get("tmpl_fields") or celllight.template_fields(rec)
    fields = dict(fields)
    if "data" in js:
        # the template's DATA has its own (unused) cube; the one the game uses is its DALC, applied next
        fields.setdefault("data_cube", [(0.0, 0.0, 0.0)] * 6)
        apply_interior(fields, 0, js["data"], cube_key="data_cube")
    if "directionalAmbientLightingColors" in js:
        fields["cube"] = apply_dalc(fields["cube"], js["directionalAmbientLightingColors"])
    rec["tmpl_fields"] = fields


def _apply_imagespace(rec: dict, js: dict):
    if "data" not in js:
        return
    d = _obj(js["data"])
    if "cinematic" in d:
        c = _obj(d["cinematic"])
        sat, bright, con = rec.get("cinematic") or (1.0, 1.0, 1.0)
        sat = _f(c["saturation"]) if "saturation" in c else sat
        bright = _f(c["brightness"]) if "brightness" in c else bright
        con = _f(c["contrast"]) if "contrast" in c else con
        rec["cinematic"] = (sat, bright, con)
    if "tint" in d:
        t = _obj(d["tint"])
        amount, r, g, b = rec.get("tint") or (0.0, 0.0, 0.0, 0.0)
        if "amount" in t:
            amount = _f(t["amount"])
        if "color" in t:
            r, g, b = nicolor(t["color"], (r, g, b))
        rec["tint"] = (amount, r, g, b)
    if "hdr" in d:
        h = _obj(d["hdr"])
        names = ("eyeAdaptSpeed", "bloomBlurRadius", "bloomThreshold", "bloomScale", "receiveBloomThreshold", "white",
                 "sunlightScale", "skyScale", "eyeAdaptStrength")
        hdr = list(rec.get("hdr") or (0.0,) * 9)
        for i, n in enumerate(names):
            if n in h:
                hdr[i] = _f(h[n])
        rec["hdr"] = tuple(hdr)
    if "depthOfField" in d:
        for k, v in _obj(d["depthOfField"]).items():
            _f(v)


def short(path: str) -> str:
    """A Luma file as its mod and its place: '<mod>: Luma\\...'."""
    p = os.path.normpath(path)
    low = p.lower()
    i = low.rfind(os.sep + "luma" + os.sep)
    if i < 0:
        return p
    return "%s: %s" % (os.path.basename(p[:i]), p[i + 1:])
