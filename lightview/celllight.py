"""
An interior's own lighting, as the game takes it for the cell: the cell's lighting (XCLL), each part
it inherits from its lighting template (LTMP -> LGTM), and its imagespace (XCIM -> IMGS).

XCLL (92 bytes in SSE, read off Skyrim.esm: 589 of 590 interiors): ambient color, directional
color, fog near color (RGBA bytes each), fog near, fog far (floats), directional rotation XY and Z
(int degrees), directional fade, fog clip distance, fog power (floats), six directional ambient
colors (X+, X-, Y+, Y-, Z+, Z-), specular color, fresnel power, fog far color, fog max, light fade
begin and end, and the inherit flags: a set bit takes that part from the template. LGTM's DATA has
the same layout without the ambient colors and flags (its directional ambient is its DALC).

The directional ambient colors are named by the way the light travels: the day colors of every
weather in Skyrim.esm have Z- (the sky's light, coming down) about twice as bright as Z+, so Z- is
what a surface facing up receives. The viewer's shading uses them that way: a normal facing +A gets
the A- color.
"""
from __future__ import annotations

import json
import math
import os
import struct

# XCLL inherit flags: a set bit = that part comes from the lighting template
INHERIT_AMBIENT = 0x001
INHERIT_DIRECTIONAL = 0x002
INHERIT_FOG_COLOR = 0x004
INHERIT_FOG_NEAR = 0x008
INHERIT_FOG_FAR = 0x010
INHERIT_ROTATION = 0x020
INHERIT_FADE = 0x040
INHERIT_CLIP = 0x080
INHERIT_FOG_POWER = 0x100
INHERIT_FOG_MAX = 0x200


def _rgb(raw: bytes, at: int):
    """An RGBA byte color as 0..1 floats (alpha left out); black past the record's end."""
    if len(raw) < at + 3:
        return (0.0, 0.0, 0.0)
    return tuple(b / 255.0 for b in raw[at:at + 3])


def _f(raw: bytes, at: int, default: float) -> float:
    return struct.unpack_from("<f", raw, at)[0] if len(raw) >= at + 4 else default


def _i(raw: bytes, at: int, default: int) -> int:
    return struct.unpack_from("<i", raw, at)[0] if len(raw) >= at + 4 else default


def _fields(raw: bytes, dalc: bytes | None = None) -> dict:
    """The lighting fields of an XCLL (dalc None: its own ambient colors) or an LGTM DATA + DALC."""
    amb_src, amb_at = (dalc, 0) if dalc is not None else (raw, 40)
    near_col = _rgb(raw, 8)
    return {
        "ambient": _rgb(raw, 0),
        "cube": [_rgb(amb_src or b"", amb_at + 4 * k) for k in range(6)],
        "directional": _rgb(raw, 4),
        "fog_near_color": near_col,
        "fog_near": _f(raw, 12, 0.0),
        "fog_far": _f(raw, 16, 0.0),
        "rot_xy": _i(raw, 20, 0),
        "rot_z": _i(raw, 24, 0),
        "fade": _f(raw, 28, 1.0),
        "clip": _f(raw, 32, 0.0),
        "fog_power": _f(raw, 36, 1.0),
        "fog_far_color": _rgb(raw, 72) if len(raw) >= 75 else near_col,
        "fog_max": _f(raw, 76, 1.0),
    }


# ---- Luma Utility: room files that replace a cell's lighting, template and imagespace in game
# Luma\Cell\<plugin that must be loaded>\<plugin that defines the cell>\<local id, hex>.json (Lumina's own and every
# Lumina patch are laid out so: codeberg laminin/lumina-patches Guide/readme.md section 4). Luma Utility applies
# them when the cell is set up (its log: "Installed InitCell Hook"), over what the plugins wrote.

_LUMA_INHERIT = {"AmbientColor": INHERIT_AMBIENT, "DirectionalColor": INHERIT_DIRECTIONAL, "FogColor": INHERIT_FOG_COLOR,
                 "FogNear": INHERIT_FOG_NEAR, "FogFar": INHERIT_FOG_FAR, "DirectionalRotation": INHERIT_ROTATION,
                 "DirectionalFade": INHERIT_FADE, "ClipDistance": INHERIT_CLIP, "FogPower": INHERIT_FOG_POWER,
                 "FogMax": INHERIT_FOG_MAX, "LightFadeDistance": 0x400}


def _luma_rgb(c, default=(0.0, 0.0, 0.0)):
    if not isinstance(c, dict):
        return default
    try:
        return tuple(max(0.0, min(float(c.get(k, 0)), 255.0)) / 255.0 for k in ("red", "green", "blue"))
    except (TypeError, ValueError):
        return default


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def luma_link(text):
    """Luma's form link '<local id hex>:<plugin>' as a form key, or None."""
    if not isinstance(text, str) or ":" not in text:
        return None
    a, b = text.split(":", 1)
    try:
        return (b.strip().lower(), int(a.strip(), 16) & 0xFFFFFF)
    except ValueError:
        return None


def find_luma_cell(source, placements, cell: int):
    """(the room file's parsed JSON, its path) for `cell`, or (None, None). Of several room files for one cell, the
    one under the plugin latest in the load order counts (the same path in two mods: the higher mod wins, as for
    every loose file)."""
    if source is None or not hasattr(source, "list_loose"):
        return None, None
    ck = placements.form_key(cell)
    if ck is None:
        return None, None
    cache = placements.__dict__.setdefault("_luma_dirs", {})
    owners = cache.get("")
    if owners is None:
        owners = cache[""] = source.list_loose("Luma\\Cell")
    best = None
    for low, (real, _full) in owners.items():
        rank = placements.index.get(low)
        if rank is None:                              # its plugin is not loaded: Luma leaves the file alone
            continue
        key = (low, ck[0])
        files = cache.get(key)
        if files is None:
            files = {}
            for n, (rn, full) in source.list_loose("Luma\\Cell\\%s\\%s" % (real, ck[0])).items():
                if n.endswith(".json"):
                    try:
                        files[int(n[:-5], 16)] = full
                    except ValueError:
                        pass
            cache[key] = files
        path = files.get(ck[1])
        if path and (best is None or rank > best[0]):
            best = (rank, path)
    if best is None:
        return None, None
    try:
        with open(best[1], "rb") as f:
            data = json.loads(f.read().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None, best[1]
    return (data if isinstance(data, dict) else None), best[1]


def _luma_fields(lighting: dict, base: dict | None) -> tuple:
    """(fields, inherit flags) of a Luma room file's lighting block, over `base` (the plugin's own) for what it leaves out."""
    b = dict(base) if base else _fields(b"")
    out = dict(b)
    for js, key in (("ambient", "ambient"), ("directional", "directional"), ("fogColorNear", "fog_near_color"),
                    ("fogColorFar", "fog_far_color")):
        if js in lighting:
            out[key] = _luma_rgb(lighting[js], b[key])
    for js, key in (("fogNear", "fog_near"), ("fogFar", "fog_far"), ("fogMax", "fog_max"), ("fogPower", "fog_power"),
                    ("directionalFade", "fade"), ("clipDist", "clip"), ("directionalXY", "rot_xy"), ("directionalZ", "rot_z")):
        if js in lighting:
            out[key] = _num(lighting[js], b[key])
    dal = (lighting.get("directionalAmbientLightingColors") or {}).get("directional")
    if isinstance(dal, dict):
        cube = []
        for axis in ("x", "y", "z"):
            ax = dal.get(axis) or {}
            cube += [_luma_rgb(ax.get("max")), _luma_rgb(ax.get("min"))]   # max = the + side (X+), min = the - side
        out["cube"] = cube
    flags = 0
    inh = lighting.get("inherit")
    if isinstance(inh, dict):
        for name, bit in _LUMA_INHERIT.items():
            if inh.get(name):
                flags |= bit
    return out, flags


def _edid(records, key) -> str:
    rec = records.get(key) if key is not None else None
    return (rec or {}).get("edid") or ("%06X" % key[1] if key else "")


def resolve(placements, records, cell: int, source=None) -> dict | None:
    """The lighting the game gives interior `cell` (a merged form int), or None for an exterior or a
    cell none of whose lighting is known. A Luma Utility room file for the cell replaces what the plugins
    wrote (its lighting block, template and imagespace). Colors are 0..1 as stored (bytes / 255)."""
    entry = getattr(placements, "cell_light", {}).get(int(cell))
    if entry is None:
        return None
    xcll, ltmp, xcim = entry
    own = _fields(xcll) if len(xcll) >= 40 else None
    flags = struct.unpack_from("<I", xcll, 88)[0] if len(xcll) >= 92 else 0
    tkey = placements.form_key(ltmp) if ltmp >= 0 else None
    ikey = placements.form_key(xcim) if xcim >= 0 else None
    luma, luma_path = find_luma_cell(source, placements, cell)
    source_note = ""
    if luma_path and luma is None:
        source_note = "its Luma room file does not read"
    if luma is not None:
        parts = os.path.normpath(luma_path).split(os.sep)
        source_note = "Luma room file" + (" of %s" % parts[-6] if len(parts) >= 6 else "")
        if isinstance(luma.get("lighting"), dict):
            own, flags = _luma_fields(luma["lighting"], own)
        if "lightTemplate" in luma:
            tkey = luma_link(luma["lightTemplate"])
        if "imagespace" in luma:
            ikey = luma_link(luma["imagespace"])
    trec = records.get(tkey) if tkey is not None else None
    tmpl = None
    if trec is not None and trec.get("sig") == "LGTM" and trec.get("lgtm"):
        tmpl = _fields(trec["lgtm"], trec.get("dalc") or b"")
    if own is None and tmpl is None:
        return None
    if own is None:                        # no lighting of its own: the template's whole
        flags, own = 0xFFFFFFFF, tmpl
    out = dict(own)
    notes = []
    if tmpl is not None:
        for bit, names in ((INHERIT_AMBIENT, ("ambient", "cube")), (INHERIT_DIRECTIONAL, ("directional",)),
                           (INHERIT_FOG_COLOR, ("fog_near_color", "fog_far_color")),
                           (INHERIT_FOG_NEAR, ("fog_near",)), (INHERIT_FOG_FAR, ("fog_far",)),
                           (INHERIT_ROTATION, ("rot_xy", "rot_z")), (INHERIT_FADE, ("fade",)),
                           (INHERIT_CLIP, ("clip",)), (INHERIT_FOG_POWER, ("fog_power",)),
                           (INHERIT_FOG_MAX, ("fog_max",))):
            if flags & bit:
                for n in names:
                    out[n] = tmpl[n]
    elif tkey is not None:
        notes.append("its lighting template is not in the load order")
    # no directional ambient set: the plain ambient color all round
    if not any(sum(c) > 0 for c in out["cube"]):
        out["cube"] = [out["ambient"]] * 6
    a, e = math.radians(out["rot_xy"]), math.radians(out["rot_z"])
    # toward the light: XY from north, clockwise (+X east, +Y north); Z up from the horizon
    out["direction"] = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))
    out["template"] = _edid(records, tkey) if tkey is not None else ""
    out["imagespace"] = ""
    out["cinematic"] = (1.0, 1.0, 1.0)
    out["tint"] = (0.0, 0.0, 0.0, 0.0)
    irec = records.get(ikey) if ikey is not None else None
    if irec is not None and irec.get("sig") == "IMGS":
        out["imagespace"] = _edid(records, ikey)
        out["cinematic"] = tuple(irec.get("cinematic") or (1.0, 1.0, 1.0))
        out["tint"] = tuple(irec.get("tint") or (0.0, 0.0, 0.0, 0.0))
    elif ikey is not None:
        notes.append("its imagespace is not in the load order")
    out["source"] = source_note
    out["notes"] = notes
    return out
