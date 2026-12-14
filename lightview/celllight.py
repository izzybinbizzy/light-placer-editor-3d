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

import math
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


def _edid(records, key) -> str:
    rec = records.get(key) if key is not None else None
    return (rec or {}).get("edid") or ("%06X" % key[1] if key else "")


def resolve(placements, records, cell: int) -> dict | None:
    """The lighting the game gives interior `cell` (a merged form int), or None for an exterior or a
    cell none of whose lighting is known. Colors are 0..1 as the plugin stores them (not yet linear)."""
    entry = getattr(placements, "cell_light", {}).get(int(cell))
    if entry is None:
        return None
    xcll, ltmp, xcim = entry
    own = _fields(xcll) if len(xcll) >= 40 else None
    flags = struct.unpack_from("<I", xcll, 88)[0] if len(xcll) >= 92 else 0
    tkey = placements.form_key(ltmp) if ltmp >= 0 else None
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
    elif ltmp >= 0:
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
    ikey = placements.form_key(xcim) if xcim >= 0 else None
    irec = records.get(ikey) if ikey is not None else None
    if irec is not None and irec.get("sig") == "IMGS":
        out["imagespace"] = _edid(records, ikey)
        out["cinematic"] = tuple(irec.get("cinematic") or (1.0, 1.0, 1.0))
        out["tint"] = tuple(irec.get("tint") or (0.0, 0.0, 0.0, 0.0))
    elif xcim >= 0:
        notes.append("its imagespace is not in the load order")
    out["notes"] = notes
    return out
