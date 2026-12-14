"""
An interior's own lighting, as the game has it for a place in the cell: the cell's lighting (XCLL), each part
it inherits from its lighting template, and its imagespace - after Luma Utility's room files (luma.py), and in a
room whose room marker carries its own template or imagespace, that room's.

XCLL (92 bytes in SSE, read off Skyrim.esm: 589 of 590 interiors): ambient color, directional
color, fog near color (RGBA bytes each), fog near, fog far (floats), directional rotation XY and Z
(int degrees), directional fade, fog clip distance, fog power (floats), six directional ambient
colors (X+, X-, Y+, Y-, Z+, Z-), specular color, fresnel power, fog far color, fog max, light fade
begin and end, and the inherit flags: a set bit takes that part from the template. LGTM's DATA has
the same layout without the ambient colors and flags (its directional ambient is its DALC).

The directional ambient colors are named by the way the light travels: the day colors of every
weather in Skyrim.esm have Z- (the sky's light, coming down) about twice as bright as Z+, so Z- is
what a surface facing up receives. The viewer's shading uses them that way: a normal facing +A gets
the A- color. Luma's files name them max (the + side) and min (the - side).

Room markers (Skyrim.esm: 3,441, 593 with a template, 83 with an imagespace) are boxes: XPRM holds half sizes
(92,000 of 98,000 references of 80 room cells fall inside a box read as half sizes, 26,000 as whole sizes).
"""
from __future__ import annotations

import math
import struct

from . import luma as lumamod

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

_INHERITED = ((INHERIT_AMBIENT, ("ambient", "cube")), (INHERIT_DIRECTIONAL, ("directional",)),
              (INHERIT_FOG_COLOR, ("fog_near_color", "fog_far_color")), (INHERIT_FOG_NEAR, ("fog_near",)),
              (INHERIT_FOG_FAR, ("fog_far",)), (INHERIT_ROTATION, ("rot_xy", "rot_z")), (INHERIT_FADE, ("fade",)),
              (INHERIT_CLIP, ("clip",)), (INHERIT_FOG_POWER, ("fog_power",)), (INHERIT_FOG_MAX, ("fog_max",)))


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


def template_fields(rec: dict) -> dict:
    """A lighting template's fields: Luma's changed ones (luma.py) or its own DATA + DALC."""
    if rec.get("tmpl_fields"):
        return rec["tmpl_fields"]
    return _fields(rec.get("lgtm") or b"", rec.get("dalc") or b"")


def _edid(records, key) -> str:
    rec = records.get(key) if key is not None else None
    if rec and rec.get("edid"):
        return rec["edid"]
    if not key:
        return ""
    name = getattr(records, "plugin_info", {}).get(key[0], {}).get("name", key[0])
    return "%06X:%s" % (key[1], name)


def resolve(placements, records, cell: int, ref=None) -> dict | None:
    """The lighting the game gives interior `cell` (a merged form int) at `ref`'s place, or None for an exterior
    or a cell none of whose lighting is known. Colors are 0..1 as stored (bytes / 255)."""
    entry = getattr(placements, "cell_light", {}).get(int(cell))
    if entry is None:
        return None
    xcll, ltmp, xcim = entry
    own = _fields(xcll) if len(xcll) >= 40 else None
    flags = struct.unpack_from("<I", xcll, 88)[0] if len(xcll) >= 92 else 0
    tkey = placements.form_key(ltmp) if ltmp >= 0 else None
    ikey = placements.form_key(xcim) if xcim >= 0 else None
    cflags = {"UsesSkyLighting": bool(getattr(placements, "cell_flags", {}).get(int(cell), 0) & 0x100)}
    notes, sources = [], []
    idx = getattr(records, "luma", None)
    # Luma's room files, every owner's in load order (luma.py; LumaUtil Config/Cell.h)
    if idx is not None:
        for owner, path in idx.files_for("Cell", placements.form_key(int(cell))):
            js = idx.load(path)
            if js is None:
                notes.append("a Luma room file does not read, so the game skips it: %s" % lumamod.short(path))
                continue
            try:
                o2, f2, t2, i2, c2 = (dict(own) if own else _fields(b"")), flags, tkey, ikey, dict(cflags)
                if "flags" in js:
                    for k, v in lumamod._obj(js["flags"]).items():
                        c2[k] = lumamod._b(v)
                if "lighting" in js:
                    f2 = lumamod.apply_interior(o2, f2, js["lighting"])
                if "lightTemplate" in js:
                    k2 = idx.link(js["lightTemplate"], "LGTM")
                    t2 = k2 if k2 is not None else t2
                if "imagespace" in js:
                    k2 = idx.link(js["imagespace"], "IMGS")
                    i2 = k2 if k2 is not None else i2
                if "skylight" in js:
                    lumamod._str(js["skylight"])
                    c2["_skylight"] = js["skylight"]
            except lumamod.Bad as e:
                notes.append("a Luma room file the game skips (%s): %s" % (e, lumamod.short(path)))
                continue
            own = o2 if ("lighting" in js or own is not None) else own
            flags, tkey, ikey, cflags = f2, t2, i2, c2
            sources.append(lumamod.short(path))
    # the room the place stands in: its marker's own template / imagespace, then Luma's room bound files over them
    room_note = ""
    room = placements.room_at(ref) if ref is not None and hasattr(placements, "room_at") else None
    if room is not None:
        r_t = placements.form_key(int(room["ltmp"])) if int(room["ltmp"]) >= 0 else None
        r_i = placements.form_key(int(room["xcim"])) if int(room["xcim"]) >= 0 else None
        has_data = bool(room["data"])
        if idx is not None:
            for owner, path in idx.files_for("ObjectReference", placements.form_key(int(room["key"]))):
                js = idx.load(path)
                if js is None or "roomBound" not in js:
                    continue
                try:
                    rb = lumamod._obj(js["roomBound"])
                    add = lumamod._b(rb["addIfMissing"]) if "addIfMissing" in rb else False
                    if not (has_data or add):
                        continue
                    # ExtraRoomRefData::Apply: a link that finds nothing clears the room's own
                    if "lightingTemplate" in rb:
                        r_t = idx.link(rb["lightingTemplate"], "LGTM")
                    if "imageSpace" in rb:
                        r_i = idx.link(rb["imageSpace"], "IMGS")
                    has_data = True
                    sources.append(lumamod.short(path))
                except lumamod.Bad as e:
                    notes.append("a Luma room bound file the game skips (%s): %s" % (e, lumamod.short(path)))
        if has_data and (r_t is not None or r_i is not None):
            room_note = "room %s" % _edid(records, placements.form_key(int(room["key"])))
            if r_t is not None:
                tkey = r_t
            if r_i is not None:
                ikey = r_i
    trec = records.get(tkey) if tkey is not None else None
    tmpl = template_fields(trec) if trec is not None and trec.get("sig") == "LGTM" else None
    if own is None and tmpl is None:
        return None
    if own is None:                        # no lighting of its own: the template's whole
        flags, own = 0xFFFFFFFF, tmpl
    out = dict(own)
    if tmpl is not None:
        for bit, names in _INHERITED:
            if flags & bit:
                for n in names:
                    out[n] = tmpl[n]
    elif tkey is not None:
        notes.append("its lighting template is not in the load order")
    if not any(sum(c) > 0 for c in out["cube"]):        # no directional ambient set: the plain ambient all round
        out["cube"] = [out["ambient"]] * 6
    a, e = math.radians(out["rot_xy"]), math.radians(out["rot_z"])
    # toward the light: XY from north, clockwise (+X east, +Y north); Z up from the horizon
    out["direction"] = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))
    out["template"] = _edid(records, tkey) if tkey is not None else ""
    out["imagespace"], out["cinematic"], out["tint"] = "", (1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)
    irec = records.get(ikey) if ikey is not None else None
    if irec is not None and irec.get("sig") == "IMGS":
        out["imagespace"] = _edid(records, ikey)
        out["cinematic"] = tuple(irec.get("cinematic") or (1.0, 1.0, 1.0))
        out["tint"] = tuple(irec.get("tint") or (0.0, 0.0, 0.0, 0.0))
    elif ikey is not None:
        notes.append("its imagespace is not in the load order")
    if cflags.get("UsesSkyLighting"):
        notes.append("the cell uses sky lighting: the weather lights it in game, which the viewer does not draw")
    out["room"] = room_note
    out["sources"] = sources
    mods = list(dict.fromkeys(s.split(":")[0] for s in sources))
    out["source"] = ("Luma: " + "; ".join(mods)) if mods else ""
    out["notes"] = notes
    out["flags"] = flags
    return out
