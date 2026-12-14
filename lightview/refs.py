"""
Where things stand in the game world: every placed object reference (REFR) of the load
order, the exterior cells' grid spots, the worldspaces and the ground (LAND), for
the 3D viewer's surroundings view.

Each plugin's CELL and WRLD groups are walked once; a REFR gives its base object (NAME),
position and rotation (DATA: 3 floats each, rotation in radians) and scale (XSCL). The
cell it belongs to is the label of its enclosing persistent / temporary children group,
its worldspace the label of the enclosing world children group (0 = an interior).
The load order is merged the way the engine does: the last plugin to define a record
wins it, and a deleted one is gone. Each plugin's tables are cached on disk, one file per
plugin (its size, time and the format version stored inside), so only the first read of
a plugin is slow and an edited plugin replaces its own cache file.
"""
from __future__ import annotations

import math
import os
import re
import struct
import zlib

import numpy as np

from .vfs import cache_dir

CACHE_VERSION = 8                # 8: a light reference's radius / XLIG overrides (7: room markers; 6: each cell's lighting)
MERGED_FORMAT = 5                # the merged load-order file's own layout (5: light overrides; 4: room markers; 3: the cells' lighting)
UDR_Z = -30000.0                 # xEdit's undelete-and-disable parks a removed reference here, initially disabled
FLAG_DELETED = 0x20
FLAG_DISABLED = 0x800
FLAG_COMPRESSED = 0x40000
GROUP_WORLD_CHILDREN = 1
GROUP_CELL_PERSISTENT = 8
GROUP_CELL_TEMPORARY = 9
WRLD_USE_LAND = 0x01            # PNAM: the worldspace takes its ground from its parent
CELL_SIZE = 4096.0              # an exterior cell is 4096 units square, its ground 33 x 33 heights
NAME_LEN = 64

_DT = np.dtype([("ref", "<u4"), ("base", "<u4"), ("cell", "<u4"), ("world", "<u4"),
                ("pos", "<f4", 3), ("rot", "<f4", 3), ("scale", "<f4"), ("flags", "<u4")])
ROOM_MARKER = 0x1F               # Skyrim.esm's RoomMarker static (LumaUtil ObjectRef.h IsValid: base 0x1F)
# every room marker: its box (half sizes) and its own lighting template / imagespace (raw ids, 0 = none)
_ROOM_DT = np.dtype([("ref", "<u4"), ("base", "<u4"), ("cell", "<u4"), ("pos", "<f4", 3), ("rot", "<f4", 3),
                     ("scale", "<f4"), ("half", "<f4", 3), ("data", "u1"), ("ltmp", "<u4"), ("xcim", "<u4")])
# a reference's own light overrides: XRDS (its radius, 0 = the record's) and XLIG (fov and fade offsets, shadow depth bias)
_LIGHTX_DT = np.dtype([("ref", "<u4"), ("radius", "<f4"), ("fov", "<f4"), ("fade", "<f4"), ("bias", "<f4")])
_LIGHTX_GDT = np.dtype([("key", "<i8"), ("radius", "<f4"), ("fov", "<f4"), ("fade", "<f4"), ("bias", "<f4"), ("src", "<i4")])
XCLL_SIZE = 92                  # a cell's lighting (SSE); an older 64-byte one is kept as far as it goes
CELL_INTERIOR = 0x01             # CELL DATA: the cell is an interior
# every CELL: its grid spot (exteriors) and editor ID; xy = 0 for an interior. Interiors also keep their
# lighting as the plugin wrote it: XCLL's bytes (lsize of them), the lighting template (LTMP) and the
# imagespace (XCIM), raw form ids (0 = none)
_CELL_DT = np.dtype([("cell", "<u4"), ("x", "<i4"), ("y", "<i4"), ("xy", "u1"), ("edid", "S%d" % NAME_LEN),
                     ("inside", "u1"), ("xcll", "u1", XCLL_SIZE), ("lsize", "u1"), ("ltmp", "<u4"), ("xcim", "<u4"),
                     ("cflags", "<u2")])
# every LAND: its place in the plugin, read only when drawn
_LAND_DT = np.dtype([("land", "<u4"), ("cell", "<u4"), ("world", "<u4"), ("flags", "<u4"), ("at", "<u8")])
# every WRLD: its parent worldspace and what it takes from it
_WRLD_DT = np.dtype([("world", "<u4"), ("parent", "<u4"), ("pflags", "<u2"), ("edid", "S%d" % NAME_LEN)])


def _subs(data: bytes):
    p, n = 0, len(data)
    big = None
    while p + 6 <= n:
        sig = data[p:p + 4]
        size = struct.unpack_from("<H", data, p + 4)[0]
        p += 6
        if big is not None:
            size, big = big, None
        if sig == b"XXXX":
            big = struct.unpack_from("<I", data, p)[0] if size >= 4 else None
            p += size
            continue
        yield sig, data[p:p + size]
        p += size


def _sub(data: bytes, want: bytes, need: int):
    for sig, d in _subs(data):
        if sig == want and len(d) >= need:
            return d
    return None


def _name(d) -> bytes:
    return (d or b"").split(b"\x00", 1)[0][:NAME_LEN]


def _body(buf, body, size, flags):
    data = buf[body:body + size]
    if flags & FLAG_COMPRESSED:
        try:
            return zlib.decompress(data[4:])
        except zlib.error:
            return None
    return data


def _parse_refr(data: bytes, room=None):
    """(base, position, rotation, scale); a room marker's own parts go into `room` when it is given: its box
    (XPRM: half sizes, a box type), whether it carries room data (XRMR / LNAM / INAM) and its lighting template
    (LNAM) and imagespace (INAM), raw form ids."""
    base = 0
    pos = rot = None
    scale = 1.0
    for sig, d in _subs(data):
        if sig == b"NAME" and len(d) >= 4:
            base = struct.unpack_from("<I", d)[0]
        elif sig == b"DATA" and len(d) >= 24:
            v = struct.unpack_from("<6f", d)
            pos, rot = v[:3], v[3:]
        elif sig == b"XSCL" and len(d) >= 4:
            scale = struct.unpack_from("<f", d)[0]
        elif room is not None:
            if sig == b"XPRM" and len(d) >= 12:
                room["half"] = struct.unpack_from("<3f", d)
            elif sig == b"XRDS" and len(d) >= 4:
                room["lradius"] = struct.unpack_from("<f", d)[0]
            elif sig == b"XLIG" and len(d) >= 12:
                room["xlig"] = struct.unpack_from("<3f", d)[0:2] + ((struct.unpack_from("<f", d, 12)[0],) if len(d) >= 16 else (0.0,))
            elif sig in (b"XRMR", b"LNAM", b"INAM"):
                room["data"] = 1
                if sig == b"LNAM" and len(d) >= 4:
                    room["ltmp"] = struct.unpack_from("<I", d)[0]
                elif sig == b"INAM" and len(d) >= 4:
                    room["xcim"] = struct.unpack_from("<I", d)[0]
    return base, pos, rot, scale


def read_refs(path: str):
    """(masters, REFRs, CELLs, LANDs, WRLDs, room markers, placed-light overrides) of one plugin."""
    out = {"rows": [], "cells": [], "lands": [], "worlds": [], "rooms": [], "lightx": []}
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b"TES4" or len(buf) < 24:
        raise ValueError("not a Skyrim plugin")
    hsize = struct.unpack_from("<I", buf, 4)[0]
    # master names in full: a plugin name may be far longer than an editor ID
    masters = [(d or b"").split(b"\x00", 1)[0].decode("cp1252", "replace")
               for s, d in _subs(buf[24:24 + hsize]) if s == b"MAST"]
    pos = 24 + hsize
    n = len(buf)
    while pos + 24 <= n:
        if buf[pos:pos + 4] != b"GRUP":
            break
        gsize = struct.unpack_from("<I", buf, pos + 4)[0]
        if gsize < 24:                   # a damaged group: nothing after it can be trusted
            break
        if buf[pos + 8:pos + 12] in (b"CELL", b"WRLD"):
            _walk(buf, pos + 24, min(pos + gsize, n), 0, 0, out)
        pos += gsize
    rows = np.array(out["rows"], dtype=_DT) if out["rows"] else np.zeros(0, dtype=_DT)
    cells = np.array(out["cells"], dtype=_CELL_DT) if out["cells"] else np.zeros(0, dtype=_CELL_DT)
    lands = np.array(out["lands"], dtype=_LAND_DT) if out["lands"] else np.zeros(0, dtype=_LAND_DT)
    worlds = np.array(out["worlds"], dtype=_WRLD_DT) if out["worlds"] else np.zeros(0, dtype=_WRLD_DT)
    rooms = np.array(out["rooms"], dtype=_ROOM_DT) if out["rooms"] else np.zeros(0, dtype=_ROOM_DT)
    lightx = np.array(out["lightx"], dtype=_LIGHTX_DT) if out["lightx"] else np.zeros(0, dtype=_LIGHTX_DT)
    return masters, rows, cells, lands, worlds, rooms, lightx


def _walk(buf, pos, end, world, cell, out):
    while pos + 24 <= end:
        sig = buf[pos:pos + 4]
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        if sig == b"GRUP":
            if size < 24:                # a damaged group: stop here rather than loop on it
                return
            glabel, gtype = struct.unpack_from("<Ii", buf, pos + 8)
            w, c = world, cell
            if gtype == GROUP_WORLD_CHILDREN:
                w = glabel
            elif gtype in (GROUP_CELL_PERSISTENT, GROUP_CELL_TEMPORARY):
                c = glabel
            _walk(buf, pos + 24, min(pos + size, end), w, c, out)
            pos += size
            continue
        flags, fid = struct.unpack_from("<II", buf, pos + 8)
        body = pos + 24
        pos = body + size
        if sig == b"REFR":
            if flags & FLAG_DELETED:
                out["rows"].append((fid, 0, cell, world, (0, 0, 0), (0, 0, 0), 1.0, flags))
                continue
            data = _body(buf, body, size, flags)
            if data is None:
                continue
            room = {} if (b"XPRM" in data or b"XRDS" in data or b"XLIG" in data) else None
            base, p, r, s = _parse_refr(data, room)
            if p is not None:
                out["rows"].append((fid, base, cell, world, p, r, s, flags))
                # a room marker (the RoomMarker base, 0x1F of the first file) with a box: kept for the rooms' lighting
                if room and ("lradius" in room or "xlig" in room):
                    fov, fade, bias = room.get("xlig", (0.0, 0.0, 0.0))
                    out["lightx"].append((fid, room.get("lradius", 0.0), fov, fade, bias))
                if room and "half" in room and (base & 0xFFFFFF) == ROOM_MARKER:
                    out["rooms"].append((fid, base, cell, p, r, s, room["half"], room.get("data", 0),
                                         room.get("ltmp", 0), room.get("xcim", 0)))
        elif sig == b"LAND" and world:
            out["lands"].append((fid, cell, world, flags, body - 24))
        elif sig == b"CELL":
            data = _body(buf, body, size, flags) or b""
            xy = _sub(data, b"XCLC", 8) if world else None
            x, y = struct.unpack_from("<ii", xy) if xy is not None else (0, 0)
            cflags = _sub(data, b"DATA", 1)
            inside = 1 if (not world and cflags is not None and cflags[0] & CELL_INTERIOR) else 0
            xcll = (_sub(data, b"XCLL", 40) or b"")[:XCLL_SIZE] if inside else b""
            ltmp = _sub(data, b"LTMP", 4) if inside else None
            xcim = _sub(data, b"XCIM", 4) if inside else None
            out["cells"].append((fid, x, y, 1 if xy is not None else 0, _name(_sub(data, b"EDID", 1)), inside,
                                 tuple(xcll.ljust(XCLL_SIZE, b"\0")), len(xcll),
                                 struct.unpack_from("<I", ltmp)[0] if ltmp else 0,
                                 struct.unpack_from("<I", xcim)[0] if xcim else 0,
                                 (cflags[0] | (cflags[1] << 8 if len(cflags) > 1 else 0)) if cflags else 0))
        elif sig == b"WRLD":
            data = _body(buf, body, size, flags) or b""
            parent = _sub(data, b"WNAM", 4)
            pflags = _sub(data, b"PNAM", 2)
            out["worlds"].append((fid, struct.unpack_from("<I", parent)[0] if parent else 0,
                                  struct.unpack_from("<H", pflags)[0] if pflags else 0,
                                  _name(_sub(data, b"EDID", 1))))


def read_land(path: str, at: int) -> dict | None:
    """One LAND record, read from its plugin: heights (33 x 33), vertex colors (33 x 33 x 3 or
    None), each quadrant's base texture form (raw ids, 0 = the default) and its alpha layers
    [(quadrant, layer, raw texture form, 17 x 17 opacity)] in layer order."""
    try:
        with open(path, "rb") as f:
            f.seek(at)
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"LAND":
                return None
            size, flags = struct.unpack_from("<II", head, 4)
            data = f.read(size)
    except OSError:
        return None
    if flags & FLAG_COMPRESSED:
        try:
            data = zlib.decompress(data[4:])
        except zlib.error:
            return None
    out = {"heights": None, "colors": None, "base": [0, 0, 0, 0], "layers": []}
    layer = None
    for sig, d in _subs(data):
        if sig == b"VHGT" and len(d) >= 4 + 33 * 33:
            out["heights"] = heights(struct.unpack_from("<f", d)[0], np.frombuffer(d, np.int8, 33 * 33, 4))
        elif sig == b"VCLR" and len(d) >= 33 * 33 * 3:
            out["colors"] = np.frombuffer(d, np.uint8, 33 * 33 * 3).reshape(33, 33, 3)
        elif sig == b"BTXT" and len(d) >= 8:
            tex, quad = struct.unpack_from("<IB", d)
            if quad < 4:
                out["base"][quad] = tex
            layer = None
        elif sig == b"ATXT" and len(d) >= 8:
            tex, quad, _pad, lay = struct.unpack_from("<IBBH", d)
            layer = [quad, lay, tex, np.zeros((17, 17), np.float32)] if quad < 4 else None
            if layer is not None:
                out["layers"].append(layer)
        elif sig == b"VTXT" and layer is not None:
            e = np.frombuffer(d, _VTXT_DT, len(d) // 8)
            e = e[(e["p"] < 289) & np.isfinite(e["op"])]
            layer[3][e["p"] // 17, e["p"] % 17] = e["op"]
    out["layers"].sort(key=lambda L: (L[0], L[1]))
    return out


_VTXT_DT = np.dtype([("p", "<u2"), ("pad", "<u2"), ("op", "<f4")])


def heights(offset: float, deltas: np.ndarray) -> np.ndarray:
    """A LAND's 33 x 33 ground heights in game units (row = y south to north, column = x west
    to east): VHGT's offset, then each row's first delta adds to the running start and the rest
    add along the row, all x 8."""
    d = deltas.reshape(33, 33).astype(np.float64)
    starts = offset + np.cumsum(d[:, 0])
    rows = starts[:, None] + np.cumsum(np.c_[np.zeros(33), d[:, 1:]], axis=1)
    return rows * 8.0


def _cache_folder() -> str:
    d = os.path.join(cache_dir(), "refs v%d" % CACHE_VERSION)
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        _drop_old_caches()
    return d


def _drop_old_caches():
    """Older formats' cache files are never read again: remove them (they are only ours). A NEWER
    version's folder is left alone - a newer build on the same PC still reads it."""
    root = cache_dir()
    for name in os.listdir(root):
        p = os.path.join(root, name)
        older = name == "refs"
        if name.startswith("refs v"):
            try:
                older = int(name[6:]) < CACHE_VERSION
            except ValueError:
                older = False
        if older:
            if os.path.isdir(p):
                for f in os.listdir(p):
                    if f.endswith(".npz"):
                        try:
                            os.remove(os.path.join(p, f))
                        except OSError:
                            pass
                try:
                    os.rmdir(p)
                except OSError:
                    pass


def _order_stamp(order: list, paths: list) -> str:
    """The load order and every plugin's size and time, folded into one key: any change - a plugin
    added, removed, moved or edited - and the merged file is rebuilt."""
    crc = zlib.crc32(("%d|%d|" % (CACHE_VERSION, MERGED_FORMAT)).encode("utf-8"))
    for name, path in zip(order, paths):
        try:
            st = os.stat(path) if path else None
        except OSError:
            st = None
        part = "%s|%s|%d|%d\n" % (name, (path or "").lower(), st.st_size if st else -1, st.st_mtime_ns if st else -1)
        crc = zlib.crc32(part.encode("utf-8"), crc)
    return "%08x-%d" % (crc, len(order))


_ROOM_GDT = np.dtype([("key", "<i8"), ("base", "<i8"), ("cell", "<i8"), ("pos", "<f4", 3), ("rot", "<f4", 3),
                      ("scale", "<f4"), ("half", "<f4", 3), ("data", "u1"), ("ltmp", "<i8"), ("xcim", "<i8")])

_ROW_DT = np.dtype([("key", "<i8"), ("base", "<i8"), ("cell", "<i8"), ("world", "<i8"),
                    ("pos", "<f4", 3), ("rot", "<f4", 3), ("scale", "<f4"), ("flags", "<u4"), ("src", "<i4")])


def _is_udr(rows):
    """Removed the xEdit way: initially disabled and parked at z -30000 (works on one row or many)."""
    return ((rows["flags"] & FLAG_DISABLED) != 0) & (rows["pos"][..., 2] == np.float32(UDR_Z))


def _cache_name(path: str) -> str:
    """One cache file per plugin path: its name readable, its full path folded in by CRC."""
    full = os.path.abspath(path).lower()
    stem = re.sub(r"[^a-z0-9.]+", " ", os.path.basename(full)).strip()[:60]
    return "%s %08x.npz" % (stem, zlib.crc32(full.encode("utf-8")))


def _cached(path: str):
    st = os.stat(path)
    stamp = np.array([st.st_size, st.st_mtime_ns, CACHE_VERSION], np.int64)
    f = os.path.join(_cache_folder(), _cache_name(path))
    if os.path.isfile(f):
        try:
            with np.load(f, allow_pickle=False) as z:
                if np.array_equal(z["stamp"], stamp):
                    return ([str(x) for x in z["masters"]], z["refs"], z["cells"], z["lands"], z["worlds"], z["rooms"], z["lightx"])
        except (OSError, ValueError, KeyError):
            pass
    tables = read_refs(path)
    masters, rows, cells, lands, worlds, rooms, lightx = tables
    tmp = f[:-4] + " tmp %d.npz" % os.getpid()        # two viewers never share a half-written file
    try:
        np.savez(tmp, stamp=stamp, masters=np.array(masters, dtype=str), refs=rows, cells=cells,
                 lands=lands, worlds=worlds, rooms=rooms, lightx=lightx)
        os.replace(tmp, f)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return tables


class Placements:
    """Every reference of the load order, merged. Form keys are (plugin lower, local id)."""

    def __init__(self, source, records, progress=None):
        order = [p.lower() for p in source.plugins]
        self.order = order
        self.index = {p: i for i, p in enumerate(order)}
        self.records = records
        self._by_model = None
        self._base_ix = None             # references sorted by base form, built on first find()
        self._space_ix = None            # by worldspace + grid square / interior cell, on first around()
        # the whole load order merged, in ONE file: one read instead of one per plugin
        paths = [source.plugin_path(name) for name in source.plugins]
        stamp = _order_stamp(order, paths)
        if self._load_merged(stamp):
            return
        self.masters, self.paths = {}, {}
        parts, cparts, lparts, wparts, rparts, xparts = [], [], [], [], [], []
        total = len(source.plugins)
        for i, name in enumerate(source.plugins):
            if progress and (i % 10 == 0 or i == total - 1):
                progress("Reading placed objects %d/%d (first time per plugin only)" % (i + 1, total))
            path = source.plugin_path(name)
            if not path:
                continue
            try:
                masters, t, ct, lt, wt, rt, xt = _cached(path)
            except (OSError, ValueError, struct.error):
                continue
            own = self.index[name.lower()]
            self.masters[own] = [m.lower() for m in masters]
            self.paths[own] = path
            mi = np.array([self.index.get(m.lower(), -1) for m in masters] + [own], np.int64)

            def glob(raw, mi=mi, nm=len(masters)):
                hi = np.minimum((raw >> 24).astype(np.int64), nm)
                return (mi[hi] << 24) | (raw & 0xFFFFFF).astype(np.int64)

            if len(t):
                g = np.zeros(len(t), dtype=_ROW_DT)
                g["src"] = own
                g["key"], g["base"], g["cell"] = glob(t["ref"]), glob(t["base"]), glob(t["cell"])
                g["world"] = np.where(t["world"] == 0, -1, glob(t["world"]))
                g["pos"], g["rot"], g["scale"], g["flags"] = t["pos"], t["rot"], t["scale"], t["flags"]
                parts.append(g)
            if len(ct):
                c = np.zeros(len(ct), dtype=[("cell", "<i8"), ("x", "<i4"), ("y", "<i4"), ("xy", "u1"),
                                             ("edid", "S%d" % NAME_LEN), ("inside", "u1"), ("xcll", "u1", XCLL_SIZE),
                                             ("lsize", "u1"), ("ltmp", "<i8"), ("xcim", "<i8"), ("cflags", "<u2")])
                c["cell"], c["x"], c["y"], c["xy"], c["edid"] = glob(ct["cell"]), ct["x"], ct["y"], ct["xy"], ct["edid"]
                c["inside"], c["xcll"], c["lsize"], c["cflags"] = ct["inside"], ct["xcll"], ct["lsize"], ct["cflags"]
                c["ltmp"] = np.where(ct["ltmp"] == 0, -1, glob(ct["ltmp"]))
                c["xcim"] = np.where(ct["xcim"] == 0, -1, glob(ct["xcim"]))
                cparts.append(c)
            if len(lt):
                lg = np.zeros(len(lt), dtype=[("land", "<i8"), ("cell", "<i8"), ("world", "<i8"), ("flags", "<u4"),
                                              ("at", "<u8"), ("order", "<i4")])
                lg["land"], lg["cell"], lg["world"] = glob(lt["land"]), glob(lt["cell"]), glob(lt["world"])
                lg["flags"], lg["at"], lg["order"] = lt["flags"], lt["at"], own
                lparts.append(lg)
            if len(wt):
                wg = np.zeros(len(wt), dtype=[("world", "<i8"), ("parent", "<i8"), ("pflags", "<u2"),
                                              ("edid", "S%d" % NAME_LEN)])
                wg["world"] = glob(wt["world"])
                wg["parent"] = np.where(wt["parent"] == 0, -1, glob(wt["parent"]))
                wg["pflags"], wg["edid"] = wt["pflags"], wt["edid"]
                wparts.append(wg)
            if len(rt):
                rg = np.zeros(len(rt), dtype=_ROOM_GDT)
                rg["key"], rg["base"], rg["cell"] = glob(rt["ref"]), glob(rt["base"]), glob(rt["cell"])
                rg["pos"], rg["rot"], rg["scale"], rg["half"], rg["data"] = rt["pos"], rt["rot"], rt["scale"], rt["half"], rt["data"]
                rg["ltmp"] = np.where(rt["ltmp"] == 0, -1, glob(rt["ltmp"]))
                rg["xcim"] = np.where(rt["xcim"] == 0, -1, glob(rt["xcim"]))
                rparts.append(rg)
            if len(xt):
                xg = np.zeros(len(xt), dtype=_LIGHTX_GDT)
                xg["key"], xg["src"] = glob(xt["ref"]), own
                xg["radius"], xg["fov"], xg["fade"], xg["bias"] = xt["radius"], xt["fov"], xt["fade"], xt["bias"]
                xparts.append(xg)
        self.removed = np.zeros(0, dtype=_ROW_DT)       # the placement before the removal, per removed key
        if parts:
            every = np.concatenate(parts)
            rev = every[::-1]
            _u, first = np.unique(rev["key"], return_index=True)    # the last plugin wins each one
            allr = rev[first]
            allr = allr[((allr["flags"] & FLAG_DELETED) == 0) & ((allr["key"] >> 24) >= 0)]
            gone = allr["key"][_is_udr(allr)]
            if len(gone):
                # where the reference stood before the plugin that removed it: its latest version not parked
                prior = rev[np.isin(rev["key"], gone) & ~_is_udr(rev)]
                if len(prior):
                    _u2, firstp = np.unique(prior["key"], return_index=True)
                    self.removed = prior[firstp]
        else:
            allr = np.zeros(0, dtype=_ROW_DT)
        self.refs = allr
        # room markers: the last plugin's version of each, the ones still placed, RoomMarker bases only
        # a light reference's own overrides: the last plugin's version of each reference (a later one without them has none)
        self.lightx = {}
        if xparts and len(allr):
            winner = dict(zip(allr["key"].tolist(), allr["src"].tolist()))
            xa = np.concatenate(xparts)
            for k, s, r, fv, fd, bi in zip(xa["key"].tolist(), xa["src"].tolist(), xa["radius"].tolist(), xa["fov"].tolist(),
                                          xa["fade"].tolist(), xa["bias"].tolist()):
                if winner.get(k) == s:
                    self.lightx[k] = (r, fv, fd, bi)
        room_base = self.form_int(("skyrim.esm", ROOM_MARKER))
        self.rooms = np.zeros(0, dtype=_ROOM_GDT)
        if rparts and room_base is not None:
            rr = np.concatenate(rparts)[::-1]
            _u, first = np.unique(rr["key"], return_index=True)
            rr = rr[first]
            self.rooms = rr[(rr["base"] == room_base) & np.isin(rr["key"], allr["key"])]
        # cells and worldspaces: later plugins override earlier ones
        self.cell_xy, self.cell_name = {}, {}
        # an interior's lighting as the last plugin to touch the cell wrote it: (XCLL bytes, template, imagespace)
        self.cell_light = {}
        self.cell_flags = {}             # an interior's DATA flags (0x100 = uses sky lighting)
        for c in cparts:
            for k, (cell, x, y, has, edid) in enumerate(zip(c["cell"].tolist(), c["x"].tolist(), c["y"].tolist(),
                                                            c["xy"].tolist(), c["edid"].tolist())):
                if has:
                    self.cell_xy[cell] = (x, y)
                if edid:
                    self.cell_name[cell] = edid.decode("cp1252", "replace")
                if c["inside"][k]:
                    self.cell_light[cell] = (bytes(c["xcll"][k][:int(c["lsize"][k])]), int(c["ltmp"][k]), int(c["xcim"][k]))
                    self.cell_flags[cell] = int(c["cflags"][k])
                else:
                    self.cell_light.pop(cell, None)
                    self.cell_flags.pop(cell, None)
        self.worlds = {}            # world -> (parent or -1, parent flags, editor ID)
        for w in wparts:
            for world, parent, pf, edid in zip(w["world"].tolist(), w["parent"].tolist(),
                                               w["pflags"].tolist(), w["edid"].tolist()):
                self.worlds[world] = (parent, pf, edid.decode("cp1252", "replace"))
        self.ground = {}            # (world, x, y) -> (plugin index, record place)
        self.worlds_with_land = set()
        if lparts:
            la = np.concatenate(lparts)[::-1]
            _u, first = np.unique(la["land"], return_index=True)
            # two LAND records on one cell: the later plugin's is the one the game shows
            for row in la[np.sort(first)[::-1]]:
                if row["flags"] & FLAG_DELETED:
                    continue
                xy = self.cell_xy.get(int(row["cell"]))
                if xy is not None:
                    self.ground[(int(row["world"]), xy[0], xy[1])] = (int(row["order"]), int(row["at"]))
                    self.worlds_with_land.add(int(row["world"]))
        self._save_merged(stamp)

    _MERGED_PREFIX = "load order "
    _MERGED_KEEP = 4               # merged files kept (one per load order: profile switches stay fast)

    def _merged_path(self) -> str:
        """One merged file per load order, named by the plugin list (its sizes and times are
        checked inside, by the stamp)."""
        crc = zlib.crc32("\n".join(self.order).encode("utf-8"))
        return os.path.join(_cache_folder(), "%s%08x merged.npz" % (self._MERGED_PREFIX, crc))

    @classmethod
    def _trim_merged(cls, keep_path: str):
        folder = os.path.dirname(keep_path)
        try:
            names = [n for n in os.listdir(folder)
                     if n.startswith(cls._MERGED_PREFIX) and n.endswith(" merged.npz")]
        except OSError:
            return
        full = sorted((os.path.join(folder, n) for n in names),
                      key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0, reverse=True)
        for p in full[cls._MERGED_KEEP:]:
            if os.path.normcase(p) != os.path.normcase(keep_path):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def _save_merged(self, stamp: str):
        """Every merged table into one file, read back whole by the next start of the same load order."""
        g_keys = list(self.ground.keys())
        g_vals = [self.ground[k] for k in g_keys]
        w_keys = list(self.worlds.keys())
        c_keys = list(self.cell_xy.keys())
        n_keys = list(self.cell_name.keys())
        l_keys = list(self.cell_light.keys())
        l_bytes = np.zeros((len(l_keys), XCLL_SIZE), np.uint8)
        for i, k in enumerate(l_keys):
            raw = self.cell_light[k][0]
            l_bytes[i, :len(raw)] = np.frombuffer(raw, np.uint8)
        order_ids = sorted(self.paths)
        tables = {
            "stamp": np.array([stamp]),
            "refs": self.refs,
            "removed": self.removed,
            "rooms": self.rooms,
            "lightx_keys": np.array(list(self.lightx.keys()), np.int64),
            "lightx_vals": np.array(list(self.lightx.values()), np.float32).reshape(-1, 4),
            "ground_keys": np.array(g_keys, np.int64).reshape(-1, 3),
            "ground_vals": np.array(g_vals, np.int64).reshape(-1, 2),
            "worlds_keys": np.array(w_keys, np.int64),
            "worlds_parent": np.array([self.worlds[k][0] for k in w_keys], np.int64),
            "worlds_flags": np.array([self.worlds[k][1] for k in w_keys], np.int64),
            "worlds_names": np.array([self.worlds[k][2] for k in w_keys], dtype=str),
            "cell_keys": np.array(c_keys, np.int64),
            "cell_xy": np.array([self.cell_xy[k] for k in c_keys], np.int64).reshape(-1, 2),
            "name_keys": np.array(n_keys, np.int64),
            "name_vals": np.array([self.cell_name[k] for k in n_keys], dtype=str),
            "light_keys": np.array(l_keys, np.int64),
            "light_xcll": l_bytes,
            "light_size": np.array([len(self.cell_light[k][0]) for k in l_keys], np.int64),
            "light_ltmp": np.array([self.cell_light[k][1] for k in l_keys], np.int64),
            "light_xcim": np.array([self.cell_light[k][2] for k in l_keys], np.int64),
            "light_flags": np.array([self.cell_flags.get(k, 0) for k in l_keys], np.int64),
            "land_worlds": np.array(sorted(self.worlds_with_land), np.int64),
            "plugin_ids": np.array(order_ids, np.int64),
            "plugin_paths": np.array([self.paths[i] for i in order_ids], dtype=str),
            "plugin_masters": np.array(["\n".join(self.masters.get(i, [])) for i in order_ids], dtype=str),
        }
        f = self._merged_path()
        tmp = f[:-4] + " tmp %d.npz" % os.getpid()
        try:
            np.savez(tmp, **tables)
            os.replace(tmp, f)
            self._trim_merged(f)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def _load_merged(self, stamp: str) -> bool:
        f = self._merged_path()
        if not os.path.isfile(f):
            return False
        try:
            with np.load(f, allow_pickle=False) as z:
                if str(z["stamp"][0]) != stamp:
                    return False
                self.refs = z["refs"]
                self.removed = z["removed"]
                self.rooms = z["rooms"]
                self.lightx = {int(k): tuple(float(x) for x in v) for k, v in zip(z["lightx_keys"].tolist(), z["lightx_vals"].tolist())}
                self.ground = {(int(a), int(b), int(c)): (int(o), int(at))
                               for (a, b, c), (o, at) in zip(z["ground_keys"].tolist(), z["ground_vals"].tolist())}
                self.worlds = {int(k): (int(p), int(fl), str(nm)) for k, p, fl, nm in zip(
                    z["worlds_keys"].tolist(), z["worlds_parent"].tolist(), z["worlds_flags"].tolist(),
                    z["worlds_names"].tolist())}
                self.cell_xy = {int(k): (int(x), int(y)) for k, (x, y) in zip(z["cell_keys"].tolist(), z["cell_xy"].tolist())}
                self.cell_name = dict(zip(z["name_keys"].tolist(), z["name_vals"].tolist()))
                self.cell_light = {int(k): (bytes(raw[:int(n)]), int(t), int(i)) for k, raw, n, t, i in zip(
                    z["light_keys"].tolist(), z["light_xcll"], z["light_size"].tolist(), z["light_ltmp"].tolist(),
                    z["light_xcim"].tolist())}
                self.cell_flags = dict(zip(z["light_keys"].tolist(), z["light_flags"].tolist()))
                self.worlds_with_land = set(z["land_worlds"].tolist())
                ids = z["plugin_ids"].tolist()
                self.paths = dict(zip(ids, z["plugin_paths"].tolist()))
                self.masters = {i: (m.split("\n") if m else []) for i, m in zip(ids, z["plugin_masters"].tolist())}
            return True
        except (OSError, ValueError, KeyError):
            return False

    def form_int(self, key) -> int | None:
        i = self.index.get(key[0])
        return None if i is None else (i << 24) | key[1]

    def form_key(self, v: int):
        i = int(v) >> 24
        return (self.order[i], int(v) & 0xFFFFFF) if 0 <= i < len(self.order) else None

    def find(self, form_key=None, model=None) -> np.ndarray:
        """Rows that place the target: its form (a form entry), or any form whose model is
        `model` (a model entry - Light Placer matches the record's model path)."""
        if not len(self.refs):
            return self.refs
        bases = set()
        if form_key is not None:
            v = self.form_int(form_key)
            if v is not None:
                bases.add(v)
        if model:
            if self._by_model is None:                       # model -> forms, built once
                self._by_model = {}
                for k, rec in self.records.records.items():
                    m = rec.get("model")
                    v = self.form_int(k) if m else None
                    if v is not None:
                        self._by_model.setdefault(_norm_model(m), set()).add(v)
            bases |= self._by_model.get(_norm_model(model), set())
        if not bases:
            return self.refs[:0]
        if self._base_ix is None:
            order = np.argsort(self.refs["base"], kind="stable")
            self._base_ix = (order, self.refs["base"][order])
        order, sorted_base = self._base_ix
        want = np.fromiter(sorted(bases), np.int64)
        lo = np.searchsorted(sorted_base, want, "left")
        hi = np.searchsorted(sorted_base, want, "right")
        rows = np.concatenate([order[a:b] for a, b in zip(lo, hi)]) if len(want) else order[:0]
        hit = self.refs[np.sort(rows)]
        # placements that start enabled first, then the ones a quest turns on, then removed ones; by load order
        rank = np.where(_is_udr(hit), 2, np.where((hit["flags"] & FLAG_DISABLED) != 0, 1, 0))
        return hit[np.lexsort((hit["key"], rank))]

    def removed_by(self, ref):
        """(plugin that removed it, its placement before the removal or None) for a removed reference,
        else None."""
        if not _is_udr(ref):
            return None
        by = self.order[int(ref["src"])] if 0 <= int(ref["src"]) < len(self.order) else "?"
        hit = self.removed[self.removed["key"] == ref["key"]] if len(self.removed) else self.removed
        return by, (hit[0] if len(hit) else None)

    def around(self, ref, radius: float, limit: int) -> np.ndarray:
        """References near `ref`: its own cell (an interior) or its worldspace, nearest first.
        Objects a quest turns on later are left out - unless `ref` is one of them itself: then it
        is shown among the set it is enabled with (such sets are often parked out of sight)."""
        near = self.refs[self._rows_near(ref, radius)]
        near = near[~_is_udr(near)]           # removed references are never drawn in game
        if not int(ref["flags"]) & FLAG_DISABLED:
            near = near[(near["flags"] & FLAG_DISABLED) == 0]
        if not len(near):
            return near
        d = np.linalg.norm(near["pos"] - ref["pos"], axis=1)
        keep = (d <= radius) & (near["key"] != ref["key"])
        near, d = near[keep], d[keep]
        return near[np.argsort(d, kind="stable")][:limit]

    _GRID = 4096.0

    def _space_index(self):
        """(exterior keys sorted, their rows, interior cells sorted, their rows): an exterior reference's key
        is its worldspace's rank and its 4096-unit grid square; an interior one is keyed by its cell."""
        if self._space_ix is None:
            r = self.refs
            ext = np.nonzero(r["world"] >= 0)[0]
            inn = np.nonzero(r["world"] < 0)[0]
            worlds = np.unique(r["world"][ext])
            wr = np.searchsorted(worlds, r["world"][ext]).astype(np.int64)
            gx = np.clip(np.floor(r["pos"][ext, 0] / self._GRID), -16383, 16383).astype(np.int64) + 16384
            gy = np.clip(np.floor(r["pos"][ext, 1] / self._GRID), -16383, 16383).astype(np.int64) + 16384
            ekey = (wr << 30) | (gx << 15) | gy
            eo = np.argsort(ekey, kind="stable")
            io = np.argsort(r["cell"][inn], kind="stable")
            self._space_ix = (worlds, ekey[eo], ext[eo], r["cell"][inn][io], inn[io])
        return self._space_ix

    def _rows_near(self, ref, radius: float) -> np.ndarray:
        """Row numbers of the references in `ref`'s interior cell, or in the grid squares of its worldspace
        that the radius reaches."""
        worlds, ekeys, erows, icells, irows = self._space_index()
        if int(ref["world"]) < 0:
            c = int(ref["cell"])
            return irows[np.searchsorted(icells, c, "left"):np.searchsorted(icells, c, "right")]
        wi = int(np.searchsorted(worlds, int(ref["world"])))
        if wi >= len(worlds) or int(worlds[wi]) != int(ref["world"]):
            return erows[:0]
        x, y = float(ref["pos"][0]), float(ref["pos"][1])
        parts = []
        for gx in range(int(np.floor((x - radius) / self._GRID)), int(np.floor((x + radius) / self._GRID)) + 1):
            gx = min(max(gx, -16383), 16383) + 16384
            k0 = (wi << 30) | (gx << 15) | (min(max(int(np.floor((y - radius) / self._GRID)), -16383), 16383) + 16384)
            k1 = (wi << 30) | (gx << 15) | (min(max(int(np.floor((y + radius) / self._GRID)), -16383), 16383) + 16384)
            a, b = np.searchsorted(ekeys, k0, "left"), np.searchsorted(ekeys, k1, "right")
            if b > a:
                parts.append(erows[a:b])
        return np.concatenate(parts) if parts else erows[:0]

    def ground_world(self, world: int) -> int:
        """The worldspace whose LAND draws `world`'s ground: its own, or up its parents while
        a parent link says 'use land data' (or the child has no ground of its own)."""
        seen = set()
        w = world
        while w not in seen:
            seen.add(w)
            parent, pflags, _n = self.worlds.get(w, (-1, 0, ""))
            if parent < 0 or (w in self.worlds_with_land and not pflags & WRLD_USE_LAND):
                return w
            w = parent
        return world

    def room_at(self, ref):
        """The room marker whose box holds `ref`'s position in its interior cell (the smallest when boxes overlap),
        or None. A box is the marker's XPRM half sizes, turned and scaled as the marker is placed."""
        if int(ref["world"]) >= 0 or not len(self.rooms):
            return None
        rows = self.rooms[self.rooms["cell"] == int(ref["cell"])]
        best, best_vol = None, None
        p = np.asarray(ref["pos"], float)
        for r in rows:
            m = ref_matrix(r["pos"], r["rot"], 1.0)
            local = m[:3, :3].T @ (p - m[:3, 3])
            half = np.abs(np.asarray(r["half"], float)) * float(r["scale"] if r["scale"] > 0 else 1.0)
            if np.all(np.abs(local) <= half + 1e-3):
                vol = float(np.prod(half))
                if best is None or vol < best_vol:
                    best, best_vol = r, vol
        return best

    def describe_cell(self, ref) -> str:
        cell = int(ref["cell"])
        ck = self.form_key(cell)
        name = self.cell_name.get(cell) or ("%06X" % ck[1] if ck else "?")
        if int(ref["world"]) >= 0:
            wname = self.worlds.get(int(ref["world"]), (-1, 0, ""))[2] or "worldspace"
            xy = self.cell_xy.get(cell)
            spot = " (%d, %d)" % xy if xy else ""
            return "%s, %s%s" % (wname, name, spot)
        return name


_QUAD = None


def _cell_indices():
    global _QUAD
    if _QUAD is None:
        q = []
        for j in range(32):
            for i in range(32):
                a = j * 33 + i
                q += [a, a + 1, a + 34, a, a + 34, a + 33]
        _QUAD = np.array(q, np.uint32)
    return _QUAD


def ground_cells(placements, ref, radius: float) -> list:
    """The ground around a reference in an exterior, one entry per cell within `radius`:
    {"key", "pos", "nrm", "uv", "idx", "land"} in world units; [] in an interior or where no LAND
    covers it. `land` is read_land()'s result, with "resolve" turning its raw texture ids into
    form keys."""
    w = int(ref["world"])
    if w < 0:
        return []
    gw = placements.ground_world(w)
    px, py = float(ref["pos"][0]), float(ref["pos"][1])
    x0, x1 = int(np.floor((px - radius) / CELL_SIZE)), int(np.floor((px + radius) / CELL_SIZE))
    y0, y1 = int(np.floor((py - radius) / CELL_SIZE)), int(np.floor((py + radius) / CELL_SIZE))
    step = CELL_SIZE / 32.0
    gx, gy = np.meshgrid(np.arange(33) * step, np.arange(33) * step)
    uv = np.c_[(np.arange(33)[None, :].repeat(33, 0) / 32.0).ravel(),
               (np.arange(33)[:, None].repeat(33, 1) / 32.0).ravel()]
    out = []
    for cx in range(x0, x1 + 1):
        for cy in range(y0, y1 + 1):
            key = (w, cx, cy) if (w, cx, cy) in placements.ground else (gw, cx, cy)
            g = placements.ground.get(key)
            if g is None:
                continue
            order, at = g
            land = read_land(placements.paths.get(order, ""), at)
            if land is None or land["heights"] is None:
                continue
            h = land["heights"]
            # normals from the height field (central differences; edges one-sided)
            dzdx = np.gradient(h, step, axis=1)
            dzdy = np.gradient(h, step, axis=0)
            n = np.dstack([-dzdx, -dzdy, np.ones_like(h)])
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            masters = placements.masters.get(order, [])
            own = placements.order[order]

            def resolve(raw, masters=masters, own=own):
                if not raw:
                    return None
                mi = raw >> 24
                return (masters[mi] if mi < len(masters) else own, raw & 0xFFFFFF)

            land["resolve"] = resolve
            out.append({"key": key,
                        "pos": np.c_[(gx + cx * CELL_SIZE).ravel(), (gy + cy * CELL_SIZE).ravel(), h.ravel()],
                        "nrm": n.reshape(-1, 3), "uv": uv, "idx": _cell_indices(), "land": land})
    return out


def _norm_model(m: str) -> str:
    m = m.replace("/", "\\").lower().strip().lstrip("\\")
    return m[7:] if m.startswith("meshes\\") else m


def ref_matrix(pos, rot, scale) -> np.ndarray:
    """A reference's placement as a 4x4 matrix (column vectors, as nif.Transform.matrix4):
    the game turns a reference by -x, -y, -z about X, then Y, then Z."""
    x, y, z = (float(a) for a in rot)
    cx, sx = math.cos(-x), math.sin(-x)
    cy, sy = math.cos(-y), math.sin(-y)
    cz, sz = math.cos(-z), math.sin(-z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = (rz @ ry @ rx) * float(scale)
    m[:3, 3] = np.asarray(pos, float)
    return m
