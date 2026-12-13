"""
Where things stand in the game world: every placed object reference (REFR) of the load
order, for SlopSkope's surroundings view.

Each plugin's CELL and WRLD groups are walked once; a REFR gives its base object (NAME),
position and rotation (DATA: 3 floats each, rotation in radians) and scale (XSCL). The
cell it belongs to is the label of its enclosing persistent / temporary children group,
its worldspace the label of the enclosing world children group (0 = an interior).
The load order is merged the way the engine does: the last plugin to define a reference
wins it, and a deleted one is gone. Each plugin's table is cached on disk (keyed by
size + time), so only the first read of a plugin is slow.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import zlib

import numpy as np

from .vfs import cache_dir

CACHE_VERSION = 1
FLAG_DELETED = 0x20
FLAG_DISABLED = 0x800
FLAG_COMPRESSED = 0x40000
GROUP_WORLD_CHILDREN = 1
GROUP_CELL_PERSISTENT = 8
GROUP_CELL_TEMPORARY = 9

_DT = np.dtype([("ref", "<u4"), ("base", "<u4"), ("cell", "<u4"), ("world", "<u4"),
                ("pos", "<f4", 3), ("rot", "<f4", 3), ("scale", "<f4"), ("flags", "<u4")])


def _parse_refr(data: bytes):
    base = 0
    pos = rot = None
    scale = 1.0
    p, n = 0, len(data)
    while p + 6 <= n:
        sig = data[p:p + 4]
        size = struct.unpack_from("<H", data, p + 4)[0]
        p += 6
        if sig == b"NAME" and size >= 4:
            base = struct.unpack_from("<I", data, p)[0]
        elif sig == b"DATA" and size >= 24:
            v = struct.unpack_from("<6f", data, p)
            pos, rot = v[:3], v[3:]
        elif sig == b"XSCL" and size >= 4:
            scale = struct.unpack_from("<f", data, p)[0]
        p += size
    return base, pos, rot, scale


def read_refs(path: str) -> tuple[list, np.ndarray]:
    """(masters, table of every REFR in the plugin)."""
    rows = []
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b"TES4":
        raise ValueError("not a Skyrim plugin")
    hsize = struct.unpack_from("<I", buf, 4)[0]
    masters = []
    p, end = 24, 24 + hsize
    while p + 6 <= end:
        sig = buf[p:p + 4]
        size = struct.unpack_from("<H", buf, p + 4)[0]
        if sig == b"MAST":
            masters.append(buf[p + 6:p + 6 + size].split(b"\x00", 1)[0].decode("cp1252", "replace"))
        p += 6 + size
    pos = end
    n = len(buf)
    # a stack of (group end, world, cell) while walking nested groups
    while pos + 24 <= n:
        if buf[pos:pos + 4] != b"GRUP":
            break
        gsize = struct.unpack_from("<I", buf, pos + 4)[0]
        label = buf[pos + 8:pos + 12]
        if label not in (b"CELL", b"WRLD"):
            pos += gsize
            continue
        _walk(buf, pos + 24, pos + gsize, 0, 0, rows)
        pos += gsize
    table = np.array(rows, dtype=_DT) if rows else np.zeros(0, dtype=_DT)
    return masters, table


def _walk(buf, pos, end, world, cell, rows):
    while pos + 24 <= end:
        sig = buf[pos:pos + 4]
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        if sig == b"GRUP":
            glabel, gtype = struct.unpack_from("<Ii", buf, pos + 8)
            w, c = world, cell
            if gtype == GROUP_WORLD_CHILDREN:
                w = glabel
            elif gtype in (GROUP_CELL_PERSISTENT, GROUP_CELL_TEMPORARY):
                c = glabel
            _walk(buf, pos + 24, pos + size, w, c, rows)
            pos += size
            continue
        flags, fid = struct.unpack_from("<II", buf, pos + 8)
        body = pos + 24
        pos = body + size
        if sig != b"REFR":
            continue
        if flags & FLAG_DELETED:
            rows.append((fid, 0, cell, world, (0, 0, 0), (0, 0, 0), 1.0, flags))
            continue
        data = buf[body:body + size]
        if flags & FLAG_COMPRESSED:
            try:
                data = zlib.decompress(data[4:])
            except zlib.error:
                continue
        base, p, r, s = _parse_refr(data)
        if p is None:
            continue
        rows.append((fid, base, cell, world, p, r, s, flags))


def _cached(path: str):
    st = os.stat(path)
    key = hashlib.sha1(("%s|%d|%d|%d" % (os.path.abspath(path).lower(), st.st_size, st.st_mtime_ns,
                                          CACHE_VERSION)).encode("utf-8")).hexdigest()[:20]
    d = os.path.join(cache_dir(), "refs")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, key + ".npz")
    if os.path.isfile(f):
        try:
            z = np.load(f, allow_pickle=False)
            return [str(x) for x in z["masters"]], z["table"]
        except (OSError, ValueError, KeyError):
            pass
    masters, table = read_refs(path)
    tmp = f + ".tmp.npz"
    try:
        np.savez(tmp, masters=np.array(masters, dtype=str), table=table)
        os.replace(tmp, f)
    except OSError:
        pass
    return masters, table


class Placements:
    """Every reference of the load order, merged. Form keys are (plugin lower, local id)."""

    def __init__(self, source, records, progress=None):
        order = [p.lower() for p in source.plugins]
        self.order = order
        self.index = {p: i for i, p in enumerate(order)}
        parts = []
        total = len(source.plugins)
        for i, name in enumerate(source.plugins):
            if progress and (i % 10 == 0 or i == total - 1):
                progress("Reading placed objects %d/%d (first time per plugin only)" % (i + 1, total))
            path = source.plugin_path(name)
            if not path:
                continue
            try:
                masters, t = _cached(path)
            except (OSError, ValueError, struct.error):
                continue
            if not len(t):
                continue
            own = self.index[name.lower()]
            mi = np.array([self.index.get(m.lower(), -1) for m in masters] + [own], np.int64)

            def glob(raw):
                hi = (raw >> 24).astype(np.int64)
                hi = np.minimum(hi, len(masters))
                return (mi[hi] << 24) | (raw & 0xFFFFFF).astype(np.int64)

            g = np.zeros(len(t), dtype=[("key", "<i8"), ("base", "<i8"), ("cell", "<i8"), ("world", "<i8"),
                                        ("pos", "<f4", 3), ("rot", "<f4", 3), ("scale", "<f4"),
                                        ("flags", "<u4"), ("order", "<i4")])
            g["key"] = glob(t["ref"])
            g["base"] = glob(t["base"])
            g["cell"] = glob(t["cell"])
            g["world"] = np.where(t["world"] == 0, -1, glob(t["world"]))
            g["pos"], g["rot"], g["scale"], g["flags"] = t["pos"], t["rot"], t["scale"], t["flags"]
            g["order"] = own
            parts.append(g)
        if parts:
            allr = np.concatenate(parts)
            # the last plugin in the load order wins each reference
            rev = allr[::-1]
            _u, first = np.unique(rev["key"], return_index=True)
            allr = rev[first]
            allr = allr[(allr["flags"] & FLAG_DELETED) == 0]
            allr = allr[(allr["key"] >> 24) >= 0]
        else:
            allr = np.zeros(0)
        self.refs = allr
        self.records = records

    def form_int(self, key) -> int | None:
        i = self.index.get(key[0])
        return None if i is None else (i << 24) | key[1]

    def form_key(self, v: int):
        i = int(v) >> 24
        return (self.order[i], int(v) & 0xFFFFFF) if 0 <= i < len(self.order) else None

    def find(self, form_key=None, model=None) -> np.ndarray:
        """Rows that place the target: its form, or any form whose model is `model`."""
        if not len(self.refs):
            return self.refs
        bases = set()
        if form_key is not None:
            v = self.form_int(form_key)
            if v is not None:
                bases.add(v)
        if model:
            want = _norm_model(model)
            for k, rec in self.records.records.items():
                m = rec.get("model")
                if m and _norm_model(m) == want:
                    v = self.form_int(k)
                    if v is not None:
                        bases.add(v)
        if not bases:
            return self.refs[:0]
        hit = self.refs[np.isin(self.refs["base"], np.fromiter(bases, np.int64))]
        # placements that start enabled first, then by load order
        return hit[np.lexsort((hit["key"], (hit["flags"] & FLAG_DISABLED) != 0))]

    def around(self, ref, radius: float, limit: int) -> np.ndarray:
        """References near `ref`: its own cell (an interior) or its worldspace, nearest first."""
        r = self.refs
        r = r[(r["flags"] & FLAG_DISABLED) == 0]     # off until a quest turns it on: not shown
        if int(ref["world"]) < 0:
            near = r[(r["world"] < 0) & (r["cell"] == ref["cell"])]
        else:
            near = r[r["world"] == ref["world"]]
        if not len(near):
            return near
        d = np.linalg.norm(near["pos"] - ref["pos"], axis=1)
        keep = (d <= radius) & (near["key"] != ref["key"])
        near, d = near[keep], d[keep]
        return near[np.argsort(d)][:limit]

    def describe_cell(self, ref) -> str:
        ck = self.form_key(int(ref["cell"]))
        rec = self.records.records.get(ck) if ck else None
        name = (rec or {}).get("edid") or ("%06X" % ck[1] if ck else "?")
        if int(ref["world"]) >= 0:
            wk = self.form_key(int(ref["world"]))
            wrec = self.records.records.get(wk) if wk else None
            wname = (wrec or {}).get("edid") or "worldspace"
            return "%s, %s" % (wname, name)
        return name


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
