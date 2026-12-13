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

CACHE_VERSION = 2
FLAG_DELETED = 0x20
FLAG_DISABLED = 0x800
FLAG_COMPRESSED = 0x40000
GROUP_WORLD_CHILDREN = 1
GROUP_CELL_PERSISTENT = 8
GROUP_CELL_TEMPORARY = 9

_LAND_DT = np.dtype([("land", "<u4"), ("cell", "<u4"), ("world", "<u4"), ("flags", "<u4"),
                     ("offset", "<f4"), ("deltas", "i1", 33 * 33)])
_CELL_DT = np.dtype([("cell", "<u4"), ("x", "<i4"), ("y", "<i4")])
CELL_SIZE = 4096.0          # an exterior cell is 4096 units square, its ground 33 x 33 heights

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


def read_refs(path: str):
    """(masters, every REFR, every exterior CELL's grid spot, every LAND's heights) of a plugin."""
    rows, cells, lands = [], [], []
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
        _walk(buf, pos + 24, pos + gsize, 0, 0, rows, cells, lands)
        pos += gsize
    table = np.array(rows, dtype=_DT) if rows else np.zeros(0, dtype=_DT)
    ctab = np.array(cells, dtype=_CELL_DT) if cells else np.zeros(0, dtype=_CELL_DT)
    ltab = np.zeros(len(lands), dtype=_LAND_DT)
    for i, (fid, cell, world, flags, off, deltas) in enumerate(lands):
        ltab[i] = (fid, cell, world, flags, off, np.frombuffer(deltas, np.int8))
    return masters, table, ctab, ltab


def _walk(buf, pos, end, world, cell, rows, cells, lands):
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
            _walk(buf, pos + 24, pos + size, w, c, rows, cells, lands)
            pos += size
            continue
        flags, fid = struct.unpack_from("<II", buf, pos + 8)
        body = pos + 24
        pos = body + size
        if sig in (b"CELL", b"LAND") and world:
            data = buf[body:body + size]
            if flags & FLAG_COMPRESSED:
                try:
                    data = zlib.decompress(data[4:])
                except zlib.error:
                    continue
            if sig == b"CELL":
                xy = _sub(data, b"XCLC", 8)
                if xy is not None:
                    cells.append((fid,) + struct.unpack_from("<ii", xy))
            elif flags & FLAG_DELETED:
                lands.append((fid, cell, world, flags, 0.0, bytes(33 * 33)))
            else:
                h = _sub(data, b"VHGT", 4 + 33 * 33)
                if h is not None:
                    lands.append((fid, cell, world, flags, struct.unpack_from("<f", h)[0], h[4:4 + 33 * 33]))
            continue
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


def _sub(data: bytes, want: bytes, need: int):
    p, n = 0, len(data)
    while p + 6 <= n:
        sig = data[p:p + 4]
        size = struct.unpack_from("<H", data, p + 4)[0]
        if sig == want and size >= need:
            return data[p + 6:p + 6 + size]
        p += 6 + size
    return None


def heights(offset: float, deltas: np.ndarray) -> np.ndarray:
    """A LAND's 33 x 33 ground heights in game units (row = y, column = x): VHGT's offset, then
    each row's first delta adds to the running start and the rest add along the row, all x 8."""
    d = deltas.reshape(33, 33).astype(np.float64)
    starts = offset + np.cumsum(d[:, 0])
    rows = starts[:, None] + np.cumsum(np.c_[np.zeros(33), d[:, 1:]], axis=1)
    return rows * 8.0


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
            return [str(x) for x in z["masters"]], z["table"], z["cells"], z["lands"]
        except (OSError, ValueError, KeyError):
            pass
    masters, table, cells, lands = read_refs(path)
    tmp = f + ".tmp.npz"
    try:
        np.savez(tmp, masters=np.array(masters, dtype=str), table=table, cells=cells, lands=lands)
        os.replace(tmp, f)
    except OSError:
        pass
    return masters, table, cells, lands


class Placements:
    """Every reference of the load order, merged. Form keys are (plugin lower, local id)."""

    def __init__(self, source, records, progress=None):
        order = [p.lower() for p in source.plugins]
        self.order = order
        self.index = {p: i for i, p in enumerate(order)}
        parts, cparts, lparts = [], [], []
        total = len(source.plugins)
        for i, name in enumerate(source.plugins):
            if progress and (i % 10 == 0 or i == total - 1):
                progress("Reading placed objects %d/%d (first time per plugin only)" % (i + 1, total))
            path = source.plugin_path(name)
            if not path:
                continue
            try:
                masters, t, ct, lt = _cached(path)
            except (OSError, ValueError, struct.error):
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
            if len(g):
                parts.append(g)
            if len(ct):
                c = np.zeros(len(ct), dtype=[("cell", "<i8"), ("x", "<i4"), ("y", "<i4")])
                c["cell"], c["x"], c["y"] = glob(ct["cell"]), ct["x"], ct["y"]
                cparts.append(c)
            if len(lt):
                lg = np.zeros(len(lt), dtype=[("land", "<i8"), ("cell", "<i8"), ("world", "<i8"), ("flags", "<u4"),
                                              ("offset", "<f4"), ("deltas", "i1", 33 * 33)])
                lg["land"], lg["cell"], lg["world"] = glob(lt["land"]), glob(lt["cell"]), glob(lt["world"])
                lg["flags"], lg["offset"], lg["deltas"] = lt["flags"], lt["offset"], lt["deltas"]
                lparts.append(lg)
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
        # the ground: each exterior cell's grid spot (last plugin wins), each LAND's heights
        self.cell_xy = {}
        for c in cparts:
            for cell, x, y in zip(c["cell"].tolist(), c["x"].tolist(), c["y"].tolist()):
                self.cell_xy[cell] = (x, y)
        self.ground = {}            # (world, x, y) -> 33 x 33 heights
        if lparts:
            la = np.concatenate(lparts)[::-1]
            _u, first = np.unique(la["land"], return_index=True)
            for row in la[first]:
                if row["flags"] & FLAG_DELETED:
                    continue
                xy = self.cell_xy.get(int(row["cell"]))
                if xy is not None:
                    self.ground[(int(row["world"]), xy[0], xy[1])] = (float(row["offset"]), row["deltas"].copy())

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


def ground_mesh(placements, ref, radius: float):
    """The ground around a reference in an exterior: (positions, normals, triangle indices) in
    world units, or None in an interior or where no LAND covers it."""
    w = int(ref["world"])
    if w < 0:
        return None
    px, py = float(ref["pos"][0]), float(ref["pos"][1])
    x0, x1 = int(np.floor((px - radius) / CELL_SIZE)), int(np.floor((px + radius) / CELL_SIZE))
    y0, y1 = int(np.floor((py - radius) / CELL_SIZE)), int(np.floor((py + radius) / CELL_SIZE))
    pos, idx = [], []
    step = CELL_SIZE / 32.0
    gx, gy = np.meshgrid(np.arange(33) * step, np.arange(33) * step)
    quad = []
    for j in range(32):
        for i in range(32):
            a = j * 33 + i
            quad += [a, a + 1, a + 34, a, a + 34, a + 33]
    quad = np.array(quad, np.uint32)
    for cx in range(x0, x1 + 1):
        for cy in range(y0, y1 + 1):
            g = placements.ground.get((w, cx, cy))
            if g is None:
                continue
            h = heights(*g)
            p = np.c_[(gx + cx * CELL_SIZE).ravel(), (gy + cy * CELL_SIZE).ravel(), h.ravel()]
            idx.append(quad + sum(len(q) for q in pos))
            pos.append(p)
    if not pos:
        return None
    P = np.vstack(pos)
    I = np.concatenate(idx)
    tri = I.reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, tri[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return P, N / ln, I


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
