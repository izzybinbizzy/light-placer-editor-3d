"""Off-game test of the 3D viewer's world reading (lightview/refs.py) on two small synthetic plugins.

Base.esm: a worldspace with one exterior cell (grid 0, 0) holding a LAND (heights, a base
texture, one alpha layer) and a REFR (scale 2, turned 90 degrees); an interior cell with a
persistent REFR. Patch.esp (master Base.esm): moves the interior REFR, adds a new one and
deletes the exterior one. Checks: each plugin's tables, the load-order merge (last plugin
wins, a deleted reference is gone), the heights, the land layers, the ground cells, the
placement matrix, the cache (one file per plugin, reused) and that a damaged zero-size group
ends the reading instead of looping.
"""
import math
import os
import struct
import sys
import tempfile
import time

TMP = tempfile.mkdtemp()
os.environ["LOCALAPPDATA"] = TMP          # the cache goes to this test's own folder
os.environ["XDG_CACHE_HOME"] = TMP
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from lightview import esp, refs, scene  # noqa: E402


def sub(sig, data):
    return sig + struct.pack("<H", len(data)) + data


def rec(sig, fid, subs, flags=0):
    body = b"".join(subs)
    return sig + struct.pack("<IIIIHH", len(body), flags, fid, 0, 44, 0) + body


def grp(label, gtype, content):
    lab = label if isinstance(label, bytes) else struct.pack("<I", label)
    return b"GRUP" + struct.pack("<I", 24 + len(content)) + lab + struct.pack("<iIHH", gtype, 0, 0, 0) + content


def tes4(masters):
    subs = [sub(b"HEDR", struct.pack("<fII", 1.7, 0, 0x800))]
    for m in masters:
        subs += [sub(b"MAST", m.encode() + b"\x00"), sub(b"DATA", b"\x00" * 8)]
    return rec(b"TES4", 0, subs)


def refr(fid, base, pos, rot, scale=None, flags=0):
    subs = [sub(b"NAME", struct.pack("<I", base)), sub(b"DATA", struct.pack("<6f", *pos, *rot))]
    if scale is not None:
        subs.append(sub(b"XSCL", struct.pack("<f", scale)))
    return rec(b"REFR", fid, subs, flags)


def land(fid, offset=1.0):
    vhgt = struct.pack("<f", offset) + bytes([1]) * (33 * 33) + b"\x00" * 3
    vtxt = struct.pack("<HHf", 18, 0, 0.5)                 # row 1, column 1 of the quarter
    return rec(b"LAND", fid, [sub(b"DATA", struct.pack("<I", 0)), sub(b"VHGT", vhgt),
                              sub(b"BTXT", struct.pack("<IBBh", 0x000900, 0, 0, -1)),
                              sub(b"ATXT", struct.pack("<IBBH", 0x000901, 1, 0, 0)),
                              sub(b"VTXT", vtxt)])


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def main():
    d = os.path.join(TMP, "Data")
    os.makedirs(d)
    ext_cell = rec(b"CELL", 0x000200, [sub(b"EDID", b"TestExterior\x00"), sub(b"XCLC", struct.pack("<iiI", 0, 0, 0))])
    ext_children = grp(0x000200, 6, grp(0x000200, 9, land(0x000300) +
                                          refr(0x000400, 0x000500, (100, 200, 10), (0, 0, math.pi / 2), 2.0)))
    world = rec(b"WRLD", 0x000100, [sub(b"EDID", b"TestWorld\x00")])
    wrld_group = grp(b"WRLD", 0, world + grp(0x000100, 1, ext_cell + ext_children))
    int_cell = rec(b"CELL", 0x000600, [sub(b"EDID", b"TestInn\x00")])
    int_children = grp(0x000600, 6, grp(0x000600, 8, refr(0x000700, 0x000500, (1, 2, 3), (0, 0, 0))))
    cell_group = grp(b"CELL", 0, grp(0, 2, grp(0, 3, int_cell + int_children)))
    write(os.path.join(d, "Base.esm"), tes4([]) + wrld_group + cell_group)

    p_int = grp(b"CELL", 0, grp(0, 2, grp(0, 3, int_cell + grp(0x000600, 6, grp(0x000600, 8,
        refr(0x000700, 0x000500, (50, 60, 70), (0, 0, 0)) +
        refr(0x01000800, 0x000500, (5, 5, 5), (0, 0, 0)))))))
    p_wrld = grp(b"WRLD", 0, world + grp(0x000100, 1, ext_cell + grp(0x000200, 6, grp(0x000200, 9,
        refr(0x000400, 0, (0, 0, 0), (0, 0, 0), flags=refs.FLAG_DELETED)))))
    write(os.path.join(d, "Patch.esp"), tes4(["Base.esm"]) + p_wrld + p_int)

    tables = refs.read_refs(os.path.join(d, "Base.esm"))
    check(len(tables) == 7, "a plugin reads into seven tables (masters, references, cells, ground, worlds, room markers, light overrides)")
    masters, rows, cells, lands, worlds = tables[:5]
    check(len(rows) == 2, "Base.esm: 2 references (got %d)" % len(rows))
    check(len(cells) == 2 and sorted(cells["xy"].tolist()) == [0, 1], "Base.esm: 2 cells, one with a grid spot")
    check(len(lands) == 1 and len(worlds) == 1, "Base.esm: 1 LAND, 1 worldspace")
    check(worlds[0]["edid"] == b"TestWorld", "worldspace editor ID read")

    h = refs.heights(1.0, np.ones(33 * 33, np.int8))
    check(h[0, 0] == 16 and h[0, 1] == 24 and h[1, 0] == 24 and h[32, 32] == (1 + 33 + 32) * 8,
          "heights: offset + row start + row deltas, x 8 (%g %g %g %g)" % (h[0, 0], h[0, 1], h[1, 0], h[32, 32]))

    L = refs.read_land(os.path.join(d, "Base.esm"), int(lands[0]["at"]))
    check(L is not None and L["base"][0] == 0x900, "LAND: quarter 0's base texture")
    check(L is not None and len(L["layers"]) == 1 and L["layers"][0][0] == 1
          and abs(L["layers"][0][3][1, 1] - 0.5) < 1e-6 and L["layers"][0][3][0, 0] == 0,
          "LAND: one alpha layer in quarter 1, 0.5 at row 1 column 1")

    class Source:
        plugins = ["Base.esm", "Patch.esp"]

        @staticmethod
        def plugin_path(name):
            return os.path.join(d, name)

    class Records:
        records = {}

    pl = refs.Placements(Source, Records)
    keys = sorted((pl.form_key(int(k)) for k in pl.refs["key"]))
    check(keys == [("base.esm", 0x700), ("patch.esp", 0x800)],
          "merge: the deleted reference is gone, the new one added (%s)" % keys)
    moved = pl.refs[pl.refs["key"] == pl.form_int(("base.esm", 0x700))]
    check(len(moved) == 1 and moved[0]["pos"].tolist() == [50, 60, 70], "merge: the last plugin's position wins")
    check(pl.describe_cell(moved[0]) == "TestInn", "interior cell named (%s)" % pl.describe_cell(moved[0]))
    wkey = pl.form_int(("base.esm", 0x100))
    check((wkey, 0, 0) in pl.ground, "the ground of cell (0, 0) found")

    ref = {"world": wkey, "pos": np.array([100.0, 200.0, 10.0])}      # a placement in the exterior
    gc = refs.ground_cells(pl, ref, 100.0)
    check(len(gc) == 1 and gc[0]["pos"][0].tolist() == [0.0, 0.0, 16.0] and gc[0]["pos"].shape == (33 * 33, 3),
          "ground cell: 33 x 33 points from the cell's corner")
    check(gc and gc[0]["land"]["resolve"](0x000901) == ("base.esm", 0x901), "land texture form resolved")

    m = refs.ref_matrix((100, 200, 10), (0, 0, math.pi / 2), 2.0)
    p = m @ np.array([1.0, 0, 0, 1])
    check(np.allclose(p[:3], [100, 198, 10]), "placement: +90 degrees about Z turns +x to -y, scale 2 (%s)" % p[:3])

    folder = os.path.join(TMP, "LightPlacerViewer", "refs v%d" % refs.CACHE_VERSION)
    def is_merged(f):
        return f.startswith(refs.Placements._MERGED_PREFIX) and f.endswith(" merged.npz")

    merged = [f for f in os.listdir(folder) if is_merged(f)]
    cache = [f for f in os.listdir(folder) if not is_merged(f)]
    check(len(cache) == 2 and len(merged) == 1,
          "cache: one file per plugin (%d) and the merged load order (%d)" % (len(cache), len(merged)))
    again = refs.Placements(Source, Records)
    check(len(os.listdir(folder)) == 3 and sorted(again.refs["key"].tolist()) == sorted(pl.refs["key"].tolist())
          and again.ground == pl.ground and again.cell_name == pl.cell_name and again.worlds == pl.worlds
          and again.paths == pl.paths and again.masters == pl.masters,
          "cache: the merged file read back equal, no new files")
    patch = os.path.join(d, "Patch.esp")
    st = os.stat(patch)
    os.utime(patch, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    refs.Placements(Source, Records)
    check(len([f for f in os.listdir(folder) if not is_merged(f)]) == 2
          and len([f for f in os.listdir(folder) if is_merged(f)]) == 1,
          "cache: an edited plugin rebuilds its own file and the merged one, nothing piles up")

    class SourceBaseOnly(Source):                    # a second profile: another load order
        plugins = ["Base.esm"]

    only = refs.Placements(SourceBaseOnly, Records)
    check(len([f for f in os.listdir(folder) if is_merged(f)]) == 2
          # without Patch.esp the reference it deletes (0x400) is back
          and sorted(only.form_key(int(k)) for k in only.refs["key"]) == [("base.esm", 0x400), ("base.esm", 0x700)],
          "cache: a second load order keeps its own merged file beside the first (%d files, %s)" % (
              len([f for f in os.listdir(folder) if is_merged(f)]),
              sorted(only.form_key(int(k)) for k in only.refs["key"])))
    again2 = refs.Placements(Source, Records)
    check(sorted(again2.refs["key"].tolist()) == sorted(pl.refs["key"].tolist()),
          "cache: switching back reads the first load order's file, not the second's")

    broken = os.path.join(d, "Broken.esp")
    write(broken, tes4([]) + b"GRUP" + struct.pack("<I", 0) + b"CELL" + b"\x00" * 12 + b"\x00" * 64)
    t0 = time.time()
    out = refs.read_refs(broken)
    check(time.time() - t0 < 5 and len(out[1]) == 0, "a zero-size group ends the reading")
    nested = os.path.join(d, "Nested.esp")
    write(nested, tes4([]) + grp(b"CELL", 0, b"GRUP" + struct.pack("<I", 0) + b"\x00" * 16 + b"\x00" * 48))
    t0 = time.time()
    refs.read_refs(nested)
    check(time.time() - t0 < 5, "a zero-size nested group ends the walk")

    t0 = time.time()
    esp.read_plugin(broken)
    check(time.time() - t0 < 5, "the plugin reader also stops at a zero-size group")

    # a master whose name is longer than 64 characters, and a second LAND on an existing cell
    long_name = "A Very Long Plugin Name For Testing Master Names Past Sixty Four Characters.esm"
    long_cell = rec(b"CELL", 0x000A00, [sub(b"EDID", b"LongInn\x00")])
    write(os.path.join(d, long_name), tes4([]) + grp(b"CELL", 0, grp(0, 2, grp(0, 3, long_cell + grp(
        0x000A00, 6, grp(0x000A00, 8, refr(0x000910, 0x000500, (1, 1, 1), (0, 0, 0))))))))
    write(os.path.join(d, "Over.esp"), tes4([long_name]) + grp(b"CELL", 0, grp(0, 2, grp(0, 3, long_cell + grp(
        0x000A00, 6, grp(0x000A00, 8, refr(0x00000910, 0x000500, (9, 9, 9), (0, 0, 0))))))))
    write(os.path.join(d, "Ground.esp"), tes4(["Base.esm"]) + grp(b"WRLD", 0, world + grp(
        0x000100, 1, ext_cell + grp(0x000200, 6, grp(0x000200, 9, land(0x01000950, 5.0))))))

    class Source2:
        plugins = ["Base.esm", "Patch.esp", long_name, "Over.esp", "Ground.esp"]

        @staticmethod
        def plugin_path(name):
            return os.path.join(d, name)

    pl2 = refs.Placements(Source2, Records)
    over = pl2.refs[pl2.refs["key"] == pl2.form_int((long_name.lower(), 0x910))]
    check(len(over) == 1 and over[0]["pos"].tolist() == [9, 9, 9],
          "a master named past 64 characters: its reference's override wins")
    gc2 = refs.ground_cells(pl2, ref, 100.0)
    check(len(gc2) == 1 and gc2[0]["pos"][0][2] == 48.0,
          "a second LAND on the same cell: the later plugin's ground (%s)" % (gc2[0]["pos"][0][2] if gc2 else None))

    base = os.path.join(TMP, "LightPlacerViewer")
    for v in (1, 99):
        os.makedirs(os.path.join(base, "refs v%d" % v), exist_ok=True)
        write(os.path.join(base, "refs v%d" % v, "x.npz"), b"0")
    refs._drop_old_caches()
    check(not os.path.isdir(os.path.join(base, "refs v1")) and os.path.isdir(os.path.join(base, "refs v99")),
          "cache: an older version's folder goes, a newer version's stays")

    up = scene.World._up(np.array([[0.0, 1.0], [2.0, 3.0]]), 3)
    check(np.allclose(up, [[0, 0.5, 1], [1, 1.5, 2], [2, 2.5, 3]]), "bilinear resample of a grid")
    up3 = scene.World._up(np.zeros((17, 17, 3)), 8)
    check(up3.shape == (8, 8, 3), "bilinear resample keeps the channels")

    # a reference removed the xEdit way (initially disabled, parked at z -30000) by a later plugin
    r_int = grp(b"CELL", 0, grp(0, 2, grp(0, 3, int_cell + grp(0x000600, 6, grp(0x000600, 8,
        refr(0x000700, 0x000500, (50, 60, refs.UDR_Z), (0, 0, 0), flags=refs.FLAG_DISABLED))))))
    write(os.path.join(d, "Removal.esp"), tes4(["Base.esm"]) + r_int)

    class SourceRemoval(Source):
        plugins = ["Base.esm", "Patch.esp", "Removal.esp"]

    rm = refs.Placements(SourceRemoval, Records)
    hits = rm.find(("base.esm", 0x500))
    keys = [rm.form_key(int(k)) for k in hits["key"]]
    check(keys and keys[-1] == ("base.esm", 0x700), "a removed reference comes last among the placements (%s)" % keys)
    gone = rm.removed_by(hits[-1])
    check(gone is not None and gone[0] == "removal.esp" and gone[1] is not None
          and gone[1]["pos"].tolist() == [50, 60, 70],
          "the removal is named with the placement before it (%s)" % (
              repr((gone[0], gone[1] is not None and gone[1]["pos"].tolist())) if gone else "none",))
    near = rm.around(hits[0], 100000.0, 100)
    check(not any(int(k) == int(hits[-1]["key"]) for k in near["key"]), "a removed reference is never drawn around another")
    check(rm.removed_by(hits[0]) is None, "a placed reference is not called removed")
    again_rm = refs.Placements(SourceRemoval, Records)
    check(len(again_rm.removed) == len(rm.removed) == 1, "the removal survives the merged cache")

    print("PASS" if not FAILS else "FAILED: %d" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
