"""
Skyrim Special Edition NIF reader (Gamebryo 20.2.0.7, Bethesda stream 100), with
Skyrim LE (stream 83) NiTriShape meshes read too.

Only what a viewer needs is decoded: the node tree (names, transforms, switch
index, flags), triangle geometry (BSTriShape family, NiTriShape / NiTriStrips +
data, SSE skinning through NiSkinPartition), shader and alpha properties. Every
other block is skipped by its size from the header, so an unknown or unusual
block never breaks the read.

Layouts follow nif.xml (niftools); transform math follows CommonLibSSE
(NiTransform: world = R * (p * s) + t, R stored row by row).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# block type families (by name, so subclasses we never decode still count)

NODE_TYPES = {
    "NiNode", "BSFadeNode", "BSLeafAnimNode", "BSTreeNode", "BSMultiBoundNode",
    "BSOrderedNode", "BSValueNode", "BSRangeNode", "BSDamageStage", "BSBlastNode",
    "BSDebrisNode", "NiBillboardNode", "NiSwitchNode", "NiLODNode", "BSMasterParticleSystem",
    "NiBone", "BSFaceGenNiNode", "NiSortAdjustNode", "BSNiNode", "BSWArray",
}
SWITCH_TYPES = {"NiSwitchNode", "NiLODNode"}
FADE_NODE_TYPES = {"BSFadeNode", "BSLeafAnimNode", "BSTreeNode"}  # AsFadeNode() is true for these

BSTRISHAPE_TYPES = {"BSTriShape", "BSDynamicTriShape", "BSMeshLODTriShape",
                    "BSSubIndexTriShape", "BSLODTriShape_SSE"}
NITRISHAPE_TYPES = {"NiTriShape", "BSLODTriShape", "BSSegmentedTriShape"}
NITRISTRIPS_TYPES = {"NiTriStrips"}
PARTICLE_TYPES = {"NiParticleSystem", "BSStripParticleSystem", "NiMeshParticleSystem",
                  "NiParticles", "BSMasterParticleSystem"}

# vertex attribute flags: BSVertexDesc >> 44 (nif.xml's VertexFlags ushort starts at
# bit 40, so its "ARG & 16" test is bit 0 here)
VF_VERTEX = 1 << 0
VF_UV = 1 << 1
VF_UV2 = 1 << 2
VF_NORMAL = 1 << 3
VF_TANGENT = 1 << 4
VF_COLOR = 1 << 5
VF_SKINNED = 1 << 6
VF_LAND = 1 << 7
VF_EYE = 1 << 8
VF_FULLPREC = 1 << 10

# Skyrim shader flags we use
SF1_VERTEX_ALPHA = 1 << 3
SF1_GREYSCALE_COLOR = 1 << 4
SF1_FALLOFF = 1 << 6
SF1_MODEL_SPACE_NORMALS = 1 << 12
SF1_OWN_EMIT = 1 << 22
SF1_EXTERNAL_EMITTANCE = 1 << 29
SF1_ZBUFFER_TEST = 1 << 31
SF2_ZBUFFER_WRITE = 1 << 0
SF2_DOUBLE_SIDED = 1 << 4
SF2_VERTEX_COLORS = 1 << 5
SF2_GLOW_MAP = 1 << 6
SF2_EFFECT_LIGHTING = 1 << 30


class NifError(Exception):
    pass


# ---------------------------------------------------------------------------
# transforms

@dataclass
class Transform:
    rot: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    trans: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    scale: float = 1.0

    def __mul__(self, rhs: "Transform") -> "Transform":
        # CommonLibSSE NiTransform::operator*
        return Transform(self.rot @ rhs.rot,
                         self.trans + (self.rot @ rhs.trans) * self.scale,
                         self.scale * rhs.scale)

    def apply(self, p) -> np.ndarray:
        return (self.rot @ np.asarray(p, dtype=np.float64)) * self.scale + self.trans

    def apply_many(self, pts: np.ndarray) -> np.ndarray:
        return (pts.astype(np.float64) @ self.rot.T) * self.scale + self.trans

    def is_identity(self) -> bool:
        return (self.scale == 1.0 and not self.trans.any()
                and np.array_equal(self.rot, np.eye(3)))

    def matrix4(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.rot * self.scale
        m[:3, 3] = self.trans
        return m

    def inverse(self) -> "Transform":
        inv_rot = self.rot.T
        inv_scale = 1.0 / self.scale
        return Transform(inv_rot, -(inv_rot @ self.trans) * inv_scale, inv_scale)


IDENTITY = Transform()


# ---------------------------------------------------------------------------
# scene objects

@dataclass
class Shader:
    kind: str = "none"                 # "lighting" | "effect" | "none"
    shader_type: int = 0
    flags1: int = 0
    flags2: int = 0
    textures: list = field(default_factory=list)   # lighting: texture set slots; effect: [source, greyscale]
    emissive_color: tuple = (0.0, 0.0, 0.0, 1.0)
    emissive_mult: float = 0.0
    alpha: float = 1.0
    uv_offset: tuple = (0.0, 0.0)
    uv_scale: tuple = (1.0, 1.0)
    glossiness: float = 80.0
    specular_color: tuple = (1.0, 1.0, 1.0)
    specular_strength: float = 1.0
    falloff: tuple = (1.0, 1.0, 1.0, 1.0)   # effect: start angle, stop angle, start opacity, stop opacity


@dataclass
class AlphaProp:
    flags: int = 0
    threshold: int = 128

    @property
    def blend(self) -> bool:
        return bool(self.flags & 1)

    @property
    def test(self) -> bool:
        return bool(self.flags & (1 << 9))

    @property
    def src_blend(self) -> int:
        return (self.flags >> 1) & 0xF

    @property
    def dst_blend(self) -> int:
        return (self.flags >> 5) & 0xF

    @property
    def test_func(self) -> int:
        return (self.flags >> 10) & 0x7


@dataclass
class NifObject:
    index: int
    type: str
    name: str = ""
    flags: int = 0
    local: Transform = field(default_factory=Transform)
    parent: "NifObject | None" = None
    children: list = field(default_factory=list)
    switch_index: int = -1             # NiSwitchNode active child
    is_node: bool = False
    is_geometry: bool = False
    is_trishape: bool = False          # AsTriShape() true (bounds use only these)
    is_particles: bool = False
    is_dynamic: bool = False
    is_bsgeometry: bool = False        # AsGeometry() true: tri shapes and particle systems
    # geometry
    bound_center: np.ndarray | None = None
    bound_radius: float = 0.0
    positions: np.ndarray | None = None      # (N,3) float32, geometry local space
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    colors: np.ndarray | None = None         # (N,4) float32 0..1
    indices: np.ndarray | None = None        # (M*3,) uint32
    shader: Shader | None = None
    alpha: AlphaProp | None = None
    skin: dict | None = None                 # bones, weights, indices, transforms
    skinned_world: np.ndarray | None = None  # positions after bind-pose skinning (root space)
    skinned_normals: np.ndarray | None = None
    skin_vertex: tuple | None = None         # (weights (N,4), bone indices (N,4)) from SSE vertex data
    dynamic_positions: np.ndarray | None = None
    shader_type: int = 0
    warnings: list = field(default_factory=list)

    @property
    def hidden(self) -> bool:            # NiAVObject app-culled flag
        return bool(self.flags & 1)

    def world(self) -> Transform:
        """Transform from this object's space to the model root's space. The root's
        own transform is never applied: the engine replaces it with the reference's
        placement."""
        chain = []
        o = self
        while o is not None and o.parent is not None:
            chain.append(o.local)
            o = o.parent
        t = Transform()
        for lt in reversed(chain):
            t = t * lt
        return t

    def walk(self):
        """Depth-first, parent before children (BSVisit::TraverseScenegraphObjects order)."""
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class NifFile:
    path: str
    version: int
    user_version: int
    bs_version: int
    root: NifObject | None
    objects: list
    block_types: list
    warnings: list = field(default_factory=list)

    def geometries(self):
        return [o for o in self.objects if o is not None and o.is_geometry]

    def find(self, name: str):
        """First object whose name equals `name` (case-insensitive, like BSFixedString)."""
        low = name.lower()
        for o in self.root.walk() if self.root else []:
            if o.name.lower() == low:
                return o
        return None


# ---------------------------------------------------------------------------
# reader

class _Reader:
    __slots__ = ("buf", "pos", "strings")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos
        self.strings: list[str] = []

    def u8(self):
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def u16(self):
        v = struct.unpack_from("<H", self.buf, self.pos)[0]
        self.pos += 2
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.buf, self.pos)[0]
        self.pos += 8
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def floats(self, n):
        v = struct.unpack_from("<%df" % n, self.buf, self.pos)
        self.pos += 4 * n
        return v

    def raw(self, n):
        v = self.buf[self.pos:self.pos + n]
        if len(v) != n:
            raise NifError("unexpected end of file")
        self.pos += n
        return v

    def array(self, dtype, count):
        dt = np.dtype(dtype)
        n = dt.itemsize * count
        if self.pos + n > len(self.buf):
            raise NifError("array runs past the end of the file")
        a = np.frombuffer(self.buf, dtype=dt, count=count, offset=self.pos)
        self.pos += n
        return a

    def sized_string(self):
        n = self.u32()
        return self.raw(n).decode("cp1252", "replace").rstrip("\x00")

    def short_string(self):
        n = self.u8()
        return self.raw(n).decode("cp1252", "replace").rstrip("\x00")

    def string(self):
        idx = self.u32()
        if idx == 0xFFFFFFFF or idx >= len(self.strings):
            return ""
        return self.strings[idx]

    def transform(self):
        t = self.floats(3)
        r = self.floats(9)
        s = self.f32()
        return Transform(np.array(r, dtype=np.float64).reshape(3, 3),
                         np.array(t, dtype=np.float64), float(s))


def _ver(a, b, c, d):
    return (a << 24) | (b << 16) | (c << 8) | d


V20_2_0_7 = _ver(20, 2, 0, 7)


def read_nif(data: bytes, path: str = "") -> NifFile:
    nl = data.find(b"\n", 0, 128)
    if nl < 0 or not data.startswith(b"Gamebryo File Format"):
        raise NifError("not a Gamebryo NIF")
    r = _Reader(data, nl + 1)
    version = r.u32()
    if version != V20_2_0_7:
        raise NifError("NIF version %08X is not Skyrim's 20.2.0.7" % version)
    r.u8()                       # endian
    user_version = r.u32()
    num_blocks = r.u32()
    bs_version = 0
    if user_version >= 3:
        bs_version = r.u32()
        r.short_string()         # author
        if bs_version > 130:
            r.u32()
        r.short_string()         # process script
        r.short_string()         # export script
        if bs_version == 130:
            r.short_string()     # max filepath
    if bs_version not in (83, 100):
        raise NifError("Bethesda stream %d is not Skyrim (83 LE / 100 SE)" % bs_version)
    num_types = r.u16()
    block_types = [r.sized_string() for _ in range(num_types)]
    type_index = [r.u16() & 0x7FFF for _ in range(num_blocks)]
    sizes = [r.u32() for _ in range(num_blocks)]
    num_strings = r.u32()
    r.u32()                      # max string length
    r.strings = [r.sized_string() for _ in range(num_strings)]
    num_groups = r.u32()
    r.pos += 4 * num_groups

    objects: list = [None] * num_blocks
    raw_blocks: dict = {}
    warnings: list[str] = []
    pos = r.pos
    parsed = {}
    for i in range(num_blocks):
        tname = block_types[type_index[i]] if type_index[i] < len(block_types) else "?"
        start, end = pos, pos + sizes[i]
        if end > len(data):
            warnings.append("block %d (%s) runs past the end of the file" % (i, tname))
            break
        raw_blocks[i] = (tname, start, end)
        pos = end

    ctx = _Ctx(data, r.strings, bs_version, raw_blocks, warnings)
    for i, (tname, start, end) in raw_blocks.items():
        try:
            parsed[i] = ctx.parse_block(i, tname, start, end)
        except (NifError, struct.error, IndexError, ValueError) as e:
            warnings.append("block %d (%s) could not be read: %s" % (i, tname, e))
            parsed[i] = None

    # build the scene graph
    for i, p in parsed.items():
        if isinstance(p, NifObject):
            objects[i] = p
    for i, p in parsed.items():
        if isinstance(p, NifObject) and p.is_node:
            kids = []
            for ci in ctx.children.get(i, []):
                c = objects[ci] if 0 <= ci < num_blocks else None
                if c is not None and c.parent is None and c is not p and not _is_ancestor(c, p):
                    c.parent = p
                    kids.append(c)
            p.children = kids
    # geometry properties
    for i, o in enumerate(objects):
        if o is None or not o.is_geometry:
            continue
        refs = ctx.geom_refs.get(i, {})
        sh = parsed.get(refs.get("shader", -1))
        o.shader = sh if isinstance(sh, Shader) else None
        al = parsed.get(refs.get("alpha", -1))
        o.alpha = al if isinstance(al, AlphaProp) else None
        if isinstance(sh, Shader) and sh.kind == "lighting":
            ts = parsed.get(ctx.shader_texset.get(refs.get("shader", -1), -1))
            if isinstance(ts, list):
                sh.textures = ts
        ctx.finish_geometry(i, o, parsed, objects)

    root = objects[0] if objects and objects[0] is not None else None
    if root is None:
        for o in objects:
            if o is not None and o.parent is None and o.is_node:
                root = o
                break
    nif = NifFile(path, version, user_version, bs_version, root, objects, block_types, warnings)
    for g in nif.geometries():
        if g.skin is not None:
            _skin_bind_pose(g)
    return nif


class _Ctx:
    def __init__(self, data, strings, bsver, raw_blocks, warnings):
        self.data = data
        self.strings = strings
        self.bsver = bsver
        self.raw_blocks = raw_blocks
        self.warnings = warnings
        self.children: dict[int, list] = {}
        self.geom_refs: dict[int, dict] = {}
        self.shader_texset: dict[int, int] = {}
        self.pending: dict[int, dict] = {}

    def reader(self, start):
        r = _Reader(self.data, start)
        r.strings = self.strings
        return r

    # -- shared prefixes -----------------------------------------------------

    def _net(self, r, obj, lighting_shader=False):
        if lighting_shader and self.bsver >= 83:
            obj.shader_type = r.u32()
        name = r.string()
        n_extra = r.u32()
        r.pos += 4 * n_extra
        r.i32()                      # controller
        return name

    def _av(self, r, obj: NifObject):
        obj.name = self._net(r, obj)
        obj.flags = r.u32() if self.bsver > 26 else r.u16()
        obj.local = r.transform()
        if self.bsver <= 34:
            n = r.u32()
            r.pos += 4 * n
        r.i32()                      # collision object

    # -- dispatch --------------------------------------------------------------

    def parse_block(self, i, tname, start, end):
        r = self.reader(start)
        if tname in NODE_TYPES or tname.endswith("Node"):
            o = NifObject(i, tname, is_node=True)
            self._av(r, o)
            n = r.u32()
            self.children[i] = [r.i32() for _ in range(n)]
            if tname in SWITCH_TYPES:
                if self.bsver < 130:
                    ne = r.u32()
                    r.pos += 4 * ne
                r.u16()
                o.switch_index = r.i32()
            return o
        if tname in BSTRISHAPE_TYPES:
            return self._bstrishape(i, tname, r, end)
        if tname in NITRISHAPE_TYPES or tname in NITRISTRIPS_TYPES:
            return self._nigeometry(i, tname, r)
        if tname in PARTICLE_TYPES:
            o = NifObject(i, tname, is_geometry=False, is_particles=True,
                          is_bsgeometry=(tname != "BSMasterParticleSystem"))
            self._av(r, o)
            if self.bsver >= 100 and o.is_bsgeometry:
                c = r.floats(3)                       # BSGeometry bound (nif.xml NiGeometry)
                o.bound_center = np.array(c, dtype=np.float64)
                o.bound_radius = r.f32()
            return o
        if tname == "BSLightingShaderProperty":
            return self._lighting_shader(i, r)
        if tname == "BSEffectShaderProperty":
            return self._effect_shader(r)
        if tname == "BSShaderTextureSet":
            n = r.i32()
            return [r.sized_string() for _ in range(max(0, n))]
        if tname == "NiAlphaProperty":
            self._net(r, NifObject(i, tname))
            return AlphaProp(r.u16(), r.u8())
        if tname in ("NiTriShapeData", "NiTriStripsData"):
            return self._trishape_data(tname, r)
        if tname in ("NiSkinInstance", "BSDismemberSkinInstance"):
            data_ref = r.i32()
            part_ref = r.i32()
            r.i32()                    # skeleton root
            n = r.u32()
            bones = [r.i32() for _ in range(n)]
            return {"kind": "skininst", "data": data_ref, "partition": part_ref, "bones": bones}
        if tname == "NiSkinData":
            return self._skin_data(r)
        if tname == "NiSkinPartition":
            return self._skin_partition(r)
        return None

    # -- geometry --------------------------------------------------------------

    def _bstrishape(self, i, tname, r, end):
        o = NifObject(i, tname, is_geometry=True, is_trishape=True, is_bsgeometry=True,
                      is_dynamic=(tname == "BSDynamicTriShape"))
        self._av(r, o)
        c = r.floats(3)
        o.bound_center = np.array(c, dtype=np.float64)
        o.bound_radius = r.f32()
        if self.bsver >= 130:
            r.floats(6)                # bound min max (FO4+)
        skin = r.i32()
        shader = r.i32()
        alpha = r.i32()
        self.geom_refs[i] = {"skin": skin, "shader": shader, "alpha": alpha}
        desc = r.u64()
        ntri = r.u32() if self.bsver >= 130 else r.u16()
        nvert = r.u16()
        data_size = r.u32()
        if data_size > 0:
            stride = (desc & 0xF) * 4
            if stride * nvert + 6 * ntri != data_size:
                o.warnings.append("vertex data size does not match its description")
            verts = r.raw(stride * nvert)
            _decode_vertices(o, verts, desc, nvert)
            o.indices = r.array("<u2", ntri * 3).astype(np.uint32)
        else:
            self.pending[i] = {"desc": desc, "ntri": ntri, "nvert": nvert}
        if tname == "BSDynamicTriShape":
            # skip particle data
            if self.bsver == 100:
                pds = r.u32()
                if pds > 0:
                    r.pos += 12 * nvert + 6 * ntri
            dsz = r.u32()
            if dsz > 0 and nvert:
                dyn = r.array("<f4", nvert * 4).reshape(nvert, 4)
                o.dynamic_positions = np.ascontiguousarray(dyn[:, :3], dtype=np.float32)
        return o

    def _nigeometry(self, i, tname, r):
        o = NifObject(i, tname, is_geometry=True, is_trishape=True, is_bsgeometry=True)
        self._av(r, o)
        data_ref = r.i32()
        skin = r.i32()
        nmat = r.u32()
        r.pos += 8 * nmat            # names + extra data
        r.i32()                      # active material
        r.u8()                       # needs update
        shader = r.i32()
        alpha = r.i32()
        self.geom_refs[i] = {"data": data_ref, "skin": skin, "shader": shader, "alpha": alpha}
        return o

    def _trishape_data(self, tname, r):
        d = {"kind": tname}
        r.i32()                      # group id
        nv = r.u16()
        r.u8()
        r.u8()
        has_v = r.u8()
        if has_v:
            d["positions"] = r.array("<f4", nv * 3).reshape(nv, 3).copy()
        bsflags = r.u16()
        r.u32()                      # material CRC
        has_n = r.u8()
        if has_n:
            d["normals"] = r.array("<f4", nv * 3).reshape(nv, 3).copy()
            if bsflags & 4096:
                r.pos += 24 * nv     # tangents + bitangents (recomputed from UVs)
        c = r.floats(3)
        d["center"] = np.array(c, dtype=np.float64)
        d["radius"] = r.f32()
        has_c = r.u8()
        if has_c:
            d["colors"] = r.array("<f4", nv * 4).reshape(nv, 4).copy()
        nuv = bsflags & 1
        if nuv:
            d["uvs"] = r.array("<f4", nv * 2).reshape(nv, 2).copy()
        r.u16()                      # consistency
        r.i32()                      # additional data
        ntri = r.u16()
        if tname == "NiTriShapeData":
            r.u32()
            has_t = r.u8()
            if has_t:
                d["indices"] = r.array("<u2", ntri * 3).astype(np.uint32)
        else:
            nstrips = r.u16()
            lengths = [r.u16() for _ in range(nstrips)]
            has_p = r.u8()
            tris = []
            if has_p:
                for ln in lengths:
                    tris.append(_strip_to_tris(r.array("<u2", ln)))
            d["indices"] = np.concatenate(tris) if tris else np.zeros(0, np.uint32)
        return d

    def _skin_data(self, r):
        skin_t = _read_skin_transform(r)
        nb = r.u32()
        has_w = r.u8()
        bones = []
        for _ in range(nb):
            bt = _read_skin_transform(r)
            r.floats(4)
            nvw = r.u16()
            w = None
            if has_w:
                raw = r.array([("i", "<u2"), ("w", "<f4")], nvw)
                w = (raw["i"].astype(np.int64), raw["w"].astype(np.float32))
            bones.append({"transform": bt, "weights": w})
        return {"kind": "skindata", "transform": skin_t, "bones": bones}

    def _skin_partition(self, r):
        nparts = r.u32()
        out = {"kind": "skinpart", "parts": []}
        if self.bsver == 100:
            data_size = r.u32()
            vsize = r.u32()
            desc = r.u64()
            out["desc"] = desc
            out["vsize"] = vsize
            if data_size > 0 and vsize > 0:
                out["vertices"] = r.raw(data_size)
                out["nvert"] = data_size // vsize
        for _ in range(nparts):
            nv = r.u16()
            nt = r.u16()
            nb = r.u16()
            ns = r.u16()
            nw = r.u16()
            bones = r.array("<u2", nb).copy()
            has_map = r.u8()
            vmap = r.array("<u2", nv).copy() if has_map else None
            has_w = r.u8()
            weights = r.array("<f4", nv * nw).reshape(nv, nw).copy() if has_w else None
            lengths = [r.u16() for _ in range(ns)]
            has_faces = r.u8()
            tris = None
            if has_faces and ns:
                acc = [_strip_to_tris(r.array("<u2", ln)) for ln in lengths]
                tris = np.concatenate(acc) if acc else np.zeros(0, np.uint32)
            elif has_faces:
                tris = r.array("<u2", nt * 3).astype(np.uint32)
            has_bi = r.u8()
            bidx = r.array("<u1", nv * nw).reshape(nv, nw).copy() if has_bi else None
            if self.bsver > 34:
                r.u16()
            tris_copy = None
            if self.bsver == 100:
                r.u64()                # vertex desc
                tris_copy = r.array("<u2", nt * 3).astype(np.uint32)
            out["parts"].append({"bones": bones, "vmap": vmap, "weights": weights,
                                 "tris": tris, "bidx": bidx, "tris_copy": tris_copy})
        return out

    def finish_geometry(self, i, o: NifObject, parsed, objects):
        refs = self.geom_refs.get(i, {})
        if o.type in NITRISHAPE_TYPES or o.type in NITRISTRIPS_TYPES:
            d = parsed.get(refs.get("data", -1))
            if isinstance(d, dict) and d.get("kind", "").startswith("NiTri"):
                o.positions = d.get("positions")
                o.normals = d.get("normals")
                o.uvs = d.get("uvs")
                o.colors = d.get("colors")
                o.indices = d.get("indices")
                o.bound_center = d.get("center")
                o.bound_radius = d.get("radius", 0.0)
            else:
                o.warnings.append("geometry data block missing")
        si = parsed.get(refs.get("skin", -1))
        if isinstance(si, dict) and si.get("kind") == "skininst":
            sd = parsed.get(si["data"])
            sp = parsed.get(si["partition"])
            if i in self.pending and isinstance(sp, dict) and "vertices" in sp:
                # SSE skinned shapes keep their vertices in the skin partition
                nvert = sp.get("nvert", 0)
                _decode_vertices(o, sp["vertices"], sp["desc"], nvert)
                tris = [part["tris_copy"] for part in sp["parts"] if part["tris_copy"] is not None]
                o.indices = np.concatenate(tris) if tris else np.zeros(0, np.uint32)
            bone_objs = [objects[b] if 0 <= b < len(objects) else None for b in si["bones"]]
            o.skin = {"bones": bone_objs, "data": sd if isinstance(sd, dict) else None,
                      "partition": sp if isinstance(sp, dict) else None}
        elif i in self.pending:
            o.warnings.append("shape has no vertex data")
        if o.dynamic_positions is not None and (o.positions is None
                                                or len(o.positions) == len(o.dynamic_positions)):
            o.positions = o.dynamic_positions
        if o.positions is None:
            o.is_geometry = False   # nothing to draw; still a scene object for node lookups
            o.is_trishape = True

    # -- properties ------------------------------------------------------------

    def _lighting_shader(self, i, r):
        s = Shader(kind="lighting")
        tmp = NifObject(i, "BSLightingShaderProperty")
        tmp.shader_type = 0
        self._net(r, tmp, lighting_shader=True)
        s.shader_type = getattr(tmp, "shader_type", 0)
        s.flags1 = r.u32()
        s.flags2 = r.u32()
        s.uv_offset = r.floats(2)
        s.uv_scale = r.floats(2)
        self.shader_texset[i] = r.i32()
        ec = r.floats(3)
        s.emissive_color = (ec[0], ec[1], ec[2], 1.0)
        s.emissive_mult = r.f32()
        r.u32()                      # clamp mode
        s.alpha = r.f32()
        r.f32()                      # refraction
        s.glossiness = r.f32()
        s.specular_color = r.floats(3)
        s.specular_strength = r.f32()
        return s

    def _effect_shader(self, r):
        s = Shader(kind="effect")
        tmp = NifObject(-1, "BSEffectShaderProperty")
        self._net(r, tmp)
        s.flags1 = r.u32()
        s.flags2 = r.u32()
        s.uv_offset = r.floats(2)
        s.uv_scale = r.floats(2)
        src = r.sized_string()
        r.u8()
        r.u8()
        r.u8()
        r.u8()
        s.falloff = r.floats(4)
        ec = r.floats(4)
        s.emissive_color = tuple(ec)
        s.emissive_mult = r.f32()
        r.f32()                      # soft falloff depth
        grey = r.sized_string()
        s.textures = [src, grey]
        return s



def _is_ancestor(a, b) -> bool:
    """True when `a` is `b` or above it: making `a` b's child would close a loop (a broken file)."""
    seen = 0
    while b is not None and seen < 100000:
        if b is a:
            return True
        b = b.parent
        seen += 1
    return False


def _read_skin_transform(r):
    rot = r.floats(9)
    t = r.floats(3)
    s = r.f32()
    return Transform(np.array(rot, dtype=np.float64).reshape(3, 3),
                     np.array(t, dtype=np.float64), float(s))


def _strip_to_tris(pts) -> np.ndarray:
    """A triangle strip as triangle indices: odd triangles turned back to the strip's winding, degenerate
    ones (two corners the same) dropped."""
    p = np.asarray(pts, dtype=np.uint32)
    if len(p) < 3:
        return np.zeros(0, np.uint32)
    a, b, c = p[:-2], p[1:-1], p[2:]
    odd = (np.arange(len(a)) % 2) == 1
    b2, c2 = np.where(odd, c, b), np.where(odd, b, c)
    keep = (a != b) & (b != c) & (a != c)
    return np.stack([a, b2, c2], axis=1)[keep].reshape(-1)


def _decode_vertices(o: NifObject, verts: bytes, desc: int, nvert: int):
    """Decode packed BSVertexDataSSE with numpy (one structured view, no Python loop)."""
    attrs = (desc >> 44) & 0xFFF
    stride = (desc & 0xF) * 4
    fields = []
    off = 0
    full = True  # SSE always stores float32 positions (nif.xml BSVertexDataSSE)
    if attrs & VF_VERTEX:
        if full:
            fields.append(("pos", "<f4", (3,), off))
            off += 16
        else:
            fields.append(("posh", "<f2", (3,), off))
            off += 8
    if attrs & VF_UV:
        fields.append(("uv", "<f2", (2,), off))
        off += 4
    if attrs & VF_UV2:
        off += 4
    if attrs & VF_NORMAL:
        fields.append(("nrm", "u1", (3,), off))
        off += 4
        if attrs & VF_TANGENT:
            off += 4
    if attrs & VF_COLOR:
        fields.append(("col", "u1", (4,), off))
        off += 4
    if attrs & VF_SKINNED:
        fields.append(("bw", "<f2", (4,), off))
        fields.append(("bi", "u1", (4,), off + 8))
        off += 12
    if attrs & VF_LAND:
        off += 4
    if attrs & VF_EYE:
        off += 4
    if off != stride or nvert == 0:
        if nvert:
            o.warnings.append("vertex layout %d bytes does not match stride %d" % (off, stride))
        return
    dt = np.dtype({"names": [f[0] for f in fields],
                   "formats": [(f[1], f[2]) for f in fields],
                   "offsets": [f[3] for f in fields],
                   "itemsize": stride})
    a = np.frombuffer(verts, dtype=dt, count=nvert)
    if "pos" in a.dtype.names:
        o.positions = np.ascontiguousarray(a["pos"], dtype=np.float32)
    if "uv" in a.dtype.names:
        o.uvs = np.ascontiguousarray(a["uv"], dtype=np.float32)
    if "nrm" in a.dtype.names:
        o.normals = (a["nrm"].astype(np.float32) / 127.5 - 1.0)
    if "col" in a.dtype.names:
        o.colors = a["col"].astype(np.float32) / 255.0
    if "bw" in a.dtype.names:
        o.skin_vertex = (a["bw"].astype(np.float32), a["bi"].astype(np.int64))



def _skin_bind_pose(o: NifObject):
    """Place a skinned shape where its bones put it (the bind pose stored in the
    file): v' = sum_i w_i * (boneWorld_i * boneSkin_i) * v."""
    skin = o.skin
    bones = skin["bones"]
    sd = skin.get("data")
    if o.positions is None or not bones or sd is None or len(sd["bones"]) != len(bones):
        o.warnings.append("skinned shape drawn unskinned (skin data incomplete)")
        return
    mats = []
    for b, bd in zip(bones, sd["bones"]):
        bw = b.world() if b is not None else Transform()
        mats.append((bw * bd["transform"]).matrix4())
    mats = np.array(mats)                                   # (B,4,4)
    nv = len(o.positions)
    weights = np.zeros((nv, 4), np.float32)
    idx = np.zeros((nv, 4), np.int64)
    if o.skin_vertex is not None:
        weights, idx = o.skin_vertex
    else:
        cnt = np.zeros(nv, np.int64)
        for bi, bd in enumerate(sd["bones"]):
            if bd["weights"] is None:
                continue
            vi, w = bd["weights"]
            ok = vi < nv
            vi, w = vi[ok], w[ok]
            slot = cnt[vi]
            keep = slot < 4
            weights[vi[keep], slot[keep]] = w[keep]
            idx[vi[keep], slot[keep]] = bi
            cnt[vi[keep]] += 1
    idx = np.clip(idx, 0, len(bones) - 1)
    tot = weights.sum(axis=1, keepdims=True)
    tot[tot == 0] = 1.0
    weights = weights / tot
    p = np.concatenate([o.positions.astype(np.float64), np.ones((nv, 1))], axis=1)
    out = np.zeros((nv, 3))
    nout = np.zeros((nv, 3))
    n = o.normals.astype(np.float64) if o.normals is not None else None
    for k in range(4):
        m = mats[idx[:, k]]                                 # (N,4,4)
        w = weights[:, k:k + 1]
        out += w * np.einsum("nij,nj->ni", m, p)[:, :3]
        if n is not None:
            nout += w * np.einsum("nij,nj->ni", m[:, :3, :3], n)
    o.skinned_world = out.astype(np.float32)
    if n is not None:
        ln = np.linalg.norm(nout, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        o.skinned_normals = (nout / ln).astype(np.float32)


def load_nif(path_or_bytes, name: str = "") -> NifFile:
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return read_nif(bytes(path_or_bytes), name)
    with open(path_or_bytes, "rb") as f:
        return read_nif(f.read(), str(path_or_bytes))
