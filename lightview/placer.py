"""
Light Placer's placement rules, run on a loaded model, so the viewer puts every
light exactly where the plugin would. Each rule below names the Light Placer
source it follows (powerof3/LightPlacer: LightData.cpp, Manager.cpp, RE.cpp),
and the brightness model follows Community Shaders' Light Limit Fix
(RadiusMath.h, Attenuation.hlsli).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import esp
from .nif import FADE_NODE_TYPES, SWITCH_TYPES, NifFile, NifObject, Transform

# Light Placer flag names (LightData.h read_flags)
LP_FLAGS = ["PortalStrict", "Shadow", "Simple", "InverseSquare", "Linear", "UpdateOnWaiting",
            "UpdateOnCellTransition", "SyncAddonNodes", "IgnoreScale", "RandomAnimStart",
            "NoExternalEmittance", "CenterOnBounds"]

ENTRY_KEYS = {"whiteList", "blackList", "points", "nodes", "data"}
DATA_KEYS = {"light", "color", "radius", "fade", "fov", "cutoff", "size", "shadowDepthBias", "offset",
             "rotation", "externalEmittance", "flags", "conditions", "conditionalNodes", "colorController",
             "radiusController", "fadeController", "positionController", "rotationController",
             "lightController"}

# Community Shaders ISL constants (RadiusMath.h)
ISL_SCALE = 0.8
METRES_TO_UNITS = 70.0
SCALED_UNITS_SQ = ISL_SCALE * METRES_TO_UNITS * METRES_TO_UNITS
FADE_ZONE_BASE = 4.5 * ISL_SCALE * METRES_TO_UNITS
DEFAULT_CUTOFF = 0.05
DEFAULT_SHADOW_CUTOFF = 0.022


def parse_flags(raw) -> list[str]:
    if isinstance(raw, list):
        toks = [str(t).strip() for t in raw]
    else:
        toks = [t.strip() for t in str(raw or "").split("|")]
    # read_flags hashes the exact text: case matters in Light Placer
    return [t for t in toks if t]


def euler_xyz_deg(rot) -> np.ndarray:
    """RE::ToMatrix -> NiMatrix3::SetEulerAnglesXYZ (CommonLibSSE NiMatrix3.cpp)."""
    x, y, z = (math.radians(float(v)) for v in rot)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    return np.array([
        [cy * cz, cy * sz, -sy],
        [sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy],
        [cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy],
    ], dtype=np.float64)


def isl_radius(intensity: float, shadow: bool, cutoff_override: float, size: float) -> float:
    cutoff = DEFAULT_SHADOW_CUTOFF if shadow else DEFAULT_CUTOFF
    cutoff = cutoff if cutoff_override == 1.0 else cutoff_override
    arg = SCALED_UNITS_SQ * ((2 * intensity - cutoff * size * size) / (2 * cutoff))
    r = math.sqrt(arg) if arg > 0 else float("nan")
    return r if math.isfinite(r) and r > 0 else 1.0


@dataclass
class PlacedLight:
    group: tuple                     # (file, entry index, lights index)
    slot: int                        # point / node number inside the group
    attach: str                      # human description
    position: np.ndarray             # model root space
    rotation: np.ndarray             # model root space orientation of the light's node
    color: tuple                     # diffuse (can be negative)
    fade: float                      # brightness the shader multiplies by
    radius: float                    # reach the shader uses
    isl: bool
    size: float
    cutoff: float
    sizebias: float
    fadezone: float
    shadow: bool
    portal_strict: bool
    shadow_bias: float
    light_edid: str
    light_desc: str
    lp_flags: list
    ligh_flags: list
    fov_deg: float
    hidden_reason: str = ""          # e.g. under an inactive switch child
    json_fade: float = 0.0           # fade after Light Placer (before CS's x4 for ISL)
    lp_radius: float = 0.0           # radius after Light Placer (ISL replaces it)
    color_from: str = ""             # "JSON" | "LIGH"
    notes: list = field(default_factory=list)
    # a drag in the viewer: which JSON value moves the light ("point" = points[slot], "offset" =
    # data.offset), its value now, and the 3x3 that turns a change of it into a move in model space
    edit_kind: str = ""
    edit_value: tuple = (0.0, 0.0, 0.0)
    edit_frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    flicker: tuple = (0, 0.0, 0.0, 0.0)  # LIGH flags, period, intensity amplitude, movement amplitude

    def intensity_at(self, d: float) -> float:
        if self.isl:
            t = max(0.0, min(1.0, (self.radius - d) * self.fadezone))
            return SCALED_UNITS_SQ / (d * d + self.sizebias) * (t * t * (3 - 2 * t))
        f = max(0.0, min(1.0, d / self.radius)) if self.radius > 0 else 1.0
        return 1.0 - f * f


@dataclass
class GroupReport:
    group: tuple
    light_field: str
    status: str                      # "placed" | "dropped" | "nothing placed"
    reason: str = ""
    filters: list = field(default_factory=list)
    extras: list = field(default_factory=list)
    count: int = 0


@dataclass
class Settings:
    radius_mult: float = 1.0
    fade_mult: float = 1.0
    ref_scale: float = 1.0
    # what an IgnoreScale light's radius / fade is multiplied by: 1 in game units; in a view
    # drawn in the placed reference's own scale (the 3D viewer's surroundings), 1 / that scale
    ignore_scale: float = 1.0


# ---------------------------------------------------------------------------

def bound_center(obj: NifObject, space: NifObject | None) -> np.ndarray:
    """LIGH::LightDefinition::GetBoundCenter: AABB of the model-space bound spheres of
    every visible trishape under obj, carried up to obj, then to `space`."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for g in obj.walk():
        if not g.is_trishape or g.bound_center is None:    # particles never count (AsTriShape)
            continue
        if is_under_inactive_switch(g, obj):
            continue
        center = np.array(g.bound_center, dtype=np.float64)
        radius = float(g.bound_radius)
        skip = False
        o = g
        while o is not None and o is not obj:
            if o.hidden or o.name.startswith("LP_DebugMarker"):
                skip = True
                break
            center = o.local.apply(center)
            radius *= o.local.scale
            o = o.parent
        if skip:
            continue
        lo = np.minimum(lo, center - radius)
        hi = np.maximum(hi, center + radius)
    c = (lo + hi) * 0.5 if lo[0] <= hi[0] else np.zeros(3)
    o = obj
    while o is not None and o is not space:
        if o.parent is None:          # the root's own transform is the reference's
            break
        c = o.local.apply(c)
        o = o.parent
    return c


def is_under_inactive_switch(obj: NifObject, attach: NifObject | None) -> bool:
    """RE::IsUnderInactiveSwitchNode."""
    child = obj
    while child is not None and child is not attach and child.parent is not None:
        sw = child.parent
        if sw.type in SWITCH_TYPES:
            idx = sw.switch_index
            if idx < 0 or idx >= len(sw.children) or sw.children[idx] is not child:
                return True
        child = sw
    return False


def point_attach(root: NifObject):
    """RE::GetPointAttachNode: the first switch node's first child, with the inverse of
    its transform from the root."""
    sw = None
    for o in root.walk():
        if o.type in SWITCH_TYPES:
            sw = o
            break
    child = sw.children[0] if sw is not None and sw.children and sw.children[0].is_node else None
    if child is None:
        return root, Transform()
    t = Transform()
    o = child
    chain = []
    while o is not None and o is not root:
        chain.append(o.local)
        o = o.parent
    for lt in reversed(chain):
        t = t * lt
    if not math.isfinite(t.scale) or t.scale <= 0:
        return root, Transform()
    return child, t.inverse()


def _world(obj: NifObject) -> Transform:
    return obj.world()


class Placement:
    """Everything that decides one light group's lights."""

    def __init__(self, data: dict, records, settings: Settings):
        self.data = data if isinstance(data, dict) else {}
        self.records = records
        self.settings = settings
        self.flags = parse_flags(self.data.get("flags", ""))
        self.offset = np.array(_vec3(self.data.get("offset")), dtype=np.float64)
        self.rotation = np.array(_vec3(self.data.get("rotation")), dtype=np.float64)
        self.has_pos_ctrl = bool(_keys(self.data.get("positionController")) or
                                 _aio_has(self.data.get("lightController"), "translation"))
        self.has_rot_ctrl = bool(_keys(self.data.get("rotationController")) or
                                 _aio_has(self.data.get("lightController"), "rotation"))

    def flag(self, name):
        return name in self.flags

    def is_static(self) -> bool:
        """LightDefinition::IsStaticLight."""
        return (not self.offset.any() and not self.rotation.any() and not self.has_pos_ctrl
                and not self.has_rot_ctrl and not self.flag("CenterOnBounds"))

    def node_rotation(self):
        return euler_xyz_deg(self.rotation) if self.rotation.any() else np.eye(3)


def _vec3(v):
    if isinstance(v, (list, tuple)) and len(v) == 3:
        try:
            return [float(x) for x in v]
        except (TypeError, ValueError):
            pass
    return [0.0, 0.0, 0.0]


def _keys(ctrl):
    return isinstance(ctrl, dict) and bool(ctrl.get("keys"))


def _aio_has(ctrl, what):
    if not isinstance(ctrl, dict):
        return False
    for k in ctrl.get("keys") or []:
        if isinstance(k, dict) and isinstance(k.get("value"), dict) and what in k["value"]:
            return True
    return False


def _color_from_json(c):
    """glz::meta<RE::NiColor>: all three in [-1, 1] = as written, else divided by 255."""
    if not (isinstance(c, (list, tuple)) and len(c) == 3):
        return None
    try:
        v = [float(x) for x in c]
    except (TypeError, ValueError):
        return None
    if all(-1.0 <= x <= 1.0 for x in v):
        return tuple(v)
    return tuple(x / 255.0 for x in v)


def place_group(scene: NifFile, group_id: tuple, lights_entry: dict, records, settings: Settings,
                follow_switch: bool = False):
    """-> (list[PlacedLight], GroupReport)"""
    data = lights_entry.get("data") if isinstance(lights_entry.get("data"), dict) else {}
    light_field = str(data.get("light", ""))
    rep = GroupReport(group_id, light_field, "placed")
    for key in ("whiteList", "blackList"):
        vals = lights_entry.get(key)
        if isinstance(vals, list) and vals:
            rep.filters.append("%s: %s (decided per placed object in game)" % (key, ", ".join(map(str, vals[:4]))
                                                                             + (" ..." if len(vals) > 4 else "")))
    # Filter::PostProcess: a whiteList none of whose forms load drops the entry. A form
    # named '0x...~Plugin' cannot load when that plugin is not in the load order.
    wl = lights_entry.get("whiteList")
    if records is not None and isinstance(wl, list) and wl:
        missing = []
        for w in wl:
            s = str(w)
            if "~" in s and s.split("~", 1)[1].strip().lower() not in records.plugin_info:
                missing.append(s.split("~", 1)[1].strip())
            else:
                break
        else:
            rep.status = "dropped"
            rep.reason = ("Light Placer drops this entry: every whiteList form is in a plugin that is not "
                          "loaded (%s)" % ", ".join(sorted(set(missing))))
            return [], rep
    if data.get("conditions"):
        rep.extras.append("conditions: %s (decided in game)" % "; ".join(map(str, data["conditions"][:3])))
    for ck in ("colorController", "radiusController", "fadeController", "positionController",
               "rotationController", "lightController"):
        if _keys(data.get(ck)):
            rep.extras.append("%s (animated in game; shown at rest)" % ck)
    if data.get("externalEmittance"):
        rep.extras.append("externalEmittance: %s (tints the light in game)" % data["externalEmittance"])
    if data.get("conditionalNodes"):
        rep.extras.append("conditionalNodes: %s" % ", ".join(map(str, data["conditionalNodes"])))
    # glaze reads Light Placer's files with unknown keys as errors (ConfigData.h / LightData.h meta)
    bad_keys = [k for k in lights_entry if k not in ENTRY_KEYS] + [k for k in data if k not in DATA_KEYS]
    if bad_keys:
        rep.extras.append("KEY LIGHT PLACER DOES NOT KNOW: %s - its JSON reader stops on it, so this "
                          "file may not load in game" % ", ".join(map(str, bad_keys)))
    unknown = [f for f in parse_flags(data.get("flags", "")) if f not in LP_FLAGS]
    if unknown:
        rep.extras.append("not Light Placer flag(s), so ignored: %s%s" % (
            ", ".join(unknown),
            " (flicker comes from the LIGH record)" if "Flicker" in unknown else ""))

    # LightDefinition::PostProcess: no LIGH form = the whole entry is dropped
    edid, lkey, lrec = (None, None, None)
    if records is not None and light_field:
        edid, lkey, lrec = records.find_light(light_field)
    if lrec is None:
        rep.status = "dropped"
        rep.reason = ("no LIGH record named %r in the load order - Light Placer drops this entry"
                      % light_field) if records is not None else "load order not read yet"
        return [], rep

    pl = Placement(data, records, settings)
    L = lrec["light"]
    ligh_flags = L["flags"]
    root = scene.root
    if root is None:
        rep.status = "nothing placed"
        rep.reason = "model has no root node"
        return [], rep

    # --- light values (LightData getters) ---
    jc = _color_from_json(data.get("color"))
    if jc is not None and any(x != 0.0 for x in jc):
        color = jc
        color_from = "JSON"
    else:
        color = tuple(x / 255.0 for x in L["color"])
        color_from = "LIGH"
    if ligh_flags & esp.LF_NEGATIVE:
        color = tuple(-x for x in color)
    scale = settings.ignore_scale if pl.flag("IgnoreScale") else settings.ref_scale

    def num(key):
        try:
            v = float(data.get(key, 0) or 0)
            return v if math.isfinite(v) else 0.0
        except (TypeError, ValueError):
            return 0.0

    radius = (num("radius") if num("radius") > 0 else float(L["radius"])) * settings.radius_mult * scale
    fade = (num("fade") if num("fade") > 0 else float(lrec.get("fade", 1.0))) * settings.fade_mult * scale
    cutoff = min(max(num("cutoff") if num("cutoff") > 0 else L["falloff"], 0.01), 1.0)
    size = num("size") if num("size") > 0 else L["fov"]
    size = 1.414 if size >= 50.0 else size
    size = min(max(size, 0.01), 50.0) * scale
    shadow = pl.flag("Shadow")
    isl = pl.flag("InverseSquare") or bool(ligh_flags & esp.LF_INVERSE_SQUARE)
    portal = pl.flag("PortalStrict") or bool(ligh_flags & esp.LF_PORTAL_STRICT)
    if not shadow:
        fov = 360.0
    elif ligh_flags & esp.LF_HEMI_SHADOW:
        fov = 180.0
    elif ligh_flags & esp.LF_SPOT_SHADOW:
        fov = num("fov") if num("fov") > 0 else L["fov"]
    else:
        fov = 360.0
    shader_fade = fade
    sizebias = 0.0
    fadezone = 0.0
    eff_radius = radius
    if isl:
        shader_fade = fade * 4.0
        eff_radius = isl_radius(shader_fade, shadow, cutoff, size)
        fadezone = 1.0 / (eff_radius * min(max(FADE_ZONE_BASE / eff_radius, 0.0), 1.0))
        sizebias = SCALED_UNITS_SQ * size * size * 0.5
    try:
        bias = float(data.get("shadowDepthBias", 1.0))
    except (TypeError, ValueError):
        bias = 1.0
    ligh_names = [n for b, n in esp.LIGHT_FLAG_NAMES if ligh_flags & b]
    desc = records.describe(lkey) if records is not None else edid

    base = dict(color=color, fade=shader_fade, radius=eff_radius, isl=isl, size=size, cutoff=cutoff,
                sizebias=sizebias, fadezone=fadezone, shadow=shadow, portal_strict=portal,
                shadow_bias=bias, light_edid=edid, light_desc=desc, lp_flags=pl.flags,
                ligh_flags=ligh_names, fov_deg=fov, json_fade=fade, lp_radius=radius,
                color_from=color_from,
                flicker=(int(ligh_flags), float(L.get("flicker_period", 0) or 0),
                         float(L.get("flicker_intensity", 0) or 0), float(L.get("flicker_movement", 0) or 0)))
    out: list[PlacedLight] = []
    rot = pl.node_rotation()

    points = lights_entry.get("points")
    nodes = lights_entry.get("nodes")
    if isinstance(points, list):
        attach, to_parent = (point_attach(root) if follow_switch else (root, Transform()))
        bc = bound_center(root, root) if pl.flag("CenterOnBounds") else np.zeros(3)
        for i, p in enumerate(points):
            pt = np.array(_vec3(p), dtype=np.float64)
            if attach is root and not pt.any() and pl.is_static():
                node_t = Transform()                     # the light sits on the root itself
                where = "point %d at the model's origin" % i
            else:
                local = Transform(rot.copy(), pt + pl.offset + bc, 1.0)
                node_t = to_parent * local
                node_t = _world(attach) * node_t if attach is not root else node_t
                where = "point %d [%g, %g, %g]" % (i, pt[0], pt[1], pt[2])
                if follow_switch and attach is not root:
                    where += " (follows the harvest switch)"
            hidden = "under an inactive switch child" if is_under_inactive_switch(attach, root) else ""
            frame_t = (_world(attach) * to_parent) if attach is not root else to_parent
            out.append(PlacedLight(group_id, i, where, node_t.trans.copy(), node_t.rot.copy(),
                                   hidden_reason=hidden, edit_kind="point", edit_value=tuple(pt),
                                   edit_frame=frame_t.rot * frame_t.scale, **base))
    elif isinstance(nodes, list):
        names = {str(n).lower(): str(n) for n in nodes}
        found = []
        for o in root.walk():           # TraverseScenegraphObjects from the attach node
            if o.name and o.name.lower() in names:
                found.append(o)
        missing = [n for n in names.values() if not any(f.name.lower() == n.lower() for f in found)]
        if missing:
            rep.extras.append("node(s) not in this model: %s" % ", ".join(missing))
        for i, obj in enumerate(found):
            t, how = _node_light_transform(root, obj, pl)
            hidden = "under an inactive switch child" if is_under_inactive_switch(obj, root) else ""
            fa = _offset_attach(root, obj)
            frame_t = _world(fa) if fa is not root else Transform()
            out.append(PlacedLight(group_id, i, "node %r: %s" % (obj.name, how), t.trans.copy(), t.rot.copy(),
                                   hidden_reason=hidden, edit_kind="offset", edit_value=tuple(pl.offset),
                                   edit_frame=frame_t.rot * frame_t.scale, **base))
    else:
        rep.status = "nothing placed"
        rep.reason = "entry has neither points nor nodes"
        return [], rep
    rep.count = len(out)
    if not out:
        rep.status = "nothing placed"
        rep.reason = rep.reason or ("none of its nodes are in this model" if isinstance(nodes, list) else "no points")
    return out, rep


def placed_reference_light(lrec: dict, lkey, records, mat: np.ndarray, radius: float, fade: float, fov_offset: float,
                           depth_bias: float, attach: str, ref_key: int) -> PlacedLight:
    """A LIGH placed as a reference in the cell (no Light Placer involved): its record's color, radius (or the reference's
    own XRDS), fade (plus the reference's XLIG fade offset), shadow from its shadow flags and Community Shaders' inverse
    square when the record has that flag. `mat` places it in the view's space; `radius` is already in that space."""
    L = lrec["light"]
    flags = L["flags"]
    color = tuple(x / 255.0 for x in L["color"])
    if flags & esp.LF_NEGATIVE:
        color = tuple(-x for x in color)
    isl = bool(flags & esp.LF_INVERSE_SQUARE)
    shadow = bool(flags & (esp.LF_OMNI_SHADOW | esp.LF_HEMI_SHADOW | esp.LF_SPOT_SHADOW))
    size = L["fov"]
    size = 1.414 if size >= 50.0 else min(max(size, 0.01), 50.0)
    cutoff = min(max(L["falloff"], 0.01), 1.0)
    shader_fade, eff_radius, sizebias, fadezone = fade, radius, 0.0, 0.0
    if isl:
        shader_fade = fade * 4.0
        eff_radius = isl_radius(shader_fade, shadow, cutoff, size)
        fadezone = 1.0 / (eff_radius * min(max(FADE_ZONE_BASE / eff_radius, 0.0), 1.0))
        sizebias = SCALED_UNITS_SQ * size * size * 0.5
    fov = 180.0 if flags & esp.LF_HEMI_SHADOW else (L["fov"] + fov_offset if flags & esp.LF_SPOT_SHADOW else 360.0)
    rot = mat[:3, :3] / max(np.linalg.norm(mat[:3, 0]), 1e-9)
    return PlacedLight(("placed reference", ref_key, 0), 0, attach, mat[:3, 3].copy(), rot,
                       color=color, fade=shader_fade, radius=eff_radius, isl=isl, size=size, cutoff=cutoff,
                       sizebias=sizebias, fadezone=fadezone, shadow=shadow,
                       portal_strict=bool(flags & esp.LF_PORTAL_STRICT), shadow_bias=depth_bias or 1.0,
                       light_edid=lrec.get("edid") or "", light_desc=records.describe(lkey), lp_flags=[],
                       ligh_flags=[n for b, n in esp.LIGHT_FLAG_NAMES if flags & b], fov_deg=fov, json_fade=fade,
                       lp_radius=radius, color_from="LIGH (placed)",
                       flicker=(int(flags), float(L.get("flicker_period", 0) or 0), float(L.get("flicker_intensity", 0) or 0),
                                float(L.get("flicker_movement", 0) or 0)))


def _offset_attach(root: NifObject, obj: NifObject) -> NifObject:
    """The node a node entry's offset is measured in once it has one (GetOrCreateNode's attach)."""
    if not obj.is_bsgeometry:
        return obj
    p = obj.parent
    while p is not None:
        if p.type in SWITCH_TYPES:
            return obj.parent
        p = p.parent
    return root


def _node_light_transform(root: NifObject, obj: NifObject, pl: Placement):
    """LightDefinition::GetOrCreateNode(root, obj) -> the light node's root-space transform."""
    if obj.is_node and pl.is_static():
        return _world(obj), "on the node"
    geometry = obj if obj.is_bsgeometry else None          # NiAVObject::AsGeometry()
    if geometry is not None and geometry.parent is not None and geometry.parent.type not in FADE_NODE_TYPES:
        if geometry.local.is_identity() and not pl.offset.any() and not pl.flag("CenterOnBounds"):
            return _world(geometry.parent), "on the shape's parent node %r" % geometry.parent.name
    if geometry is not None:
        attach = root
        p = geometry.parent
        while p is not None:
            if p.type in SWITCH_TYPES:
                attach = geometry.parent
                break
            p = p.parent
    else:
        attach = obj
    if pl.flag("CenterOnBounds"):
        trans = bound_center(obj, attach)
        how = "at its bounds' centre"
    elif geometry is not None:
        if attach is root:
            trans = np.array(geometry.bound_center if geometry.bound_center is not None else np.zeros(3),
                             dtype=np.float64)
            how = "at the shape's bound centre"
        else:
            trans = geometry.local.trans.copy()
            how = "at the shape's position under its switch"
    else:
        trans = np.zeros(3)
        how = "on the node"
    trans = trans + pl.offset
    if pl.offset.any():
        how += " + offset"
    local = Transform(pl.node_rotation(), trans, 1.0)
    return (_world(attach) * local if attach is not root else local), how
