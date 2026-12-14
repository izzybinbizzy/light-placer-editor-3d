"""
OpenGL 3.3 core renderer (moderngl) for a Skyrim model and its Light Placer lights.

- static vertex buffers, one draw per shape; textures uploaded once per path;
- forward shading in linear light: every placed light with its real falloff
  (vanilla 1 - (d/r)^2, or Community Shaders' inverse square with size bias and
  fade zone), Blinn-Phong specular from the normal map's alpha, glow maps and
  emissive color, Skyrim alpha test / blending, effect shaders;
- omni shadow maps for lights with the Shadow flag, kept in one depth atlas and
  re-rendered only when the scene or a light changes;
- markers, radius rings, node points, grid and axes; ACES tonemapping.
Nothing is drawn while nothing changes: the window waits for events.
"""
from __future__ import annotations

import copy
import math
import os
import struct

import moderngl
import numpy as np

from .nif import (SF1_FALLOFF, SF1_GREYSCALE_COLOR, SF1_OWN_EMIT, SF1_VERTEX_ALPHA,
                  SF2_DOUBLE_SIDED, SF2_VERTEX_COLORS, SF2_ZBUFFER_WRITE)
from .placer import is_under_inactive_switch

MAX_LIGHTS = 64
MAX_SHADOW = 8
MAX_MARKERS = MAX_LIGHTS * 4 + 1024   # the lights' markers and the room's lit objects
SHADOW_FACE = 512
SF1_SPECULAR = 1 << 0
SF1_REFRACTION = 1 << 15
SF1_FIRE_REFRACTION = 1 << 16

FRONT_FACE = "ccw"

BLEND_MAP = {0: moderngl.ONE, 1: moderngl.ZERO, 2: moderngl.SRC_COLOR, 3: moderngl.ONE_MINUS_SRC_COLOR,
             4: moderngl.DST_COLOR, 5: moderngl.ONE_MINUS_DST_COLOR, 6: moderngl.SRC_ALPHA,
             7: moderngl.ONE_MINUS_SRC_ALPHA, 8: moderngl.DST_ALPHA, 9: moderngl.ONE_MINUS_DST_ALPHA,
             10: moderngl.SRC_ALPHA}

MESH_VS = """
#version 330
uniform mat4 u_viewproj;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_tan; in vec3 in_bit; in vec2 in_uv; in vec4 in_col;
out vec3 v_wpos; out vec3 v_nrm; out vec3 v_tan; out vec3 v_bit; out vec2 v_uv; out vec4 v_col;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_wpos = w.xyz;
    v_nrm = u_normal_mat * in_nrm;
    v_tan = u_normal_mat * in_tan;
    v_bit = u_normal_mat * in_bit;
    v_uv = in_uv;
    v_col = in_col;
    gl_Position = u_viewproj * w;
}
"""

MESH_FS = """
#version 330
struct Light { vec4 pos_radius; vec4 color_fade; vec4 params; vec4 extra; };
layout(std140) uniform Lights { Light lights[%(MAX)d]; ivec4 light_count; };
uniform sampler2D u_diffuse; uniform sampler2D u_normal; uniform sampler2D u_glow;
uniform sampler2D u_shadow;
uniform mat4 u_face_vp[6];
uniform vec2 u_shadow_atlas;      // tiles across (6), rows
uniform int u_use_shadows;
uniform int u_has_normal; uniform int u_has_glow;
uniform int u_effect;             // 1 = BSEffectShader
uniform int u_vcol; uniform int u_valpha;
uniform int u_alpha_test; uniform int u_alpha_func; uniform float u_alpha_ref;
uniform float u_mat_alpha;
uniform vec3 u_emissive; uniform int u_own_emit;
uniform vec3 u_spec_color; uniform float u_gloss; uniform int u_specular;
uniform vec4 u_falloff; uniform int u_use_falloff;
uniform int u_greyscale; uniform sampler2D u_palette; uniform int u_has_palette;
uniform vec2 u_uv_offset; uniform vec2 u_uv_scale;
uniform vec3 u_ambient; uniform vec3 u_eye; uniform float u_exposure;
uniform int u_mode;               // 0 lit, 1 unlit textured, 2 normals, 3 grey clay, 4 reach map
uniform int u_reach_light;
uniform int u_textures;           // textures on/off
uniform int u_headlight;
uniform int u_sun_on; uniform vec3 u_sun_dir; uniform vec3 u_sun_col;
uniform sampler2D u_sun_shadow; uniform mat4 u_sun_vp; uniform float u_sun_texel; uniform int u_sun_has_shadow;
// an interior's own lighting (celllight.py): directional ambient (world axes: +X, -X, +Y, -Y, +Z, -Z normals),
// its directional light, its fog (near, far, power, max; distances in world units) and its imagespace
uniform int u_cell_on; uniform vec3 u_cube[6]; uniform mat3 u_to_world;
uniform vec3 u_cdir; uniform vec3 u_cdir_col;
uniform int u_fog_on; uniform vec4 u_fog; uniform vec3 u_fog_near_col; uniform vec3 u_fog_far_col; uniform float u_world_scale;
uniform vec3 u_fog_eye;           // where the fog is measured from: the point the camera orbits (where a player would stand)
uniform int u_is_on; uniform vec3 u_cine; uniform vec4 u_tint;
in vec3 v_wpos; in vec3 v_nrm; in vec3 v_tan; in vec3 v_bit; in vec2 v_uv; in vec4 v_col;
out vec4 f_color;

vec3 cube_ambient(vec3 n) {
    vec3 w = normalize(u_to_world * n);
    vec3 s = w * w;
    return s.x * (w.x > 0.0 ? u_cube[0] : u_cube[1]) + s.y * (w.y > 0.0 ? u_cube[2] : u_cube[3])
         + s.z * (w.z > 0.0 ? u_cube[4] : u_cube[5]);
}
// fog, then the imagespace's cinematic and tint, on the finished (display) color
vec3 cell_post(vec3 c) {
    if (u_cell_on == 0) return c;
    if (u_fog_on == 1) {
        float dist = length(u_fog_eye - v_wpos) * u_world_scale;
        float t = clamp((dist - u_fog.x) / max(u_fog.y - u_fog.x, 1.0), 0.0, 1.0);
        float f = min(pow(t, max(u_fog.z, 0.01)), u_fog.w);
        c = mix(c, mix(u_fog_near_col, u_fog_far_col, t), f);
    }
    if (u_is_on == 1) {
        float lum = dot(c, vec3(0.2125, 0.7154, 0.0721));
        c = mix(vec3(lum), c, u_cine.x);
        c = mix(c, u_tint.rgb * lum, u_tint.a);
        c *= u_cine.y;
        c = mix(vec3(0.5), c, u_cine.z);
    }
    return clamp(c, 0.0, 1.0);
}

vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
bool alpha_pass(float a) {
    float r = u_alpha_ref;
    if (u_alpha_func == 0) return true;
    if (u_alpha_func == 1) return a < r;
    if (u_alpha_func == 2) return abs(a - r) < 0.002;
    if (u_alpha_func == 3) return a <= r;
    if (u_alpha_func == 4) return a > r;
    if (u_alpha_func == 5) return abs(a - r) >= 0.002;
    if (u_alpha_func == 6) return a >= r;
    return false;
}
float shadow_at(int slot, vec3 lpos, float radius, vec3 gn) {
    vec3 v = v_wpos + gn * 0.6 - lpos;
    vec3 av = abs(v);
    int face;
    if (av.x >= av.y && av.x >= av.z) face = v.x > 0.0 ? 0 : 1;
    else if (av.y >= av.z) face = v.y > 0.0 ? 2 : 3;
    else face = v.z > 0.0 ? 4 : 5;
    vec4 c = u_face_vp[face] * vec4(v, 1.0);
    vec2 uv = c.xy / c.w * 0.5 + 0.5;
    float tile = 1.0 / %(FACE)d.0;
    uv = clamp(uv, vec2(1.5 * tile), vec2(1.0 - 1.5 * tile));
    float depth = length(v) / radius;
    float bias = 0.004 + 0.002 * (1.0 - abs(dot(gn, normalize(-v))));
    float lit = 0.0;
    for (int dx = -1; dx <= 1; dx++)
    for (int dy = -1; dy <= 1; dy++) {
        vec2 t = uv + vec2(dx, dy) * tile;
        vec2 auv = vec2((float(face) + t.x) / u_shadow_atlas.x, (float(slot) + t.y) / u_shadow_atlas.y);
        float d = texture(u_shadow, auv).r;
        lit += (depth - bias <= d) ? 1.0 : 0.0;
    }
    return lit / 9.0;
}
float sun_shadow(vec3 gn) {
    if (u_sun_has_shadow == 0) return 1.0;
    vec4 c = u_sun_vp * vec4(v_wpos + gn * 1.5, 1.0);
    vec3 p = c.xyz / c.w * 0.5 + 0.5;
    if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0 || p.z >= 1.0) return 1.0;
    float bias = 0.0015;
    float lit = 0.0;
    for (int dx = -1; dx <= 1; dx++)
    for (int dy = -1; dy <= 1; dy++)
        lit += (p.z - bias <= texture(u_sun_shadow, p.xy + vec2(dx, dy) * u_sun_texel).r) ? 1.0 : 0.0;
    return lit / 9.0;
}
void main() {
    vec2 uv = v_uv * u_uv_scale + u_uv_offset;
    vec4 base = u_textures == 1 ? texture(u_diffuse, uv) : vec4(0.72, 0.72, 0.72, 1.0);
    if (u_textures == 0 && u_effect == 1) base = vec4(1.0);
    vec4 vc = v_col;
    float alpha = base.a * u_mat_alpha;
    if (u_valpha == 1) alpha *= vc.a;
    if (u_alpha_test == 1 && !alpha_pass(alpha)) discard;
    vec3 gn = normalize(v_nrm);
    if (!gl_FrontFacing) gn = -gn;
    vec3 n = gn;
    if (u_mode == 2) { f_color = vec4(n * 0.5 + 0.5, 1.0); return; }
    if (u_mode == 4) {
        // reach map of one light: its falloff on every surface (red = full, blue = edge,
        // dark = out of reach), dimmed where the surface faces away; glows and beams
        // (effect shaders) are not surfaces a light falls on, so they are left out
        if (u_effect == 1) discard;
        if (u_reach_light < 0 || u_reach_light >= light_count.x) { f_color = vec4(0.15, 0.15, 0.17, 1.0); return; }
        Light R = lights[u_reach_light];
        vec3 lv0 = R.pos_radius.xyz - v_wpos;
        float d0 = length(lv0);
        float r0 = R.pos_radius.w;
        float a0;
        if (R.params.x > 0.5) {
            float t0 = clamp((r0 - d0) * R.params.z, 0.0, 1.0);
            float near_v = %(SCALED)f / (R.params.y + 1.0);
            a0 = (%(SCALED)f / (d0 * d0 + R.params.y)) * (t0 * t0 * (3.0 - 2.0 * t0)) / near_v;
            a0 = clamp(sqrt(a0), 0.0, 1.0);
        } else {
            float f0 = clamp(d0 / max(r0, 1e-4), 0.0, 1.0);
            a0 = 1.0 - f0 * f0;
        }
        if (a0 <= 0.0) { f_color = vec4(0.1, 0.1, 0.11, 1.0); return; }
        vec3 heat = a0 < 0.5 ? mix(vec3(0.1, 0.2, 1.0), vec3(0.1, 1.0, 0.3), a0 * 2.0)
                             : mix(vec3(0.1, 1.0, 0.3), vec3(1.0, 0.15, 0.05), a0 * 2.0 - 1.0);
        float facing = dot(n, lv0 / max(d0, 1e-4)) > 0.0 ? 1.0 : 0.35;
        f_color = vec4(heat * facing, 1.0);
        return;
    }

    if (u_effect == 1) {
        vec3 col = base.rgb;
        if (u_greyscale == 1 && u_has_palette == 1) col = texture(u_palette, vec2(base.r, 0.5)).rgb;
        col *= u_emissive;
        if (u_vcol == 1) { col *= vc.rgb; }
        float a = alpha;
        if (u_use_falloff == 1) {
            float ndv = abs(dot(n, normalize(u_eye - v_wpos)));
            float t = clamp((ndv - u_falloff.x) / max(u_falloff.y - u_falloff.x, 1e-4), 0.0, 1.0);
            a *= mix(u_falloff.z, u_falloff.w, t);
        }
        vec3 lin = pow(max(col, 0.0), vec3(2.2)) * u_exposure;
        f_color = vec4(cell_post(pow(aces(lin), vec3(1.0 / 2.2))), clamp(a, 0.0, 1.0));
        return;
    }

    vec4 nm = texture(u_normal, uv);
    if (u_has_normal == 1 && u_textures == 1) {
        vec3 tn = nm.xyz * 2.0 - 1.0;
        vec3 T = v_tan - gn * dot(gn, v_tan);
        vec3 B = v_bit - gn * dot(gn, v_bit);
        if (dot(T, T) > 1e-10 && dot(B, B) > 1e-10) {
            T = normalize(T);
            B = normalize(B);
            n = normalize(T * tn.x + B * tn.y + gn * tn.z);
        }
    }
    float spec_mask = (u_has_normal == 1 && u_textures == 1) ? nm.a : 1.0;
    vec3 albedo = pow(base.rgb, vec3(2.2));
    if (u_vcol == 1) albedo *= pow(vc.rgb, vec3(2.2));
    if (u_mode == 3) albedo = vec3(0.6);
    if (u_mode == 1) {
        f_color = vec4(pow(albedo, vec3(1.0 / 2.2)), alpha);
        return;
    }
    vec3 V = normalize(u_eye - v_wpos);
    vec3 acc = (u_cell_on == 1 ? cube_ambient(n) : u_ambient) * albedo;
    if (u_cell_on == 1) acc += albedo * u_cdir_col * max(dot(n, u_cdir), 0.0);
    if (u_headlight == 1) acc += albedo * 0.55 * max(dot(n, V), 0.0);
    int count = light_count.x;
    for (int i = 0; i < count; i++) {
        Light L = lights[i];
        float on = L.extra.x;
        if (on <= 0.0) continue;
        vec3 lv = L.pos_radius.xyz - v_wpos;
        float d = length(lv);
        float r = L.pos_radius.w;
        float att;
        if (L.params.x > 0.5) {
            float t = clamp((r - d) * L.params.z, 0.0, 1.0);
            att = %(SCALED)f / (d * d + L.params.y) * (t * t * (3.0 - 2.0 * t));
        } else {
            float f = clamp(d / max(r, 1e-4), 0.0, 1.0);
            att = 1.0 - f * f;
        }
        if (att < 1e-5) continue;
        vec3 l = lv / max(d, 1e-4);
        float ndl = dot(n, l);
        if (ndl <= 0.0) continue;
        float sh = 1.0;
        int slot = int(L.params.w);
        if (u_use_shadows == 1 && slot >= 0) sh = shadow_at(slot, L.pos_radius.xyz, r, gn);
        vec3 lc = L.color_fade.rgb * L.color_fade.a * att * sh * on;
        acc += albedo * lc * ndl;
        if (u_specular == 1) {
            vec3 h = normalize(l + V);
            float s = pow(max(dot(n, h), 0.0), max(u_gloss, 1.0));
            acc += lc * u_spec_color * s * spec_mask * ndl;
        }
    }
    if (u_sun_on == 1) {
        float sndl = dot(n, u_sun_dir);
        if (sndl > 0.0) {
            vec3 sc = u_sun_col * sun_shadow(gn);
            acc += albedo * sc * sndl;
            if (u_specular == 1) {
                vec3 h = normalize(u_sun_dir + V);
                acc += sc * u_spec_color * pow(max(dot(n, h), 0.0), max(u_gloss, 1.0)) * spec_mask * sndl;
            }
        }
    }
    vec3 emit = vec3(0.0);
    if (u_has_glow == 1 && u_textures == 1) emit = pow(texture(u_glow, uv).rgb, vec3(2.2)) * u_emissive;
    else if (u_own_emit == 1) emit = pow(max(u_emissive, 0.0), vec3(2.2));
    vec3 lin = (acc + emit) * u_exposure;
    f_color = vec4(cell_post(pow(aces(lin), vec3(1.0 / 2.2))), alpha);
}
"""

SHADOW_VS = """
#version 330
uniform mat4 u_model; uniform mat4 u_face_vp; uniform vec3 u_lpos;
in vec3 in_pos;
out vec3 v_rel;
void main() {
    vec3 w = (u_model * vec4(in_pos, 1.0)).xyz;
    v_rel = w - u_lpos;
    gl_Position = u_face_vp * vec4(v_rel, 1.0);
}
"""
SHADOW_FS = """
#version 330
uniform float u_far;
in vec3 v_rel;
void main() { gl_FragDepth = clamp(length(v_rel) / u_far, 0.0, 1.0); }
"""

PICK_VS = """
#version 330
uniform mat4 u_vp; uniform mat4 u_model;
in vec3 in_pos;
void main() { gl_Position = u_vp * u_model * vec4(in_pos, 1.0); }
"""

PICK_FS = """
#version 330
void main() {}
"""

FLAT_VS = """
#version 330
uniform mat4 u_viewproj;
uniform float u_point;
uniform vec2 u_viewport;
in vec3 in_pos; in vec4 in_col;
out vec4 v_col;
flat out vec2 v_center;
void main() {
    v_col = in_col;
    gl_Position = u_viewproj * vec4(in_pos, 1.0);
    gl_PointSize = u_point;
    v_center = (gl_Position.xy / max(gl_Position.w, 1e-6) * 0.5 + 0.5) * u_viewport;
}
"""
# round points from the fragment's distance to the point's centre: gl_PointCoord reads 0 on drivers
# that give this context no point sprites (measured: every round fragment was discarded)
FLAT_FS = """
#version 330
in vec4 v_col; flat in vec2 v_center; out vec4 f_color;
uniform int u_round; uniform float u_point;
void main() {
    if (u_round == 1 && distance(gl_FragCoord.xy, v_center) > u_point * 0.5) discard;
    f_color = v_col;
}
"""

MARKER_VS = """
#version 330
uniform mat4 u_viewproj;
in vec3 in_pos;
in vec3 i_center; in float i_scale; in vec4 i_col;
out vec4 v_col; out vec3 v_n;
void main() {
    v_col = i_col; v_n = in_pos;
    gl_Position = u_viewproj * vec4(i_center + in_pos * i_scale, 1.0);
}
"""
MARKER_FS = """
#version 330
in vec4 v_col; in vec3 v_n; out vec4 f_color;
void main() {
    float rim = 0.55 + 0.45 * normalize(v_n).z;
    f_color = vec4(v_col.rgb * (0.75 + 0.25 * rim), v_col.a);
}
"""

HUD_VS = """
#version 330
in vec2 in_pos; in vec2 in_uv; out vec2 v_uv;
void main() { v_uv = in_uv; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""
HUD_FS = """
#version 330
uniform sampler2D u_tex; in vec2 v_uv; out vec4 f_color;
void main() { f_color = texture(u_tex, v_uv); }
"""


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up):
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f) or 1.0
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, [0, 1, 0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def gl_mat(m):
    """numpy row-major 4x4 -> column-major bytes for GLSL."""
    return np.ascontiguousarray(np.asarray(m, dtype=np.float32).T).tobytes()


# cube faces: +X -X +Y -Y +Z -Z (seen from the light at the origin)
_FACE_DIRS = [((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)),
              ((0, -1, 0), (0, 0, 1)), ((0, 0, 1), (0, 1, 0)), ((0, 0, -1), (0, 1, 0))]


def face_matrices():
    proj = perspective(90.0, 1.0, 0.5, 200000.0)
    return [proj @ look_at((0, 0, 0), d, up) for d, up in _FACE_DIRS]


def compute_tangents(pos, nrm, uv, idx):
    """Per-vertex dP/du and dP/dv (Skyrim UVs, v down: matches its DirectX normal maps)."""
    n = len(pos)
    tan = np.zeros((n, 3), np.float64)
    bit = np.zeros((n, 3), np.float64)
    if uv is None or len(idx) < 3:
        t = np.cross(nrm, [0, 0, 1])
        bad = np.linalg.norm(t, axis=1) < 1e-3
        t[bad] = np.cross(nrm[bad], [0, 1, 0])
        return t, np.cross(nrm, t)
    tri = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    w0, w1, w2 = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = w1 - w0, w2 - w0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    r = 1.0 / det
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r[:, None]
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r[:, None]
    corners = tri.reshape(-1)
    tan += scatter_add(n, corners, np.repeat(sdir, 3, axis=0))
    bit += scatter_add(n, corners, np.repeat(tdir, 3, axis=0))
    return tan, bit


def scatter_add(n, index, values):
    """out[index[i]] += values[i] for (k, c) values - np.bincount per column, many times faster than np.add.at."""
    values = np.asarray(values, np.float64)
    out = np.empty((n, values.shape[1]), np.float64)
    for c in range(values.shape[1]):
        out[:, c] = np.bincount(index, weights=values[:, c], minlength=n)[:n]
    return out


def vertex_data(g):
    """A shape's interleaved vertex buffer (pos, normal, tangent, bitangent, uv, colour as float32) with its
    indices and model matrix, built once per shape and kept on it - the worker builds it when the NIF is read,
    so the window thread only uploads. None when the shape has nothing to draw."""
    cached = getattr(g, "_vertex_cache", None)
    if cached is not None:
        return cached or None
    result = False
    if g.positions is not None and g.indices is not None and len(g.indices) >= 3:
        if g.skinned_world is not None:
            pos = g.skinned_world.astype(np.float64)
            nrm = g.skinned_normals
            model = np.eye(4)
        else:
            pos = g.positions.astype(np.float64)
            nrm = g.normals
            model = g.world().matrix4()
        n = len(pos)
        idx = g.indices.astype(np.uint32)
        idx = idx[: (len(idx) // 3) * 3]
        if idx.size and int(idx.max()) < n:
            if nrm is None:
                nrm = _flat_normals(pos, idx)
            nrm = nrm.astype(np.float64)
            uv = g.uvs.astype(np.float64) if g.uvs is not None else None
            tan, bit = compute_tangents(pos, nrm, uv, idx)
            col = g.colors if g.colors is not None else np.ones((n, 4), np.float32)
            uvv = uv if uv is not None else np.zeros((n, 2))
            data = np.hstack([pos, nrm, tan, bit, uvv, col]).astype("f4")
            lo, hi = pos.min(0), pos.max(0)
            result = (data, idx, model, lo, hi)
        elif idx.size:
            g.warnings.append("triangle indices outside the vertex list - shape skipped")
    g._vertex_cache = result
    return result or None


def prepare_vertex_data(nif_file):
    """Build every shape's vertex buffer ahead of the upload (worker thread)."""
    if nif_file is None:
        return
    for g in nif_file.geometries():
        try:
            vertex_data(g)
        except Exception:                   # the upload reports a broken shape the same way as before
            g._vertex_cache = None


class Mesh:
    __slots__ = ("vao", "shadow_vao", "vbo", "ibo", "model", "normal_mat", "shape", "count",
                 "blend", "center", "textures", "double_sided", "alpha", "name", "lo", "hi",
                 "emissive_override", "pbr", "local_corners", "context", "shared", "ref_info",
                 "ukey", "uvals", "tex_ver", "texs", "mat_id", "mvals")

    def __init__(self):
        self.ukey = None         # the per-draw uniform values, built on the first draw
        self.uvals = None
        self.tex_ver = -1        # the renderer's texture set these were resolved against
        self.texs = None         # (diffuse, normal, glow, palette) textures bound for it
        self.mat_id = -1         # its material: textures + every uniform but the matrices
        self.mvals = None        # (u_model, u_normal_mat) values


class Renderer:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self._ucache: dict = {}
        self._ulast: dict = {}           # id(uniform) -> the value last written to it
        self.tex_ver = 0                 # bumped whenever a texture arrives or leaves
        self._materials: dict = {}       # material tuple -> its number
        sub = {"MAX": MAX_LIGHTS, "FACE": SHADOW_FACE, "SCALED": 0.8 * 70.0 * 70.0}
        self.mesh_prog = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS % sub)
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.flat_prog = ctx.program(vertex_shader=FLAT_VS, fragment_shader=FLAT_FS)
        self.marker_prog = ctx.program(vertex_shader=MARKER_VS, fragment_shader=MARKER_FS)
        self.hud_prog = ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)
        self.pick_prog = ctx.program(vertex_shader=PICK_VS, fragment_shader=PICK_FS)
        self._pick_vaos: dict = {}           # id(vbo) -> its depth-only vertex array
        self._pick_tex = None
        self._pick_fbo = None
        self.ubo = ctx.buffer(reserve=MAX_LIGHTS * 64 + 16)
        self.ubo.write(b"\x00" * (MAX_LIGHTS * 64 + 16))
        if "Lights" in self.mesh_prog:
            self.mesh_prog["Lights"].binding = 0
        self.face_vp = face_matrices()
        self._set(self.mesh_prog, "u_face_vp", b"".join(gl_mat(m) for m in self.face_vp))
        self.white = ctx.texture((1, 1), 4, bytes([255, 255, 255, 255]))
        self.flat_normal = ctx.texture((1, 1), 4, bytes([128, 128, 255, 255]))
        self.black = ctx.texture((1, 1), 4, bytes([0, 0, 0, 255]))
        self.meshes: list[Mesh] = []
        self.textures: dict[str, moderngl.Texture] = {}
        self.lights = []
        self.shadow_tex = None
        self.shadow_fbo = None
        self.shadow_rows = 0
        self.shadow_dirty = True
        self.shadow_slots: list = []
        ico_v, ico_i = _icosphere(1)
        self.ico_vbo = ctx.buffer(ico_v.astype("f4").tobytes())
        self.ico_ibo = ctx.buffer(ico_i.astype("u4").tobytes())
        self.marker_inst = ctx.buffer(reserve=MAX_MARKERS * 8 * 4)
        self.marker_vao = ctx.vertex_array(self.marker_prog, [
            (self.ico_vbo, "3f", "in_pos"),
            (self.marker_inst, "3f 1f 4f/i", "i_center", "i_scale", "i_col")],
            index_buffer=self.ico_ibo, index_element_size=4)
        self.ico_count = len(ico_i)
        self.marker_count = 0
        self._lines = {}
        quad = np.array([[-1, -1, 0, 1], [1, -1, 1, 1], [-1, 1, 0, 0], [1, 1, 1, 0]], "f4")
        self.hud_vbo = ctx.buffer(quad.tobytes())
        self.hud_vao = ctx.vertex_array(self.hud_prog, [(self.hud_vbo, "2f 2f", "in_pos", "in_uv")])
        self.hud_tex = None

    def _uniform(self, prog, name):
        """The program's uniform, looked up once (`name in prog` walks every uniform of it)."""
        key = (id(prog), name)
        try:
            return self._ucache[key]
        except KeyError:
            u = self._ucache[key] = prog[name] if name in prog else None
            return u

    def _set(self, prog, name, value):
        u = self._uniform(prog, name)
        if u is None:
            return
        if self._ulast.get(id(u)) == value:
            return                       # it already holds this value
        self._ulast[id(u)] = value
        if isinstance(value, (bytes, bytearray)):
            u.write(value)
        else:
            u.value = value

    # -- scene -------------------------------------------------------------------

    def clear_scene(self):
        for vao in self._pick_vaos.values():
            vao.release()
        self._pick_vaos = {}
        for m in self.meshes:
            if getattr(m, "shared", False):
                continue            # an instance: its buffers belong to the first copy
            m.vao.release()
            m.shadow_vao.release()
            m.vbo.release()
            m.ibo.release()
        self.meshes = []
        self.shadow_dirty = True
        self.sun_dirty = True
        self._shadow_key = None

    def build_scene(self, nif_file, texture_request, texture_plan=None):
        """Upload every visible shape. texture_plan(shape) -> {"diffuse", "normal", "glow",
        "palette", "emissive", "pbr"}; texture_request(path) starts a texture load."""
        self.clear_scene()
        self.meshes.extend(self._upload(nif_file, texture_request, texture_plan))
        self.shadow_dirty = True

    def add_instances(self, nif_file, matrices, texture_request, texture_plan=None, infos=None):
        """The surroundings: one upload of a model, drawn at every placement matrix (4x4).
        Marked `context`, so framing the object and its lights leaves them out."""
        base = self._upload(nif_file, texture_request, texture_plan)
        local = [b.model.copy() for b in base]
        for k, mat in enumerate(matrices):
            for j, b in enumerate(base):
                m = b if k == 0 else copy.copy(b)
                m.shared = k > 0
                m.ukey = None
                m.uvals = None
                m.tex_ver = -1
                m.mvals = None
                m.context = True
                m.ref_info = infos[k] if infos is not None and k < len(infos) else None
                m.model = mat @ local[j]
                lin = m.model[:3, :3]
                try:
                    m.normal_mat = np.linalg.inv(lin).T
                except np.linalg.LinAlgError:
                    m.normal_mat = lin
                c = (np.c_[b.local_corners, np.ones(8)] @ m.model.T)[:, :3]
                m.lo, m.hi = c.min(0), c.max(0)
                m.center = (m.lo + m.hi) * 0.5
                self.meshes.append(m)
        self.shadow_dirty = True
        self.sun_dirty = True

    def add_ground(self, pos, nrm, uv, idx, matrix, tex_key, rgba):
        """One cell of the game's terrain around the object, painted with its own land textures
        (`rgba`, uploaded as `tex_key`); context, casts and takes shadows."""
        n = len(pos)
        tan, bit = compute_tangents(pos, nrm, None, idx)
        col = np.ones((n, 4), np.float32)
        data = np.hstack([pos, nrm, tan, bit, uv, col]).astype("f4")
        m = Mesh()
        m.name = "ground"
        m.vbo = self.ctx.buffer(data.tobytes())
        m.ibo = self.ctx.buffer(np.ascontiguousarray(idx, np.uint32).tobytes())
        m.vao = self._vao(self.mesh_prog, m.vbo, m.ibo)
        m.shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(m.vbo, "3f 60x", "in_pos")],
                                             index_buffer=m.ibo, index_element_size=4)
        m.count = len(idx)
        m.model = matrix
        try:
            m.normal_mat = np.linalg.inv(matrix[:3, :3]).T
        except np.linalg.LinAlgError:
            m.normal_mat = matrix[:3, :3]
        m.shape = _GroundShape()
        m.alpha = None
        m.blend = False
        lo, hi = pos.min(0), pos.max(0)
        m.local_corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        c = (np.c_[m.local_corners, np.ones(8)] @ matrix.T)[:, :3]
        m.lo, m.hi = c.min(0), c.max(0)
        m.center = (m.lo + m.hi) * 0.5
        m.double_sided = True
        self.upload_texture(tex_key.lower(), rgba)
        m.textures = {"diffuse": tex_key}
        m.emissive_override = None
        m.pbr = False
        m.context = True
        m.shared = False
        m.ref_info = None
        self.meshes.append(m)
        self.shadow_dirty = True

    def _upload(self, nif_file, texture_request, texture_plan):
        out = []
        if nif_file is None or nif_file.root is None:
            return out
        root = nif_file.root
        for g in nif_file.geometries():
            if g.positions is None or g.indices is None or len(g.indices) < 3:
                continue
            if _hidden(g) or is_under_inactive_switch(g, root):
                continue
            if g.name.lower().startswith("editormarker"):
                continue
            sh = g.shader
            if sh is not None and sh.kind == "lighting" and sh.flags1 & (SF1_REFRACTION | SF1_FIRE_REFRACTION):
                continue           # heat-haze refraction planes: a distortion, not a surface
            vd = vertex_data(g)
            if vd is None:
                continue
            data, idx, model, lo, hi = vd
            m = Mesh()
            m.name = g.name
            m.vbo = self.ctx.buffer(data.tobytes())
            m.ibo = self.ctx.buffer(idx.tobytes())
            m.vao = self._vao(self.mesh_prog, m.vbo, m.ibo)
            m.shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(m.vbo, "3f 60x", "in_pos")],
                                                 index_buffer=m.ibo, index_element_size=4)
            m.count = len(idx)
            m.model = model
            lin = model[:3, :3]
            try:
                m.normal_mat = np.linalg.inv(lin).T
            except np.linalg.LinAlgError:
                m.normal_mat = lin
            m.shape = g
            m.alpha = g.alpha
            m.blend = bool(g.alpha is not None and g.alpha.blend)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            m.local_corners = corners
            m.context = False
            m.shared = False
            m.ref_info = None
            wc = (np.c_[corners, np.ones(8)] @ model.T)[:, :3]
            m.lo, m.hi = wc.min(0), wc.max(0)
            m.center = (m.lo + m.hi) * 0.5
            m.double_sided = bool(sh is not None and (sh.flags2 & SF2_DOUBLE_SIDED or sh.kind == "effect"))
            plan = texture_plan(g) if texture_plan else {}
            m.textures = {k: v for k, v in plan.items() if k in ("diffuse", "normal", "glow", "palette") and v}
            m.emissive_override = plan.get("emissive")
            m.pbr = bool(plan.get("pbr"))
            for p in m.textures.values():
                texture_request(p)
            out.append(m)
        return out

    def _vao(self, prog, vbo, ibo):
        names = ["in_pos", "in_nrm", "in_tan", "in_bit", "in_uv", "in_col"]
        sizes = [3, 3, 3, 3, 2, 4]
        fmt, used = [], []
        for nme, sz in zip(names, sizes):
            if nme in prog:
                fmt.append("%df" % sz)
                used.append(nme)
            else:
                fmt.append("%dx" % (sz * 4))
        return self.ctx.vertex_array(prog, [(vbo, " ".join(fmt), *used)], index_buffer=ibo,
                                     index_element_size=4)

    def upload_texture(self, path_key: str, rgba: np.ndarray):
        h, w = rgba.shape[:2]
        tex = self.ctx.texture((w, h), 4, np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        try:
            tex.anisotropy = 8.0
        except Exception:
            pass
        old = self.textures.get(path_key)
        if old is not None:
            old.release()
        self.textures[path_key] = tex
        self.tex_ver += 1

    def upload_compressed(self, path_key: str, fmt: int, grey: bool, levels) -> bool:
        """A DDS's own block-compressed mips straight onto the GPU (see dds.compressed_levels). False when the
        driver will not take them - the caller decodes instead."""
        gl = _gl()
        if gl is None:
            return False
        (w, h), _first = levels[0]
        tex = self.ctx.texture((w, h), 4)
        tex.use(7)                                         # unit 7: used by nothing else
        try:
            gl.glGetError()
            for k, ((lw, lh), blob) in enumerate(levels):
                gl.glCompressedTexImage2D(0x0DE1, k, fmt, lw, lh, 0, len(blob), blob)
            gl.glTexParameteri(0x0DE1, 0x813C, 0)              # GL_TEXTURE_BASE_LEVEL
            gl.glTexParameteri(0x0DE1, 0x813D, len(levels) - 1)  # GL_TEXTURE_MAX_LEVEL
            if grey:                                           # one red channel read as grey, opaque
                gl.glTexParameteri(0x0DE1, 0x8E43, 0x1903)
                gl.glTexParameteri(0x0DE1, 0x8E44, 0x1903)
                gl.glTexParameteri(0x0DE1, 0x8E45, 1)
            if gl.glGetError() != 0:
                tex.release()
                return False
        except Exception:
            tex.release()
            return False
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR) if len(levels) > 1 else \
            (moderngl.LINEAR, moderngl.LINEAR)
        try:
            tex.anisotropy = 8.0
        except Exception:
            pass
        old = self.textures.get(path_key)
        if old is not None:
            old.release()
        self.textures[path_key] = tex
        self.tex_ver += 1
        return True

    def drop_textures(self, keep=()):
        """Release every texture but those named in `keep` (lower-case paths)."""
        keep = set(keep)
        for k in list(self.textures):
            if k not in keep:
                self.textures.pop(k).release()
        self.tex_ver += 1

    def bounds(self, solid_only=False):
        """Box of the drawn shapes; solid_only keeps to lit surfaces (glows and beams
        can reach far past the object itself)."""
        ms = [m for m in self.meshes if not getattr(m, "context", False)]
        if solid_only:
            solid = [m for m in ms if m.shape.shader is not None and m.shape.shader.kind == "lighting"
                     and not m.blend]
            ms = solid or ms
        if not ms:
            return np.zeros(3), 64.0, np.full(3, -32.0), np.full(3, 32.0)
        lo = np.min([m.lo for m in ms], axis=0)
        hi = np.max([m.hi for m in ms], axis=0)
        return (lo + hi) * 0.5, max(float(np.linalg.norm(hi - lo)) * 0.5, 8.0), lo, hi

    # -- lights ------------------------------------------------------------------

    def set_lights(self, lights, enabled_mask, shadows_on=True, keep_shadows=False):
        """keep_shadows: an animation frame (flicker) - the shadow maps stay as drawn at rest."""
        lights = lights[:MAX_LIGHTS]
        shadow_lights = [i for i, L in enumerate(lights)
                         if L.shadow and enabled_mask[i] > 0 and not L.hidden_reason][:MAX_SHADOW]
        self.shadow_slots = shadow_lights if shadows_on else []
        buf = bytearray()
        for i, L in enumerate(lights):
            slot = self.shadow_slots.index(i) if i in self.shadow_slots else -1
            on = enabled_mask[i] if not L.hidden_reason else 0.0
            buf += struct.pack("<4f4f4f4f", float(L.position[0]), float(L.position[1]),
                               float(L.position[2]), float(L.radius),
                               float(L.color[0]), float(L.color[1]), float(L.color[2]), float(L.fade),
                               1.0 if L.isl else 0.0, float(L.sizebias), float(L.fadezone), float(slot),
                               float(on), 0.0, 0.0, 0.0)
        buf += b"\x00" * (MAX_LIGHTS * 64 - len(buf))
        buf += struct.pack("<4i", len(lights), 0, 0, 0)
        buf = bytes(buf)
        self.ubo.write(buf)
        self.lights = lights
        # shadow maps depend on the shadow lights and the scene only: a new selection or a
        # light switched on / off elsewhere does not redraw them
        if keep_shadows:
            return
        key = (tuple(self.shadow_slots),
               tuple((tuple(float(x) for x in lights[i].position), float(lights[i].radius))
                     for i in self.shadow_slots))
        if key != getattr(self, "_shadow_key", None):
            self._shadow_key = key
            self.shadow_dirty = True

    def render_shadows(self):
        self.shadow_dirty = False
        if not self.shadow_slots:
            return
        rows = len(self.shadow_slots)
        if self.shadow_tex is None or self.shadow_rows != rows:
            if self.shadow_tex is not None:
                self.shadow_fbo.release()
                self.shadow_tex.release()
            self.shadow_tex = self.ctx.depth_texture((SHADOW_FACE * 6, SHADOW_FACE * rows))
            self.shadow_tex.compare_func = ""
            self.shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
            self.shadow_rows = rows
        fbo = self.shadow_fbo
        fbo.use()
        fbo.viewport = (0, 0, SHADOW_FACE * 6, SHADOW_FACE * rows)
        fbo.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.wireframe = False
        p = self.shadow_prog
        casters = [m for m in self.meshes
                   if not m.blend and not (m.shape.shader is not None and m.shape.shader.kind == "effect")]
        for row, li in enumerate(self.shadow_slots):
            L = self.lights[li]
            self._set(p, "u_lpos", tuple(float(x) for x in L.position))
            self._set(p, "u_far", float(max(L.radius, 1.0)))
            # only what the light reaches can cast into its map: box vs sphere
            lp = np.asarray(L.position, float)
            r = float(max(L.radius, 1.0))
            near = [m for m in casters
                    if float(np.sum((np.clip(lp, m.lo, m.hi) - lp) ** 2)) <= r * r]
            for face in range(6):
                fbo.viewport = (face * SHADOW_FACE, row * SHADOW_FACE, SHADOW_FACE, SHADOW_FACE)
                self._set(p, "u_face_vp", gl_mat(self.face_vp[face]))
                for m in near:
                    self._set(p, "u_model", gl_mat(m.model))
                    m.shadow_vao.render(moderngl.TRIANGLES, vertices=m.count)

    # -- the sun ------------------------------------------------------------------

    SUN_MAP = 2048

    def set_sun(self, direction, color):
        """direction: toward the sun (unit, model space); None turns it off."""
        self.sun = None if direction is None else (np.asarray(direction, float), tuple(color))
        self.sun_dirty = True

    def render_sun_shadow(self):
        """One orthographic depth map along the sun over every drawn shape (the room included)."""
        self.sun_dirty = False
        self.sun_vp = None
        if getattr(self, "sun", None) is None:
            return
        casters = [m for m in self.meshes
                   if not m.blend and not (m.shape.shader is not None and m.shape.shader.kind == "effect")]
        if not casters:
            return
        lo = np.min([m.lo for m in casters], axis=0)
        hi = np.max([m.hi for m in casters], axis=0)
        center = (lo + hi) * 0.5
        r = float(np.linalg.norm(hi - lo)) * 0.5 + 1.0
        d = self.sun[0]
        up = (0, 0, 1) if abs(d[2]) < 0.95 else (0, 1, 0)
        view = look_at(center + d * r * 2.0, center, up)
        proj = np.array([[1 / r, 0, 0, 0], [0, 1 / r, 0, 0], [0, 0, -1 / (2 * r), -1.0], [0, 0, 0, 1]], float)
        # z maps the slab [r, 3r] in front of the eye to [-1, 1]
        proj[2] = [0, 0, -1.0 / r, -2.0]
        vp = proj @ view
        if getattr(self, "_sun_tex", None) is None:
            self._sun_tex = self.ctx.depth_texture((self.SUN_MAP, self.SUN_MAP))
            self._sun_tex.compare_func = ""
            self._sun_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._sun_tex.repeat_x = self._sun_tex.repeat_y = False
            self._sun_fbo = self.ctx.framebuffer(depth_attachment=self._sun_tex)
        fbo = self._sun_fbo
        fbo.use()
        fbo.viewport = (0, 0, self.SUN_MAP, self.SUN_MAP)
        fbo.clear(depth=1.0)
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        wire = ctx.wireframe
        ctx.wireframe = False
        p = self.pick_prog
        self._set(p, "u_vp", gl_mat(vp))
        for m in casters:
            vao = self._pick_vaos.get(id(m.vbo))
            if vao is None:
                vao = ctx.vertex_array(p, [(m.vbo, "3f 60x", "in_pos")], index_buffer=m.ibo, index_element_size=4)
                self._pick_vaos[id(m.vbo)] = vao
            self._set(p, "u_model", gl_mat(m.model))
            vao.render(moderngl.TRIANGLES, vertices=m.count)
        ctx.wireframe = wire
        self.sun_vp = vp

    def pick_depth(self, vp, size, px, py):
        """The world point drawn at framebuffer pixel (px, py) (top-left origin), or None over
        empty space: the solid shapes' depth rendered into 3x3 pixels around it."""
        w, h = int(size[0]), int(size[1])
        if w <= 0 or h <= 0 or not (0 <= px < w and 0 <= py < h):
            return None
        if self._pick_fbo is None:
            self._pick_tex = self.ctx.depth_texture((3, 3))
            self._pick_tex.compare_func = ""
            self._pick_fbo = self.ctx.framebuffer(depth_attachment=self._pick_tex)
        cx = 2.0 * (px + 0.5) / w - 1.0
        cy = 1.0 - 2.0 * (py + 0.5) / h
        sx, sy = w / 3.0, h / 3.0
        pick = np.array([[sx, 0, 0, -cx * sx], [0, sy, 0, -cy * sy], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        ctx = self.ctx
        fbo = self._pick_fbo
        fbo.use()
        fbo.viewport = (0, 0, 3, 3)
        fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        wire = ctx.wireframe
        ctx.wireframe = False
        p = self.pick_prog
        self._set(p, "u_vp", gl_mat(pick @ vp))
        for m in self.meshes:
            if m.blend or (m.shape.shader is not None and m.shape.shader.kind == "effect"):
                continue                  # glows and see-through parts are not a place to stand on
            vao = self._pick_vaos.get(id(m.vbo))
            if vao is None:
                vao = ctx.vertex_array(p, [(m.vbo, "3f 60x", "in_pos")], index_buffer=m.ibo,
                                       index_element_size=4)
                self._pick_vaos[id(m.vbo)] = vao
            self._set(p, "u_model", gl_mat(m.model))
            vao.render(moderngl.TRIANGLES, vertices=m.count)
        ctx.wireframe = wire
        depth = np.frombuffer(self._pick_tex.read(), np.float32)
        ctx.screen.use()                  # every draw binds its own target; leave the window's bound
        d = float(depth[4]) if len(depth) >= 5 else 1.0
        if not d < 0.999999:
            return None
        q = np.linalg.inv(vp) @ np.array([cx, cy, 2.0 * d - 1.0, 1.0])
        if abs(q[3]) < 1e-12:
            return None
        return q[:3] / q[3]

    def object_at(self, point, tolerance=2.0):
        """The placed surrounding object whose box holds `point` (the tightest one), as its ref_info."""
        if point is None:
            return None
        p = np.asarray(point, float)
        best, best_rank = None, None
        for m in self.meshes:
            info = getattr(m, "ref_info", None)
            if info is None:
                continue
            if np.any(p < m.lo - tolerance) or np.any(p > m.hi + tolerance):
                continue
            volume = float(np.prod(np.maximum(m.hi - m.lo, 1.0)))
            # an object with a Light Placer entry before one without (the table under a candle)
            rank = (0 if (len(info) > 3 and info[3]) else 1, volume)
            if best_rank is None or rank < best_rank:
                best, best_rank = info, rank
        return best

    def lit_objects(self):
        """Each surrounding object with a Light Placer entry once: (its box top, its ref_info)."""
        boxes = {}
        for m in self.meshes:
            info = getattr(m, "ref_info", None)
            if info is None or len(info) < 4 or not info[3]:
                continue
            b = boxes.get(info[0])
            if b is None:
                boxes[info[0]] = [m.lo.copy(), m.hi.copy(), info]
            else:
                b[0] = np.minimum(b[0], m.lo)
                b[1] = np.maximum(b[1], m.hi)
        return [(np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]]), info)
                for lo, hi, info in boxes.values()]

    # -- overlays ------------------------------------------------------------------

    def set_lines(self, key: str, verts):
        """GL_LINES vertices (N,7): xyz rgba. key: 'scene' (depth tested) or 'xray'."""
        old = self._lines.pop(key, None)
        if old is not None:
            old[0].release()
            old[1].release()
        if verts is not None and len(verts):
            vbo = self.ctx.buffer(np.ascontiguousarray(verts, "f4").tobytes())
            vao = self.ctx.vertex_array(self.flat_prog, [(vbo, "3f 4f", "in_pos", "in_col")])
            self._lines[key] = (vao, vbo, len(verts))

    def set_markers(self, inst):
        """(N,8): center xyz, scale, rgba."""
        self.marker_count = 0 if inst is None else min(len(inst), MAX_MARKERS)
        if self.marker_count:
            self.marker_inst.write(np.ascontiguousarray(inst[:self.marker_count], "f4").tobytes())

    def set_hud(self, rgba: np.ndarray):
        h, w = rgba.shape[:2]
        if self.hud_tex is None or self.hud_tex.size != (w, h):
            if self.hud_tex is not None:
                self.hud_tex.release()
            self.hud_tex = self.ctx.texture((w, h), 4)
            self.hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.hud_tex.write(np.ascontiguousarray(rgba, np.uint8).tobytes())

    # -- frame -------------------------------------------------------------------

    def _set_cell(self, p, cell):
        """An interior's lighting (app.py's cell_uniforms: colors scaled as the placed lights' are, the
        directional light already turned into the shown object's space), or None: the viewer's own
        ambient, no fog, no imagespace."""
        if not cell:
            self._set(p, "u_cell_on", 0)
            return
        self._set(p, "u_cell_on", 1)
        self._set(p, "u_cube", [tuple(float(x) for x in c) for c in cell["cube"]])
        self._set(p, "u_to_world", tuple(float(x) for x in np.asarray(cell["to_world"], float).T.ravel()))
        self._set(p, "u_cdir", tuple(float(x) for x in cell["dir"]))
        self._set(p, "u_cdir_col", tuple(float(x) for x in cell["dir_color"]))
        fog = cell.get("fog")
        self._set(p, "u_fog_on", 1 if fog else 0)
        if fog:
            self._set(p, "u_fog", tuple(float(x) for x in fog["params"]))
            self._set(p, "u_fog_near_col", tuple(float(x) for x in fog["near_color"]))
            self._set(p, "u_fog_far_col", tuple(float(x) for x in fog["far_color"]))
            self._set(p, "u_world_scale", float(cell.get("scale", 1.0)))
            self._set(p, "u_fog_eye", tuple(float(x) for x in fog["eye"]))
        im = cell.get("imagespace")
        self._set(p, "u_is_on", 1 if im else 0)
        if im:
            self._set(p, "u_cine", tuple(float(x) for x in im["cinematic"]))
            self._set(p, "u_tint", tuple(float(x) for x in im["tint"]))

    def render(self, fbo, size, view, proj, eye, opts):
        ctx = self.ctx
        if self.shadow_dirty:
            self.render_shadows()
        if getattr(self, "sun_dirty", False):
            self.render_sun_shadow()
        fbo.use()
        fbo.viewport = (0, 0, size[0], size[1])
        bg = opts.get("background", (0.075, 0.078, 0.09))
        fbo.clear(bg[0], bg[1], bg[2], 1.0, depth=1.0)
        vp = proj @ view
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.front_face = FRONT_FACE
        p = self.mesh_prog
        self._set(p, "u_viewproj", gl_mat(vp))
        self._set(p, "u_eye", tuple(float(x) for x in eye))
        self._set(p, "u_ambient", tuple(float(x) for x in opts.get("ambient", (0.04, 0.04, 0.05))))
        self._set(p, "u_exposure", float(opts.get("exposure", 1.0)))
        self._set(p, "u_mode", int(opts.get("mode", 0)))
        self._set(p, "u_reach_light", int(opts.get("reach_light", -1)))
        self._set(p, "u_textures", 1 if opts.get("textures", True) else 0)
        self._set(p, "u_headlight", 1 if opts.get("headlight") else 0)
        self._set_cell(p, opts.get("cell"))
        sun = getattr(self, "sun", None)
        self._set(p, "u_sun_on", 1 if sun is not None else 0)
        if sun is not None:
            self._set(p, "u_sun_dir", tuple(float(x) for x in sun[0]))
            self._set(p, "u_sun_col", tuple(float(x) for x in sun[1]))
            has = getattr(self, "sun_vp", None) is not None and opts.get("shadows", True)
            self._set(p, "u_sun_has_shadow", 1 if has else 0)
            self._set(p, "u_sun_shadow", 5)
            if has:
                self._sun_tex.use(5)
                self._set(p, "u_sun_vp", gl_mat(self.sun_vp))
                self._set(p, "u_sun_texel", 1.0 / self.SUN_MAP)
            else:
                self.black.use(5)
        use_sh = 1 if (self.shadow_slots and self.shadow_tex is not None) else 0
        self._set(p, "u_use_shadows", use_sh)
        self.ubo.bind_to_uniform_block(0)
        for k, v in {"u_diffuse": 0, "u_normal": 1, "u_glow": 2, "u_shadow": 3, "u_palette": 4}.items():
            self._set(p, k, v)
        if use_sh:
            self.shadow_tex.use(3)
            self._set(p, "u_shadow_atlas", (6.0, float(self.shadow_rows)))
        else:
            self.black.use(3)
        wire = bool(opts.get("wireframe"))
        visible = self._in_view(vp)
        opaque = [m for m in visible if not m.blend]
        for m in opaque:
            if m.tex_ver != self.tex_ver:
                self._resolve_material(m)
        opaque.sort(key=lambda m: m.mat_id)        # one material after another: fewer state changes
        self._last_mat = -2
        blended = [m for m in visible if m.blend]
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        self._cull_on = False
        self._bound = [None] * 5         # the texture on each unit this frame (unit 3: the shadow atlas)
        ctx.wireframe = wire
        for m in opaque:
            self._draw_mesh(m, opts)
        ctx.wireframe = False
        ctx.disable(moderngl.CULL_FACE)
        self._set(self.flat_prog, "u_viewproj", gl_mat(vp))
        self._set(self.flat_prog, "u_round", 0)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        clean = bool(opts.get("clean"))
        if "scene" in self._lines and not clean:
            vao, _vbo, _n = self._lines["scene"]
            vao.render(moderngl.LINES)
        if self.marker_count and opts.get("markers", True) and not clean:
            ctx.disable(moderngl.BLEND)
            self._set(self.marker_prog, "u_viewproj", gl_mat(vp))
            self.marker_vao.render(moderngl.TRIANGLES, instances=self.marker_count)
        if blended:
            ctx.enable(moderngl.BLEND)
            ctx.wireframe = wire
            blended.sort(key=lambda m: -float(np.linalg.norm(m.center - eye)))
            self._last_mat = -2
            for m in blended:
                a = m.alpha
                ctx.blend_func = (BLEND_MAP.get(a.src_blend, moderngl.SRC_ALPHA),
                                  BLEND_MAP.get(a.dst_blend, moderngl.ONE_MINUS_SRC_ALPHA))
                sh = m.shape.shader
                fbo.depth_mask = sh is None or bool(sh.flags2 & SF2_ZBUFFER_WRITE)
                self._draw_mesh(m, opts)
                fbo.depth_mask = True
            ctx.wireframe = False
        # x-ray overlays: always visible
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._set(self.flat_prog, "u_viewproj", gl_mat(vp))
        self._set(self.flat_prog, "u_viewport", (float(size[0]), float(size[1])))
        self._set(self.flat_prog, "u_round", 0)
        if "xray" in self._lines and not clean:
            self._lines["xray"][0].render(moderngl.LINES)
        if "points" in self._lines and not clean:
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
            self._set(self.flat_prog, "u_point", 7.0)
            self._set(self.flat_prog, "u_round", 1)
            self._lines["points"][0].render(moderngl.POINTS)
        # the room's other lit objects: a click on a dot switches to that object
        for key, size in (("room_rim", 13.0), ("room_dot", 8.0)):
            if key in self._lines and not clean:
                ctx.enable(moderngl.PROGRAM_POINT_SIZE)
                ctx.point_size = size            # where the driver ignores the shader's size
                self._set(self.flat_prog, "u_point", size)
                self._set(self.flat_prog, "u_round", 1)
                self._lines[key][0].render(moderngl.POINTS)
        if self.hud_tex is not None and not clean:
            self.hud_tex.use(0)
            self._set(self.hud_prog, "u_tex", 0)
            self.hud_vao.render(moderngl.TRIANGLE_STRIP)
        ctx.enable(moderngl.DEPTH_TEST)

    def _in_view(self, vp):
        """The shapes whose box is inside the view (all six planes of the view-projection)."""
        ms = self.meshes
        if len(ms) < 32:
            return ms
        if getattr(self, "_box_meshes", None) is not ms or len(self._box_lo) != len(ms):
            self._box_meshes = ms
            self._box_lo = np.array([m.lo for m in ms], float)
            self._box_hi = np.array([m.hi for m in ms], float)
        planes = np.array([vp[3] + vp[0], vp[3] - vp[0], vp[3] + vp[1], vp[3] - vp[1],
                           vp[3] + vp[2], vp[3] - vp[2]], float)
        n = planes[:, :3]
        # the box corner furthest along each plane's normal; outside if even that is behind it
        far = np.where(n[None, :, :] >= 0, self._box_hi[:, None, :], self._box_lo[:, None, :])
        d = np.einsum("bpk,pk->bp", far, n) + planes[None, :, 3]
        keep = np.all(d >= 0, axis=1)
        return [m for m, k in zip(ms, keep) if k]

    def _tex(self, path, fallback):
        if not path:
            return fallback, False
        t = self.textures.get(path.lower())
        return (t, True) if t is not None else (fallback, False)

    def _draw_mesh(self, m: Mesh, opts):
        ctx = self.ctx
        cull = not (m.double_sided or opts.get("two_sided"))
        if cull != self._cull_on:
            self._cull_on = cull
            if cull:
                ctx.enable(moderngl.CULL_FACE)
            else:
                ctx.disable(moderngl.CULL_FACE)
        if m.tex_ver != self.tex_ver:
            self._resolve_material(m)
        last = self._ulast
        if m.mat_id != self._last_mat:
            self._last_mat = m.mat_id
            bound = self._bound
            for unit, tex in zip((0, 1, 2, 4), m.texs):
                if bound[unit] is not tex:
                    bound[unit] = tex
                    tex.use(unit)
            vals = m.uvals
        else:
            vals = m.mvals                     # the same material: only its matrices
        for u, value in vals:
            if last.get(id(u)) != value:
                last[id(u)] = value
                if isinstance(value, bytes):
                    u.write(value)
                else:
                    u.value = value
        m.vao.render(moderngl.TRIANGLES, vertices=m.count)

    def _resolve_material(self, m: Mesh):
        """A shape's textures and uniforms against the textures loaded now; its material number."""
        m.tex_ver = self.tex_ver
        dt, _ = self._tex(m.textures.get("diffuse"), self.white)
        nt, has_n = self._tex(m.textures.get("normal"), self.flat_normal)
        gt, has_g = self._tex(m.textures.get("glow"), self.black)
        pt, has_p = self._tex(m.textures.get("palette"), self.white)
        m.texs = (dt, nt, gt, pt)
        key = (has_n, has_g, has_p)
        if m.ukey != key or m.uvals is None:
            m.ukey = key
            m.uvals = self._mesh_uniforms(m, has_n, has_g, has_p)
        m.mvals = m.uvals[:2]                      # u_model, u_normal_mat come first
        mat = (tuple(id(x) for x in m.texs), m.double_sided,
               tuple((id(u), v) for u, v in m.uvals[2:]))
        mid = self._materials.get(mat)
        if mid is None:
            mid = self._materials[mat] = len(self._materials)
        m.mat_id = mid

    def _mesh_uniforms(self, m: Mesh, has_n, has_g, has_p):
        """A shape's per-draw uniform values, as (uniform, value) pairs - built once, not every frame."""
        p = self.mesh_prog
        out = []

        def put(name, value):
            u = self._uniform(p, name)
            if u is not None:
                out.append((u, value))

        sh = m.shape.shader
        put("u_model", gl_mat(m.model))
        put("u_normal_mat", np.ascontiguousarray(m.normal_mat.astype("f4").T).tobytes())
        effect = sh is not None and sh.kind == "effect"
        put("u_effect", 1 if effect else 0)
        put("u_has_normal", 1 if has_n else 0)
        put("u_has_glow", 1 if has_g else 0)
        put("u_has_palette", 1 if has_p else 0)
        f1 = sh.flags1 if sh else 0
        f2 = sh.flags2 if sh else 0
        has_col = m.shape.colors is not None
        put("u_vcol", 1 if (f2 & SF2_VERTEX_COLORS and has_col) else 0)
        put("u_valpha", 1 if (f1 & SF1_VERTEX_ALPHA and has_col) else 0)
        a = m.alpha
        put("u_alpha_test", 1 if (a is not None and a.test) else 0)
        put("u_alpha_func", int(a.test_func) if a is not None else 0)
        put("u_alpha_ref", (a.threshold / 255.0) if a is not None else 0.5)
        put("u_mat_alpha", float(sh.alpha) if (sh and sh.kind == "lighting") else 1.0)
        if sh is not None:
            ec = sh.emissive_color
            mult = sh.emissive_mult
            if m.emissive_override is not None:
                put("u_emissive", tuple(float(x) for x in m.emissive_override))
            else:
                put("u_emissive", (ec[0] * mult, ec[1] * mult, ec[2] * mult))
            put("u_own_emit", 1 if (sh.kind == "lighting" and f1 & SF1_OWN_EMIT and not m.pbr) else 0)
            put("u_specular", 1 if (sh.kind == "lighting" and f1 & SF1_SPECULAR and not m.pbr) else 0)
            s = sh.specular_strength
            sc = sh.specular_color
            put("u_spec_color", (sc[0] * s, sc[1] * s, sc[2] * s))
            put("u_gloss", float(sh.glossiness))
            put("u_uv_offset", tuple(float(x) for x in sh.uv_offset))
            put("u_uv_scale", tuple(float(x) for x in sh.uv_scale))
            put("u_falloff", tuple(float(x) for x in sh.falloff))
            put("u_use_falloff", 1 if (effect and f1 & SF1_FALLOFF) else 0)
            put("u_greyscale", 1 if (effect and f1 & SF1_GREYSCALE_COLOR) else 0)
        else:
            put("u_emissive", (0.0, 0.0, 0.0))
            put("u_own_emit", 0)
            put("u_specular", 0)
            put("u_uv_offset", (0.0, 0.0))
            put("u_uv_scale", (1.0, 1.0))
            put("u_use_falloff", 0)
            put("u_greyscale", 0)
        return out


class _GLCalls:
    """The few OpenGL calls moderngl does not offer, from the driver itself."""

    def __init__(self):
        import ctypes
        if os.name == "nt":
            gl = ctypes.WinDLL("opengl32")
            proc = gl.wglGetProcAddress
            proc.restype = ctypes.c_void_p
            proc.argtypes = [ctypes.c_char_p]
            ftype = ctypes.WINFUNCTYPE

            def get(name, restype, *args):
                fn = getattr(gl, name, None)              # OpenGL 1.1: exported by opengl32
                if fn is not None:
                    fn.restype, fn.argtypes = restype, list(args)
                    return fn
                addr = proc(name.encode())
                if not addr:
                    raise OSError(name)
                return ftype(restype, *args)(addr)
        else:
            import ctypes.util
            gl = ctypes.CDLL(ctypes.util.find_library("GL") or "libGL.so.1")

            def get(name, restype, *args):
                fn = getattr(gl, name)
                fn.restype, fn.argtypes = restype, list(args)
                return fn
        u, i = ctypes.c_uint, ctypes.c_int
        self.glCompressedTexImage2D = get("glCompressedTexImage2D", None, u, i, u, i, i, i, i, ctypes.c_char_p)
        self.glTexParameteri = get("glTexParameteri", None, u, u, i)
        self.glGetError = get("glGetError", u)


_GL_CALLS = []


def _gl():
    """The driver calls, loaded once on the window thread (None when they cannot be had)."""
    if not _GL_CALLS:
        try:
            _GL_CALLS.append(_GLCalls())
        except Exception:
            _GL_CALLS.append(None)
    return _GL_CALLS[0]


class _GroundShape:
    """What the draw code reads off a NIF shape, for the terrain (no shader: plain lit surface)."""
    shader = None
    colors = None
    name = "ground"


def _hidden(o):
    while o is not None:
        if o.hidden:
            return True
        o = o.parent
    return False


def _flat_normals(pos, idx):
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    n = scatter_add(len(pos), tri.reshape(-1), np.repeat(fn, 3, axis=0))
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return n / ln


def _icosphere(subdiv=1):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(subdiv):
        mid = {}
        nf = []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                pnt = (v[a] + v[b]) / 2
                v.append(pnt / np.linalg.norm(pnt))
                mid[k] = len(v) - 1
            return mid[k]
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f).reshape(-1)


def circle_lines(center, radius, rgba, segments=64):
    """Three great circles (XY, XZ, YZ) as GL_LINES vertices (N,7)."""
    a = np.linspace(0, 2 * np.pi, segments + 1)
    c, s = np.cos(a) * radius, np.sin(a) * radius
    z = np.zeros_like(a)
    out = []
    for pts in (np.c_[c, s, z], np.c_[c, z, s], np.c_[z, c, s]):
        pts = pts + np.asarray(center)
        seg = np.repeat(pts, 2, axis=0)[1:-1]
        out.append(np.c_[seg, np.tile(rgba, (len(seg), 1))])
    return np.vstack(out)
