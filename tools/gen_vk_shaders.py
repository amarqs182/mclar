#!/usr/bin/env python3
"""Compile Vulkan 1.3 GLSL 450 shaders to SPIR-V and emit src/mc3/vk_shaders.h."""
import os
import struct
import subprocess
import tempfile

SHADERS = {
    "vk_vs_simple": (
        "vert",
        """#version 450
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_col;
layout(location = 2) in vec3 a_uv;
layout(location = 3) in float a_fog;

layout(location = 0) out vec4 v_col;
layout(location = 1) out vec3 v_uvq;
layout(location = 2) out float v_fog;

void main() {
    gl_Position = vec4(a_pos.x, -a_pos.y, a_pos.z * 0.5 + 0.5, 1.0);
    v_col = a_col;
    v_uvq = a_uv;
    v_fog = a_fog;
}
""",
    ),
    "vk_vs_mt": (
        "vert",
        """#version 450
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_col;
layout(location = 2) in vec3 a_uv;
layout(location = 3) in float a_fog;

layout(location = 0) out vec4 v_col;
layout(location = 1) out vec3 v_uvq;
layout(location = 2) out float v_fog;
layout(location = 3) flat out float v_tex_slot;

void main() {
    gl_Position = vec4(a_pos.x, -a_pos.y, a_pos.z * 0.5 + 0.5, 1.0);
    v_col = a_col;
    v_uvq = a_uv;
    float slot = floor((a_fog + 0.5) * 0.25);
    v_tex_slot = slot;
    v_fog = a_fog - slot * 4.0;
}
""",
    ),
    "vk_fs_notex": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec3 v_uvq;
layout(location = 2) in float v_fog;

layout(push_constant) uniform PC {
    vec4  fbo_uv;       /* xy = scale, zw = offset */
    vec4  fog_col_en;   /* rgb = fog color, w = fog_enable */
    vec4  tex_env_at;   /* rgb = tex_env, w = unused */
    ivec4 flags;        /* x = tex_func, y = tex_alpha, z = tex_double, w = atest_packed */
} pc;

layout(location = 0) out vec4 frag_color;

void main() {
    vec4 col = v_col;
    if (pc.fog_col_en.w > 0.5) {
        col.rgb = mix(pc.fog_col_en.rgb, col.rgb, clamp(v_fog, 0.0, 1.0));
    }
    frag_color = col;
}
""",
    ),
    "vk_fs_tex1": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec3 v_uvq;
layout(location = 2) in float v_fog;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform PC {
    vec4  fbo_uv;       /* xy = scale, zw = offset */
    vec4  fog_col_en;   /* rgb = fog color, w = fog_enable */
    vec4  tex_env_at;   /* rgb = tex_env, w = unused */
    ivec4 flags;        /* x = tex_func, y = tex_alpha, z = tex_double, w = atest_packed */
} pc;

layout(location = 0) out vec4 frag_color;

void main() {
    vec2 raw_uv = v_uvq.xy / v_uvq.z;
    int fbo_m = int(pc.tex_env_at.w + 0.5);
    if (fbo_m != 0) {
        raw_uv.x = ((fbo_m & 2) != 0) ? clamp(raw_uv.x, 0.004, 0.996) : fract(raw_uv.x);
        raw_uv.y = ((fbo_m & 4) != 0) ? clamp(raw_uv.y, 0.004, 0.996) : fract(raw_uv.y);
    }
    vec2 uv = raw_uv * pc.fbo_uv.xy + pc.fbo_uv.zw;
    vec4 t = texture(u_tex, uv, -0.75);
    vec4 col;
    int fn = pc.flags.x;
    if (fn == 0) {
        col = vec4(v_col.rgb * t.rgb, (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    } else if (fn == 1) {
        col = (pc.flags.y != 0) ? vec4(mix(v_col.rgb, t.rgb, t.a), v_col.a)
                                : vec4(t.rgb, v_col.a);
    } else if (fn == 2) {
        col = vec4(mix(v_col.rgb, pc.tex_env_at.rgb, t.rgb),
                   (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    } else if (fn == 3) {
        col = vec4(t.rgb, (pc.flags.y != 0) ? t.a : v_col.a);
    } else {
        col = vec4(min(v_col.rgb + t.rgb, vec3(1.0)),
                   (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    }
    if (pc.flags.z != 0) col.rgb = min(col.rgb * 2.0, vec3(1.0));
    if (pc.fog_col_en.w > 0.5) {
        col.rgb = mix(pc.fog_col_en.rgb, col.rgb, clamp(v_fog, 0.0, 1.0));
    }
    frag_color = col;
}
""",
    ),
    "vk_fs_mt": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec3 v_uvq;
layout(location = 2) in float v_fog;
layout(location = 3) flat in float v_tex_slot;

layout(set = 0, binding = 0) uniform sampler2D u_tex[14];

layout(push_constant) uniform PC {
    vec4  fbo_uv;
    vec4  fog_col_en;
    vec4  tex_env_at;
    ivec4 flags;
} pc;

layout(location = 0) out vec4 frag_color;

vec4 sample_mt(int s, vec2 uv) {
    if (s < 8) {
        if (s < 4) {
            if (s < 2) return (s == 0) ? texture(u_tex[0], uv, -0.75) : texture(u_tex[1], uv, -0.75);
            else       return (s == 2) ? texture(u_tex[2], uv, -0.75) : texture(u_tex[3], uv, -0.75);
        } else {
            if (s < 6) return (s == 4) ? texture(u_tex[4], uv, -0.75) : texture(u_tex[5], uv, -0.75);
            else       return (s == 6) ? texture(u_tex[6], uv, -0.75) : texture(u_tex[7], uv, -0.75);
        }
    } else {
        if (s < 12) {
            if (s < 10) return (s == 8) ? texture(u_tex[8], uv, -0.75) : texture(u_tex[9], uv, -0.75);
            else        return (s == 10) ? texture(u_tex[10], uv, -0.75) : texture(u_tex[11], uv, -0.75);
        } else {
            return (s == 12) ? texture(u_tex[12], uv, -0.75) : texture(u_tex[13], uv, -0.75);
        }
    }
}

void main() {
    vec2 uv = v_uvq.xy / v_uvq.z;
    int s = int(v_tex_slot + 0.5);
    vec4 t = sample_mt(s, uv);
    vec4 col = vec4(v_col.rgb * t.rgb, (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    if (pc.flags.z != 0) col.rgb = min(col.rgb * 2.0, vec3(1.0));
    if (pc.fog_col_en.w > 0.5) {
        col.rgb = mix(pc.fog_col_en.rgb, col.rgb, clamp(v_fog, 0.0, 1.0));
    }
    frag_color = col;
}
""",
    ),
    "vk_fs_atest_tex1": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec3 v_uvq;
layout(location = 2) in float v_fog;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform PC {
    vec4  fbo_uv;
    vec4  fog_col_en;
    vec4  tex_env_at;
    ivec4 flags; /* w = func | (ref << 8) | (mask << 16) */
} pc;

layout(location = 0) out vec4 frag_color;

bool alpha_pass(int a, int packed) {
    int fn   = packed & 7;
    int ref  = (packed >> 8) & 255;
    int mask = (packed >> 16) & 255;
    int am = a & mask;
    int rm = ref & mask;
    if (fn == 0) return false;
    if (fn == 1) return true;
    if (fn == 2) return am == rm;
    if (fn == 3) return am != rm;
    if (fn == 4) return am <  rm;
    if (fn == 5) return am <= rm;
    if (fn == 6) return am >  rm;
    return am >= rm;
}

void main() {
    vec2 raw_uv = v_uvq.xy / v_uvq.z;
    int fbo_m = int(pc.tex_env_at.w + 0.5);
    if (fbo_m != 0) {
        raw_uv.x = ((fbo_m & 2) != 0) ? clamp(raw_uv.x, 0.004, 0.996) : fract(raw_uv.x);
        raw_uv.y = ((fbo_m & 4) != 0) ? clamp(raw_uv.y, 0.004, 0.996) : fract(raw_uv.y);
    }
    vec2 uv = raw_uv * pc.fbo_uv.xy + pc.fbo_uv.zw;
    vec4 t = texture(u_tex, uv, -0.75);
    vec4 col;
    int fn = pc.flags.x;
    if (fn == 0) {
        col = vec4(v_col.rgb * t.rgb, (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    } else if (fn == 1) {
        col = (pc.flags.y != 0) ? vec4(mix(v_col.rgb, t.rgb, t.a), v_col.a)
                                : vec4(t.rgb, v_col.a);
    } else if (fn == 2) {
        col = vec4(mix(v_col.rgb, pc.tex_env_at.rgb, t.rgb),
                   (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    } else if (fn == 3) {
        col = vec4(t.rgb, (pc.flags.y != 0) ? t.a : v_col.a);
    } else {
        col = vec4(min(v_col.rgb + t.rgb, vec3(1.0)),
                   (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    }
    int a = int(clamp(col.a, 0.0, 1.0) * 255.0 + 0.5);
    if (!alpha_pass(a, pc.flags.w)) discard;
    if (pc.flags.z != 0) col.rgb = min(col.rgb * 2.0, vec3(1.0));
    if (pc.fog_col_en.w > 0.5) {
        col.rgb = mix(pc.fog_col_en.rgb, col.rgb, clamp(v_fog, 0.0, 1.0));
    }
    frag_color = col;
}
""",
    ),
    "vk_fs_atest_mt": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec3 v_uvq;
layout(location = 2) in float v_fog;
layout(location = 3) flat in float v_tex_slot;

layout(set = 0, binding = 0) uniform sampler2D u_tex[14];

layout(push_constant) uniform PC {
    vec4  fbo_uv;
    vec4  fog_col_en;
    vec4  tex_env_at;
    ivec4 flags;
} pc;

layout(location = 0) out vec4 frag_color;

vec4 sample_mt(int s, vec2 uv) {
    if (s < 8) {
        if (s < 4) {
            if (s < 2) return (s == 0) ? texture(u_tex[0], uv, -0.75) : texture(u_tex[1], uv, -0.75);
            else       return (s == 2) ? texture(u_tex[2], uv, -0.75) : texture(u_tex[3], uv, -0.75);
        } else {
            if (s < 6) return (s == 4) ? texture(u_tex[4], uv, -0.75) : texture(u_tex[5], uv, -0.75);
            else       return (s == 6) ? texture(u_tex[6], uv, -0.75) : texture(u_tex[7], uv, -0.75);
        }
    } else {
        if (s < 12) {
            if (s < 10) return (s == 8) ? texture(u_tex[8], uv, -0.75) : texture(u_tex[9], uv, -0.75);
            else        return (s == 10) ? texture(u_tex[10], uv, -0.75) : texture(u_tex[11], uv, -0.75);
        } else {
            return (s == 12) ? texture(u_tex[12], uv, -0.75) : texture(u_tex[13], uv, -0.75);
        }
    }
}

bool alpha_pass(int a, int packed) {
    int fn   = packed & 7;
    int ref  = (packed >> 8) & 255;
    int mask = (packed >> 16) & 255;
    int am = a & mask;
    int rm = ref & mask;
    if (fn == 0) return false;
    if (fn == 1) return true;
    if (fn == 2) return am == rm;
    if (fn == 3) return am != rm;
    if (fn == 4) return am <  rm;
    if (fn == 5) return am <= rm;
    if (fn == 6) return am >  rm;
    return am >= rm;
}

void main() {
    vec2 uv = v_uvq.xy / v_uvq.z;
    int s = int(v_tex_slot + 0.5);
    vec4 t = sample_mt(s, uv);
    vec4 col = vec4(v_col.rgb * t.rgb, (pc.flags.y != 0) ? (v_col.a * t.a) : v_col.a);
    int a = int(clamp(col.a, 0.0, 1.0) * 255.0 + 0.5);
    if (!alpha_pass(a, pc.flags.w)) discard;
    if (pc.flags.z != 0) col.rgb = min(col.rgb * 2.0, vec3(1.0));
    if (pc.fog_col_en.w > 0.5) {
        col.rgb = mix(pc.fog_col_en.rgb, col.rgb, clamp(v_fog, 0.0, 1.0));
    }
    frag_color = col;
}
""",
    ),
    "vk_vs_raw_unlit": (
        "vert",
        """#version 450
layout(location = 0) in highp vec3 a_pos;
layout(location = 1) in mediump vec4 a_col;
layout(location = 2) in highp vec2 a_uv;
layout(location = 3) in mediump vec3 a_nrm;

struct RawUBO {
    highp mat4   mvp;
    highp vec4   wv_z;
    highp vec4   uv_xform;
    highp vec4   scales_fog;
    ivec4        modes;
    highp vec4   world_c0;
    highp vec4   world_c1;
    highp vec4   world_c2;
    highp vec4   tmat[3];
    mediump vec4 env_lu;
    mediump vec4 env_lv;
    mediump vec4 mat_emis;
    mediump vec4 mat_amb;
    mediump vec4 mat_diff;
    mediump vec4 mat_spec;
    mediump vec4 lt_global_amb;
    ivec4        lt_on;
    ivec4        lt_type;
    ivec4        lt_comp;
    highp vec4   lt_pos[4];
    mediump vec4 lt_dir[4];
    mediump vec4 lt_att[4];
    mediump vec4 lt_amb[4];
    mediump vec4 lt_diff[4];
    mediump vec4 lt_spec[4];
};

layout(std430, set = 1, binding = 0) readonly buffer RawSSBO {
    RawUBO items[];
} ubos;

layout(location = 0) out mediump vec4 v_col;
layout(location = 1) out highp vec3 v_uvq;
layout(location = 2) out mediump float v_fog;

void main() {
    uint xi = uint(gl_InstanceIndex);
    highp vec4 clip = ubos.items[xi].mvp * vec4(a_pos, 1.0);
    gl_Position = vec4(clip.x, clip.y, 0.5 * (clip.z + clip.w), clip.w);
    ivec4 modes = ubos.items[xi].modes;
    highp vec4 sf = ubos.items[xi].scales_fog;
    v_fog = (modes.x != 0 && sf.w != 0.0)
          ? clamp((dot(ubos.items[xi].wv_z, vec4(a_pos, 1.0)) + sf.z) * sf.w, 0.0, 1.0)
          : 1.0;
    highp vec2 uv;
    if (modes.y == 0) {
        highp vec4 uvx = ubos.items[xi].uv_xform;
        uv = a_uv * uvx.xz + uvx.yw;
    } else if (modes.y == 2) {
        mediump mat3 W = mat3(ubos.items[xi].world_c0.xyz, ubos.items[xi].world_c1.xyz, ubos.items[xi].world_c2.xyz);
        mediump vec3 wn = W * (a_nrm * sf.y);
        if (ubos.items[xi].env_lu.w > 0.5) wn = -wn;
        mediump float wl = length(wn);
        if (wl > 0.0) wn /= wl;
        uv = vec2(0.5 * (1.0 + dot(wn, ubos.items[xi].env_lu.xyz)), 0.5 * (1.0 + dot(wn, ubos.items[xi].env_lv.xyz)));
    } else {
        highp vec3 ti;
        if (modes.z == 0) ti = a_pos * sf.x;
        else if (modes.z == 1) { highp vec4 uvx = ubos.items[xi].uv_xform; ti = vec3(a_uv * uvx.xz + uvx.yw, 1.0); }
        else if (modes.z == 2) { mediump vec3 n = a_nrm * sf.y; mediump float nl = length(n); ti = (nl > 0.0) ? (n / nl) : n; }
        else ti = a_nrm * sf.y;
        highp vec4 ti4 = vec4(ti, 1.0);
        highp float tu = dot(ubos.items[xi].tmat[0], ti4);
        highp float tv = dot(ubos.items[xi].tmat[1], ti4);
        highp float tq = dot(ubos.items[xi].tmat[2], ti4);
        uv = (abs(tq) > 1e-6) ? vec2(tu / tq, tv / tq) : vec2(tu, tv);
    }
    v_uvq = vec3(uv, 1.0);
    v_col = a_col;
}
""",
    ),
    "vk_vs_raw16_unlit": (
        "vert",
        """#version 450
layout(location = 0) in highp vec3 a_pos;
layout(location = 1) in mediump vec4 a_col;
layout(location = 2) in highp vec2 a_uv;
layout(location = 3) in mediump vec3 a_nrm;
layout(location = 4) in uint a_xidx;

struct RawUBO {
    highp mat4   mvp;
    highp vec4   wv_z;
    highp vec4   uv_xform;
    highp vec4   scales_fog;
    ivec4        modes;
    highp vec4   world_c0;
    highp vec4   world_c1;
    highp vec4   world_c2;
    highp vec4   tmat[3];
    mediump vec4 env_lu;
    mediump vec4 env_lv;
    mediump vec4 mat_emis;
    mediump vec4 mat_amb;
    mediump vec4 mat_diff;
    mediump vec4 mat_spec;
    mediump vec4 lt_global_amb;
    ivec4        lt_on;
    ivec4        lt_type;
    ivec4        lt_comp;
    highp vec4   lt_pos[4];
    mediump vec4 lt_dir[4];
    mediump vec4 lt_att[4];
    mediump vec4 lt_amb[4];
    mediump vec4 lt_diff[4];
    mediump vec4 lt_spec[4];
};

layout(std430, set = 1, binding = 0) readonly buffer RawSSBO {
    RawUBO items[];
} ubos;

layout(location = 0) out mediump vec4 v_col;
layout(location = 1) out highp vec3 v_uvq;
layout(location = 2) out mediump float v_fog;

void main() {
    uint xi = a_xidx;
    highp vec4 clip = ubos.items[xi].mvp * vec4(a_pos, 1.0);
    gl_Position = vec4(clip.x, clip.y, 0.5 * (clip.z + clip.w), clip.w);
    ivec4 modes = ubos.items[xi].modes;
    highp vec4 sf = ubos.items[xi].scales_fog;
    v_fog = (modes.x != 0 && sf.w != 0.0)
          ? clamp((dot(ubos.items[xi].wv_z, vec4(a_pos, 1.0)) + sf.z) * sf.w, 0.0, 1.0)
          : 1.0;
    highp vec2 uv;
    if (modes.y == 0) {
        highp vec4 uvx = ubos.items[xi].uv_xform;
        uv = a_uv * uvx.xz + uvx.yw;
    } else if (modes.y == 2) {
        mediump mat3 W = mat3(ubos.items[xi].world_c0.xyz, ubos.items[xi].world_c1.xyz, ubos.items[xi].world_c2.xyz);
        mediump vec3 wn = W * (a_nrm * sf.y);
        if (ubos.items[xi].env_lu.w > 0.5) wn = -wn;
        mediump float wl = length(wn);
        if (wl > 0.0) wn /= wl;
        uv = vec2(0.5 * (1.0 + dot(wn, ubos.items[xi].env_lu.xyz)), 0.5 * (1.0 + dot(wn, ubos.items[xi].env_lv.xyz)));
    } else {
        highp vec3 ti;
        if (modes.z == 0) ti = a_pos * sf.x;
        else if (modes.z == 1) { highp vec4 uvx = ubos.items[xi].uv_xform; ti = vec3(a_uv * uvx.xz + uvx.yw, 1.0); }
        else if (modes.z == 2) { mediump vec3 n = a_nrm * sf.y; mediump float nl = length(n); ti = (nl > 0.0) ? (n / nl) : n; }
        else ti = a_nrm * sf.y;
        highp vec4 ti4 = vec4(ti, 1.0);
        highp float tu = dot(ubos.items[xi].tmat[0], ti4);
        highp float tv = dot(ubos.items[xi].tmat[1], ti4);
        highp float tq = dot(ubos.items[xi].tmat[2], ti4);
        uv = (abs(tq) > 1e-6) ? vec2(tu / tq, tv / tq) : vec2(tu, tv);
    }
    v_uvq = vec3(uv, 1.0);
    v_col = a_col;
}
""",
    ),
    "vk_vs_raw_lit": (
        "vert",
        """#version 450
layout(location = 0) in highp vec3 a_pos;
layout(location = 1) in mediump vec4 a_col;
layout(location = 2) in highp vec2 a_uv;
layout(location = 3) in mediump vec3 a_nrm;

struct RawUBO {
    highp mat4   mvp;
    highp vec4   wv_z;
    highp vec4   uv_xform;
    highp vec4   scales_fog;
    ivec4        modes;
    highp vec4   world_c0;
    highp vec4   world_c1;
    highp vec4   world_c2;
    highp vec4   tmat[3];
    mediump vec4 env_lu;
    mediump vec4 env_lv;
    mediump vec4 mat_emis;
    mediump vec4 mat_amb;
    mediump vec4 mat_diff;
    mediump vec4 mat_spec;
    mediump vec4 lt_global_amb;
    ivec4        lt_on;
    ivec4        lt_type;
    ivec4        lt_comp;
    highp vec4   lt_pos[4];
    mediump vec4 lt_dir[4];
    mediump vec4 lt_att[4];
    mediump vec4 lt_amb[4];
    mediump vec4 lt_diff[4];
    mediump vec4 lt_spec[4];
};

layout(std430, set = 1, binding = 0) readonly buffer RawSSBO {
    RawUBO items[];
} ubos;

layout(location = 0) out mediump vec4 v_col;
layout(location = 1) out highp vec3 v_uvq;
layout(location = 2) out mediump float v_fog;

void main() {
    uint xi = uint(gl_InstanceIndex);
    highp vec4 clip = ubos.items[xi].mvp * vec4(a_pos, 1.0);
    gl_Position = vec4(clip.x, clip.y, 0.5 * (clip.z + clip.w), clip.w);
    ivec4 modes = ubos.items[xi].modes;
    highp vec4 sf = ubos.items[xi].scales_fog;
    v_fog = (modes.x != 0 && sf.w != 0.0)
          ? clamp((dot(ubos.items[xi].wv_z, vec4(a_pos, 1.0)) + sf.z) * sf.w, 0.0, 1.0)
          : 1.0;
    highp vec4 wc0 = ubos.items[xi].world_c0;
    highp vec4 wc1 = ubos.items[xi].world_c1;
    highp vec4 wc2 = ubos.items[xi].world_c2;
    highp mat3 W = mat3(wc0.xyz, wc1.xyz, wc2.xyz);
    highp vec3 world_t = vec3(wc0.w, wc1.w, wc2.w);
    mediump vec3 nrm = a_nrm * sf.y;
    mediump mat3 Wm = mat3(wc0.xyz, wc1.xyz, wc2.xyz);
    mediump vec3 wn = Wm * nrm;
    if (ubos.items[xi].env_lu.w > 0.5) wn = -wn;
    mediump float wl = length(wn);
    if (wl > 0.0) wn /= wl;
    highp vec2 uv;
    if (modes.y == 0) {
        highp vec4 uvx = ubos.items[xi].uv_xform;
        uv = a_uv * uvx.xz + uvx.yw;
    } else if (modes.y == 2) {
        uv = vec2(0.5 * (1.0 + dot(wn, ubos.items[xi].env_lu.xyz)), 0.5 * (1.0 + dot(wn, ubos.items[xi].env_lv.xyz)));
    } else {
        highp vec3 ti;
        if (modes.z == 0) ti = a_pos * sf.x;
        else if (modes.z == 1) { highp vec4 uvx = ubos.items[xi].uv_xform; ti = vec3(a_uv * uvx.xz + uvx.yw, 1.0); }
        else if (modes.z == 2) { mediump float nl = length(nrm); ti = (nl > 0.0) ? (nrm / nl) : nrm; }
        else ti = nrm;
        highp vec4 ti4 = vec4(ti, 1.0);
        highp float tu = dot(ubos.items[xi].tmat[0], ti4);
        highp float tv = dot(ubos.items[xi].tmat[1], ti4);
        highp float tq = dot(ubos.items[xi].tmat[2], ti4);
        uv = (abs(tq) > 1e-6) ? vec2(tu / tq, tv / tq) : vec2(tu, tv);
    }
    v_uvq = vec3(uv, 1.0);

    int cmat = modes.w;
    mediump vec4 mat_a = ((cmat & 1) != 0) ? a_col : ubos.items[xi].mat_amb;
    mediump vec3 mat_d = ((cmat & 2) != 0) ? a_col.rgb : ubos.items[xi].mat_diff.rgb;
    mediump vec3 mat_s = ((cmat & 4) != 0) ? a_col.rgb : ubos.items[xi].mat_spec.rgb;
    mediump vec3 rgb = ubos.items[xi].mat_emis.rgb + mat_a.rgb * ubos.items[xi].lt_global_amb.rgb;
    highp vec3 wp = vec3(0.0);
    bool have_wp = false;
    mediump float spow = ubos.items[xi].env_lv.w;
    ivec4 lton = ubos.items[xi].lt_on;
    ivec4 lttype = ubos.items[xi].lt_type;
    ivec4 ltcomp = ubos.items[xi].lt_comp;

    for (int i = 0; i < 4; i++) {
        if (lton[i] == 0) continue;
        mediump vec3 L;
        mediump float att = 1.0;
        if (lttype[i] == 0) {
            L = ubos.items[xi].lt_pos[i].xyz;
        } else {
            if (!have_wp) {
                wp = W * (a_pos * sf.x) + world_t;
                have_wp = true;
            }
            highp vec3 d = ubos.items[xi].lt_pos[i].xyz - wp;
            highp float dist = length(d);
            L = (dist > 0.0) ? vec3(d / dist) : vec3(0.0);
            mediump vec4 la = ubos.items[xi].lt_att[i];
            att = 1.0 / max(1e-6, la.x + la.y * dist + la.z * dist * dist);
            if (lttype[i] == 2) {
                mediump vec4 ld = ubos.items[xi].lt_dir[i];
                mediump float sd = dot(-L, ld.xyz);
                if (sd < ld.w) att = 0.0;
                else att *= pow(max(sd, 0.0), ubos.items[xi].lt_pos[i].w);
            }
        }
        rgb += att * (mat_a.rgb * ubos.items[xi].lt_amb[i].rgb);
        mediump float ndotl = max(dot(wn, L), 0.0);
        if (ndotl > 0.0) {
            rgb += att * ndotl * mat_d * ubos.items[xi].lt_diff[i].rgb;
            if (ltcomp[i] == 1 && spow > 0.0) {
                mediump vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
                mediump float ndoth = max(dot(wn, H), 0.0);
                if (ndoth > 0.0) {
                    rgb += att * pow(ndoth, spow) * mat_s * ubos.items[xi].lt_spec[i].rgb;
                }
            }
        }
    }
    v_col = vec4(clamp(rgb, 0.0, 1.0), clamp(mat_a.a, 0.0, 1.0));
}
""",
    ),
    "vk_vs_raw16_lit": (
        "vert",
        """#version 450
layout(location = 0) in highp vec3 a_pos;
layout(location = 1) in mediump vec4 a_col;
layout(location = 2) in highp vec2 a_uv;
layout(location = 3) in mediump vec3 a_nrm;
layout(location = 4) in uint a_xidx;

struct RawUBO {
    highp mat4   mvp;
    highp vec4   wv_z;
    highp vec4   uv_xform;
    highp vec4   scales_fog;
    ivec4        modes;
    highp vec4   world_c0;
    highp vec4   world_c1;
    highp vec4   world_c2;
    highp vec4   tmat[3];
    mediump vec4 env_lu;
    mediump vec4 env_lv;
    mediump vec4 mat_emis;
    mediump vec4 mat_amb;
    mediump vec4 mat_diff;
    mediump vec4 mat_spec;
    mediump vec4 lt_global_amb;
    ivec4        lt_on;
    ivec4        lt_type;
    ivec4        lt_comp;
    highp vec4   lt_pos[4];
    mediump vec4 lt_dir[4];
    mediump vec4 lt_att[4];
    mediump vec4 lt_amb[4];
    mediump vec4 lt_diff[4];
    mediump vec4 lt_spec[4];
};

layout(std430, set = 1, binding = 0) readonly buffer RawSSBO {
    RawUBO items[];
} ubos;

layout(location = 0) out mediump vec4 v_col;
layout(location = 1) out highp vec3 v_uvq;
layout(location = 2) out mediump float v_fog;

void main() {
    uint xi = a_xidx;
    highp vec4 clip = ubos.items[xi].mvp * vec4(a_pos, 1.0);
    gl_Position = vec4(clip.x, clip.y, 0.5 * (clip.z + clip.w), clip.w);
    ivec4 modes = ubos.items[xi].modes;
    highp vec4 sf = ubos.items[xi].scales_fog;
    v_fog = (modes.x != 0 && sf.w != 0.0)
          ? clamp((dot(ubos.items[xi].wv_z, vec4(a_pos, 1.0)) + sf.z) * sf.w, 0.0, 1.0)
          : 1.0;
    highp vec4 wc0 = ubos.items[xi].world_c0;
    highp vec4 wc1 = ubos.items[xi].world_c1;
    highp vec4 wc2 = ubos.items[xi].world_c2;
    highp mat3 W = mat3(wc0.xyz, wc1.xyz, wc2.xyz);
    highp vec3 world_t = vec3(wc0.w, wc1.w, wc2.w);
    mediump vec3 nrm = a_nrm * sf.y;
    mediump mat3 Wm = mat3(wc0.xyz, wc1.xyz, wc2.xyz);
    mediump vec3 wn = Wm * nrm;
    if (ubos.items[xi].env_lu.w > 0.5) wn = -wn;
    mediump float wl = length(wn);
    if (wl > 0.0) wn /= wl;
    highp vec2 uv;
    if (modes.y == 0) {
        highp vec4 uvx = ubos.items[xi].uv_xform;
        uv = a_uv * uvx.xz + uvx.yw;
    } else if (modes.y == 2) {
        uv = vec2(0.5 * (1.0 + dot(wn, ubos.items[xi].env_lu.xyz)), 0.5 * (1.0 + dot(wn, ubos.items[xi].env_lv.xyz)));
    } else {
        highp vec3 ti;
        if (modes.z == 0) ti = a_pos * sf.x;
        else if (modes.z == 1) { highp vec4 uvx = ubos.items[xi].uv_xform; ti = vec3(a_uv * uvx.xz + uvx.yw, 1.0); }
        else if (modes.z == 2) { mediump float nl = length(nrm); ti = (nl > 0.0) ? (nrm / nl) : nrm; }
        else ti = nrm;
        highp vec4 ti4 = vec4(ti, 1.0);
        highp float tu = dot(ubos.items[xi].tmat[0], ti4);
        highp float tv = dot(ubos.items[xi].tmat[1], ti4);
        highp float tq = dot(ubos.items[xi].tmat[2], ti4);
        uv = (abs(tq) > 1e-6) ? vec2(tu / tq, tv / tq) : vec2(tu, tv);
    }
    v_uvq = vec3(uv, 1.0);

    int cmat = modes.w;
    mediump vec4 mat_a = ((cmat & 1) != 0) ? a_col : ubos.items[xi].mat_amb;
    mediump vec3 mat_d = ((cmat & 2) != 0) ? a_col.rgb : ubos.items[xi].mat_diff.rgb;
    mediump vec3 mat_s = ((cmat & 4) != 0) ? a_col.rgb : ubos.items[xi].mat_spec.rgb;
    mediump vec3 rgb = ubos.items[xi].mat_emis.rgb + mat_a.rgb * ubos.items[xi].lt_global_amb.rgb;
    highp vec3 wp = vec3(0.0);
    bool have_wp = false;
    mediump float spow = ubos.items[xi].env_lv.w;
    ivec4 lton = ubos.items[xi].lt_on;
    ivec4 lttype = ubos.items[xi].lt_type;
    ivec4 ltcomp = ubos.items[xi].lt_comp;

    for (int i = 0; i < 4; i++) {
        if (lton[i] == 0) continue;
        mediump vec3 L;
        mediump float att = 1.0;
        if (lttype[i] == 0) {
            L = ubos.items[xi].lt_pos[i].xyz;
        } else {
            if (!have_wp) {
                wp = W * (a_pos * sf.x) + world_t;
                have_wp = true;
            }
            highp vec3 d = ubos.items[xi].lt_pos[i].xyz - wp;
            highp float dist = length(d);
            L = (dist > 0.0) ? vec3(d / dist) : vec3(0.0);
            mediump vec4 la = ubos.items[xi].lt_att[i];
            att = 1.0 / max(1e-6, la.x + la.y * dist + la.z * dist * dist);
            if (lttype[i] == 2) {
                mediump vec4 ld = ubos.items[xi].lt_dir[i];
                mediump float sd = dot(-L, ld.xyz);
                if (sd < ld.w) att = 0.0;
                else att *= pow(max(sd, 0.0), ubos.items[xi].lt_pos[i].w);
            }
        }
        rgb += att * (mat_a.rgb * ubos.items[xi].lt_amb[i].rgb);
        mediump float ndotl = max(dot(wn, L), 0.0);
        if (ndotl > 0.0) {
            rgb += att * ndotl * mat_d * ubos.items[xi].lt_diff[i].rgb;
            if (ltcomp[i] == 1 && spow > 0.0) {
                mediump vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
                mediump float ndoth = max(dot(wn, H), 0.0);
                if (ndoth > 0.0) {
                    rgb += att * pow(ndoth, spow) * mat_s * ubos.items[xi].lt_spec[i].rgb;
                }
            }
        }
    }
    v_col = vec4(clamp(rgb, 0.0, 1.0), clamp(mat_a.a, 0.0, 1.0));
}
""",
    ),
    "vk_vs_quad": (
        "vert",
        """#version 450
layout(location = 0) out vec2 v_uv;
void main() {
    /* Fullscreen triangle (3 vertices, zero VBO needed). */
    vec2 pos = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0,
                    (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_uv = pos * 0.5 + 0.5;
}
""",
    ),
    "vk_fs_quad": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec2 v_uv;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) out vec4 frag_color;
void main() {
    frag_color = texture(u_tex, v_uv);
}
""",
    ),
    "vk_vs_hud": (
        "vert",
        """#version 450
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec4 a_col;
layout(location = 2) in vec2 a_uv;

layout(location = 0) out vec4 v_col;
layout(location = 1) out vec2 v_uv;

void main() {
    gl_Position = vec4(a_pos.x, -a_pos.y, 0.0, 1.0);
    v_col = a_col;
    v_uv = a_uv;
}
""",
    ),
    "vk_fs_hud": (
        "frag",
        """#version 450
precision mediump float;
layout(location = 0) in vec4 v_col;
layout(location = 1) in vec2 v_uv;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) out vec4 frag_color;
void main() {
    if (v_uv.x < 0.0) frag_color = v_col;
    else frag_color = vec4(v_col.rgb, v_col.a * texture(u_tex, v_uv).a);
}
""",
    ),
}

def _make_raw16_mt(src: str) -> str:
    src = src.replace(
        "layout(location = 4) in uint a_xidx;",
        "layout(location = 4) in uint a_xidx;\nlayout(location = 5) in uint a_tslot;",
    )
    src = src.replace(
        "layout(location = 2) out mediump float v_fog;",
        "layout(location = 2) out mediump float v_fog;\nlayout(location = 3) flat out float v_tex_slot;",
    )
    src = src.replace(
        "void main() {\n",
        "void main() {\n    v_tex_slot = float(a_tslot);\n",
    )
    return src

SHADERS["vk_vs_raw16_unlit_mt"] = ("vert", _make_raw16_mt(SHADERS["vk_vs_raw16_unlit"][1]))
SHADERS["vk_vs_raw16_lit_mt"]   = ("vert", _make_raw16_mt(SHADERS["vk_vs_raw16_lit"][1]))

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "src", "mc3", "vk_shaders.h")
    out_lines = [
        "/* Auto-generated by tools/gen_vk_shaders.py -- do not edit manually. */",
        "#ifndef MC3_VK_SHADERS_H",
        "#define MC3_VK_SHADERS_H",
        "#include <stdint.h>",
        "",
    ]
    with tempfile.TemporaryDirectory() as td:
        for name, (stage, src) in SHADERS.items():
            src_file = os.path.join(td, f"{name}.{stage}")
            spv_file = os.path.join(td, f"{name}.spv")
            with open(src_file, "w") as f:
                f.write(src)
            subprocess.run(
                ["glslc", "-O", f"-fshader-stage={stage}", src_file, "-o", spv_file],
                check=True,
            )
            data = open(spv_file, "rb").read()
            assert len(data) % 4 == 0
            words = struct.unpack(f"<{len(data)//4}I", data)
            out_lines.append(f"static const uint32_t {name}_spv[{len(words)}] = {{")
            for i in range(0, len(words), 8):
                chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
                out_lines.append(f"    {chunk},")
            out_lines.append("};")
            out_lines.append("")
    out_lines.append("#endif /* MC3_VK_SHADERS_H */")
    with open(out_path, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"Generated {out_path} ({len(SHADERS)} SPIR-V shaders)")

if __name__ == "__main__":
    main()
