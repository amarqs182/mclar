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
    vec2 uv = (v_uvq.xy / v_uvq.z) * pc.fbo_uv.xy + pc.fbo_uv.zw;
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
    vec2 uv = (v_uvq.xy / v_uvq.z) * pc.fbo_uv.xy + pc.fbo_uv.zw;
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
}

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
