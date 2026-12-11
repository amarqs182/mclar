/* render_vk.c -- SDL2 + Vulkan 1.3 render backend for Midnight Club: L.A. Remix.
 *
 * Uses Vulkan 1.3 core dynamic rendering, extended dynamic state, precompiled
 * SPIR-V shaders (vk_shaders.h), 64-byte push constants, persistently mapped
 * vertex buffers, 4 MB slab-allocated LRU texture cache with mipmaps, 14-slot
 * multi-texture batching, multipass car batching, and an async stage_worker
 * thread pinned to Core 3.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "render_vk.h"
#include "vk_shaders.h"
#include "mc3_telemetry.h"
#include "mc3_dev_menu.h"

#include "psprecomp/hle.h"
#include "psprecomp/mem.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <SDL.h>
#include <SDL_vulkan.h>

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---- Vulkan dynamic function table -------------------------------------- */

static PFN_vkGetInstanceProcAddr g_vkGetInstanceProcAddr = NULL;

#define VK_GLOBAL_FUNCS(X) \
    X(vkCreateInstance) \
    X(vkEnumerateInstanceExtensionProperties)

#define VK_INST_FUNCS(X) \
    X(vkDestroyInstance) \
    X(vkGetDeviceProcAddr) \
    X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceFeatures) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceFormatProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceSurfaceSupportKHR) \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR) \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR) \
    X(vkDestroySurfaceKHR) \
    X(vkCreateDevice)

#define VK_DEV_FUNCS(X) \
    X(vkDestroyDevice) \
    X(vkGetDeviceQueue) \
    X(vkDeviceWaitIdle) \
    X(vkCreateSwapchainKHR) \
    X(vkDestroySwapchainKHR) \
    X(vkGetSwapchainImagesKHR) \
    X(vkAcquireNextImageKHR) \
    X(vkQueueSubmit) \
    X(vkQueuePresentKHR) \
    X(vkQueueWaitIdle) \
    X(vkCreateCommandPool) \
    X(vkDestroyCommandPool) \
    X(vkResetCommandPool) \
    X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) \
    X(vkCreateSemaphore) \
    X(vkDestroySemaphore) \
    X(vkCreateFence) \
    X(vkDestroyFence) \
    X(vkWaitForFences) \
    X(vkResetFences) \
    X(vkCreateBuffer) \
    X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements) \
    X(vkBindBufferMemory) \
    X(vkCreateImage) \
    X(vkDestroyImage) \
    X(vkGetImageMemoryRequirements) \
    X(vkBindImageMemory) \
    X(vkCreateImageView) \
    X(vkDestroyImageView) \
    X(vkCreateSampler) \
    X(vkDestroySampler) \
    X(vkAllocateMemory) \
    X(vkFreeMemory) \
    X(vkMapMemory) \
    X(vkUnmapMemory) \
    X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkCreateDescriptorPool) \
    X(vkDestroyDescriptorPool) \
    X(vkResetDescriptorPool) \
    X(vkAllocateDescriptorSets) \
    X(vkUpdateDescriptorSets) \
    X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) \
    X(vkCreatePipelineCache) \
    X(vkDestroyPipelineCache) \
    X(vkGetPipelineCacheData) \
    X(vkCreateGraphicsPipelines) \
    X(vkDestroyPipeline) \
    X(vkCmdBeginRendering) \
    X(vkCmdEndRendering) \
    X(vkCmdPipelineBarrier) \
    X(vkCmdBindPipeline) \
    X(vkCmdBindDescriptorSets) \
    X(vkCmdBindVertexBuffers) \
    X(vkCmdBindIndexBuffer) \
    X(vkCmdPushConstants) \
    X(vkCmdSetViewport) \
    X(vkCmdSetScissor) \
    X(vkCmdSetCullMode) \
    X(vkCmdSetFrontFace) \
    X(vkCmdSetPrimitiveTopology) \
    X(vkCmdSetDepthTestEnable) \
    X(vkCmdSetDepthWriteEnable) \
    X(vkCmdSetDepthCompareOp) \
    X(vkCmdSetStencilTestEnable) \
    X(vkCmdSetStencilOp) \
    X(vkCmdSetStencilCompareMask) \
    X(vkCmdSetStencilWriteMask) \
    X(vkCmdSetStencilReference) \
    X(vkCmdSetBlendConstants) \
    X(vkCmdDraw) \
    X(vkCmdDrawIndexed) \
    X(vkCmdCopyBufferToImage) \
    X(vkCmdCopyImageToBuffer) \
    X(vkCmdClearColorImage)

#define DECL_VK_FN(fn) static PFN_##fn p_##fn = NULL;
VK_GLOBAL_FUNCS(DECL_VK_FN)
VK_INST_FUNCS(DECL_VK_FN)
VK_DEV_FUNCS(DECL_VK_FN)
#undef DECL_VK_FN

static int vk_load_global(void) {
    g_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
    if (!g_vkGetInstanceProcAddr) {
        fprintf(stderr, "vk: SDL_Vulkan_GetVkGetInstanceProcAddr failed: %s\n", SDL_GetError());
        return -1;
    }
#define LOAD_G(fn) p_##fn = (PFN_##fn)g_vkGetInstanceProcAddr(NULL, #fn); \
    if (!p_##fn) { fprintf(stderr, "vk: missing global proc %s\n", #fn); return -1; }
    VK_GLOBAL_FUNCS(LOAD_G)
#undef LOAD_G
    return 0;
}

static int vk_load_instance(VkInstance inst) {
#define LOAD_I(fn) p_##fn = (PFN_##fn)g_vkGetInstanceProcAddr(inst, #fn); \
    if (!p_##fn) { fprintf(stderr, "vk: missing instance proc %s\n", #fn); return -1; }
    VK_INST_FUNCS(LOAD_I)
#undef LOAD_I
    return 0;
}

static int vk_load_device(VkDevice dev) {
#define LOAD_D(fn) p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(dev, #fn); \
    if (!p_##fn) { fprintf(stderr, "vk: missing device proc %s\n", #fn); return -1; }
    VK_DEV_FUNCS(LOAD_D)
#undef LOAD_D
    return 0;
}

/* ---- helpers & timing --------------------------------------------------- */

static inline uint64_t vk_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

#if defined(__aarch64__)
__attribute__((target("+crc")))
static inline uint32_t fnv1a_32(const uint8_t *data, uint32_t len) {
    uint32_t h = 0xFFFFFFFFu;
    uint32_t i = 0;
    for (; i + 16u <= len; i += 16u) {
        uint64_t w0, w1;
        memcpy(&w0, data + i, 8);
        memcpy(&w1, data + i + 8, 8);
        __asm__("crc32x %w0, %w0, %x1\n\t"
                "crc32x %w0, %w0, %x2"
                : "+r"(h) : "r"(w0), "r"(w1));
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w0;
        memcpy(&w0, data + i, 8);
        __asm__("crc32x %w0, %w0, %x1" : "+r"(h) : "r"(w0));
    }
    if (i + 4u <= len) {
        uint32_t w0;
        memcpy(&w0, data + i, 4);
        __asm__("crc32w %w0, %w0, %w1" : "+r"(h) : "r"(w0));
        i += 4u;
    }
    for (; i < len; i++) {
        uint32_t b = data[i];
        __asm__("crc32b %w0, %w0, %w1" : "+r"(h) : "r"(b));
    }
    return h ? h : 1u;
}
#else
static inline uint32_t fnv1a_32(const uint8_t *data, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}
#endif

/* ---- constants & shared staging types ----------------------------------- */

#define VK_MAX_FRAMES_IN_FLIGHT 1
#define VK_MAX_SWAP_IMAGES      6
#define VK_MT_MAX               14
#define VK_FBO_SLOTS            8
#define VK_TEX_CACHE_SLOTS      2048
#define VK_TEX_HASH_BUCKETS     4096
#define VK_PIPE_CACHE_MAX       256
#define VK_MT_DESC_PER_FRAME    512
#define VK_VBUF_BYTES           (12u * 1024u * 1024u)  /* 12 MB = 393k verts */
#define VK_RAW_VBUF_BYTES       (6u * 1024u * 1024u)   /* 6 MB = 174k raw verts */
#define VK_RAW_IBUF_BYTES       (1u * 1024u * 1024u)   /* 1 MB = 524k uint16 idxs */
#define VK_RAW_UBO_MAX          2048u                  /* 2048 x 768B = 1.5 MB */
#define VK_TEX_STAGING_BYTES    (8u * 1024u * 1024u)   /* 8 MB staging */
#define VK_TEX_SLAB_BYTES       (4u * 1024u * 1024u)   /* 4 MB GPU slabs */
#define VK_TEX_MAX_SLABS        64

typedef struct {
    float    x, y, z;
    uint32_t rgba;
    float    u, v, q;
    float    fog;
} vk_vert; /* 32 bytes */

typedef struct {
    float    x, y, z;
    uint32_t rgba;
    float    u, v;
    int8_t   nx, ny, nz, _npad;
} vk_raw_vert; /* 28 bytes (float pos/uv fallback) */

typedef struct {
    int16_t  x, y, z, _ppad;    /*  8 B: VK_FORMAT_R16G16B16A16_SNORM (zero CPU float conv!) */
    uint32_t rgba;              /*  4 B: VK_FORMAT_R8G8B8A8_UNORM */
    uint16_t u, v;              /*  4 B: VK_FORMAT_R16G16_UNORM (zero CPU float conv!) */
    int8_t   nx, ny, nz, _npad; /*  4 B: VK_FORMAT_R8G8B8A8_SNORM */
} vk_raw_vert16; /* 20 bytes (-29% GPU bandwidth & CPU copy) */
_Static_assert(sizeof(vk_raw_vert16) == 20, "vk_raw_vert16 must be 20 bytes");

typedef struct {
    float   mvp[16];
    float   wv_z[4];
    float   uv_xform[4];
    float   scales_fog[4];
    int32_t modes[4];
    float   world_c0[4];
    float   world_c1[4];
    float   world_c2[4];
    float   tmat[12];
    float   env_lu[4];
    float   env_lv[4];
    float   mat_emis[4];
    float   mat_amb[4];
    float   mat_diff[4];
    float   mat_spec[4];
    float   lt_global_amb[4];
    int32_t lt_on[4];
    int32_t lt_type[4];
    int32_t lt_comp[4];
    float   lt_pos[16];
    float   lt_dir[16];
    float   lt_att[16];
    float   lt_amb[16];
    float   lt_diff[16];
    float   lt_spec[16];
} vk_raw_ubo; /* 768 bytes (3 * 256, aligned for dynamic UBO) */

_Static_assert(sizeof(vk_raw_ubo) == 768, "vk_raw_ubo must be 768 bytes (std140 + 256B aligned)");

typedef struct {
    uint32_t tex_addr;
    int      tex_w, tex_h, tex_bw, tex_fmt;
    int      tex_swizzle, tex_clamp_u, tex_clamp_v;
    uint32_t clut_offset, clut_len, clut_hash, data_hash;
    int      clut_fmt, clut_shift, clut_mask, clut_start;
} vk_mt_slot;

typedef struct {
    uint32_t       target_addr;
    uint8_t        prim_topo;   /* 0=TRIS, 1=LINES, 2=POINTS */
    uint8_t        mt_count;    /* 0=single-tex, 2..14=multi-tex */
    uint16_t       mt_start;
    uint32_t       first_vert;
    uint32_t       vert_count;
    psp_draw_state st;
    uint32_t       clut_offset;
    uint32_t       clut_len;
    uint32_t       clut_hash;
    uint32_t       data_hash;
    uint8_t        is_raw;
    uint8_t        is_raw16;
    uint8_t        opaque_alpha;
    uint8_t        raw_lit;
    uint16_t       xform_idx;
    uint32_t       raw_vbase;
    uint32_t       raw_first_idx;
} vk_cmd;

typedef struct {
    vk_vert    *verts;
    uint32_t    vert_count, vert_cap;
    vk_raw_vert *raw_verts;
    uint32_t    raw_vert_count, raw_vert_cap;
    vk_raw_vert16 *raw16_verts;
    uint32_t    raw16_vert_count, raw16_vert_cap;
    uint16_t   *raw_idxs;
    uint32_t    raw_idx_count, raw_idx_cap;
    vk_raw_ubo *raw_ubos;
    uint32_t    raw_ubo_count, raw_ubo_cap;
    vk_cmd     *cmds;
    uint32_t    cmd_count, cmd_cap;
    uint8_t    *cluts;
    uint32_t    clut_bytes, clut_cap;
    vk_mt_slot *mt_slots;
    uint32_t    mt_count, mt_cap;
    uint32_t    disp_addr;
    uint8_t    *fmv_buf;
    uint32_t    fmv_tex_addr;
    int         fmv_valid;
} vk_frame_list;

typedef struct {
    float fbo_uv[4];     /* xy = scale, zw = offset */
    float fog_col_en[4]; /* rgb = fog_color, w = fog_enable */
    float tex_env_at[4]; /* rgb = tex_env, w = 0 */
    int32_t flags[4];    /* x = tex_func, y = tex_alpha, z = tex_double, w = atest_packed */
} vk_push_const; /* 64 bytes */

/* ---- Vulkan core state -------------------------------------------------- */

static SDL_Window      *g_window = NULL;
static SDL_GameController *g_gamepad = NULL;
static SDL_Joystick    *g_joystick = NULL;
static int              g_window_w = 640, g_window_h = 480;
static int              g_viewport_x = 0, g_viewport_y = 0;
static int              g_viewport_w = 640, g_viewport_h = 480;
static int              g_fbo_w = 640, g_fbo_h = 480;

static VkInstance       g_inst = VK_NULL_HANDLE;
static VkSurfaceKHR     g_surface = VK_NULL_HANDLE;
static VkPhysicalDevice g_phys = VK_NULL_HANDLE;
static VkDevice         g_dev = VK_NULL_HANDLE;
static VkQueue          g_queue = VK_NULL_HANDLE;
static uint32_t         g_queue_family = 0;
static VkPhysicalDeviceMemoryProperties g_mem_props;
static VkFormat         g_depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
static VkFormat         g_pp_fmt = VK_FORMAT_R5G6B5_UNORM_PACK16;
static float            g_max_aniso = 1.0f;

static VkSwapchainKHR   g_swapchain = VK_NULL_HANDLE;
static VkFormat         g_swap_fmt = VK_FORMAT_B8G8R8A8_UNORM;
static VkExtent2D       g_swap_extent = { 640, 480 };
static uint32_t         g_swap_count = 0;
static VkImage          g_swap_imgs[VK_MAX_SWAP_IMAGES];
static VkImageView      g_swap_views[VK_MAX_SWAP_IMAGES];
static VkImageLayout    g_swap_layouts[VK_MAX_SWAP_IMAGES];

/* Samplers: [clamp_u][clamp_v] + 3 anisotropy tiers (1x/2x/4x) + linear clamp for FBOs */
static VkSampler        g_samplers[2][2];
static VkSampler        g_samplers_aniso[3][2][2];
static volatile int     g_aniso_dirty = 0;
static VkSampler        g_fbo_sampler = VK_NULL_HANDLE;

/* Live FN dev/graphics/audio/log submenu state & cross-module config hooks */
mc3_dev_cfg             g_mc3_cfg;
volatile int            g_mc3_audio_mute   = 0;
volatile int            g_mc3_lighting_en  = 1;
volatile int            g_mc3_aabb_cull_en = 1;
static int              g_mc3_menu_open    = 0;
static int              g_mc3_menu_tab     = 0; /* 0=GRAFICOS, 1=AUDIO, 2=LOG/HUD, 3=DEV/ADV */
static int              g_mc3_menu_cur     = 0;
static uint32_t         g_mc3_menu_toast_frames = 0;
static char             g_mc3_menu_toast[64] = {0};

/* Zero-float-conversion bare-metal AArch64 inline-ASM unpackers for 20-byte vk_raw_vert16
 * (SNORM16 pos + UNORM16 uv + UNORM8 rgba + SNORM8 nrm): pure integer loads/stores + prfm! */
#if defined(__aarch64__)
static inline void vk_unpack_raw16_p2t2c0_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    uint32_t nrm_z = 0x007F0000u; /* nx=0, ny=0, nz=127, pad=0 */
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"                 /* int16 x, y */
        "ldrh  w9, [%[sp], #4]\n\t"             /* int16 z */
        "orr   w9, w9, %w[xhi]\n\t"             /* pack uint16 xform_idx in _ppad */
        "ldr   w10, [%[st]]\n\t"                /* uint16 u, v */
        "stp   w8, w9, [%[dst], #0]\n\t"        /* dst->x, y, z, _ppad */
        "stp   %w[rgba], w10, [%[dst], #8]\n\t" /* dst->rgba, u, v */
        "str   %w[nrm], [%[dst], #16]\n\t"      /* dst->nx, ny, nz, _npad */
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t2c0n1_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int no, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_nrm = src + no;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldr   w10, [%[st]]\n\t"
        "ldrh  w11, [%[sn]]\n\t"
        "ldrb  w12, [%[sn], #2]\n\t"
        "orr   w11, w11, w12, lsl #16\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   %w[rgba], w10, [%[dst], #8]\n\t"
        "str   w11, [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sn], %[sn], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sn] "+r"(sp_nrm), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t2c7_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int co, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_col = src + co;
    uint32_t nrm_z = 0x007F0000u;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldr   w10, [%[st]]\n\t"
        "ldr   w11, [%[sc]]\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   w11, w10, [%[dst], #8]\n\t"
        "str   %w[nrm], [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sc], %[sc], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sc] "+r"(sp_col), [cnt] "+r"(cnt)
        : [str] "r"(str64), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t2c7n1_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int co, int no, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_col = src + co;
    const uint8_t *sp_nrm = src + no;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldr   w10, [%[st]]\n\t"
        "ldr   w11, [%[sc]]\n\t"
        "ldrh  w12, [%[sn]]\n\t"
        "ldrb  w13, [%[sn], #2]\n\t"
        "orr   w12, w12, w13, lsl #16\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   w11, w10, [%[dst], #8]\n\t"
        "str   w12, [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sc], %[sc], %[str]\n\t"
        "add   %[sn], %[sn], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sc] "+r"(sp_col), [sn] "+r"(sp_nrm), [cnt] "+r"(cnt)
        : [str] "r"(str64), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "w13", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t2c0n2_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int no, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_nrm = src + no;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldr   w10, [%[st]]\n\t"
        "ldrb  w11, [%[sn], #1]\n\t"
        "ldrb  w12, [%[sn], #3]\n\t"
        "ldrb  w13, [%[sn], #5]\n\t"
        "orr   w11, w11, w12, lsl #8\n\t"
        "orr   w11, w11, w13, lsl #16\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   %w[rgba], w10, [%[dst], #8]\n\t"
        "str   w11, [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sn], %[sn], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sn] "+r"(sp_nrm), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "w13", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t1c0_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    uint32_t nrm_z = 0x007F0000u;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldrb  w10, [%[st]]\n\t"
        "ldrb  w11, [%[st], #1]\n\t"
        "orr   w10, w10, w11, lsl #16\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   %w[rgba], w10, [%[dst], #8]\n\t"
        "str   %w[nrm], [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t1c7_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int co, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_col = src + co;
    uint32_t nrm_z = 0x007F0000u;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldrb  w10, [%[st]]\n\t"
        "ldrb  w11, [%[st], #1]\n\t"
        "orr   w10, w10, w11, lsl #16\n\t"
        "ldr   w12, [%[sc]]\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   w12, w10, [%[dst], #8]\n\t"
        "str   %w[nrm], [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sc], %[sc], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sc] "+r"(sp_col), [cnt] "+r"(cnt)
        : [str] "r"(str64), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t1c4_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int co, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_col = src + co;
    uint32_t nrm_z = 0x007F0000u;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldrb  w10, [%[st]]\n\t"
        "ldrb  w11, [%[st], #1]\n\t"
        "orr   w10, w10, w11, lsl #16\n\t"
        "ldrh  w11, [%[sc]]\n\t"
        "ubfx  w12, w11, #0, #5\n\t"
        "lsl   w13, w12, #3\n\t"
        "orr   w12, w13, w12, lsr #2\n\t"
        "ubfx  w13, w11, #5, #6\n\t"
        "lsl   w14, w13, #2\n\t"
        "orr   w13, w14, w13, lsr #4\n\t"
        "orr   w12, w12, w13, lsl #8\n\t"
        "ubfx  w13, w11, #11, #5\n\t"
        "lsl   w14, w13, #3\n\t"
        "orr   w13, w14, w13, lsr #2\n\t"
        "orr   w12, w12, w13, lsl #16\n\t"
        "orr   w12, w12, #0xFF000000\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   w12, w10, [%[dst], #8]\n\t"
        "str   %w[nrm], [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sc], %[sc], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sc] "+r"(sp_col), [cnt] "+r"(cnt)
        : [str] "r"(str64), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "w13", "w14", "cc", "memory");
}

static inline void vk_unpack_raw16_p1t1c0n1_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int no, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_nrm = src + no;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldrsb w8, [%[sp]]\n\t"
        "ldrsb w9, [%[sp], #1]\n\t"
        "bfi   w8, w9, #16, #16\n\t"
        "ldrsb w9, [%[sp], #2]\n\t"
        "and   w9, w9, #0xFFFF\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "ldrb  w10, [%[st]]\n\t"
        "ldrb  w11, [%[st], #1]\n\t"
        "orr   w10, w10, w11, lsl #16\n\t"
        "ldrh  w11, [%[sn]]\n\t"
        "ldrb  w12, [%[sn], #2]\n\t"
        "orr   w11, w11, w12, lsl #16\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   %w[rgba], w10, [%[dst], #8]\n\t"
        "str   w11, [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sn], %[sn], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sn] "+r"(sp_nrm), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [xhi] "r"(xidx_hi)
        : "w8", "w9", "w10", "w11", "w12", "cc", "memory");
}

static inline void vk_unpack_raw16_p2t0c0_asm(
    vk_raw_vert16 *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, uint32_t mat_rgba, uint32_t xidx_hi)
{
    const uint8_t *sp_pos = src + po;
    uint32_t nrm_z = 0x007F0000u;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   w8, [%[sp]]\n\t"
        "ldrh  w9, [%[sp], #4]\n\t"
        "orr   w9, w9, %w[xhi]\n\t"
        "stp   w8, w9, [%[dst], #0]\n\t"
        "stp   %w[rgba], wzr, [%[dst], #8]\n\t"
        "str   %w[nrm], [%[dst], #16]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[dst], %[dst], #20\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [nrm] "r"(nrm_z), [xhi] "r"(xidx_hi)
        : "w8", "w9", "cc", "memory");
}
#endif

/* Bare-metal AArch64 inline-assembly vertex unpacker for MC3's hottest raw format
 * (pfmt=2 int16x3 pos, tfmt=2 uint16x2 uv, cfmt=0 material color, unlit).
 * Zero stack spills on in-order Cortex-A35: 100% register-to-register NEON + prfm. */
#if defined(__aarch64__)
static inline void vk_unpack_raw_p2t2c0_neon_asm(
    vk_raw_vert *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, uint32_t mat_rgba)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    uint32_t nrm_z = 0x007F0000u; /* nx=0, ny=0, nz=127, pad=0 */
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   s0, [%[sp]]\n\t"              /* int16 x, y */
        "ldrsh w8, [%[sp], #4]\n\t"          /* int16 z */
        "ldr   s1, [%[st]]\n\t"              /* uint16 u, v */
        "sxtl  v0.4s, v0.4h\n\t"             /* int32 x, y */
        "scvtf v0.4s, v0.4s\n\t"             /* float x, y */
        "scvtf s2, w8\n\t"                   /* float z */
        "uxtl  v1.4s, v1.4h\n\t"             /* uint32 u, v */
        "ucvtf v1.4s, v1.4s\n\t"             /* float u, v */
        "str   d0, [%[dst], #0]\n\t"         /* dst->x, y */
        "str   s2, [%[dst], #8]\n\t"         /* dst->z */
        "str   %w[rgba], [%[dst], #12]\n\t"  /* dst->rgba */
        "str   d1, [%[dst], #16]\n\t"        /* dst->u, v */
        "str   %w[nrm], [%[dst], #24]\n\t"   /* dst->nx,ny,nz,pad */
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[dst], %[dst], #28\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba), [nrm] "r"(nrm_z)
        : "w8", "v0", "v1", "v2", "cc", "memory");
}

static inline void vk_unpack_raw_p2t2c0n1_neon_asm(
    vk_raw_vert *dst, const uint8_t *src, uint32_t nverts,
    uint32_t stride, int po, int to, int no, uint32_t mat_rgba)
{
    const uint8_t *sp_pos = src + po;
    const uint8_t *sp_tex = src + to;
    const uint8_t *sp_nrm = src + no;
    uint64_t str64 = (uint64_t)stride;
    uint64_t cnt = (uint64_t)nverts;
    __asm__ volatile(
        "1:\n\t"
        "prfm  pldl1keep, [%[sp], #128]\n\t"
        "ldr   s0, [%[sp]]\n\t"
        "ldrsh w8, [%[sp], #4]\n\t"
        "ldr   s1, [%[st]]\n\t"
        "ldrh  w9, [%[sn]]\n\t"
        "ldrb  w10, [%[sn], #2]\n\t"
        "sxtl  v0.4s, v0.4h\n\t"
        "scvtf v0.4s, v0.4s\n\t"
        "scvtf s2, w8\n\t"
        "uxtl  v1.4s, v1.4h\n\t"
        "ucvtf v1.4s, v1.4s\n\t"
        "orr   w9, w9, w10, lsl #16\n\t"
        "str   d0, [%[dst], #0]\n\t"
        "str   s2, [%[dst], #8]\n\t"
        "str   %w[rgba], [%[dst], #12]\n\t"
        "str   d1, [%[dst], #16]\n\t"
        "str   w9, [%[dst], #24]\n\t"
        "add   %[sp], %[sp], %[str]\n\t"
        "add   %[st], %[st], %[str]\n\t"
        "add   %[sn], %[sn], %[str]\n\t"
        "add   %[dst], %[dst], #28\n\t"
        "subs  %[cnt], %[cnt], #1\n\t"
        "b.ne  1b\n\t"
        : [dst] "+r"(dst), [sp] "+r"(sp_pos), [st] "+r"(sp_tex), [sn] "+r"(sp_nrm), [cnt] "+r"(cnt)
        : [str] "r"(str64), [rgba] "r"(mat_rgba)
        : "w8", "w9", "w10", "v0", "v1", "v2", "cc", "memory");
}
#endif

/* Descriptor layouts & pools */
static VkDescriptorSetLayout g_dsl_tex1 = VK_NULL_HANDLE;
static VkDescriptorSetLayout g_dsl_mt   = VK_NULL_HANDLE;
static VkDescriptorSetLayout g_dsl_ubo  = VK_NULL_HANDLE;
static VkPipelineLayout      g_pl_tex1  = VK_NULL_HANDLE;
static VkPipelineLayout      g_pl_mt     = VK_NULL_HANDLE;
static VkPipelineLayout      g_pl_raw    = VK_NULL_HANDLE;
static VkPipelineLayout      g_pl_raw_mt = VK_NULL_HANDLE;
static VkDescriptorPool      g_tex1_pool = VK_NULL_HANDLE;
static VkDescriptorPool      g_ubo_pool  = VK_NULL_HANDLE;

/* Shader modules */
enum {
    VK_SH_NOTEX = 0,
    VK_SH_TEX1,
    VK_SH_MT,
    VK_SH_ATEST_TEX1,
    VK_SH_ATEST_MT,
    VK_SH_COUNT
};
static VkShaderModule g_sm_vs_simple    = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_mt        = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw_unlit      = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw_lit        = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw16_unlit    = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw16_lit      = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw16_unlit_mt = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_raw16_lit_mt   = VK_NULL_HANDLE;
static VkShaderModule g_sm_fs[VK_SH_COUNT];
static VkShaderModule g_sm_vs_quad   = VK_NULL_HANDLE;
static VkShaderModule g_sm_fs_quad   = VK_NULL_HANDLE;
static VkShaderModule g_sm_vs_hud    = VK_NULL_HANDLE;
static VkShaderModule g_sm_fs_hud    = VK_NULL_HANDLE;
static VkPipeline     g_quad_pipe_swap = VK_NULL_HANDLE;
static VkPipeline     g_quad_pipe_565  = VK_NULL_HANDLE;
static VkPipeline     g_quad_pipe_rgba = VK_NULL_HANDLE;
static VkPipeline     g_hud_pipe       = VK_NULL_HANDLE;
static VkSampler      g_hud_sampler    = VK_NULL_HANDLE;
static VkImage        g_hud_img        = VK_NULL_HANDLE;
static VkDeviceMemory g_hud_mem        = VK_NULL_HANDLE;
static VkImageView    g_hud_view       = VK_NULL_HANDLE;
static VkDescriptorSet g_hud_ds        = VK_NULL_HANDLE;
static VkBuffer       g_hud_vbuf       = VK_NULL_HANDLE;
static VkDeviceMemory g_hud_vbuf_mem   = VK_NULL_HANDLE;
static void          *g_hud_vbuf_mapped = NULL;
static int            g_vk_hud_enabled = 1;
extern const uint8_t  mc3_hud_font_5x7[95][5];

/* Per-frame-in-flight resources */
typedef struct {
    VkCommandPool    cmd_pool;
    VkCommandBuffer  cmd;
    VkSemaphore      sem_avail;
    VkSemaphore      sem_done;
    VkFence          fence;
    VkBuffer         vbuf;
    VkDeviceMemory   vbuf_mem;
    void            *vbuf_mapped;
    VkBuffer         raw_vbuf;
    VkDeviceMemory   raw_vbuf_mem;
    void            *raw_vbuf_mapped;
    VkBuffer         raw16_vbuf;
    VkDeviceMemory   raw16_vbuf_mem;
    void            *raw16_vbuf_mapped;
    VkBuffer         raw_ibuf;
    VkDeviceMemory   raw_ibuf_mem;
    void            *raw_ibuf_mapped;
    VkBuffer         raw_ubuf;
    VkDeviceMemory   raw_ubuf_mem;
    void            *raw_ubuf_mapped;
    VkDescriptorSet  ubo_ds;
    VkDescriptorPool mt_pool;
    VkBuffer         stg_buf;
    VkDeviceMemory   stg_mem;
    uint8_t         *stg_mapped;
} vk_frame_res;

static vk_frame_res g_frames[VK_MAX_FRAMES_IN_FLIGHT];
static uint32_t     g_cur_frame = 0;

/* Staging buffer for texture uploads + PPM readback */
static VkBuffer       g_stg_buf = VK_NULL_HANDLE;
static VkDeviceMemory g_stg_mem = VK_NULL_HANDLE;
static uint8_t       *g_stg_mapped = NULL;
static uint32_t       g_stg_off = 0;

/* Fallback 1x1 white texture */
static VkImage         g_white_img = VK_NULL_HANDLE;
static VkDeviceMemory  g_white_mem = VK_NULL_HANDLE;
static VkImageView     g_white_view = VK_NULL_HANDLE;
static VkDescriptorSet g_white_ds = VK_NULL_HANDLE;

/* Software framebuffer upload texture (for non-GE frames like boot logos) */
static VkImage         g_fb_img = VK_NULL_HANDLE;
static VkDeviceMemory  g_fb_mem = VK_NULL_HANDLE;
static VkImageView     g_fb_view = VK_NULL_HANDLE;
static VkDescriptorSet g_fb_ds = VK_NULL_HANDLE;
static VkImageLayout   g_fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;

/* FMV 512x512 dynamic texture */
static VkImage         g_fmv_img = VK_NULL_HANDLE;
static VkDeviceMemory  g_fmv_mem = VK_NULL_HANDLE;
static VkImageView     g_fmv_view = VK_NULL_HANDLE;
static VkDescriptorSet g_fmv_ds = VK_NULL_HANDLE;
static VkImageLayout   g_fmv_layout = VK_IMAGE_LAYOUT_UNDEFINED;

/* FBO slots */
typedef struct {
    int             valid;
    int             has_ge_draws;
    int             is_pp;
    int             w, h;
    uint32_t        target_off;
    VkFormat        color_fmt;
    VkImage         color_img;
    VkDeviceMemory  color_mem;
    VkImageView     color_view;
    VkDescriptorSet color_ds;
    VkImageLayout   color_layout;
    VkImage         scratch_img;
    VkDeviceMemory  scratch_mem;
    VkImageView     scratch_view;
    VkDescriptorSet scratch_ds;
    VkImageLayout   scratch_layout;
    VkImage         depth_img;
    VkDeviceMemory  depth_mem;
    VkImageView     depth_view;
    VkImageLayout   depth_layout;
} vk_fbo_slot;

static vk_fbo_slot g_fbos[VK_FBO_SLOTS];
static vk_fbo_slot *g_last_fbo = NULL;
static uint32_t g_tex_slots_used = 0;

/* Texture slab allocator */
typedef struct {
    VkDeviceMemory mem;
    uint32_t       mem_type;
    VkDeviceSize   offset;
    VkDeviceSize   size;
} vk_mem_slab;

static vk_mem_slab g_tex_slabs[VK_TEX_MAX_SLABS];
static int         g_tex_slab_count = 0;

/* Texture cache */
typedef struct {
    int             valid;
    uint64_t        last_used;
    uint32_t        tex_addr;
    int             tex_w, tex_h, tex_bw, tex_fmt;
    int             tex_swizzle;
    uint32_t        clut_hash, data_hash;
    int             clut_fmt, clut_shift, clut_mask, clut_start;
    uint32_t        bucket;
    int             hash_next;
    VkImage         img;
    VkDeviceMemory  mem;
    VkImageView     view;
    VkDescriptorSet ds[2][2]; /* [clamp_u][clamp_v] pre-baked */
    int             mip_levels;
} vk_tex_entry;

static vk_tex_entry g_tex_cache[VK_TEX_CACHE_SLOTS];
static int          g_tex_buckets[VK_TEX_HASH_BUCKETS];
static uint64_t     g_tex_lru_tick = 0;
static uint32_t     g_exec_tex_hits = 0, g_exec_tex_misses = 0;
static uint64_t     g_exec_tex_up_us = 0;

/* Pipeline cache */
typedef struct {
    uint64_t   key;
    VkPipeline pipe;
} vk_pipe_entry;

static vk_pipe_entry g_pipe_cache[VK_PIPE_CACHE_MAX];
static int           g_pipe_count = 0;
static VkPipelineCache g_vk_pcache = VK_NULL_HANDLE;

/* Double-buffered frame lists & stage_worker */
static vk_frame_list   g_stage, g_front, g_exec;
static pthread_mutex_t g_vram_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_frame_cond = PTHREAD_COND_INITIALIZER;
static int             g_front_ready = 0;
static int             g_front_has_cmds = 0;
static int             g_ever_had_ge_draws = 0;
static uint32_t        g_fb_addr = 0;
static uint32_t        g_fb_stride = 512;
static int             g_fb_fmt = PSP_TPSM_8888;
static uint32_t        g_upload_buf[480 * 272];
static uint32_t        g_front_pixels[480 * 272];

/* GPU profiling counters */
static int      g_gpu_prof_en = -1;
static uint64_t g_gp_vbo_us = 0, g_gp_draw_us = 0, g_gp_submit_us = 0;
static uint32_t g_gp_fbo_cnt = 0, g_gp_pipe_cnt = 0;
static uint32_t g_gp_sh_t1 = 0, g_gp_sh_mt = 0, g_gp_sh_nt = 0, g_gp_sh_at = 0;
static uint64_t g_rp_calls = 0, g_rp_vhits = 0, g_rp_fbv = 0, g_rp_unp_us = 0, g_rp_idx_us = 0, g_rp_ubo_us = 0, g_rp_hash_us = 0, g_rp_cmd_us = 0, g_rp_frames = 0;
static uint32_t g_rp_fb_vtype = 0, g_rp_fb_nrm = 0;

/* ---- memory helpers ----------------------------------------------------- */

static uint32_t vk_find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (g_mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
        if (type_bits & (1u << i)) return i;
    }
    return 0;
}

static int vk_alloc_tex_slab(const VkMemoryRequirements *req, VkDeviceMemory *out_mem, VkDeviceSize *out_off) {
    uint32_t mt = vk_find_mem_type(req->memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceSize align = req->alignment ? req->alignment : 256;
    for (int i = 0; i < g_tex_slab_count; i++) {
        if (g_tex_slabs[i].mem_type != mt) continue;
        VkDeviceSize aligned = (g_tex_slabs[i].offset + align - 1) & ~(align - 1);
        if (aligned + req->size <= g_tex_slabs[i].size) {
            *out_mem = g_tex_slabs[i].mem;
            *out_off = aligned;
            g_tex_slabs[i].offset = aligned + req->size;
            return 0;
        }
    }
    if (g_tex_slab_count >= VK_TEX_MAX_SLABS) return -1;
    VkDeviceSize slab_sz = (req->size > VK_TEX_SLAB_BYTES) ? req->size : VK_TEX_SLAB_BYTES;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = slab_sz;
    ai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (p_vkAllocateMemory(g_dev, &ai, NULL, &mem) != VK_SUCCESS) return -1;
    vk_mem_slab *s = &g_tex_slabs[g_tex_slab_count++];
    s->mem = mem;
    s->mem_type = mt;
    s->size = slab_sz;
    s->offset = req->size;
    *out_mem = mem;
    *out_off = 0;
    return 0;
}

static void vk_transition_image(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                                uint32_t mip_levels, VkImageLayout old_l, VkImageLayout new_l) {
    if (old_l == new_l) return;
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.baseMipLevel = 0;
    b.subresourceRange.levelCount = mip_levels;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount = 1;

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    switch (old_l) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        b.srcAccessMask = 0;
        src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        break;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        b.srcAccessMask = 0;
        src_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        break;
    default:
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        break;
    }
    switch (new_l) {
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        break;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        b.dstAccessMask = 0;
        dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        break;
    default:
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        break;
    }
    p_vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkDescriptorSet vk_alloc_tex1_ds(VkImageView view, VkSampler samp) {
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = g_tex1_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_dsl_tex1;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (p_vkAllocateDescriptorSets(g_dev, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii = { samp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    w.dstSet = ds;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    p_vkUpdateDescriptorSets(g_dev, 1, &w, 0, NULL);
    return ds;
}

static void vk_update_viewport(int w, int h) {
    g_window_w = w;
    g_window_h = h;
    const char *asp = getenv("MC3_ASPECT");
    if (asp && strcmp(asp, "4:3") == 0) {
        float ca = 4.0f / 3.0f;
        float wa = (float)w / (float)h;
        if (wa > ca) {
            g_viewport_h = h;
            g_viewport_w = (int)(g_viewport_h * ca + 0.5f);
            g_viewport_x = (w - g_viewport_w) / 2;
            g_viewport_y = 0;
        } else {
            g_viewport_w = w;
            g_viewport_h = (int)(g_viewport_w / ca + 0.5f);
            g_viewport_x = 0;
            g_viewport_y = (h - g_viewport_h) / 2;
        }
    } else if (w * 272 < h * 480 && !getenv("MC3_LETTERBOX")) {
        g_viewport_x = 0; g_viewport_y = 0;
        g_viewport_w = w; g_viewport_h = h;
    } else {
        float ca = 480.0f / 272.0f;
        float wa = (float)w / (float)h;
        if (wa > ca) {
            g_viewport_h = h;
            g_viewport_w = (int)(g_viewport_h * ca + 0.5f);
            g_viewport_x = (w - g_viewport_w) / 2;
            g_viewport_y = 0;
        } else {
            g_viewport_w = w;
            g_viewport_h = (int)(g_viewport_w / ca + 0.5f);
            g_viewport_x = 0;
            g_viewport_y = (h - g_viewport_h) / 2;
        }
    }
    if (g_viewport_w > 0 && g_viewport_h > 0) {
        psp_ge_set_aspect((float)g_viewport_w / (float)g_viewport_h);
    }
}

/* ---- FBOs & texture cache ----------------------------------------------- */

static int vk_create_image_2d(int w, int h, VkFormat fmt, VkImageUsageFlags usage,
                              VkImageAspectFlags aspect, uint32_t mips, int use_slab,
                              VkImage *out_img, VkDeviceMemory *out_mem, VkImageView *out_view) {
    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent.width = (uint32_t)w;
    ci.extent.height = (uint32_t)h;
    ci.extent.depth = 1;
    ci.mipLevels = mips;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (p_vkCreateImage(g_dev, &ci, NULL, out_img) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    p_vkGetImageMemoryRequirements(g_dev, *out_img, &req);
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize off = 0;
    if (use_slab) {
        if (vk_alloc_tex_slab(&req, &mem, &off) != 0) {
            p_vkDestroyImage(g_dev, *out_img, NULL);
            *out_img = VK_NULL_HANDLE;
            return -1;
        }
        if (out_mem) *out_mem = VK_NULL_HANDLE; /* slab-owned */
    } else {
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (p_vkAllocateMemory(g_dev, &ai, NULL, &mem) != VK_SUCCESS) {
            p_vkDestroyImage(g_dev, *out_img, NULL);
            *out_img = VK_NULL_HANDLE;
            return -1;
        }
        if (out_mem) *out_mem = mem;
    }
    p_vkBindImageMemory(g_dev, *out_img, mem, off);

    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vi.image = *out_img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange.aspectMask = aspect;
    vi.subresourceRange.baseMipLevel = 0;
    vi.subresourceRange.levelCount = mips;
    vi.subresourceRange.baseArrayLayer = 0;
    vi.subresourceRange.layerCount = 1;
    if (p_vkCreateImageView(g_dev, &vi, NULL, out_view) != VK_SUCCESS) {
        p_vkDestroyImage(g_dev, *out_img, NULL);
        *out_img = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

static vk_fbo_slot *vk_get_fbo(uint32_t target_off, int create) {
    for (int i = 0; i < VK_FBO_SLOTS; i++) {
        if (g_fbos[i].valid && g_fbos[i].target_off == target_off)
            return &g_fbos[i];
    }
    if (!create) return NULL;
    int idx = 0;
    for (int i = 0; i < VK_FBO_SLOTS; i++) {
        if (!g_fbos[i].valid) { idx = i; break; }
    }
    vk_fbo_slot *s = &g_fbos[idx];
    if (!s->color_img) {
        int is_pp = (target_off >= 0x154000u);
        int fw = g_fbo_w, fh = g_fbo_h;
        /* Native 480x272 RGBA8888 for 0x154000 reflection map (so its 64x64 corner
         * is exact 1:1 PSP texels); 256x192 RGBA8888 for 0x156000 bloom to keep
         * Mali-G31 Vulkan host FPS locked 1:1 with guest 30 FPS. */
        if (target_off == 0x154000u) {
            if (fw > 240 && fh > 136) { fw = 240; fh = 136; }
        } else if (is_pp && fw > 256 && fh > 192) {
            fw = 256; fh = 192;
        }
        s->w = fw;
        s->h = fh;
        s->is_pp = is_pp;
        s->color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkImageUsageFlags cusage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (vk_create_image_2d(fw, fh, s->color_fmt, cusage, VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                               &s->color_img, &s->color_mem, &s->color_view) != 0) {
            return NULL;
        }
        s->color_ds = vk_alloc_tex1_ds(s->color_view, g_fbo_sampler);
        s->color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        /* Always attach depth/stencil (including 0x154000 reflection map!) so 3D
         * reflections render with proper Z-ordering instead of depthless chaos. */
        if (vk_create_image_2d(fw, fh, g_depth_fmt,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1, 0,
                               &s->depth_img, &s->depth_mem, &s->depth_view) != 0) {
            return NULL;
        }
        s->depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    s->valid = 1;
    s->target_off = target_off;
    return s;
}

#if defined(__aarch64__)
__attribute__((target("+crc")))
#endif
static uint32_t hash_tex_sample(uint32_t tex_addr, int tex_w, int tex_h, int tex_bw, int tex_fmt) {
    if (!tex_addr || tex_w <= 0 || tex_h <= 0) return 0;
    uint32_t bpp_bits = 16u;
    switch (tex_fmt) {
    case PSP_TPSM_T4: case 8: bpp_bits = 4u; break;
    case PSP_TPSM_T8: case 9: case 10: bpp_bits = 8u; break;
    case PSP_TPSM_8888: case PSP_TPSM_T32: bpp_bits = 32u; break;
    default: bpp_bits = 16u; break;
    }
    uint32_t bw = (tex_bw > 0) ? (uint32_t)tex_bw : (uint32_t)tex_w;
    uint32_t total_bytes = (uint32_t)(((uint64_t)bw * (uint64_t)tex_h * (uint64_t)bpp_bits) / 8u);
    if (total_bytes < 4u) total_bytes = 4u;
    uint32_t step = total_bytes > 64u ? (total_bytes >> 4) : 4u;
    if (step < 4u) step = 4u;
    uint32_t base = tex_addr & 0x1FFFFFFFu;
    const uint8_t *ptr = (const uint8_t *)psp_mem_ptr(base, total_bytes);
#if defined(__aarch64__)
    uint32_t h = 0xFFFFFFFFu;
    if (ptr) {
        for (uint32_t off = 0; off + 4u <= total_bytes; off += step) {
            uint32_t word;
            memcpy(&word, ptr + off, 4);
            __asm__("crc32w %w0, %w0, %w1" : "+r"(h) : "r"(word));
        }
    } else {
        for (uint32_t off = 0; off + 4u <= total_bytes; off += step) {
            uint32_t word = psp_read32(base + off);
            __asm__("crc32w %w0, %w0, %w1" : "+r"(h) : "r"(word));
        }
    }
    return h ? h : 1u;
#else
    uint32_t h = 2166136261u;
    if (ptr) {
        for (uint32_t off = 0; off + 4u <= total_bytes; off += step) {
            uint32_t word;
            memcpy(&word, ptr + off, 4);
            h ^= word;
            h *= 16777619u;
        }
    } else {
        for (uint32_t off = 0; off + 4u <= total_bytes; off += step) {
            uint32_t word = psp_read32(base + off);
            h ^= word;
            h *= 16777619u;
        }
    }
    return h ? h : 1u;
#endif
}

static inline uint32_t tex_cache_bucket(uint32_t addr, int w, int h, int fmt, uint32_t chash, uint32_t dhash) {
    uint32_t k = addr ^ ((uint32_t)w << 12) ^ ((uint32_t)h << 20) ^ ((uint32_t)fmt << 8) ^ chash ^ dhash;
    k ^= k >> 16; k *= 0x85ebca6bu; k ^= k >> 13;
    return k & (VK_TEX_HASH_BUCKETS - 1u);
}

static vk_tex_entry *vk_get_cached_tex(VkCommandBuffer upload_cmd, const vk_mt_slot *ms,
                                       const uint8_t *clut_data) {
    int w = ms->tex_w > 0 ? ms->tex_w : 1;
    int h = ms->tex_h > 0 ? ms->tex_h : 1;
    if (w > 1024) w = 1024;
    if (h > 1024) h = 1024;
    g_tex_lru_tick++;

    uint32_t b = tex_cache_bucket(ms->tex_addr, w, h, ms->tex_fmt, ms->clut_hash, ms->data_hash);
    int cur = g_tex_buckets[b];
    while (cur > 0) {
        vk_tex_entry *e = &g_tex_cache[cur - 1];
        if (e->valid &&
            e->tex_addr == ms->tex_addr &&
            e->tex_w == w && e->tex_h == h &&
            e->tex_bw == ms->tex_bw && e->tex_fmt == ms->tex_fmt &&
            e->tex_swizzle == ms->tex_swizzle &&
            e->clut_hash == ms->clut_hash &&
            e->data_hash == ms->data_hash &&
            e->clut_fmt == ms->clut_fmt &&
            e->clut_shift == ms->clut_shift &&
            e->clut_mask == ms->clut_mask &&
            e->clut_start == ms->clut_start) {
            e->last_used = g_tex_lru_tick;
            g_exec_tex_hits++;
            return e;
        }
        cur = e->hash_next;
    }

    static int free_hint = 0;
    int lru_idx = 0;
    if (free_hint < VK_TEX_CACHE_SLOTS && !g_tex_cache[free_hint].valid) {
        lru_idx = free_hint++;
    } else {
        uint64_t lru_min = UINT64_MAX;
        for (int i = 0; i < VK_TEX_CACHE_SLOTS; i++) {
            if (!g_tex_cache[i].valid) { lru_idx = i; break; }
            if (g_tex_cache[i].last_used < lru_min) {
                lru_min = g_tex_cache[i].last_used;
                lru_idx = i;
            }
        }
    }

    vk_tex_entry *slot = &g_tex_cache[lru_idx];
    int can_reuse_img = (slot->valid && slot->tex_w == w && slot->tex_h == h && slot->img != VK_NULL_HANDLE);
    if (!slot->valid) {
        g_tex_slots_used++;
    } else {
        int *pp = &g_tex_buckets[slot->bucket];
        while (*pp > 0) {
            if (*pp == lru_idx + 1) { *pp = slot->hash_next; break; }
            pp = &g_tex_cache[*pp - 1].hash_next;
        }
    }

    uint64_t t_up0 = vk_now_us();
    g_exec_tex_misses++;

    int mips = 1;
    if ((w & (w - 1)) == 0 && (h & (h - 1)) == 0 && w >= 16 && h >= 16) {
        int mw = w, mh = h;
        while (mw > 1 || mh > 1) {
            if (mw > 1) mw >>= 1;
            if (mh > 1) mh >>= 1;
            mips++;
        }
    }

    if (!can_reuse_img) {
        if (slot->view) {
            p_vkDestroyImageView(g_dev, slot->view, NULL);
            p_vkDestroyImage(g_dev, slot->img, NULL);
            if (slot->mem) { p_vkFreeMemory(g_dev, slot->mem, NULL); slot->mem = VK_NULL_HANDLE; }
            slot->view = VK_NULL_HANDLE;
            slot->img = VK_NULL_HANDLE;
        }
        /* Try fast slab first; if slabs are full (after thousands of evictions),
         * fall back to dedicated VkDeviceMemory that is freed on eviction. */
        if (vk_create_image_2d(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mips, 1,
                               &slot->img, NULL, &slot->view) != 0) {
            if (vk_create_image_2d(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mips, 0,
                                   &slot->img, &slot->mem, &slot->view) != 0) {
                return NULL;
            }
        }
        for (int cu = 0; cu < 2; cu++) {
            for (int cv = 0; cv < 2; cv++) {
                if (!slot->ds[cu][cv]) {
                    slot->ds[cu][cv] = vk_alloc_tex1_ds(slot->view, g_samplers[cu][cv]);
                } else {
                    VkDescriptorImageInfo ii = { g_samplers[cu][cv], slot->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                    VkWriteDescriptorSet wd = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
                    wd.dstSet = slot->ds[cu][cv];
                    wd.dstBinding = 0;
                    wd.descriptorCount = 1;
                    wd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    wd.pImageInfo = &ii;
                    p_vkUpdateDescriptorSets(g_dev, 1, &wd, 0, NULL);
                }
            }
        }
    }

    slot->valid = 1;
    slot->last_used = g_tex_lru_tick;
    slot->tex_addr = ms->tex_addr;
    slot->tex_w = w; slot->tex_h = h;
    slot->tex_bw = ms->tex_bw; slot->tex_fmt = ms->tex_fmt;
    slot->tex_swizzle = ms->tex_swizzle;
    slot->clut_hash = ms->clut_hash; slot->data_hash = ms->data_hash;
    slot->clut_fmt = ms->clut_fmt; slot->clut_shift = ms->clut_shift;
    slot->clut_mask = ms->clut_mask; slot->clut_start = ms->clut_start;
    slot->mip_levels = mips;
    slot->bucket = b;
    slot->hash_next = g_tex_buckets[b];
    g_tex_buckets[b] = lru_idx + 1;

    /* Decode mip 0 + software 2x2 box-filter mipmap chain straight into staging buffer. */
    uint32_t total_px = 0;
    {
        int mw = w, mh = h;
        for (int m = 0; m < mips; m++) {
            total_px += (uint32_t)(mw * mh);
            if (mw > 1) mw >>= 1;
            if (mh > 1) mh >>= 1;
        }
    }
    uint32_t need_bytes = total_px * 4u;
    uint32_t aligned_off = (g_stg_off + 15u) & ~15u;
    if (aligned_off + need_bytes > VK_TEX_STAGING_BYTES) {
        /* Staging ring full mid-frame: flush upload_cmd if needed; wrap around. */
        aligned_off = 0u;
    }

    uint32_t *mip0 = (uint32_t *)(g_stg_mapped + aligned_off);
    psp_draw_state local_st;
    memset(&local_st, 0, sizeof(local_st));
    local_st.tex_addr = ms->tex_addr;
    local_st.tex_w = ms->tex_w; local_st.tex_h = ms->tex_h;
    local_st.tex_bw = ms->tex_bw; local_st.tex_fmt = ms->tex_fmt;
    local_st.tex_swizzle = ms->tex_swizzle;
    local_st.clut_fmt = ms->clut_fmt; local_st.clut_shift = ms->clut_shift;
    local_st.clut_mask = ms->clut_mask; local_st.clut_start = ms->clut_start;
    local_st.clut = clut_data;
    for (int y = 0; y < h; y++) {
        uint32_t *row = &mip0[y * w];
        for (int x = 0; x < w; x++) row[x] = psp_tex_fetch(&local_st, x, y);
    }

    VkBufferImageCopy regions[12];
    uint32_t cur_off = aligned_off;
    int mw = w, mh = h;
    uint32_t *prev_ptr = mip0;
    for (int m = 0; m < mips; m++) {
        memset(&regions[m], 0, sizeof(regions[m]));
        regions[m].bufferOffset = cur_off;
        regions[m].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[m].imageSubresource.mipLevel = (uint32_t)m;
        regions[m].imageSubresource.layerCount = 1;
        regions[m].imageExtent.width = (uint32_t)mw;
        regions[m].imageExtent.height = (uint32_t)mh;
        regions[m].imageExtent.depth = 1;

        uint32_t *cur_ptr = (uint32_t *)(g_stg_mapped + cur_off);
        if (m > 0) {
            int pw = (w >> (m - 1)) ? (w >> (m - 1)) : 1;
            int ph = (h >> (m - 1)) ? (h >> (m - 1)) : 1;
            for (int y = 0; y < mh; y++) {
                int sy0 = y * 2, sy1 = (sy0 + 1 < ph) ? (sy0 + 1) : sy0;
                for (int x = 0; x < mw; x++) {
                    int sx0 = x * 2, sx1 = (sx0 + 1 < pw) ? (sx0 + 1) : sx0;
                    uint32_t c00 = prev_ptr[sy0 * pw + sx0];
                    uint32_t c10 = prev_ptr[sy0 * pw + sx1];
                    uint32_t c01 = prev_ptr[sy1 * pw + sx0];
                    uint32_t c11 = prev_ptr[sy1 * pw + sx1];
                    uint32_t r = ((c00 & 0xFFu) + (c10 & 0xFFu) + (c01 & 0xFFu) + (c11 & 0xFFu) + 2u) >> 2;
                    uint32_t g = (((c00 >> 8) & 0xFFu) + ((c10 >> 8) & 0xFFu) + ((c01 >> 8) & 0xFFu) + ((c11 >> 8) & 0xFFu) + 2u) >> 2;
                    uint32_t b2 = (((c00 >> 16) & 0xFFu) + ((c10 >> 16) & 0xFFu) + ((c01 >> 16) & 0xFFu) + ((c11 >> 16) & 0xFFu) + 2u) >> 2;
                    uint32_t a = (((c00 >> 24) & 0xFFu) + ((c10 >> 24) & 0xFFu) + ((c01 >> 24) & 0xFFu) + ((c11 >> 24) & 0xFFu) + 2u) >> 2;
                    cur_ptr[y * mw + x] = r | (g << 8) | (b2 << 16) | (a << 24);
                }
            }
            prev_ptr = cur_ptr;
        }
        cur_off += (uint32_t)(mw * mh) * 4u;
        if (mw > 1) mw >>= 1;
        if (mh > 1) mh >>= 1;
    }
    g_stg_off = cur_off;

    vk_transition_image(upload_cmd, slot->img, VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mips,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    p_vkCmdCopyBufferToImage(upload_cmd, g_stg_buf, slot->img,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)mips, regions);
    vk_transition_image(upload_cmd, slot->img, VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)mips,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    g_exec_tex_up_us += vk_now_us() - t_up0;
    return slot;
}

/* ---- Vulkan 1.3 pipeline cache ------------------------------------------ */

static VkBlendFactor vk_map_blend_factor(int f, int is_src, uint32_t fix) {
    switch (f) {
    case 0: return is_src ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_SRC_COLOR;
    case 1: return is_src ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 2: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 3: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 4: return VK_BLEND_FACTOR_DST_ALPHA;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 6: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 7: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 8: return VK_BLEND_FACTOR_DST_ALPHA;
    case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 10: {
        uint32_t rgb = fix & 0xFFFFFFu;
        if (rgb == 0x000000u) return VK_BLEND_FACTOR_ZERO;
        if (rgb == 0xFFFFFFu) return VK_BLEND_FACTOR_ONE;
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    }
    default: return VK_BLEND_FACTOR_ONE;
    }
}

static VkBlendOp vk_map_blend_op(int op) {
    switch (op) {
    case 1: return VK_BLEND_OP_SUBTRACT;
    case 2: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 3: return VK_BLEND_OP_MIN;
    case 4: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

static VkCompareOp vk_map_cmp(int fn) {
    switch (fn & 7) {
    case 0: return VK_COMPARE_OP_NEVER;
    case 1: return VK_COMPARE_OP_ALWAYS;
    case 2: return VK_COMPARE_OP_EQUAL;
    case 3: return VK_COMPARE_OP_NOT_EQUAL;
    case 4: return VK_COMPARE_OP_LESS;
    case 5: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 6: return VK_COMPARE_OP_GREATER;
    default: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    }
}

static VkStencilOp vk_map_stencil_op(int op) {
    switch (op & 7) {
    case 1: return VK_STENCIL_OP_ZERO;
    case 2: return VK_STENCIL_OP_REPLACE;
    case 3: return VK_STENCIL_OP_INVERT;
    case 4: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 5: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    default: return VK_STENCIL_OP_KEEP;
    }
}

static VkPipeline vk_get_pipeline(int sh_id, int blend_en, VkBlendOp bop,
                                  VkBlendFactor bsrc, VkBlendFactor bdst,
                                  uint32_t cmask, int is_pp_target, int raw_mode) {
    uint64_t key = ((uint64_t)sh_id) |
                   ((uint64_t)(blend_en ? 1 : 0) << 4) |
                   ((uint64_t)(bop & 7) << 5) |
                   ((uint64_t)(bsrc & 31) << 8) |
                   ((uint64_t)(bdst & 31) << 13) |
                   ((uint64_t)(cmask & 15) << 18) |
                   ((uint64_t)(is_pp_target ? 1 : 0) << 22) |
                   ((uint64_t)(raw_mode & 7) << 23);
    static uint64_t s_last_pkey = UINT64_MAX;
    static VkPipeline s_last_pipe = VK_NULL_HANDLE;
    if (key == s_last_pkey && s_last_pipe != VK_NULL_HANDLE) return s_last_pipe;
    for (int i = 0; i < g_pipe_count; i++) {
        if (g_pipe_cache[i].key == key) {
            s_last_pkey = key;
            s_last_pipe = g_pipe_cache[i].pipe;
            return s_last_pipe;
        }
    }

    int is_mt = (sh_id == VK_SH_MT || sh_id == VK_SH_ATEST_MT);
    int is_raw_mt = (raw_mode >= 3 && is_mt);
    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = is_raw_mt ? ((raw_mode == 4) ? g_sm_vs_raw16_lit_mt : g_sm_vs_raw16_unlit_mt) :
                       (raw_mode == 4) ? g_sm_vs_raw16_lit :
                       (raw_mode == 3) ? g_sm_vs_raw16_unlit :
                       (raw_mode == 2) ? g_sm_vs_raw_lit :
                       (raw_mode == 1) ? g_sm_vs_raw_unlit :
                       (is_mt ? g_sm_vs_mt : g_sm_vs_simple);
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = g_sm_fs[sh_id];
    stages[1].pName = "main";

    uint32_t vstride = (raw_mode >= 3) ? (uint32_t)sizeof(vk_raw_vert16) :
                       (raw_mode >= 1) ? (uint32_t)sizeof(vk_raw_vert) :
                                         (uint32_t)sizeof(vk_vert);
    VkVertexInputBindingDescription vbind = {
        0, vstride,
        VK_VERTEX_INPUT_RATE_VERTEX
    };
    VkVertexInputAttributeDescription vattr_cpu[4] = {
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        { 1, 0, VK_FORMAT_R8G8B8A8_UNORM,   12 },
        { 2, 0, VK_FORMAT_R32G32B32_SFLOAT, 16 },
        { 3, 0, VK_FORMAT_R32_SFLOAT,       28 },
    };
    VkVertexInputAttributeDescription vattr_raw[4] = {
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        { 1, 0, VK_FORMAT_R8G8B8A8_UNORM,   12 },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT,    16 },
        { 3, 0, VK_FORMAT_R8G8B8A8_SNORM,   24 },
    };
    VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vbind;
    vi.vertexAttributeDescriptionCount = is_raw_mt ? 6 : (raw_mode >= 3) ? 5 : 4;
    VkVertexInputAttributeDescription vattr_raw16[6] = {
        { 0, 0, VK_FORMAT_R16G16B16A16_SNORM, 0 },
        { 1, 0, VK_FORMAT_R8G8B8A8_UNORM,     8 },
        { 2, 0, VK_FORMAT_R16G16_UNORM,      12 },
        { 3, 0, VK_FORMAT_R8G8B8A8_SNORM,    16 },
        { 4, 0, VK_FORMAT_R16_UINT,           6 },
        { 5, 0, VK_FORMAT_R8_UINT,           19 },
    };
    vi.pVertexAttributeDescriptions = (raw_mode >= 3) ? vattr_raw16 :
                                      (raw_mode >= 1) ? vattr_raw : vattr_cpu;

    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof(cba));
    cba.blendEnable = blend_en ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = bsrc;
    cba.dstColorBlendFactor = bdst;
    cba.colorBlendOp = bop;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = (VkColorComponentFlags)cmask;

    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    static const VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    };
    VkPipelineDynamicStateCreateInfo dyn = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = (uint32_t)(sizeof(dyn_states) / sizeof(dyn_states[0]));
    dyn.pDynamicStates = dyn_states;

    VkFormat cfmt = is_pp_target ? g_pp_fmt : VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rci = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &cfmt;
    rci.depthAttachmentFormat = g_depth_fmt;
    rci.stencilAttachmentFormat = g_depth_fmt;

    VkGraphicsPipelineCreateInfo pci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pci.pNext = &rci;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = is_raw_mt ? g_pl_raw_mt : (raw_mode ? g_pl_raw : (is_mt ? g_pl_mt : g_pl_tex1));

    VkPipeline pipe = VK_NULL_HANDLE;
    if (p_vkCreateGraphicsPipelines(g_dev, g_vk_pcache, 1, &pci, NULL, &pipe) != VK_SUCCESS) {
        fprintf(stderr, "vk: failed to create pipeline key=0x%llx\n", (unsigned long long)key);
        return VK_NULL_HANDLE;
    }
    if (g_pipe_count < VK_PIPE_CACHE_MAX) {
        g_pipe_cache[g_pipe_count].key = key;
        g_pipe_cache[g_pipe_count].pipe = pipe;
        g_pipe_count++;
    }
    return pipe;
}

static VkPipeline vk_create_quad_pipeline(VkFormat color_fmt, int with_depth) {
    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = g_sm_vs_quad;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = g_sm_fs_quad;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof(cba));
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    static const VkDynamicState dyn_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = 2; dyn.pDynamicStates = dyn_states;
    VkPipelineRenderingCreateInfo rci = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &color_fmt;
    if (with_depth) {
        rci.depthAttachmentFormat = g_depth_fmt;
        rci.stencilAttachmentFormat = g_depth_fmt;
    }

    VkGraphicsPipelineCreateInfo pci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pci.pNext = &rci;
    pci.stageCount = 2; pci.pStages = stages;
    pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp; pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = with_depth ? &ds : NULL;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn; pci.layout = g_pl_tex1;

    VkPipeline pipe = VK_NULL_HANDLE;
    p_vkCreateGraphicsPipelines(g_dev, g_vk_pcache, 1, &pci, NULL, &pipe);
    return pipe;
}

typedef struct {
    float x, y;
    float r, g, b, a;
    float u, v;
} vk_hud_vert; /* 32 bytes */

#define VK_MAX_HUD_VERTS 16384

static VkPipeline vk_create_hud_pipeline(VkFormat color_fmt) {
    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = g_sm_vs_hud;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = g_sm_fs_hud;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vbind = { 0, sizeof(vk_hud_vert), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription vattr[3] = {
        { 0, 0, VK_FORMAT_R32G32_SFLOAT,       0 },
        { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8 },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT,       24 },
    };
    VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbind;
    vi.vertexAttributeDescriptionCount = 3; vi.pVertexAttributeDescriptions = vattr;

    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof(cba));
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    static const VkDynamicState dyn_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = 2; dyn.pDynamicStates = dyn_states;
    VkPipelineRenderingCreateInfo rci = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &color_fmt;

    VkGraphicsPipelineCreateInfo pci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pci.pNext = &rci;
    pci.stageCount = 2; pci.pStages = stages;
    pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp; pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms; pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn; pci.layout = g_pl_tex1;

    VkPipeline pipe = VK_NULL_HANDLE;
    p_vkCreateGraphicsPipelines(g_dev, g_vk_pcache, 1, &pci, NULL, &pipe);
    return pipe;
}

static void vk_hud_push_quad(vk_hud_vert *buf, int *cnt,
                             float x0, float y0, float w, float h,
                             float u0, float v0, float u1, float v1,
                             float r, float g, float b, float a) {
    if (*cnt + 6 > VK_MAX_HUD_VERTS) return;
    float sw = (float)g_swap_extent.width, sh = (float)g_swap_extent.height;
    float nx0 = (2.0f * x0 / sw) - 1.0f;
    float nx1 = (2.0f * (x0 + w) / sw) - 1.0f;
    float ny0 = 1.0f - (2.0f * y0 / sh);
    float ny1 = 1.0f - (2.0f * (y0 + h) / sh);
    vk_hud_vert v[6] = {
        {nx0, ny0, r, g, b, a, u0, v0},
        {nx1, ny0, r, g, b, a, u1, v0},
        {nx1, ny1, r, g, b, a, u1, v1},
        {nx0, ny0, r, g, b, a, u0, v0},
        {nx1, ny1, r, g, b, a, u1, v1},
        {nx0, ny1, r, g, b, a, u0, v1},
    };
    memcpy(&buf[*cnt], v, sizeof(v));
    *cnt += 6;
}

static void vk_hud_push_rect(vk_hud_vert *buf, int *cnt, float x, float y, float w, float h,
                             float r, float g, float b, float a) {
    vk_hud_push_quad(buf, cnt, x, y, w, h, -1.0f, 0.0f, -1.0f, 0.0f, r, g, b, a);
}

static void vk_hud_push_text(vk_hud_vert *buf, int *cnt, float x, float y, float scale,
                             float r, float g, float b, float a, const char *s) {
    float cw = 5.0f * scale, ch = 7.0f * scale, adv = 6.0f * scale;
    for (; *s; s++, x += adv) {
        int c = (unsigned char)*s;
        if (c < 32 || c > 126) c = '?';
        int idx = c - 32;
        if (idx == 0) continue;
        float u0 = (float)(idx * 6) / 1024.0f;
        float u1 = (float)(idx * 6 + 5) / 1024.0f;
        vk_hud_push_quad(buf, cnt, x, y, cw, ch, u0, 0.0f, u1, 7.0f / 8.0f, r, g, b, a);
    }
}

static volatile sig_atomic_t g_vk_sigusr1_dump = 0;
#ifdef PSP_RENDER_HAS_DRAW_RAW
static void vk_draw_raw(int prim, const void *vdata, const void *idata,
                        uint32_t count, int stride, uint32_t vtype, int isz,
                        const psp_xform_state *xf, const psp_draw_state *st);
#endif

static int vk_menu_tab_count(int tab) {
    switch (tab) {
    case 0: return 12; /* GRAFICOS */
    case 1: return 1;  /* AUDIO */
    case 2: return 4;  /* LOG/HUD */
    case 3: return 5;  /* DEV/ADV */
    default: return 1;
    }
}

static void vk_menu_apply_item(int tab, int cur, int dir) {
    /* dir: +1 (right/A) or -1 (left) */
    if (tab == 0) {
        switch (cur) {
        case 0:
            g_mc3_cfg.gpu_tl = !g_mc3_cfg.gpu_tl;
#ifdef PSP_RENDER_HAS_DRAW_RAW
            psp_render_vulkan.draw_raw = g_mc3_cfg.gpu_tl ? vk_draw_raw : NULL;
#endif
            break;
        case 1:
            g_mc3_cfg.aniso_idx = (g_mc3_cfg.aniso_idx + (dir > 0 ? 1 : 2)) % 3;
            g_aniso_dirty = 1;
            break;
        case 2:  g_mc3_cfg.tex_en = !g_mc3_cfg.tex_en; break;
        case 3:  g_mc3_cfg.lighting_en = !g_mc3_cfg.lighting_en; g_mc3_lighting_en = g_mc3_cfg.lighting_en; break;
        case 4:  g_mc3_cfg.shadows_en = !g_mc3_cfg.shadows_en; break;
        case 5:  g_mc3_cfg.fog_en = !g_mc3_cfg.fog_en; break;
        case 6:  g_mc3_cfg.bloom_mode = (g_mc3_cfg.bloom_mode + (dir > 0 ? 1 : 2)) % 3; break;
        case 7:  g_mc3_cfg.refl_mode = (g_mc3_cfg.refl_mode + (dir > 0 ? 1 : 2)) % 3; break;
        case 8:  g_mc3_cfg.pp_en = !g_mc3_cfg.pp_en; break;
        case 9:  g_mc3_cfg.atest_en = !g_mc3_cfg.atest_en; break;
        case 10: g_mc3_cfg.blend_en = !g_mc3_cfg.blend_en; break;
        case 11: g_mc3_cfg.cull_en = !g_mc3_cfg.cull_en; break;
        }
    } else if (tab == 1) {
        if (cur == 0) {
            g_mc3_cfg.audio_mute = !g_mc3_cfg.audio_mute;
            g_mc3_audio_mute = g_mc3_cfg.audio_mute;
        }
    } else if (tab == 2) {
        switch (cur) {
        case 0: g_vk_hud_enabled = !g_vk_hud_enabled; break;
        case 1:
            g_mc3_cfg.telemetry_log = !g_mc3_cfg.telemetry_log;
            mc3_telemetry_set_log_enabled(g_mc3_cfg.telemetry_log);
            break;
        case 2: g_gpu_prof_en = !g_gpu_prof_en; break;
        case 3:
            g_vk_sigusr1_dump = 1;
            snprintf(g_mc3_menu_toast, sizeof(g_mc3_menu_toast), "Frame dump salvo em /tmp/mc3_frame_dump.txt");
            g_mc3_menu_toast_frames = 120;
            break;
        }
    } else if (tab == 3) {
        switch (cur) {
        case 0: g_mc3_cfg.aabb_cull_en = !g_mc3_cfg.aabb_cull_en; g_mc3_aabb_cull_en = g_mc3_cfg.aabb_cull_en; break;
        case 1: g_mc3_cfg.draw_merge_en = !g_mc3_cfg.draw_merge_en; break;
        case 2: g_mc3_cfg.skip_early_154 = !g_mc3_cfg.skip_early_154; break;
        case 3:
            mc3_dev_cfg_defaults(&g_mc3_cfg);
            g_mc3_audio_mute   = g_mc3_cfg.audio_mute;
            g_mc3_lighting_en  = g_mc3_cfg.lighting_en;
            g_mc3_aabb_cull_en = g_mc3_cfg.aabb_cull_en;
            g_aniso_dirty      = 1;
            mc3_telemetry_set_log_enabled(g_mc3_cfg.telemetry_log);
#ifdef PSP_RENDER_HAS_DRAW_RAW
            psp_render_vulkan.draw_raw = g_mc3_cfg.gpu_tl ? vk_draw_raw : NULL;
#endif
            snprintf(g_mc3_menu_toast, sizeof(g_mc3_menu_toast), "Padroes restaurados!");
            g_mc3_menu_toast_frames = 90;
            break;
        case 4:
            g_mc3_menu_open = 0;
            break;
        }
    }
}

static void vk_render_menu_overlay(vk_hud_vert *verts, int *vcnt, const mc3_tel_snapshot *snap) {
    float sw = (float)g_swap_extent.width, sh = (float)g_swap_extent.height;
    float sc = (sh >= 720u) ? 2.0f : 1.0f;
    float mw = 460.0f * sc;
    float mh = 276.0f * sc;
    float mx = (sw - mw) * 0.5f;
    float my = (sh - mh) * 0.5f + 22.0f * sc;
    if (my + mh > sh - 6.0f * sc) my = sh - mh - 6.0f * sc;

    /* Panel background + border */
    vk_hud_push_rect(verts, vcnt, mx - 2.0f * sc, my - 2.0f * sc, mw + 4.0f * sc, mh + 4.0f * sc,
                     0.20f, 0.70f, 0.95f, 0.90f);
    vk_hud_push_rect(verts, vcnt, mx, my, mw, mh, 0.04f, 0.06f, 0.10f, 0.90f);

    /* Title bar */
    vk_hud_push_rect(verts, vcnt, mx, my, mw, 18.0f * sc, 0.08f, 0.24f, 0.38f, 0.95f);
    vk_hud_push_text(verts, vcnt, mx + 8.0f * sc, my + 5.0f * sc, sc, 0.95f, 0.98f, 1.0f, 1.0f,
                     "MCLAR DEV MENU   [L1/R1:ABA  A/LR:MUDAR  FN/B:SAIR]");

    /* 4 Tabs */
    static const char *TABS[4] = { "GRAFICOS", "AUDIO", "LOG/HUD", "DEV/ADV" };
    float tab_w = (mw - 16.0f * sc) / 4.0f;
    float tab_y = my + 22.0f * sc;
    for (int t = 0; t < 4; t++) {
        float tx = mx + 8.0f * sc + (float)t * tab_w;
        int act = (t == g_mc3_menu_tab);
        vk_hud_push_rect(verts, vcnt, tx + 2.0f * sc, tab_y, tab_w - 4.0f * sc, 15.0f * sc,
                         act ? 0.18f : 0.08f, act ? 0.55f : 0.12f, act ? 0.78f : 0.18f, 0.95f);
        vk_hud_push_text(verts, vcnt, tx + 14.0f * sc, tab_y + 4.0f * sc, sc,
                         act ? 1.0f : 0.65f, act ? 1.0f : 0.72f, act ? 1.0f : 0.80f, 1.0f, TABS[t]);
    }

    /* Menu rows */
    int n_items = vk_menu_tab_count(g_mc3_menu_tab);
    if (g_mc3_menu_cur >= n_items) g_mc3_menu_cur = n_items - 1;
    if (g_mc3_menu_cur < 0) g_mc3_menu_cur = 0;

    static const char *ANISO_LBL[3] = { "1x (OFF)", "2x", "4x" };
    static const char *BLOOM_LBL[3] = { "OFF", "1-NIVEL", "3-NIVEIS" };
    static const char *REFL_LBL[3]  = { "OFF", "HALF 15FPS", "ON 30FPS" };

    float ry = my + 44.0f * sc;
    float rh = 16.0f * sc;
    for (int i = 0; i < n_items; i++) {
        const char *label = "";
        const char *val = "";
        int state = 1; /* 0=off(red), 1=on(green), 2=mode(yellow) */
        if (g_mc3_menu_tab == 0) {
            switch (i) {
            case 0:  label = "GPU T&L (Vulkan Mali-G31)";     val = g_mc3_cfg.gpu_tl ? "ON" : "OFF (CPU)"; state = g_mc3_cfg.gpu_tl; break;
            case 1:  label = "Filtro Anisotropico";           val = ANISO_LBL[g_mc3_cfg.aniso_idx]; state = 2; break;
            case 2:  label = "Texturas";                      val = g_mc3_cfg.tex_en ? "ON" : "OFF"; state = g_mc3_cfg.tex_en; break;
            case 3:  label = "Iluminacao / Indirect Light";   val = g_mc3_cfg.lighting_en ? "ON" : "OFF"; state = g_mc3_cfg.lighting_en; break;
            case 4:  label = "Sombras 3D (Stencil)";          val = g_mc3_cfg.shadows_en ? "ON" : "OFF"; state = g_mc3_cfg.shadows_en; break;
            case 5:  label = "Neblina (Fog)";                 val = g_mc3_cfg.fog_en ? "ON" : "OFF"; state = g_mc3_cfg.fog_en; break;
            case 6:  label = "Bloom";                         val = BLOOM_LBL[g_mc3_cfg.bloom_mode]; state = g_mc3_cfg.bloom_mode ? 2 : 0; break;
            case 7:  label = "Reflexos (FBO 0x154000)";       val = REFL_LBL[g_mc3_cfg.refl_mode]; state = g_mc3_cfg.refl_mode ? 2 : 0; break;
            case 8:  label = "Pos-Proc (FBO 0x156000)";       val = g_mc3_cfg.pp_en ? "ON" : "OFF"; state = g_mc3_cfg.pp_en; break;
            case 9:  label = "Alpha Test (Cercas/Veg)";       val = g_mc3_cfg.atest_en ? "ON" : "OFF"; state = g_mc3_cfg.atest_en; break;
            case 10: label = "Blending (Transparencias 3D)";  val = g_mc3_cfg.blend_en ? "ON" : "OFF"; state = g_mc3_cfg.blend_en; break;
            case 11: label = "Backface Culling (HW)";         val = g_mc3_cfg.cull_en ? "ON" : "OFF"; state = g_mc3_cfg.cull_en; break;
            }
        } else if (g_mc3_menu_tab == 1) {
            label = "Saida de Audio"; val = g_mc3_cfg.audio_mute ? "MUDO" : "ON"; state = !g_mc3_cfg.audio_mute;
        } else if (g_mc3_menu_tab == 2) {
            switch (i) {
            case 0: label = "HUD de Desempenho";              val = g_vk_hud_enabled ? "ON" : "OFF"; state = g_vk_hud_enabled; break;
            case 1: label = "Gravacao mc3_telemetry.log";     val = g_mc3_cfg.telemetry_log ? "ON" : "OFF"; state = g_mc3_cfg.telemetry_log; break;
            case 2: label = "Perfil GPU (vk_prof stderr)";    val = g_gpu_prof_en ? "ON" : "OFF"; state = g_gpu_prof_en; break;
            case 3: label = "Dump de Frame (SIGUSR1)";        val = "[EXECUTAR]"; state = 2; break;
            }
        } else if (g_mc3_menu_tab == 3) {
            switch (i) {
            case 0: label = "AABB Frustum Cull (CPU)";        val = g_mc3_cfg.aabb_cull_en ? "ON" : "OFF"; state = g_mc3_cfg.aabb_cull_en; break;
            case 1: label = "Merge de Draws Raw";             val = g_mc3_cfg.draw_merge_en ? "ON" : "OFF"; state = g_mc3_cfg.draw_merge_en; break;
            case 2: label = "Skip Early 0x154000 (fbo=7)";    val = g_mc3_cfg.skip_early_154 ? "ON" : "OFF"; state = g_mc3_cfg.skip_early_154; break;
            case 3: label = "Restaurar Padroes";              val = "[RESET]"; state = 2; break;
            case 4: label = "Fechar Menu";                    val = "[SAIR]"; state = 2; break;
            }
        }
        int sel = (i == g_mc3_menu_cur);
        if (sel) {
            vk_hud_push_rect(verts, vcnt, mx + 6.0f * sc, ry - 1.0f * sc, mw - 12.0f * sc, rh - 1.0f * sc,
                             0.15f, 0.35f, 0.52f, 0.85f);
        }
        vk_hud_push_text(verts, vcnt, mx + 14.0f * sc, ry + 3.0f * sc, sc,
                         sel ? 1.0f : 0.85f, sel ? 1.0f : 0.88f, sel ? 1.0f : 0.92f, 1.0f, label);
        float vr = (state == 1) ? 0.35f : (state == 2 ? 1.0f : 1.0f);
        float vg = (state == 1) ? 0.95f : (state == 2 ? 0.85f : 0.35f);
        float vb = (state == 1) ? 0.45f : (state == 2 ? 0.25f : 0.35f);
        vk_hud_push_text(verts, vcnt, mx + mw - 110.0f * sc, ry + 3.0f * sc, sc, vr, vg, vb, 1.0f, val);
        ry += rh;
    }

    /* Footer: live performance readout + optional toast */
    float fy = my + mh - 24.0f * sc;
    vk_hud_push_rect(verts, vcnt, mx, fy, mw, 24.0f * sc, 0.02f, 0.04f, 0.07f, 0.95f);
    char foot[128];
    if (g_mc3_menu_toast_frames > 0) {
        g_mc3_menu_toast_frames--;
        vk_hud_push_text(verts, vcnt, mx + 10.0f * sc, fy + 4.0f * sc, sc, 0.35f, 0.95f, 0.55f, 1.0f, g_mc3_menu_toast);
    } else {
        snprintf(foot, sizeof(foot), "LIVE: G:%4.1f H:%4.1f  FT:%4.1fms  GE:%4.1fms  GPU:%4.1fms  DRW:%u",
                 snap->guest_fps, snap->host_fps, snap->ft_avg_ms,
                 snap->ge_cpu_ms, snap->gpu_exec_ms, snap->last_draws);
        vk_hud_push_text(verts, vcnt, mx + 10.0f * sc, fy + 4.0f * sc, sc, 0.80f, 0.92f, 1.0f, 1.0f, foot);
    }
    vk_hud_push_text(verts, vcnt, mx + 10.0f * sc, fy + 14.0f * sc, sc, 0.55f, 0.65f, 0.75f, 1.0f,
                     "D-PAD:Navegar  A/Dir:Alterar  L1/R1:Abas  FN/B:Fechar");
}

static void vk_render_hud(VkCommandBuffer cmd) {
    if ((!g_vk_hud_enabled && !g_mc3_menu_open) || !g_hud_pipe || !g_hud_vbuf_mapped || !g_hud_ds) return;
    if (g_swap_extent.width == 0 || g_swap_extent.height == 0) return;

    mc3_tel_snapshot snap;
    mc3_telemetry_get_snapshot(&snap);

    vk_hud_vert *verts = (vk_hud_vert *)g_hud_vbuf_mapped;
    int vcnt = 0;

    if (g_vk_hud_enabled) {

    float sc = (g_swap_extent.height >= 720u) ? 2.0f : 1.0f;
    float px = 8.0f * sc, py = 8.0f * sc, lh = 10.0f * sc;
    float pw = 356.0f * sc, gh = 34.0f * sc;
    float ph = 6.0f * sc + 6.0f * lh + gh + 10.0f * sc;

    vk_hud_push_rect(verts, &vcnt, px, py, pw, ph, 0.04f, 0.06f, 0.09f, 0.78f);
    vk_hud_push_rect(verts, &vcnt, px, py, pw, 1.0f * sc, 0.25f, 0.65f, 0.90f, 0.80f);

    float tx = px + 6.0f * sc, ty = py + 5.0f * sc;
    char line[128];

    float fr = 0.35f, fg = 0.95f, fb = 0.45f;
    if (snap.ft_avg_ms > 45.0) { fr = 1.0f; fg = 0.30f; fb = 0.30f; }
    else if (snap.ft_avg_ms > 22.0) { fr = 1.0f; fg = 0.85f; fb = 0.25f; }
    snprintf(line, sizeof(line), "VK1.3 G:%4.1f H:%4.1f FT:%5.1fms (P95:%4.1f MAX:%5.1f)",
             snap.guest_fps, snap.host_fps, snap.ft_avg_ms, snap.ft_p95_ms, snap.ft_max_ms);
    vk_hud_push_text(verts, &vcnt, tx, ty, sc, fr, fg, fb, 1.0f, line);
    ty += lh;

    snprintf(line, sizeof(line), "TIME GE:%4.1fms GPU:%4.1fms TEX:%4.1fms WAIT:%4.1fms",
             snap.ge_cpu_ms, snap.gpu_exec_ms, snap.tex_up_ms, snap.pace_wait_ms);
    vk_hud_push_text(verts, &vcnt, tx, ty, sc, 0.85f, 0.92f, 1.0f, 1.0f, line);
    ty += lh;

    snprintf(line, sizeof(line), "DRAW %4u cmds  %6.1fk verts  BBOX:%llu/%llu",
             snap.last_draws, (double)snap.last_verts / 1000.0,
             (unsigned long long)snap.bbox_culled_sec, (unsigned long long)snap.bbox_tested_sec);
    vk_hud_push_text(verts, &vcnt, tx, ty, sc, 0.92f, 0.92f, 0.92f, 1.0f, line);
    ty += lh;

    uint32_t tex_tot = snap.last_tex_hits + snap.last_tex_misses;
    double hit_pct = tex_tot ? (100.0 * (double)snap.last_tex_hits / (double)tex_tot) : 100.0;
    snprintf(line, sizeof(line), "TEX  HIT:%5.1f%%  MISS:%3u/f  SLOTS:%u/%u",
             hit_pct, snap.last_tex_misses, snap.tex_slots_used, snap.tex_slots_cap);
    vk_hud_push_text(verts, &vcnt, tx, ty, sc, 0.78f, 0.90f, 1.0f, 1.0f, line);
    ty += lh;

    float ar = 0.45f, ag = 0.95f, ab = 0.55f;
    if (snap.aud_underruns_recent > 0) { ar = 1.0f; ag = 0.30f; ab = 0.30f; }
    else if (snap.aud_buf_min_ms < 25.0 && snap.aud_active_chs > 0) { ar = 1.0f; ag = 0.85f; ab = 0.25f; }
    snprintf(line, sizeof(line), "AUD  CH:%d BUF:%3.0fms CB:%2.0fms UR:%llu OV:%llu [SEL+R1]",
             snap.aud_active_chs, snap.aud_buf_ms, snap.aud_cb_gap_ms,
             (unsigned long long)snap.aud_underruns_total,
             (unsigned long long)snap.aud_overruns_total);
    vk_hud_push_text(verts, &vcnt, tx, ty, sc, ar, ag, ab, 1.0f, line);
    ty += lh;

    /* 1Hz live SoC thermal & clock readout (zero per-frame overhead) */
    {
        static uint64_t s_soc_last_us = 0;
        static float s_soc_temp_c = 0.0f;
        static int s_soc_cpu_mhz = 0, s_soc_gpu_mhz = 0;
        uint64_t now_us = vk_now_us();
        if (now_us - s_soc_last_us >= 1000000ULL) {
            s_soc_last_us = now_us;
            FILE *tf = fopen("/sys/class/thermal/thermal_zone0/temp", "r");
            if (tf) { int v = 0; if (fscanf(tf, "%d", &v) == 1) s_soc_temp_c = (float)v / 1000.0f; fclose(tf); }
            FILE *cf = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
            if (cf) { int v = 0; if (fscanf(cf, "%d", &v) == 1) s_soc_cpu_mhz = v / 1000; fclose(cf); }
            FILE *gf = fopen("/sys/class/devfreq/ff400000.gpu/cur_freq", "r");
            if (gf) { long v = 0; if (fscanf(gf, "%ld", &v) == 1) s_soc_gpu_mhz = (int)(v / 1000000L); fclose(gf); }
        }
        float sr = 0.45f, sg = 0.95f, sb = 0.55f;
        if (s_soc_temp_c >= 80.0f) { sr = 1.0f; sg = 0.30f; sb = 0.30f; }
        else if (s_soc_temp_c >= 72.0f) { sr = 1.0f; sg = 0.85f; sb = 0.25f; }
        snprintf(line, sizeof(line), "SOC  TEMP:%4.1fC  CPU:%4dMHz  GPU:%3dMHz  [FN:MENU]",
                 s_soc_temp_c, s_soc_cpu_mhz, s_soc_gpu_mhz);
        vk_hud_push_text(verts, &vcnt, tx, ty, sc, sr, sg, sb, 1.0f, line);
    }
    ty += lh + 2.0f * sc;

    float gx = tx, gw = pw - 12.0f * sc;
    vk_hud_push_rect(verts, &vcnt, gx, ty, gw, gh, 0.02f, 0.03f, 0.05f, 0.85f);
    float y_16 = ty + gh * (1.0f - 16.667f / 80.0f);
    float y_33 = ty + gh * (1.0f - 33.333f / 80.0f);
    vk_hud_push_rect(verts, &vcnt, gx, y_16, gw, 1.0f, 0.30f, 0.70f, 0.40f, 0.45f);
    vk_hud_push_rect(verts, &vcnt, gx, y_33, gw, 1.0f, 0.85f, 0.75f, 0.25f, 0.45f);

    float bw = gw / (float)MC3_TEL_HISTORY;
    for (int i = 0; i < MC3_TEL_HISTORY; i++) {
        int idx = (snap.ft_hist_head + i) % MC3_TEL_HISTORY;
        float ms = snap.ft_hist_ms[idx];
        if (ms <= 0.0f) continue;
        float frac = ms / 80.0f;
        if (frac > 1.0f) frac = 1.0f;
        float bh = frac * gh;
        if (bh < 1.0f) bh = 1.0f;
        float br = 0.25f, bg = 0.90f, bb = 0.40f;
        if (ms > 50.0f) { br = 0.95f; bg = 0.25f; bb = 0.25f; }
        else if (ms > 33.5f) { br = 0.95f; bg = 0.80f; bb = 0.20f; }
        vk_hud_push_rect(verts, &vcnt, gx + (float)i * bw, ty + gh - bh,
                         bw > 1.2f ? (bw - 0.3f) : bw, bh, br, bg, bb, 0.90f);
    }
    } /* end if (g_vk_hud_enabled) */

    if (g_mc3_menu_open) {
        vk_render_menu_overlay(verts, &vcnt, &snap);
    }

    if (vcnt == 0) return;

    VkViewport vp = { 0.0f, 0.0f, (float)g_swap_extent.width, (float)g_swap_extent.height, 0.0f, 1.0f };
    VkRect2D sc_r = { {0, 0}, g_swap_extent };
    VkDeviceSize off = 0;
    p_vkCmdSetViewport(cmd, 0, 1, &vp);
    p_vkCmdSetScissor(cmd, 0, 1, &sc_r);
    p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_hud_pipe);
    p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pl_tex1, 0, 1, &g_hud_ds, 0, NULL);
    p_vkCmdBindVertexBuffers(cmd, 0, 1, &g_hud_vbuf, &off);
    p_vkCmdDraw(cmd, (uint32_t)vcnt, 1, 0, 0);
}

/* ---- Staging, batching & async stage_worker (Core 3) -------------------- */

static inline int vk_ensure_verts(vk_frame_list *fl, uint32_t add) {
    uint32_t need = fl->vert_count + add;
    if (need <= fl->vert_cap) return 1;
    uint32_t ncap = fl->vert_cap ? fl->vert_cap * 2u : 16384u;
    while (ncap < need) ncap *= 2u;
    vk_vert *p = (vk_vert *)realloc(fl->verts, (size_t)ncap * sizeof(*p));
    if (!p) return 0;
    fl->verts = p;
    fl->vert_cap = ncap;
    return 1;
}

static inline void vk_write_vert(vk_vert *dst, const psp_vertex *s,
                                 float inv_tw, float inv_th, int tex_en) {
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
    dst->x = s->fx * (1.0f / 240.0f) - 1.0f;
    dst->y = 1.0f - s->fy * (1.0f / 136.0f);
    dst->fog = s->fog;
#else
    dst->x = (float)s->x * (1.0f / 240.0f) - 1.0f;
    dst->y = 1.0f - (float)s->y * (1.0f / 136.0f);
    dst->fog = 1.0f;
#endif
    dst->z = s->z * (1.0f / 32767.5f) - 1.0f;
    dst->rgba = s->rgba;
    if (tex_en) {
        float q = (s->w != 0.0f) ? s->w : 1.0f;
        dst->u = s->u * inv_tw * q;
        dst->v = s->v * inv_th * q;
        dst->q = q;
    } else {
        dst->u = 0.0f; dst->v = 0.0f; dst->q = 1.0f;
    }
}

static inline int vk_tri_culled_2d(const psp_vertex *a, const psp_vertex *b,
                                   const psp_vertex *c, int cull_mode, int is_2d) {
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
    float x0 = a->fx, x1 = b->fx, x2 = c->fx;
    float y0 = a->fy, y1 = b->fy, y2 = c->fy;
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    const float min_area = 0.01f;
    if (cull_mode) {
        if (cull_mode > 0) { if (area <= min_area) return 1; }
        else               { if (area >= -min_area) return 1; }
    } else if (fabsf(area) < min_area) {
        return 1;
    }
    if ((x0 < 0.0f && x1 < 0.0f && x2 < 0.0f) ||
        (x0 > 480.0f && x1 > 480.0f && x2 > 480.0f) ||
        (y0 < 0.0f && y1 < 0.0f && y2 < 0.0f) ||
        (y0 > 272.0f && y1 > 272.0f && y2 > 272.0f)) return 1;
#else
    (void)a; (void)b; (void)c; (void)cull_mode;
#endif
    return 0;
}

static inline int vk_cmd_non_tex_eq(const psp_draw_state *a, const psp_draw_state *b) {
    if (a->gouraud != b->gouraud ||
        a->tex_func != b->tex_func || a->tex_alpha != b->tex_alpha ||
        a->tex_double != b->tex_double ||
        (a->tex_func == 2 && a->tex_env != b->tex_env) ||
        a->blend != b->blend || a->atest != b->atest ||
        a->sc_x0 != b->sc_x0 || a->sc_y0 != b->sc_y0 ||
        a->sc_x1 != b->sc_x1 || a->sc_y1 != b->sc_y1 ||
        a->ztest != b->ztest || a->zwrite != b->zwrite ||
        (a->ztest && a->zfunc != b->zfunc) ||
        a->mask_rgb != b->mask_rgb || a->mask_alpha != b->mask_alpha ||
        a->cull_enable != b->cull_enable ||
        (a->cull_enable && a->cull_dir != b->cull_dir) ||
        a->stencil_enable != b->stencil_enable ||
        a->fog_enable != b->fog_enable) {
        return 0;
    }
    if (a->blend && (a->blend_src != b->blend_src || a->blend_dst != b->blend_dst ||
                     a->blend_op != b->blend_op ||
                     (a->blend_src == 10 && a->blend_sfix != b->blend_sfix) ||
                     (a->blend_dst == 10 && a->blend_dfix != b->blend_dfix))) {
        return 0;
    }
    if (a->atest && (a->atest_func != b->atest_func || a->atest_ref != b->atest_ref ||
                     a->atest_mask != b->atest_mask)) {
        return 0;
    }
    if (a->stencil_enable && (a->stencil_func != b->stencil_func || a->stencil_ref != b->stencil_ref ||
                              a->stencil_mask != b->stencil_mask || a->stencil_sfail != b->stencil_sfail ||
                              a->stencil_zfail != b->stencil_zfail || a->stencil_zpass != b->stencil_zpass)) {
        return 0;
    }
    if (a->fog_enable && (a->fog_far != b->fog_far || a->fog_dist != b->fog_dist ||
                          a->fog_color != b->fog_color)) {
        return 0;
    }
    return 1;
}

static inline void vk_fill_mt_slot(vk_mt_slot *s, const vk_cmd *c) {
    s->tex_addr = c->st.tex_addr; s->tex_w = c->st.tex_w; s->tex_h = c->st.tex_h;
    s->tex_bw = c->st.tex_bw; s->tex_fmt = c->st.tex_fmt; s->tex_swizzle = c->st.tex_swizzle;
    s->tex_clamp_u = c->st.tex_clamp_u; s->tex_clamp_v = c->st.tex_clamp_v;
    s->clut_offset = c->clut_offset; s->clut_len = c->clut_len;
    s->clut_hash = c->clut_hash; s->data_hash = c->data_hash;
    s->clut_fmt = c->st.clut_fmt; s->clut_shift = c->st.clut_shift;
    s->clut_mask = c->st.clut_mask; s->clut_start = c->st.clut_start;
}

static inline int vk_mt_slot_eq(const vk_mt_slot *a, const vk_mt_slot *b) {
    return a->tex_addr == b->tex_addr && a->data_hash == b->data_hash &&
           a->clut_hash == b->clut_hash &&
           a->tex_w == b->tex_w && a->tex_h == b->tex_h &&
           a->tex_bw == b->tex_bw && a->tex_fmt == b->tex_fmt && a->tex_swizzle == b->tex_swizzle &&
           a->tex_clamp_u == b->tex_clamp_u && a->tex_clamp_v == b->tex_clamp_v &&
           a->clut_fmt == b->clut_fmt && a->clut_shift == b->clut_shift &&
           a->clut_mask == b->clut_mask && a->clut_start == b->clut_start;
}

static inline int vk_cmd_exact_eq(const vk_cmd *a, const vk_cmd *b) {
    if (a->target_addr != b->target_addr || a->prim_topo != b->prim_topo ||
        a->mt_count != 0 || b->mt_count != 0 ||
        a->st.clear != b->st.clear || a->st.tex_enable != b->st.tex_enable ||
        !vk_cmd_non_tex_eq(&a->st, &b->st)) return 0;
    if (!a->st.tex_enable) return 1;
    return a->st.tex_addr == b->st.tex_addr &&
           a->st.tex_w == b->st.tex_w && a->st.tex_h == b->st.tex_h &&
           a->st.tex_bw == b->st.tex_bw && a->st.tex_fmt == b->st.tex_fmt &&
           a->st.tex_swizzle == b->st.tex_swizzle &&
           a->st.tex_clamp_u == b->st.tex_clamp_u && a->st.tex_clamp_v == b->st.tex_clamp_v &&
           a->data_hash == b->data_hash && a->clut_hash == b->clut_hash &&
           a->st.clut_fmt == b->st.clut_fmt && a->st.clut_shift == b->st.clut_shift &&
           a->st.clut_mask == b->st.clut_mask && a->st.clut_start == b->st.clut_start;
}

static uint32_t g_stage_tex_epoch = 1u;

static void vk_stage_push_cmd(uint8_t prim_topo, uint32_t first_vert, uint32_t vcount,
                              const psp_draw_state *st, uint32_t fb_addr) {
    /* Discard stale unpresented frame if guest clears main render target again. */
    if (st->clear && st->clear_color && st->clear_depth &&
        (fb_addr & 0x001FFFFFu) < 0x154000u && g_stage.cmd_count > 100u &&
        st->sc_x0 <= 0 && st->sc_y0 <= 0 && st->sc_x1 >= 479 && st->sc_y1 >= 271) {
        if (first_vert > 0u && vcount > 0u) {
            memmove(g_stage.verts, g_stage.verts + first_vert, (size_t)vcount * sizeof(vk_vert));
        }
        first_vert = 0u;
        g_stage.vert_count = vcount;
        g_stage.cmd_count = 0u;
        g_stage.clut_bytes = 0u;
        g_stage.mt_count = 0u;
        g_stage.raw_vert_count = 0u;
        g_stage.raw16_vert_count = 0u;
        g_stage.raw_idx_count = 0u;
        g_stage.raw_ubo_count = 0u;
    }

    psp_draw_state new_st = *st;
    new_st.clut = NULL;
    if (!new_st.tex_enable) {
        new_st.tex_addr = 0; new_st.tex_w = 0; new_st.tex_h = 0; new_st.tex_bw = 0;
        new_st.tex_fmt = 0; new_st.tex_swizzle = 0;
        new_st.tex_clamp_u = 0; new_st.tex_clamp_v = 0;
    }
    if (prim_topo == 0 && !new_st.clear) {
        new_st.cull_enable = 0;
        new_st.cull_dir = 0;
    }

    int is_fmv_draw = 0;
    uint32_t cmd_data_hash = 0;
    if (new_st.tex_enable && new_st.tex_addr) {
        uint32_t tphys = new_st.tex_addr & 0x1FFFFFFFu;
        if (new_st.tex_fmt == PSP_TPSM_8888 && !new_st.tex_swizzle &&
            new_st.tex_w == 512 && new_st.tex_h == 512 && new_st.tex_bw == 512 &&
            tphys >= 0x08000000u) {
            is_fmv_draw = 1;
            if (!g_stage.fmv_buf) g_stage.fmv_buf = (uint8_t *)malloc(512u * 272u * 4u);
            if (g_stage.fmv_buf) {
                psp_mem_read_block(g_stage.fmv_buf, new_st.tex_addr, 512u * 272u * 4u);
                g_stage.fmv_tex_addr = new_st.tex_addr;
                g_stage.fmv_valid = 1;
            }
        } else if (tphys >= 0x08000000u) {
            /* Per-frame texture hash dedup cache */
            static uint32_t th_epoch = 0;
            static struct { uint32_t addr, w, h, fmt, hash; } th_cache[256];
            if (th_epoch != g_stage_tex_epoch) {
                memset(th_cache, 0, sizeof(th_cache));
                th_epoch = g_stage_tex_epoch;
            }
            uint32_t tidx = (new_st.tex_addr >> 4) & 255u;
            if (th_cache[tidx].addr == new_st.tex_addr &&
                th_cache[tidx].w == (uint32_t)new_st.tex_w &&
                th_cache[tidx].h == (uint32_t)new_st.tex_h &&
                th_cache[tidx].fmt == (uint32_t)new_st.tex_fmt && th_cache[tidx].hash) {
                cmd_data_hash = th_cache[tidx].hash;
            } else {
                cmd_data_hash = hash_tex_sample(new_st.tex_addr, new_st.tex_w, new_st.tex_h,
                                                new_st.tex_bw, new_st.tex_fmt);
                th_cache[tidx].addr = new_st.tex_addr;
                th_cache[tidx].w = (uint32_t)new_st.tex_w;
                th_cache[tidx].h = (uint32_t)new_st.tex_h;
                th_cache[tidx].fmt = (uint32_t)new_st.tex_fmt;
                th_cache[tidx].hash = cmd_data_hash;
            }
        }
    }

    static uint32_t last_clut_epoch = 0, last_clut_gen = UINT32_MAX;
    static uint32_t last_clut_offset = UINT32_MAX, last_clut_hash = 0;
    uint32_t cmd_clut_offset = UINT32_MAX, cmd_clut_len = 0, cmd_clut_hash = 0;
    if (new_st.tex_enable && st->clut &&
        (new_st.tex_fmt == PSP_TPSM_T4 || new_st.tex_fmt == PSP_TPSM_T8 ||
         new_st.tex_fmt == PSP_TPSM_T16 || new_st.tex_fmt == PSP_TPSM_T32)) {
        if (last_clut_epoch == g_stage_tex_epoch && last_clut_gen == new_st.clut_gen &&
            last_clut_offset != UINT32_MAX) {
            cmd_clut_offset = last_clut_offset;
            cmd_clut_len = 1024u;
            cmd_clut_hash = last_clut_hash;
        } else {
            uint32_t clut_sz = 1024u;
            if (g_stage.clut_bytes + clut_sz > g_stage.clut_cap) {
                uint32_t ncap = g_stage.clut_cap ? g_stage.clut_cap * 2u : 65536u;
                while (ncap < g_stage.clut_bytes + clut_sz) ncap *= 2u;
                uint8_t *cp = (uint8_t *)realloc(g_stage.cluts, ncap);
                if (cp) { g_stage.cluts = cp; g_stage.clut_cap = ncap; }
            }
            if (g_stage.clut_bytes + clut_sz <= g_stage.clut_cap) {
                memcpy(g_stage.cluts + g_stage.clut_bytes, st->clut, clut_sz);
                cmd_clut_offset = g_stage.clut_bytes;
                cmd_clut_len = clut_sz;
                uint32_t esz = (new_st.clut_fmt == 3) ? 4u : 2u;
                uint32_t off = ((uint32_t)new_st.clut_start << 4) * esz;
                uint32_t hlen = (new_st.tex_fmt == PSP_TPSM_T4) ? (16u * esz) : (((uint32_t)new_st.clut_mask + 1u) * esz);
                if (off >= clut_sz) { off = 0u; hlen = clut_sz; }
                else if (off + hlen > clut_sz) { hlen = clut_sz - off; }
                cmd_clut_hash = fnv1a_32(st->clut + off, hlen);
                g_stage.clut_bytes += clut_sz;
                last_clut_epoch = g_stage_tex_epoch;
                last_clut_gen = new_st.clut_gen;
                last_clut_offset = cmd_clut_offset;
                last_clut_hash = cmd_clut_hash;
            }
        }
    }

    /* Inline same-state and 14-slot multi-texture merging */
    if (!is_fmv_draw && (prim_topo == 0 || prim_topo == 1) && !new_st.clear && g_stage.cmd_count > 0u) {
        vk_cmd *prev = &g_stage.cmds[g_stage.cmd_count - 1u];
        if (!prev->is_raw && prev->prim_topo == prim_topo && !prev->st.clear &&
            prev->target_addr == fb_addr &&
            prev->first_vert + prev->vert_count == first_vert) {
            vk_cmd tmp;
            memset(&tmp, 0, sizeof(tmp));
            tmp.target_addr = fb_addr; tmp.prim_topo = prim_topo;
            tmp.st = new_st; tmp.data_hash = cmd_data_hash;
            tmp.clut_hash = cmd_clut_hash; tmp.clut_offset = cmd_clut_offset;
            if (prev->mt_count == 0 && vk_cmd_exact_eq(prev, &tmp)) {
                prev->vert_count += vcount;
                return;
            }
            if (new_st.tex_enable && new_st.tex_addr && new_st.tex_func == 0 &&
#ifdef PSP_DRAW_STATE_HAS_THROUGH
                !new_st.through && !new_st.ortho && !prev->st.through && !prev->st.ortho &&
#endif
                (new_st.tex_addr & 0x1FFFFFFFu) >= 0x08000000u &&
                prev->st.tex_enable && prev->st.tex_addr && prev->st.tex_func == 0 &&
                (prev->st.tex_addr & 0x1FFFFFFFu) >= 0x08000000u &&
                !(prev->st.tex_fmt == PSP_TPSM_8888 && !prev->st.tex_swizzle &&
                  prev->st.tex_w == 512 && prev->st.tex_h == 512 && prev->st.tex_bw == 512) &&
                vk_cmd_non_tex_eq(&prev->st, &new_st)) {
                vk_mt_slot cs;
                vk_fill_mt_slot(&cs, &tmp);
                int found = -1;
                if (prev->mt_count == 0) {
                    vk_mt_slot s0;
                    vk_fill_mt_slot(&s0, prev);
                    if (vk_mt_slot_eq(&s0, &cs)) {
                        found = 0;
                    } else {
                        if (g_stage.mt_count + 2u > g_stage.mt_cap) {
                            uint32_t ncap = g_stage.mt_cap ? g_stage.mt_cap * 2u : 1024u;
                            while (ncap < g_stage.mt_count + 2u) ncap *= 2u;
                            vk_mt_slot *mp = (vk_mt_slot *)realloc(g_stage.mt_slots, (size_t)ncap * sizeof(*mp));
                            if (mp) { g_stage.mt_slots = mp; g_stage.mt_cap = ncap; }
                        }
                        if (g_stage.mt_count + 2u <= g_stage.mt_cap && g_stage.mt_count <= 65535u) {
                            prev->mt_start = (uint16_t)g_stage.mt_count;
                            prev->mt_count = 2;
                            g_stage.mt_slots[g_stage.mt_count++] = s0;
                            g_stage.mt_slots[g_stage.mt_count++] = cs;
                            found = 1;
                        }
                    }
                } else {
                    for (uint8_t s = 0; s < prev->mt_count; s++) {
                        if (vk_mt_slot_eq(&g_stage.mt_slots[prev->mt_start + s], &cs)) { found = s; break; }
                    }
                    if (found < 0 && prev->mt_count < VK_MT_MAX &&
                        (uint32_t)prev->mt_start + prev->mt_count == g_stage.mt_count) {
                        if (g_stage.mt_count + 1u > g_stage.mt_cap) {
                            uint32_t ncap = g_stage.mt_cap ? g_stage.mt_cap * 2u : 1024u;
                            while (ncap < g_stage.mt_count + 1u) ncap *= 2u;
                            vk_mt_slot *mp = (vk_mt_slot *)realloc(g_stage.mt_slots, (size_t)ncap * sizeof(*mp));
                            if (mp) { g_stage.mt_slots = mp; g_stage.mt_cap = ncap; }
                        }
                        if (g_stage.mt_count + 1u <= g_stage.mt_cap) {
                            found = prev->mt_count++;
                            g_stage.mt_slots[g_stage.mt_count++] = cs;
                        }
                    }
                }
                if (found >= 0) {
                    if (found > 0) {
                        float bias = (float)found * 4.0f;
                        vk_vert *vp = &g_stage.verts[first_vert];
                        for (uint32_t k = 0; k < vcount; k++) vp[k].fog += bias;
                    }
                    prev->vert_count += vcount;
                    return;
                }
            }
        }
    }

    if (g_stage.cmd_count >= g_stage.cmd_cap) {
        uint32_t ncap = g_stage.cmd_cap ? g_stage.cmd_cap * 2u : 1024u;
        vk_cmd *p = (vk_cmd *)realloc(g_stage.cmds, (size_t)ncap * sizeof(*p));
        if (!p) return;
        g_stage.cmds = p;
        g_stage.cmd_cap = ncap;
    }
    vk_cmd *cmd = &g_stage.cmds[g_stage.cmd_count++];
    memset(cmd, 0, sizeof(*cmd));
    cmd->target_addr = fb_addr;
    cmd->prim_topo = prim_topo;
    cmd->first_vert = first_vert;
    cmd->vert_count = vcount;
    cmd->st = new_st;
    cmd->clut_offset = cmd_clut_offset;
    cmd->clut_len = cmd_clut_len;
    cmd->clut_hash = cmd_clut_hash;
    cmd->data_hash = cmd_data_hash;
}

static void vk_draw_exec(int prim, const psp_vertex *v, int count, const psp_draw_state *st, uint32_t fb_addr) {
    if (!v || count <= 0) return;
    int tex_en = st->tex_enable && !st->clear;
    float inv_tw = (tex_en && st->tex_w > 0) ? (1.0f / (float)st->tex_w) : 1.0f;
    float inv_th = (tex_en && st->tex_h > 0) ? (1.0f / (float)st->tex_h) : 1.0f;

    uint32_t max_out = 0;
    uint8_t topo = 0; /* 0=TRIS, 1=LINES, 2=POINTS */
    switch (prim) {
    case PSP_PRIM_POINTS:         max_out = (uint32_t)count; topo = 2; break;
    case PSP_PRIM_LINES:          max_out = (uint32_t)(count & ~1); topo = 1; break;
    case PSP_PRIM_LINE_STRIP:     max_out = (uint32_t)(count >= 2 ? (count - 1) * 2 : 0); topo = 1; break;
    case PSP_PRIM_TRIANGLES:      max_out = (uint32_t)((count / 3) * 3); topo = 0; break;
    case PSP_PRIM_TRIANGLE_STRIP: max_out = (uint32_t)(count >= 3 ? (count - 2) * 3 : 0); topo = 0; break;
    case PSP_PRIM_TRIANGLE_FAN:   max_out = (uint32_t)(count >= 3 ? (count - 2) * 3 : 0); topo = 0; break;
    case PSP_PRIM_SPRITES:        max_out = (uint32_t)((count / 2) * 6); topo = 0; break;
    default: return;
    }
    if (max_out == 0 || !vk_ensure_verts(&g_stage, max_out)) return;

    uint32_t first_vert = g_stage.vert_count;
    vk_vert *dst_base = &g_stage.verts[first_vert];
    vk_vert *dst = dst_base;
    const int gouraud = st->gouraud;
    const int cull_mode = (!st->clear && st->cull_enable) ? (st->cull_dir ? 1 : -1) : 0;
#ifdef PSP_DRAW_STATE_HAS_THROUGH
    const int is_2d_prim = (st->through || st->ortho) ? 1 : 0;
#else
    const int is_2d_prim = (!st->ztest) ? 1 : 0;
#endif

    static float s_frame_particle_px = 0.0f;
    if (g_stage.cmd_count == 0u) s_frame_particle_px = 0.0f;
    static int overdraw_cap_en = -1;
    if (overdraw_cap_en < 0) {
        /* Vulkan Mali-G31 has huge fillrate headroom (~3ms GPU); keep all
         * smoke, sparks, headlight beams, and reflections intact by default. */
        overdraw_cap_en = (getenv("MC3_OVERDRAW_CAP") != NULL);
    }
    const int is_3d_particle = (overdraw_cap_en && !st->clear && !st->cull_enable &&
                                st->blend && st->ztest && !st->zwrite && !st->stencil_enable);
    const float particle_budget = 2.0f * 480.0f * 272.0f;

    if (prim == PSP_PRIM_TRIANGLES) {
        for (int i = 0; i + 2 < count; i += 3) {
            if (!(v[i].behind | v[i + 1].behind | v[i + 2].behind)) {
                if (vk_tri_culled_2d(&v[i], &v[i + 1], &v[i + 2], cull_mode, is_2d_prim)) continue;
                if (is_3d_particle) {
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
                    float a2 = fabsf((v[i + 1].fx - v[i].fx) * (v[i + 2].fy - v[i].fy) -
                                     (v[i + 1].fy - v[i].fy) * (v[i + 2].fx - v[i].fx)) * 0.5f;
#else
                    float a2 = fabsf((float)(v[i + 1].x - v[i].x) * (float)(v[i + 2].y - v[i].y) -
                                     (float)(v[i + 1].y - v[i].y) * (float)(v[i + 2].x - v[i].x)) * 0.5f;
#endif
                    if (s_frame_particle_px + a2 > particle_budget && a2 > 300.0f) continue;
                    s_frame_particle_px += a2;
                }
                vk_write_vert(&dst[0], &v[i], inv_tw, inv_th, tex_en);
                vk_write_vert(&dst[1], &v[i + 1], inv_tw, inv_th, tex_en);
                vk_write_vert(&dst[2], &v[i + 2], inv_tw, inv_th, tex_en);
                if (!gouraud) dst[0].rgba = dst[1].rgba = dst[2].rgba;
                dst += 3;
            }
        }
    } else if (prim == PSP_PRIM_TRIANGLE_STRIP) {
        vk_vert prev0, prev1;
        int prev_valid = 0;
        for (int i = 0; i + 2 < count; i++) {
            int cm = (i & 1) ? -cull_mode : cull_mode;
            if ((v[i].behind | v[i + 1].behind | v[i + 2].behind) ||
                vk_tri_culled_2d(&v[i], &v[i + 1], &v[i + 2], cm, is_2d_prim)) {
                prev_valid = 0; continue;
            }
            if (is_3d_particle) {
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
                float a2 = fabsf((v[i + 1].fx - v[i].fx) * (v[i + 2].fy - v[i].fy) -
                                 (v[i + 1].fy - v[i].fy) * (v[i + 2].fx - v[i].fx)) * 0.5f;
#else
                float a2 = fabsf((float)(v[i + 1].x - v[i].x) * (float)(v[i + 2].y - v[i].y) -
                                 (float)(v[i + 1].y - v[i].y) * (float)(v[i + 2].x - v[i].x)) * 0.5f;
#endif
                if (s_frame_particle_px + a2 > particle_budget && a2 > 300.0f) {
                    prev_valid = 0; continue;
                }
                s_frame_particle_px += a2;
            }
            vk_vert a, b, c;
            if (prev_valid) { a = prev0; b = prev1; }
            else {
                vk_write_vert(&a, &v[i], inv_tw, inv_th, tex_en);
                vk_write_vert(&b, &v[i + 1], inv_tw, inv_th, tex_en);
                prev_valid = 1;
            }
            vk_write_vert(&c, &v[i + 2], inv_tw, inv_th, tex_en);
            prev0 = b; prev1 = c;
            if (!gouraud) { a.rgba = c.rgba; b.rgba = c.rgba; }
            dst[0] = (i & 1) ? b : a;
            dst[1] = (i & 1) ? a : b;
            dst[2] = c;
            dst += 3;
        }
    } else if (prim == PSP_PRIM_TRIANGLE_FAN) {
        if (!v[0].behind) {
            vk_vert gv0, prev_gv;
            int v0_built = 0, prev_idx = -1;
            for (int i = 1; i + 1 < count; i++) {
                if (v[i].behind || v[i + 1].behind) continue;
                if (vk_tri_culled_2d(&v[0], &v[i], &v[i + 1], cull_mode, is_2d_prim)) continue;
                if (!v0_built) { vk_write_vert(&gv0, &v[0], inv_tw, inv_th, tex_en); v0_built = 1; }
                dst[0] = gv0;
                if (prev_idx == i) dst[1] = prev_gv;
                else               vk_write_vert(&dst[1], &v[i], inv_tw, inv_th, tex_en);
                vk_write_vert(&dst[2], &v[i + 1], inv_tw, inv_th, tex_en);
                prev_gv = dst[2]; prev_idx = i + 1;
                if (!gouraud) dst[0].rgba = dst[1].rgba = dst[2].rgba;
                dst += 3;
            }
        }
    } else if (prim == PSP_PRIM_POINTS) {
        for (int i = 0; i < count; i++) {
            if (!v[i].behind) vk_write_vert(dst++, &v[i], inv_tw, inv_th, tex_en);
        }
    } else if (prim == PSP_PRIM_LINES) {
        for (int i = 0; i + 1 < count; i += 2) {
            if (!v[i].behind && !v[i + 1].behind) {
                vk_write_vert(dst++, &v[i], inv_tw, inv_th, tex_en);
                vk_write_vert(dst++, &v[i + 1], inv_tw, inv_th, tex_en);
            }
        }
    } else if (prim == PSP_PRIM_LINE_STRIP) {
        for (int i = 0; i + 1 < count; i++) {
            if (!v[i].behind && !v[i + 1].behind) {
                vk_write_vert(dst++, &v[i], inv_tw, inv_th, tex_en);
                vk_write_vert(dst++, &v[i + 1], inv_tw, inv_th, tex_en);
            }
        }
    } else { /* PSP_PRIM_SPRITES */
        for (int i = 0; i + 1 < count; i += 2) {
            if (v[i].behind || v[i + 1].behind) continue;
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
            if ((v[i].fx < 0.0f && v[i + 1].fx < 0.0f) ||
                (v[i].fx > 480.0f && v[i + 1].fx > 480.0f) ||
                (v[i].fy < 0.0f && v[i + 1].fy < 0.0f) ||
                (v[i].fy > 272.0f && v[i + 1].fy > 272.0f)) continue;
            if (is_3d_particle) {
                float a2 = fabsf(v[i + 1].fx - v[i].fx) * fabsf(v[i + 1].fy - v[i].fy);
                if (s_frame_particle_px + a2 > particle_budget && a2 > 300.0f) continue;
                s_frame_particle_px += a2;
            }
#endif
            psp_vertex tl = v[i], br = v[i + 1];
            psp_vertex tr = br, bl = br;
            tl.z = br.z; tl.rgba = br.rgba;
            tr.x = br.x; tr.y = tl.y; tr.u = br.u; tr.v = tl.v;
            bl.x = tl.x; bl.y = br.y; bl.u = tl.u; bl.v = br.v;
#ifdef PSP_VERTEX_HAS_SUBPIXEL_FOG
            tr.fx = br.fx; tr.fy = tl.fy; tr.fog = br.fog;
            bl.fx = tl.fx; bl.fy = br.fy; bl.fog = br.fog;
            tl.fog = br.fog;
#endif
            vk_vert gtl, gtr, gbl, gbr;
            vk_write_vert(&gtl, &tl, inv_tw, inv_th, tex_en);
            vk_write_vert(&gtr, &tr, inv_tw, inv_th, tex_en);
            vk_write_vert(&gbl, &bl, inv_tw, inv_th, tex_en);
            vk_write_vert(&gbr, &br, inv_tw, inv_th, tex_en);
            dst[0] = gtl; dst[1] = gtr; dst[2] = gbr;
            dst[3] = gtl; dst[4] = gbr; dst[5] = gbl;
            dst += 6;
        }
    }

    uint32_t vcount = (uint32_t)(dst - dst_base);
    if (vcount == 0) return;

    /* Uniform centered 2D UI 4:3 aspect scaling (through + ortho). */
    const psp_draw_state *push_st = st;
    psp_draw_state ui_st;
    {
        int vw = __atomic_load_n(&g_viewport_w, __ATOMIC_RELAXED);
        int vh = __atomic_load_n(&g_viewport_h, __ATOMIC_RELAXED);
        uint32_t fb_off = fb_addr & 0x001FFFFFu;
        uint32_t tex_pa = st->tex_addr & 0x1FFFFFFFu;
        int tex_is_vram = (st->tex_enable && tex_pa >= 0x04000000u && tex_pa < 0x04800000u);
#ifdef PSP_DRAW_STATE_HAS_THROUGH
        int is_2d = (st->through || st->ortho);
#else
        int is_2d = (prim == PSP_PRIM_SPRITES || (!st->ztest && v[0].w == 1.0f && v[count - 1].w == 1.0f));
#endif
        if (!st->clear && vw > 0 && vh > 0 && vw * 272 < vh * 480 &&
            fb_off < 0x00110000u && !tex_is_vram && is_2d) {
            int is_fade = 0;
            if (!st->tex_enable || (st->tex_w <= 2 && st->tex_h <= 2)) {
                float min_x = dst_base[0].x, max_x = dst_base[0].x;
                float min_y = dst_base[0].y, max_y = dst_base[0].y;
                for (uint32_t k = 1; k < vcount; k++) {
                    float x = dst_base[k].x, y = dst_base[k].y;
                    if (x < min_x) min_x = x; if (x > max_x) max_x = x;
                    if (y < min_y) min_y = y; if (y > max_y) max_y = y;
                }
                if ((max_x - min_x) >= (470.0f / 240.0f) && (max_y - min_y) >= (268.0f / 136.0f))
                    is_fade = 1;
            }
            if (!is_fade) {
                float ay = ((float)vw / (float)vh) / (480.0f / 272.0f);
                for (uint32_t k = 0; k < vcount; k++) dst_base[k].y *= ay;
                ui_st = *st;
                ui_st.sc_y0 = (int)ceilf(136.0f + ((float)ui_st.sc_y0 - 136.0f) * ay);
                ui_st.sc_y1 = (int)floorf(136.0f + ((float)(ui_st.sc_y1 + 1) - 136.0f) * ay) - 1;
                if (ui_st.sc_y0 < 0) ui_st.sc_y0 = 0;
                if (ui_st.sc_y1 > 271) ui_st.sc_y1 = 271;
                push_st = &ui_st;
            }
        }
    }

    g_stage.vert_count = first_vert + vcount;
    vk_stage_push_cmd(topo, first_vert, vcount, push_st, fb_addr);
}

/* Multipass batching disabled permanently by default (opt-in via MC3_MP_BATCH=1):
 * reordering opaque+blended pairs (A0,B0,A1,B1 -> A0,A1,B0,B1) moves underground
 * building reflection walls ahead of road asphalt, causing Z-buffer holes/slabs
 * in the street. Mali-G31 Vulkan has ample GPU headroom (~6ms) without it. */
static void vk_stage_batch_multipass(vk_frame_list *fl) {
    static int s_mp_en = -1;
    if (s_mp_en < 0) s_mp_en = (getenv("MC3_MP_BATCH") != NULL);
    if (!s_mp_en || fl->cmd_count < 4u) return;
    static vk_vert *s_mp_verts = NULL;
    static uint32_t s_mp_vcap = 0;
    uint32_t n = fl->cmd_count, write_cmd = 0, i = 0;

    while (i < n) {
        const vk_cmd *c0 = &fl->cmds[i];
        int p = 0;
        uint32_t run_k = 0;
        if (!c0->is_raw && !c0->st.clear && c0->prim_topo == 0 && c0->mt_count == 0 &&
            c0->st.ztest && c0->st.zwrite && !c0->st.blend && !c0->st.stencil_enable) {
            for (int cand_p = 4; cand_p >= 2 && p == 0; cand_p--) {
                if (i + (uint32_t)(cand_p * 2) > n) continue;
                int ok = 1;
                uint32_t expect_v = c0->first_vert + c0->vert_count;
                for (int q = 1; q < cand_p; q++) {
                    const vk_cmd *cq = &fl->cmds[i + (uint32_t)q];
                    if (cq->is_raw || cq->first_vert != expect_v ||
                        cq->target_addr != c0->target_addr || cq->prim_topo != 0 ||
                        cq->mt_count != 0 || cq->st.stencil_enable ||
                        !cq->st.blend || !cq->st.ztest || cq->st.zfunc != c0->st.zfunc) {
                        ok = 0; break;
                    }
                    expect_v = cq->first_vert + cq->vert_count;
                }
                if (!ok) continue;
                uint32_t k = 1u;
                while (i + (k + 1u) * (uint32_t)cand_p <= n) {
                    const vk_cmd *a = &fl->cmds[i + k * (uint32_t)cand_p];
                    if (a->first_vert != expect_v ||
                        a->target_addr != c0->target_addr || a->prim_topo != 0 ||
                        a->mt_count != 0 || !vk_cmd_non_tex_eq(&c0->st, &a->st)) break;
                    uint32_t next_v = a->first_vert + a->vert_count;
                    int match = 1;
                    for (int q = 1; q < cand_p; q++) {
                        const vk_cmd *cq = &fl->cmds[i + k * (uint32_t)cand_p + (uint32_t)q];
                        if (cq->first_vert != next_v || !vk_cmd_exact_eq(&fl->cmds[i + (uint32_t)q], cq)) {
                            match = 0; break;
                        }
                        next_v = cq->first_vert + cq->vert_count;
                    }
                    if (!match) break;
                    expect_v = next_v;
                    k++;
                }
                if (k >= 2u) { p = cand_p; run_k = k; }
            }
        }
        if (p == 0) {
            fl->cmds[write_cmd++] = fl->cmds[i++];
            continue;
        }
        uint32_t run_first_vert = c0->first_vert;
        uint32_t last_idx = i + run_k * (uint32_t)p - 1u;
        uint32_t total_verts = (fl->cmds[last_idx].first_vert + fl->cmds[last_idx].vert_count) - run_first_vert;
        if (total_verts > s_mp_vcap) {
            uint32_t vcap = s_mp_vcap ? s_mp_vcap * 2u : 32768u;
            while (vcap < total_verts) vcap *= 2u;
            vk_vert *vp = (vk_vert *)realloc(s_mp_verts, (size_t)vcap * sizeof(*vp));
            if (!vp) {
                for (uint32_t q = 0; q < run_k * (uint32_t)p; q++) fl->cmds[write_cmd++] = fl->cmds[i + q];
                i += run_k * (uint32_t)p;
                continue;
            }
            s_mp_verts = vp; s_mp_vcap = vcap;
        }
        uint32_t voff = 0, p0_start = write_cmd;
        for (uint32_t k = 0; k < run_k; k++) {
            vk_cmd a = fl->cmds[i + k * (uint32_t)p];
            memcpy(s_mp_verts + voff, fl->verts + a.first_vert, (size_t)a.vert_count * sizeof(vk_vert));
            a.first_vert = run_first_vert + voff;
            voff += a.vert_count;
            if (write_cmd > p0_start && vk_cmd_exact_eq(&fl->cmds[write_cmd - 1u], &a)) {
                fl->cmds[write_cmd - 1u].vert_count += a.vert_count;
            } else {
                fl->cmds[write_cmd++] = a;
            }
        }
        for (int pass = 1; pass < p; pass++) {
            vk_cmd merged = fl->cmds[i + (uint32_t)pass];
            merged.first_vert = run_first_vert + voff;
            merged.vert_count = 0;
            for (uint32_t k = 0; k < run_k; k++) {
                const vk_cmd *src = &fl->cmds[i + k * (uint32_t)p + (uint32_t)pass];
                memcpy(s_mp_verts + voff, fl->verts + src->first_vert, (size_t)src->vert_count * sizeof(vk_vert));
                voff += src->vert_count;
                merged.vert_count += src->vert_count;
            }
            fl->cmds[write_cmd++] = merged;
        }
        memcpy(fl->verts + run_first_vert, s_mp_verts, (size_t)total_verts * sizeof(vk_vert));
        i += run_k * (uint32_t)p;
    }
    fl->cmd_count = write_cmd;
}

/* Async stage_worker SPSC ring on Core 3 (CPU-staged draws only; raw GPU T&L runs
 * in-place on Core 2 to avoid +4.5 MB/frame LPDDR3 copy traffic & keep Core 3 free
 * for PipeWire audio + Sway Wayland compositor). */
#define VK_SW_RING_SIZE 4096u
#define VK_SW_RING_MASK (VK_SW_RING_SIZE - 1u)
#define VK_SW_VERT_POOL (256u * 1024u)

typedef struct {
    int            prim;
    int            count;
    uint32_t       vert_off;
    uint32_t       fb_addr;
    psp_draw_state st;
    uint8_t        has_clut;
    uint8_t        clut[1024];
} vk_sw_job;

static vk_sw_job       g_sw_ring[VK_SW_RING_SIZE];
static psp_vertex      g_sw_vpool[VK_SW_VERT_POOL];
static uint32_t        g_sw_vpos = 0;
static volatile uint32_t g_sw_head = 0, g_sw_tail = 0;
static volatile int    g_sw_stop = 0, g_sw_sleeping = 0, g_sw_started = 0;
static pthread_t       g_sw_tid;
static pthread_mutex_t g_sw_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_sw_cv  = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_sw_empty_cv = PTHREAD_COND_INITIALIZER;
static uint32_t        g_sw_last_clut_gen = UINT32_MAX;
static uint8_t         g_sw_last_clut_buf[1024];
static uint32_t        g_sw_pending_voff = UINT32_MAX;
static int             g_sw_pending_vcap = 0;

static void *vk_stage_worker_main(void *arg) {
    (void)arg;
#if defined(__linux__) && defined(__aarch64__)
    if (!getenv("MC3_NO_PIN")) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(3, &cs);
        sched_setaffinity(0, sizeof(cs), &cs);
    }
#endif
    /* Slightly lower CFS priority than vulkan_present_loop / SDLAudioP2 / Sway */
    int nice_rc = nice(2);
    (void)nice_rc;
    for (;;) {
        uint32_t h = __atomic_load_n(&g_sw_head, __ATOMIC_RELAXED);
        uint32_t t = __atomic_load_n(&g_sw_tail, __ATOMIC_ACQUIRE);
        if (h == t) {
            pthread_mutex_lock(&g_sw_mtx);
            __atomic_store_n(&g_sw_sleeping, 1, __ATOMIC_SEQ_CST);
            t = __atomic_load_n(&g_sw_tail, __ATOMIC_SEQ_CST);
            if (h == t) {
                pthread_cond_broadcast(&g_sw_empty_cv);
                if (g_sw_stop) {
                    __atomic_store_n(&g_sw_sleeping, 0, __ATOMIC_RELAXED);
                    pthread_mutex_unlock(&g_sw_mtx);
                    break;
                }
                pthread_cond_wait(&g_sw_cv, &g_sw_mtx);
            }
            __atomic_store_n(&g_sw_sleeping, 0, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&g_sw_mtx);
            continue;
        }
        vk_sw_job *j = &g_sw_ring[h & VK_SW_RING_MASK];
        if (j->has_clut) {
            memcpy(g_sw_last_clut_buf, j->clut, 1024);
            j->st.clut = g_sw_last_clut_buf;
        } else if (j->st.tex_enable &&
                   (j->st.tex_fmt == PSP_TPSM_T4 || j->st.tex_fmt == PSP_TPSM_T8 ||
                    j->st.tex_fmt == PSP_TPSM_T16 || j->st.tex_fmt == PSP_TPSM_T32)) {
            j->st.clut = g_sw_last_clut_buf;
        } else {
            j->st.clut = NULL;
        }
        vk_draw_exec(j->prim, &g_sw_vpool[j->vert_off], j->count, &j->st, j->fb_addr);
        __atomic_store_n(&g_sw_head, h + 1u, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void vk_stage_worker_drain(void) {
    if (!g_sw_started) return;
    if (__atomic_load_n(&g_sw_head, __ATOMIC_ACQUIRE) ==
        __atomic_load_n(&g_sw_tail, __ATOMIC_RELAXED)) return;
    pthread_mutex_lock(&g_sw_mtx);
    pthread_cond_signal(&g_sw_cv);
    while (__atomic_load_n(&g_sw_head, __ATOMIC_ACQUIRE) !=
           __atomic_load_n(&g_sw_tail, __ATOMIC_RELAXED)) {
        pthread_cond_wait(&g_sw_empty_cv, &g_sw_mtx);
    }
    pthread_mutex_unlock(&g_sw_mtx);
}

static psp_vertex *vk_alloc_verts(int count) {
    if (!g_sw_started || count <= 0 || (uint32_t)count >= VK_SW_VERT_POOL / 4u) return NULL;
    if (g_sw_vpos + (uint32_t)count > VK_SW_VERT_POOL) {
        vk_stage_worker_drain();
        g_sw_vpos = 0;
    }
    g_sw_pending_voff = g_sw_vpos;
    g_sw_pending_vcap = count;
    return &g_sw_vpool[g_sw_vpos];
}

static void vk_draw(int prim, const psp_vertex *v, int count, const psp_draw_state *st) {
    if (!v || count <= 0) return;
    if (!g_sw_started || (uint32_t)count >= VK_SW_VERT_POOL / 4u) {
        vk_stage_worker_drain();
        vk_draw_exec(prim, v, count, st, g_fb_addr);
        return;
    }
    uint32_t t = __atomic_load_n(&g_sw_tail, __ATOMIC_RELAXED);
    uint32_t h = __atomic_load_n(&g_sw_head, __ATOMIC_ACQUIRE);
    if (t - h >= VK_SW_RING_SIZE - 1u) {
        vk_stage_worker_drain();
        t = __atomic_load_n(&g_sw_tail, __ATOMIC_RELAXED);
        h = __atomic_load_n(&g_sw_head, __ATOMIC_ACQUIRE);
    }
    uint32_t voff;
    if (g_sw_pending_voff != UINT32_MAX && v == &g_sw_vpool[g_sw_pending_voff] && count <= g_sw_pending_vcap) {
        voff = g_sw_pending_voff;
        g_sw_vpos = voff + (uint32_t)count;
    } else {
        if (g_sw_vpos + (uint32_t)count > VK_SW_VERT_POOL) {
            vk_stage_worker_drain();
            g_sw_vpos = 0;
        }
        voff = g_sw_vpos;
        memcpy(&g_sw_vpool[voff], v, (size_t)count * sizeof(psp_vertex));
        g_sw_vpos += (uint32_t)count;
    }
    g_sw_pending_voff = UINT32_MAX;
    g_sw_pending_vcap = 0;

    vk_sw_job *j = &g_sw_ring[t & VK_SW_RING_MASK];
    j->prim = prim; j->count = count; j->vert_off = voff; j->fb_addr = g_fb_addr;
    j->st = *st;
    if (st->tex_enable && st->clut &&
        (st->tex_fmt == PSP_TPSM_T4 || st->tex_fmt == PSP_TPSM_T8 ||
         st->tex_fmt == PSP_TPSM_T16 || st->tex_fmt == PSP_TPSM_T32) &&
        st->clut_gen != g_sw_last_clut_gen) {
        memcpy(j->clut, st->clut, 1024);
        j->has_clut = 1;
        g_sw_last_clut_gen = st->clut_gen;
    } else {
        j->has_clut = 0;
    }
    uint32_t nt = t + 1u;
    if ((nt - h) <= 4u || (nt & 15u) == 0u) {
        __atomic_store_n(&g_sw_tail, nt, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&g_sw_sleeping, __ATOMIC_SEQ_CST)) {
            pthread_mutex_lock(&g_sw_mtx);
            pthread_cond_signal(&g_sw_cv);
            pthread_mutex_unlock(&g_sw_mtx);
        }
    } else {
        __atomic_store_n(&g_sw_tail, nt, __ATOMIC_RELEASE);
    }
}

#ifdef PSP_RENDER_HAS_DRAW_RAW
static void vk_raw_vertex_offsets(uint32_t vtype, int *tex_off, int *col_off, int *nrm_off, int *pos_off) {
    static const int tex_sz[4]  = { 0, 1, 2, 4 };
    static const int col_sz[8]  = { 0, 0, 0, 0, 2, 2, 2, 4 };
    static const int norm_sz[4] = { 0, 1, 2, 4 };
    static const int pos_sz[4]  = { 0, 1, 2, 4 };
    int off = 0;
    int wt_fmt = (int)((vtype >> 9) & 3u);
    int wt_cnt = wt_fmt ? ((int)((vtype >> 14) & 7u) + 1) : 0;
    int ws = tex_sz[wt_fmt];
    if (ws) { off = (off + ws - 1) & ~(ws - 1); off += ws * wt_cnt; }
    int ts = tex_sz[vtype & 3u];
    if (ts) { off = (off + ts - 1) & ~(ts - 1); *tex_off = off; off += ts * 2; } else *tex_off = -1;
    int cs = col_sz[(vtype >> 2) & 7u];
    if (cs) { off = (off + cs - 1) & ~(cs - 1); *col_off = off; off += cs; } else *col_off = -1;
    int ns = norm_sz[(vtype >> 5) & 3u];
    if (ns) { off = (off + ns - 1) & ~(ns - 1); *nrm_off = off; off += ns * 3; } else *nrm_off = -1;
    int ps = pos_sz[(vtype >> 7) & 3u];
    if (ps) { off = (off + ps - 1) & ~(ps - 1); *pos_off = off; } else *pos_off = -1;
}

static int vk_raw_aabb_outside(const float mvp[16], const float mn[3], const float mx[3]) {
    uint8_t all_out = 0x3Fu;
    for (int ci = 0; ci < 8; ci++) {
        float x = (ci & 1) ? mx[0] : mn[0];
        float y = (ci & 2) ? mx[1] : mn[1];
        float z = (ci & 4) ? mx[2] : mn[2];
        float cx = mvp[0]*x + mvp[4]*y + mvp[8]*z  + mvp[12];
        float cy = mvp[1]*x + mvp[5]*y + mvp[9]*z  + mvp[13];
        float cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
        float cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
        uint8_t code = 0;
        if (cx < -cw) code |= 1;
        if (cx >  cw) code |= 2;
        if (cy < -cw) code |= 4;
        if (cy >  cw) code |= 8;
        if (cz < -cw) code |= 16;
        if (cz >  cw) code |= 32;
        all_out &= code;
        if (!all_out) return 0;
    }
    return 1;
}

static inline uint32_t vk_unpack_col16(uint16_t px, int col_fmt) {
    uint32_t r, g, b, a;
    if (col_fmt == 4) { /* 5650 (exact bit-replication, zero division) */
        r = px & 0x1Fu;         r = (r << 3) | (r >> 2);
        g = (px >> 5) & 0x3Fu;  g = (g << 2) | (g >> 4);
        b = (px >> 11) & 0x1Fu; b = (b << 3) | (b >> 2);
        a = 255u;
    } else if (col_fmt == 5) { /* 5551 */
        r = px & 0x1Fu;         r = (r << 3) | (r >> 2);
        g = (px >> 5) & 0x1Fu;  g = (g << 3) | (g >> 2);
        b = (px >> 10) & 0x1Fu; b = (b << 3) | (b >> 2);
        a = (px & 0x8000u) ? 255u : 0u;
    } else { /* 4444 */
        r = (px & 0xFu) * 17u;
        g = ((px >> 4) & 0xFu) * 17u;
        b = ((px >> 8) & 0xFu) * 17u;
        a = ((px >> 12) & 0xFu) * 17u;
    }
    return (a << 24) | (b << 16) | (g << 8) | r;
}

static int vk_ensure_raw16_verts(vk_frame_list *fl, uint32_t add) {
    uint32_t need = fl->raw16_vert_count + add;
    if (need <= fl->raw16_vert_cap) return 1;
    uint32_t ncap = fl->raw16_vert_cap ? fl->raw16_vert_cap * 2u : 16384u;
    while (ncap < need) ncap *= 2u;
    vk_raw_vert16 *p = (vk_raw_vert16 *)realloc(fl->raw16_verts, (size_t)ncap * sizeof(*p));
    if (!p) return 0;
    fl->raw16_verts = p; fl->raw16_vert_cap = ncap;
    return 1;
}

static int vk_ensure_raw_verts(vk_frame_list *fl, uint32_t add) {
    uint32_t need = fl->raw_vert_count + add;
    if (need <= fl->raw_vert_cap) return 1;
    uint32_t ncap = fl->raw_vert_cap ? fl->raw_vert_cap * 2u : 32768u;
    while (ncap < need) ncap *= 2u;
    vk_raw_vert *p = (vk_raw_vert *)realloc(fl->raw_verts, (size_t)ncap * sizeof(*p));
    if (!p) return 0;
    fl->raw_verts = p; fl->raw_vert_cap = ncap;
    return 1;
}

static int vk_ensure_raw_idxs(vk_frame_list *fl, uint32_t add) {
    uint32_t need = fl->raw_idx_count + add;
    if (need <= fl->raw_idx_cap) return 1;
    uint32_t ncap = fl->raw_idx_cap ? fl->raw_idx_cap * 2u : 65536u;
    while (ncap < need) ncap *= 2u;
    uint16_t *p = (uint16_t *)realloc(fl->raw_idxs, (size_t)ncap * sizeof(*p));
    if (!p) return 0;
    fl->raw_idxs = p; fl->raw_idx_cap = ncap;
    return 1;
}

static void vk_fill_raw_ubo(vk_raw_ubo *u, const psp_xform_state *xf, const psp_draw_state *st, uint32_t vtype, int is_raw16) {
    int pfmt = (int)((vtype >> 7) & 3u);
    if (is_raw16) {
        /* VK_FORMAT_R16G16B16A16_SNORM divides int16 by 32767.0 in HW;
         * VK_FORMAT_R16G16_UNORM divides uint16 by 65535.0 in HW. */
#if defined(__aarch64__)
        vst1q_f32(&u->mvp[0],  vmulq_n_f32(vld1q_f32(&xf->ndc_mvp[0]),  32767.0f));
        vst1q_f32(&u->mvp[4],  vmulq_n_f32(vld1q_f32(&xf->ndc_mvp[4]),  32767.0f));
        vst1q_f32(&u->mvp[8],  vmulq_n_f32(vld1q_f32(&xf->ndc_mvp[8]),  32767.0f));
        vst1q_f32(&u->mvp[12], vld1q_f32(&xf->ndc_mvp[12]));
#else
        for (int i = 0; i < 12; i++) u->mvp[i] = xf->ndc_mvp[i] * 32767.0f;
        for (int i = 12; i < 16; i++) u->mvp[i] = xf->ndc_mvp[i];
#endif
        u->wv_z[0] = xf->wv_z[0] * 32767.0f;
        u->wv_z[1] = xf->wv_z[1] * 32767.0f;
        u->wv_z[2] = xf->wv_z[2] * 32767.0f;
        u->wv_z[3] = xf->wv_z[3];
        u->uv_xform[0] = xf->u_scale * 65535.0f; u->uv_xform[1] = xf->u_off;
        u->uv_xform[2] = xf->v_scale * 65535.0f; u->uv_xform[3] = xf->v_off;
        u->scales_fog[0] = (pfmt == 1) ? (32767.0f / 128.0f) : (32767.0f / 32768.0f);
        u->scales_fog[1] = 1.0f;
    } else {
        float pscale = (pfmt == 1) ? (1.0f / 128.0f) : (pfmt == 2) ? (1.0f / 32768.0f) : 1.0f;
        memcpy(u->mvp, xf->ndc_mvp, 64);
        memcpy(u->wv_z, xf->wv_z, 16);
        u->uv_xform[0] = xf->u_scale; u->uv_xform[1] = xf->u_off;
        u->uv_xform[2] = xf->v_scale; u->uv_xform[3] = xf->v_off;
        u->scales_fog[0] = pscale; u->scales_fog[1] = 1.0f; /* SNORM8 normals already in [-1,1] */
    }
    u->scales_fog[2] = st->fog_far; u->scales_fog[3] = st->fog_dist;
    u->modes[0] = (g_mc3_cfg.fog_en && !st->clear && st->fog_enable) ? 1 : 0;
    u->modes[1] = xf->tex_map_mode;
    u->modes[2] = xf->tex_proj_mode;
    u->modes[3] = xf->lt_enable ? xf->cmat : 0;
    if (xf->lt_enable || xf->tex_map_mode == 2) {
        u->world_c0[0] = xf->world[0]; u->world_c0[1] = xf->world[1]; u->world_c0[2] = xf->world[2]; u->world_c0[3] = xf->world[9];
        u->world_c1[0] = xf->world[3]; u->world_c1[1] = xf->world[4]; u->world_c1[2] = xf->world[5]; u->world_c1[3] = xf->world[10];
        u->world_c2[0] = xf->world[6]; u->world_c2[1] = xf->world[7]; u->world_c2[2] = xf->world[8]; u->world_c2[3] = xf->world[11];
        u->env_lu[0] = xf->env_lu[0]; u->env_lu[1] = xf->env_lu[1]; u->env_lu[2] = xf->env_lu[2]; u->env_lu[3] = xf->rnorm ? 1.0f : 0.0f;
        u->env_lv[0] = xf->env_lv[0]; u->env_lv[1] = xf->env_lv[1]; u->env_lv[2] = xf->env_lv[2]; u->env_lv[3] = xf->lt_enable ? xf->spow : 0.0f;
    }
    if (xf->tex_map_mode == 1) {
        const float *tm = xf->tmat;
        u->tmat[0] = tm[0]; u->tmat[1] = tm[3]; u->tmat[2] = tm[6]; u->tmat[3] = tm[9];
        u->tmat[4] = tm[1]; u->tmat[5] = tm[4]; u->tmat[6] = tm[7]; u->tmat[7] = tm[10];
        u->tmat[8] = tm[2]; u->tmat[9] = tm[5]; u->tmat[10] = tm[8]; u->tmat[11] = tm[11];
    }
    if (xf->lt_enable) {
        memset(u->mat_emis, 0, sizeof(*u) - offsetof(vk_raw_ubo, mat_emis));
        u->mat_emis[0] = (float)(xf->emissive & 0xFFu) / 255.0f;
        u->mat_emis[1] = (float)((xf->emissive >> 8) & 0xFFu) / 255.0f;
        u->mat_emis[2] = (float)((xf->emissive >> 16) & 0xFFu) / 255.0f;
        u->mat_emis[3] = (float)((xf->emissive >> 24) & 0xFFu) / 255.0f;
        u->mat_amb[0]  = (float)(xf->material & 0xFFu) / 255.0f;
        u->mat_amb[1]  = (float)((xf->material >> 8) & 0xFFu) / 255.0f;
        u->mat_amb[2]  = (float)((xf->material >> 16) & 0xFFu) / 255.0f;
        u->mat_amb[3]  = (float)((xf->material >> 24) & 0xFFu) / 255.0f;
        u->mat_diff[0] = (float)(xf->diffuse & 0xFFu) / 255.0f;
        u->mat_diff[1] = (float)((xf->diffuse >> 8) & 0xFFu) / 255.0f;
        u->mat_diff[2] = (float)((xf->diffuse >> 16) & 0xFFu) / 255.0f;
        u->mat_diff[3] = 1.0f;
        u->mat_spec[0] = (float)(xf->specular & 0xFFu) / 255.0f;
        u->mat_spec[1] = (float)((xf->specular >> 8) & 0xFFu) / 255.0f;
        u->mat_spec[2] = (float)((xf->specular >> 16) & 0xFFu) / 255.0f;
        u->mat_spec[3] = 1.0f;
        u->lt_global_amb[0] = (float)(xf->ambient & 0xFFu) / 255.0f;
        u->lt_global_amb[1] = (float)((xf->ambient >> 8) & 0xFFu) / 255.0f;
        u->lt_global_amb[2] = (float)((xf->ambient >> 16) & 0xFFu) / 255.0f;
        for (int li = 0; li < 4; li++) {
            u->lt_on[li] = xf->lt_on[li];
            if (!xf->lt_on[li]) continue;
            u->lt_type[li] = xf->lt_type[li];
            u->lt_comp[li] = xf->lt_comp[li];
            float px = xf->lt_pos[li][0], py = xf->lt_pos[li][1], pz = xf->lt_pos[li][2];
            if (xf->lt_type[li] == 0) {
                float ll = sqrtf(px * px + py * py + pz * pz);
                if (ll > 1e-8f) { float inv = 1.0f / ll; px *= inv; py *= inv; pz *= inv; }
                else { px = py = pz = 0.0f; }
            }
            u->lt_pos[li * 4 + 0] = px;
            u->lt_pos[li * 4 + 1] = py;
            u->lt_pos[li * 4 + 2] = pz;
            u->lt_pos[li * 4 + 3] = xf->lt_spot_exp[li];
            float dx = xf->lt_dir[li][0], dy = xf->lt_dir[li][1], dz = xf->lt_dir[li][2];
            if (xf->lt_type[li] == 2) {
                float dl = sqrtf(dx * dx + dy * dy + dz * dz);
                if (dl > 1e-8f) { float inv = 1.0f / dl; dx *= inv; dy *= inv; dz *= inv; }
                else { dx = dy = dz = 0.0f; }
            }
            u->lt_dir[li * 4 + 0] = dx;
            u->lt_dir[li * 4 + 1] = dy;
            u->lt_dir[li * 4 + 2] = dz;
            u->lt_dir[li * 4 + 3] = xf->lt_spot_cut[li];
            u->lt_att[li * 4 + 0] = xf->lt_att[li][0];
            u->lt_att[li * 4 + 1] = xf->lt_att[li][1];
            u->lt_att[li * 4 + 2] = xf->lt_att[li][2];
            for (int ch = 0; ch < 3; ch++) {
                u->lt_amb[li * 4 + ch]  = (float)((xf->lt_col[li][0] >> (ch * 8)) & 0xFFu) / 255.0f;
                u->lt_diff[li * 4 + ch] = (float)((xf->lt_col[li][1] >> (ch * 8)) & 0xFFu) / 255.0f;
                u->lt_spec[li * 4 + ch] = (float)((xf->lt_col[li][2] >> (ch * 8)) & 0xFFu) / 255.0f;
            }
        }
    }
}

static void vk_draw_raw(int prim, const void *vdata, const void *idata,
                        uint32_t count, int stride, uint32_t vtype, int isz,
                        const psp_xform_state *xf, const psp_draw_state *st) {
    if (!vdata || count == 0 || stride <= 0 || !xf || !st) return;
    vk_stage_worker_drain();
    const int rp = g_gpu_prof_en > 0;
    uint64_t rp_t0 = rp ? vk_now_us() : 0;
    if (rp) {
        g_rp_calls++;
    }

    uint8_t topo = 0;
    uint32_t out_idx_count = 0;
    switch (prim) {
    case PSP_PRIM_POINTS:         topo = 2; out_idx_count = count; break;
    case PSP_PRIM_LINES:          topo = 1; out_idx_count = count & ~1u; break;
    case PSP_PRIM_LINE_STRIP:     topo = 1; out_idx_count = (count >= 2u) ? (count - 1u) * 2u : 0u; break;
    case PSP_PRIM_TRIANGLES:      topo = 0; out_idx_count = (count / 3u) * 3u; break;
    case PSP_PRIM_TRIANGLE_STRIP: topo = 0; out_idx_count = (count >= 3u) ? (count - 2u) * 3u : 0u; break;
    case PSP_PRIM_TRIANGLE_FAN:   topo = 0; out_idx_count = (count >= 3u) ? (count - 2u) * 3u : 0u; break;
    default: return;
    }
    if (out_idx_count == 0) return;

    uint32_t nverts = count;
    if (isz > 0) {
        if (!idata) return;
        uint32_t max_idx = 0;
#ifdef PSP_XFORM_HAS_RAW_NVERTS
        if (xf->raw_nverts > 0u) {
            max_idx = xf->raw_nverts - 1u;
        } else
#endif
        if (isz == 1) {
            const uint8_t *ip = (const uint8_t *)idata;
            for (uint32_t k = 0; k < count; k++) if (ip[k] > max_idx) max_idx = ip[k];
        } else if (isz == 2) {
            const uint16_t *ip = (const uint16_t *)idata;
            for (uint32_t k = 0; k < count; k++) if (ip[k] > max_idx) max_idx = ip[k];
        } else {
            const uint32_t *ip = (const uint32_t *)idata;
            for (uint32_t k = 0; k < count; k++) if (ip[k] > max_idx) max_idx = ip[k];
        }
        nverts = max_idx + 1u;
    }
    if (nverts > 65535u) return;

    static uint32_t s_rv_vtype = ~0u;
    static int s_rv_to = -1, s_rv_co = -1, s_rv_no = -1, s_rv_po = -1;
    if (vtype != s_rv_vtype) {
        vk_raw_vertex_offsets(vtype, &s_rv_to, &s_rv_co, &s_rv_no, &s_rv_po);
        s_rv_vtype = vtype;
    }
    int to = s_rv_to, co = s_rv_co, no = s_rv_no, po = s_rv_po;
    if (po < 0) return;
    int pfmt = (int)((vtype >> 7) & 3u);
    int cfmt = (int)((vtype >> 2) & 7u);
    int tfmt = (int)(vtype & 3u);
    int nfmt = (int)((vtype >> 5) & 3u);
    const int is_raw16 = ((pfmt == 1 || pfmt == 2) && tfmt <= 2) ? 1 : 0;

    /* Pack & deduplicate SSBO transform entry BEFORE vertex unpack so is_raw16 can
     * embed uint16 xform_idx directly into vk_raw_vert16._ppad (cross-matrix batching!). */
    extern uint32_t g_psp_ge_xf_gen;
    extern uint32_t g_psp_ge_ds_gen;
    static uint32_t s_last_xf_gen = 0;
    static uint16_t s_last_xf_xidx = 0;
    static float    s_last_xf_ffar = 0.0f, s_last_xf_fdist = 0.0f;
    static uint8_t  s_last_xf_is16 = 0, s_last_xf_pfmt = 0, s_last_xf_fog = 0, s_last_xf_valid = 0;
    static uint32_t s_last_cmd_ds_gen = 0;
    static uint8_t  s_last_cmd_ds_valid = 0;
    if (g_stage.raw_ubo_count == 0u) s_last_xf_valid = 0;
    if (g_stage.cmd_count == 0u) s_last_cmd_ds_valid = 0;
    uint16_t xidx = 0;
    int ubo_found = 0;
    int fog_m = (g_mc3_cfg.fog_en && !st->clear && st->fog_enable) ? 1 : 0;
    if (s_last_xf_valid && g_psp_ge_xf_gen == s_last_xf_gen &&
        s_last_xf_is16 == (uint8_t)is_raw16 && s_last_xf_pfmt == (uint8_t)pfmt &&
        s_last_xf_fog == (uint8_t)fog_m && s_last_xf_xidx < g_stage.raw_ubo_count &&
        (!fog_m || (s_last_xf_ffar == st->fog_far && s_last_xf_fdist == st->fog_dist))) {
        xidx = s_last_xf_xidx;
        ubo_found = 1;
    }
    if (!ubo_found) {
        vk_raw_ubo ubo_tmp;
        vk_fill_raw_ubo(&ubo_tmp, xf, st, vtype, is_raw16);
        const size_t ubo_cmp_sz = xf->lt_enable ? sizeof(vk_raw_ubo) :
                                  (xf->tex_map_mode ? offsetof(vk_raw_ubo, mat_emis) : offsetof(vk_raw_ubo, world_c0));
        uint32_t ubo_scan = g_stage.raw_ubo_count < 4u ? g_stage.raw_ubo_count : 4u;
        for (uint32_t ui = 1u; ui <= ubo_scan; ui++) {
            uint32_t cand = g_stage.raw_ubo_count - ui;
            if (g_stage.raw_ubos[cand].mvp[0] == ubo_tmp.mvp[0] &&
                g_stage.raw_ubos[cand].mvp[12] == ubo_tmp.mvp[12] &&
                memcmp(&g_stage.raw_ubos[cand], &ubo_tmp, ubo_cmp_sz) == 0) {
                xidx = (uint16_t)cand;
                ubo_found = 1;
                break;
            }
        }
        if (!ubo_found) {
            if (g_stage.raw_ubo_count >= VK_RAW_UBO_MAX) return;
            if (g_stage.raw_ubo_count >= g_stage.raw_ubo_cap) {
                uint32_t ncap = g_stage.raw_ubo_cap ? g_stage.raw_ubo_cap * 2u : 512u;
                if (ncap > VK_RAW_UBO_MAX) ncap = VK_RAW_UBO_MAX;
                vk_raw_ubo *up = (vk_raw_ubo *)realloc(g_stage.raw_ubos, (size_t)ncap * sizeof(*up));
                if (!up) return;
                g_stage.raw_ubos = up; g_stage.raw_ubo_cap = ncap;
            }
            xidx = (uint16_t)g_stage.raw_ubo_count++;
            if (xf->lt_enable) {
                g_stage.raw_ubos[xidx] = ubo_tmp;
            } else {
                memcpy(&g_stage.raw_ubos[xidx], &ubo_tmp, ubo_cmp_sz);
                g_stage.raw_ubos[xidx].lt_on[0] = -1; /* sentinel: never match a lit draw */
            }
        }
        s_last_xf_gen = g_psp_ge_xf_gen;
        s_last_xf_xidx = xidx;
        s_last_xf_ffar = st->fog_far;
        s_last_xf_fdist = st->fog_dist;
        s_last_xf_is16 = (uint8_t)is_raw16;
        s_last_xf_pfmt = (uint8_t)pfmt;
        s_last_xf_fog = (uint8_t)fog_m;
        s_last_xf_valid = 1;
    }
    const uint32_t xidx_hi = (uint32_t)xidx << 16;
    uint64_t rp_t_ubo = rp ? vk_now_us() : 0;
    if (rp) g_rp_ubo_us += rp_t_ubo - rp_t0;

    /* 128-slot O(1) direct-mapped raw vertex cache with content fingerprint & frame generation:
     * zero memset per frame, zero linear scan, unpacks each shared static VB once per frame. */
    #define VK_RAW_VCACHE_SLOTS 128u
    static struct {
        const void *vdata;
        uint32_t    nverts, vtype, mat, vbase, fp0, fp1, gen;
        int         stride;
        uint16_t    xidx;
        uint8_t     is_raw16;
    } s_rvcache[VK_RAW_VCACHE_SLOTS];
    static uint32_t s_rvcache_gen = 1u;
    if (g_stage.raw_vert_count == 0u && g_stage.raw16_vert_count == 0u) {
        if (++s_rvcache_gen == 0u) { memset(s_rvcache, 0, sizeof(s_rvcache)); s_rvcache_gen = 1u; }
    }

    uint32_t mat_key = (cfmt == 0) ? xf->material : 0u;
    uint32_t fp0 = 0, fp1 = 0;
    if (nverts > 0 && stride >= 4) {
        memcpy(&fp0, vdata, 4);
        memcpy(&fp1, (const uint8_t *)vdata + (size_t)(nverts - 1u) * (uint32_t)stride, 4);
    }
    uint32_t vbase = 0;
    int hit = 0;
    uint32_t rv_slot = (uint32_t)((((uintptr_t)vdata >> 4) ^ ((uintptr_t)vdata >> 11) ^ vtype ^ (is_raw16 ? (uint32_t)xidx : 0u)) & (VK_RAW_VCACHE_SLOTS - 1u));
    if (s_rvcache[rv_slot].gen == s_rvcache_gen &&
        s_rvcache[rv_slot].vdata == vdata && s_rvcache[rv_slot].nverts >= nverts &&
        s_rvcache[rv_slot].vtype == vtype && s_rvcache[rv_slot].stride == stride &&
        s_rvcache[rv_slot].mat == mat_key && s_rvcache[rv_slot].is_raw16 == (uint8_t)is_raw16 &&
        (!is_raw16 || s_rvcache[rv_slot].xidx == xidx) &&
        s_rvcache[rv_slot].fp0 == fp0 && s_rvcache[rv_slot].fp1 == fp1) {
        vbase = s_rvcache[rv_slot].vbase;
        hit = 1;
        if (rp) g_rp_vhits++;
    }
    if (!hit) {
        const uint8_t *src_base = (const uint8_t *)vdata;
        const int need_nrm = (xf->lt_enable || xf->tex_map_mode == 2 ||
                              (xf->tex_map_mode == 1 && xf->tex_proj_mode >= 2)) ? 1 : 0;
        const int has_nrm = (need_nrm && nfmt != 0) ? 1 : 0;
        const uint32_t mat_rgba = xf->material;

        if (is_raw16) {
            if (!vk_ensure_raw16_verts(&g_stage, nverts)) return;
            vbase = g_stage.raw16_vert_count;
            vk_raw_vert16 *dst16 = &g_stage.raw16_verts[vbase];

            if (pfmt == 2 && tfmt == 2 && cfmt == 0 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t2c0_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    memcpy(&dst16[k].u, vp + to, 4);
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 2 && cfmt == 0 && nfmt == 1) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t2c0n1_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, no, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    memcpy(&dst16[k].u, vp + to, 4);
                    const int8_t *nq = (const int8_t *)(vp + no);
                    dst16[k].nx = nq[0]; dst16[k].ny = nq[1]; dst16[k].nz = nq[2]; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 2 && cfmt == 0 && nfmt == 2) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t2c0n2_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, no, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    memcpy(&dst16[k].u, vp + to, 4);
                    int16_t nq[3]; memcpy(nq, vp + no, 6);
                    dst16[k].nx = (int8_t)(nq[0] >> 8); dst16[k].ny = (int8_t)(nq[1] >> 8); dst16[k].nz = (int8_t)(nq[2] >> 8); dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 2 && cfmt == 7 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t2c7_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, co, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    memcpy(&dst16[k].rgba, vp + co, 4);
                    memcpy(&dst16[k].u, vp + to, 4);
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 2 && cfmt == 7 && nfmt == 1) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t2c7n1_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, co, no, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    memcpy(&dst16[k].rgba, vp + co, 4);
                    memcpy(&dst16[k].u, vp + to, 4);
                    const int8_t *nq = (const int8_t *)(vp + no);
                    dst16[k].nx = nq[0]; dst16[k].ny = nq[1]; dst16[k].nz = nq[2]; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 1 && cfmt == 0 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t1c0_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    dst16[k].u = vp[to]; dst16[k].v = vp[to + 1];
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 1 && cfmt == 7 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t1c7_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, co, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    memcpy(&dst16[k].rgba, vp + co, 4);
                    dst16[k].u = vp[to]; dst16[k].v = vp[to + 1];
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 1 && cfmt == 4 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t1c4_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, co, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    uint16_t px16; memcpy(&px16, vp + co, 2);
                    dst16[k].rgba = vk_unpack_col16(px16, 4);
                    dst16[k].u = vp[to]; dst16[k].v = vp[to + 1];
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 1 && tfmt == 1 && cfmt == 0 && nfmt == 1) {
#if defined(__aarch64__)
                vk_unpack_raw16_p1t1c0n1_asm(dst16, src_base, nverts, (uint32_t)stride, po, to, no, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    const int8_t *pq = (const int8_t *)(vp + po);
                    dst16[k].x = pq[0]; dst16[k].y = pq[1]; dst16[k].z = pq[2]; dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    dst16[k].u = vp[to]; dst16[k].v = vp[to + 1];
                    const int8_t *nq = (const int8_t *)(vp + no);
                    dst16[k].nx = nq[0]; dst16[k].ny = nq[1]; dst16[k].nz = nq[2]; dst16[k]._npad = 0;
                }
#endif
            } else if (pfmt == 2 && tfmt == 0 && cfmt == 0 && !has_nrm) {
#if defined(__aarch64__)
                vk_unpack_raw16_p2t0c0_asm(dst16, src_base, nverts, (uint32_t)stride, po, mat_rgba, xidx_hi);
#else
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    dst16[k].rgba = mat_rgba;
                    dst16[k].u = 0; dst16[k].v = 0;
                    dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                }
#endif
            } else {
                if (rp) { g_rp_fbv += nverts; g_rp_fb_vtype = vtype; g_rp_fb_nrm = (uint32_t)has_nrm; }
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    if (pfmt == 1) {
                        const int8_t *q = (const int8_t *)(vp + po);
                        dst16[k].x = q[0]; dst16[k].y = q[1]; dst16[k].z = q[2]; dst16[k]._ppad = (int16_t)xidx;
                    } else {
                        memcpy(&dst16[k].x, vp + po, 6); dst16[k]._ppad = (int16_t)xidx;
                    }
                    if (cfmt == 7) {
                        memcpy(&dst16[k].rgba, vp + co, 4);
                    } else if (cfmt >= 4 && cfmt <= 6) {
                        uint16_t px16; memcpy(&px16, vp + co, 2);
                        dst16[k].rgba = vk_unpack_col16(px16, cfmt);
                    } else {
                        dst16[k].rgba = mat_rgba;
                    }
                    if (tfmt == 2) {
                        memcpy(&dst16[k].u, vp + to, 4);
                    } else if (tfmt == 1) {
                        dst16[k].u = vp[to]; dst16[k].v = vp[to + 1];
                    } else {
                        dst16[k].u = 0; dst16[k].v = 0;
                    }
                    if (!need_nrm || nfmt == 0) {
                        dst16[k].nx = 0; dst16[k].ny = 0; dst16[k].nz = 127; dst16[k]._npad = 0;
                    } else if (nfmt == 1) {
                        const int8_t *q = (const int8_t *)(vp + no);
                        dst16[k].nx = q[0]; dst16[k].ny = q[1]; dst16[k].nz = q[2]; dst16[k]._npad = 0;
                    } else if (nfmt == 2) {
                        int16_t q[3]; memcpy(q, vp + no, 6);
                        dst16[k].nx = (int8_t)(q[0] >> 8);
                        dst16[k].ny = (int8_t)(q[1] >> 8);
                        dst16[k].nz = (int8_t)(q[2] >> 8);
                        dst16[k]._npad = 0;
                    } else {
                        float q[3]; memcpy(q, vp + no, 12);
                        float fx = q[0] * 127.0f, fy = q[1] * 127.0f, fz = q[2] * 127.0f;
                        dst16[k].nx = (int8_t)(fx < -127.0f ? -127.0f : (fx > 127.0f ? 127.0f : fx));
                        dst16[k].ny = (int8_t)(fy < -127.0f ? -127.0f : (fy > 127.0f ? 127.0f : fy));
                        dst16[k].nz = (int8_t)(fz < -127.0f ? -127.0f : (fz > 127.0f ? 127.0f : fz));
                        dst16[k]._npad = 0;
                    }
                }
            }
            g_stage.raw16_vert_count += nverts;
        } else {
            if (!vk_ensure_raw_verts(&g_stage, nverts)) return;
            vbase = g_stage.raw_vert_count;
            vk_raw_vert *dst = &g_stage.raw_verts[vbase];

            if (pfmt == 3 && tfmt == 3 && cfmt == 0 && !need_nrm) {
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    float pq[3], tq[2];
                    memcpy(pq, vp + po, 12);
                    memcpy(tq, vp + to, 8);
                    dst[k].x = pq[0]; dst[k].y = pq[1]; dst[k].z = pq[2];
                    dst[k].rgba = mat_rgba;
                    dst[k].u = tq[0]; dst[k].v = tq[1];
                    dst[k].nx = 0; dst[k].ny = 0; dst[k].nz = 127; dst[k]._npad = 0;
                }
            } else if (pfmt == 3 && tfmt == 3 && cfmt == 7 && !need_nrm) {
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    float pq[3], tq[2];
                    memcpy(pq, vp + po, 12);
                    memcpy(tq, vp + to, 8);
                    dst[k].x = pq[0]; dst[k].y = pq[1]; dst[k].z = pq[2];
                    memcpy(&dst[k].rgba, vp + co, 4);
                    dst[k].u = tq[0]; dst[k].v = tq[1];
                    dst[k].nx = 0; dst[k].ny = 0; dst[k].nz = 127; dst[k]._npad = 0;
                }
            } else if (pfmt == 3 && tfmt == 2 && cfmt == 7 && !need_nrm) {
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    float pq[3]; uint16_t tq[2];
                    memcpy(pq, vp + po, 12);
                    memcpy(tq, vp + to, 4);
                    dst[k].x = pq[0]; dst[k].y = pq[1]; dst[k].z = pq[2];
                    memcpy(&dst[k].rgba, vp + co, 4);
                    dst[k].u = (float)tq[0]; dst[k].v = (float)tq[1];
                    dst[k].nx = 0; dst[k].ny = 0; dst[k].nz = 127; dst[k]._npad = 0;
                }
            } else {
                if (rp) { g_rp_fbv += nverts; g_rp_fb_vtype = vtype; g_rp_fb_nrm = (uint32_t)has_nrm; }
                for (uint32_t k = 0; k < nverts; k++) {
                    const uint8_t *vp = src_base + (size_t)k * (uint32_t)stride;
                    float px, py, pz;
                    if (pfmt == 1) {
                        const int8_t *q = (const int8_t *)(vp + po);
                        px = (float)q[0]; py = (float)q[1]; pz = (float)q[2];
                    } else if (pfmt == 2) {
                        int16_t q[3]; memcpy(q, vp + po, 6);
                        px = (float)q[0]; py = (float)q[1]; pz = (float)q[2];
                    } else {
                        float q[3]; memcpy(q, vp + po, 12);
                        px = q[0]; py = q[1]; pz = q[2];
                    }
                    dst[k].x = px; dst[k].y = py; dst[k].z = pz;

                    if (cfmt == 7) {
                        memcpy(&dst[k].rgba, vp + co, 4);
                    } else if (cfmt >= 4 && cfmt <= 6) {
                        uint16_t px16; memcpy(&px16, vp + co, 2);
                        dst[k].rgba = vk_unpack_col16(px16, cfmt);
                    } else {
                        dst[k].rgba = mat_rgba;
                    }

                    if (tfmt == 1) {
                        const uint8_t *q = vp + to;
                        dst[k].u = (float)q[0]; dst[k].v = (float)q[1];
                    } else if (tfmt == 2) {
                        uint16_t q[2]; memcpy(q, vp + to, 4);
                        dst[k].u = (float)q[0]; dst[k].v = (float)q[1];
                    } else if (tfmt == 3) {
                        float q[2]; memcpy(q, vp + to, 8);
                        dst[k].u = q[0]; dst[k].v = q[1];
                    } else {
                        dst[k].u = 0.0f; dst[k].v = 0.0f;
                    }

                    if (!need_nrm || nfmt == 0) {
                        dst[k].nx = 0; dst[k].ny = 0; dst[k].nz = 127; dst[k]._npad = 0;
                    } else if (nfmt == 1) {
                        const int8_t *q = (const int8_t *)(vp + no);
                        dst[k].nx = q[0]; dst[k].ny = q[1]; dst[k].nz = q[2]; dst[k]._npad = 0;
                    } else if (nfmt == 2) {
                        int16_t q[3]; memcpy(q, vp + no, 6);
                        dst[k].nx = (int8_t)(q[0] >> 8);
                        dst[k].ny = (int8_t)(q[1] >> 8);
                        dst[k].nz = (int8_t)(q[2] >> 8);
                        dst[k]._npad = 0;
                    } else {
                        float q[3]; memcpy(q, vp + no, 12);
                        float fx = q[0] * 127.0f, fy = q[1] * 127.0f, fz = q[2] * 127.0f;
                        dst[k].nx = (int8_t)(fx < -127.0f ? -127.0f : (fx > 127.0f ? 127.0f : fx));
                        dst[k].ny = (int8_t)(fy < -127.0f ? -127.0f : (fy > 127.0f ? 127.0f : fy));
                        dst[k].nz = (int8_t)(fz < -127.0f ? -127.0f : (fz > 127.0f ? 127.0f : fz));
                        dst[k]._npad = 0;
                    }
                }
            }
            g_stage.raw_vert_count += nverts;
        }
        s_rvcache[rv_slot].vdata = vdata;
        s_rvcache[rv_slot].nverts = nverts;
        s_rvcache[rv_slot].vtype = vtype;
        s_rvcache[rv_slot].stride = stride;
        s_rvcache[rv_slot].mat = mat_key;
        s_rvcache[rv_slot].vbase = vbase;
        s_rvcache[rv_slot].fp0 = fp0;
        s_rvcache[rv_slot].fp1 = fp1;
        s_rvcache[rv_slot].is_raw16 = (uint8_t)is_raw16;
        s_rvcache[rv_slot].xidx = xidx;
        s_rvcache[rv_slot].gen = s_rvcache_gen;
    }

    /* Let Mali-G31 Vulkan hardware frustum clipping handle visibility (no CPU AABB popping). */

    /* Build 16-bit index slice */
    uint64_t rp_t1 = rp ? vk_now_us() : 0;
    if (rp) g_rp_unp_us += rp_t1 - rp_t_ubo;
    if (!vk_ensure_raw_idxs(&g_stage, out_idx_count)) return;
    uint32_t first_idx = g_stage.raw_idx_count;
    uint16_t *idst = &g_stage.raw_idxs[first_idx];
    #define RD_IDX(k) ((isz == 0) ? (uint16_t)(k) : (isz == 1) ? (uint16_t)((const uint8_t *)idata)[k] : \
                       (isz == 2) ? ((const uint16_t *)idata)[k] : (uint16_t)((const uint32_t *)idata)[k])
    if (prim == PSP_PRIM_TRIANGLES) {
        if (isz == 2) {
            memcpy(idst, idata, (size_t)out_idx_count * 2u);
        } else if (isz == 0) {
            for (uint32_t k = 0; k < out_idx_count; k++) idst[k] = (uint16_t)k;
        } else {
            for (uint32_t k = 0; k < out_idx_count; k++) idst[k] = RD_IDX(k);
        }
    } else if (prim == PSP_PRIM_TRIANGLE_STRIP) {
        uint16_t *p = idst;
        uint32_t k = 0;
        if (isz == 0) {
            /* Zero-load sequential 2-triangle unrolled strip expansion */
            for (; k + 3u < count; k += 2u) {
                uint16_t a = (uint16_t)k, b = (uint16_t)(k + 1u), c = (uint16_t)(k + 2u), d = (uint16_t)(k + 3u);
                p[0] = a; p[1] = b; p[2] = c;
                p[3] = c; p[4] = b; p[5] = d;
                p += 6;
            }
            if (k + 2u < count) {
                p[0] = (uint16_t)k; p[1] = (uint16_t)(k + 1u); p[2] = (uint16_t)(k + 2u);
            }
        } else if (isz == 2) {
            const uint16_t *ip = (const uint16_t *)idata;
            for (; k + 3u < count; k += 2u) {
                uint16_t a = ip[k], b = ip[k + 1u], c = ip[k + 2u], d = ip[k + 3u];
                p[0] = a; p[1] = b; p[2] = c;
                p[3] = c; p[4] = b; p[5] = d;
                p += 6;
            }
            if (k + 2u < count) {
                p[0] = ip[k]; p[1] = ip[k + 1u]; p[2] = ip[k + 2u];
            }
        } else {
            for (; k + 3u < count; k += 2u) {
                uint16_t a = RD_IDX(k), b = RD_IDX(k + 1u), c = RD_IDX(k + 2u), d = RD_IDX(k + 3u);
                p[0] = a; p[1] = b; p[2] = c;
                p[3] = c; p[4] = b; p[5] = d;
                p += 6;
            }
            if (k + 2u < count) {
                p[0] = RD_IDX(k); p[1] = RD_IDX(k + 1u); p[2] = RD_IDX(k + 2u);
            }
        }
    } else if (prim == PSP_PRIM_TRIANGLE_FAN) {
        uint16_t *p = idst;
        uint16_t v0 = RD_IDX(0);
        for (uint32_t k = 1u; k + 1u < count; k++) {
            p[0] = v0; p[1] = RD_IDX(k); p[2] = RD_IDX(k + 1u);
            p += 3;
        }
    } else if (prim == PSP_PRIM_LINE_STRIP) {
        uint16_t *p = idst;
        for (uint32_t k = 0; k + 1u < count; k++) {
            p[0] = RD_IDX(k); p[1] = RD_IDX(k + 1u);
            p += 2;
        }
    } else {
        for (uint32_t k = 0; k < out_idx_count; k++) idst[k] = RD_IDX(k);
    }
    #undef RD_IDX
    g_stage.raw_idx_count += out_idx_count;
    uint64_t rp_t2 = rp ? vk_now_us() : 0;
    if (rp) g_rp_idx_us += rp_t2 - rp_t1;

    const uint8_t raw_lit = xf->lt_enable ? 1u : 0u;
    const uint8_t opq_a = (cfmt == 4 || (cfmt == 0 && (xf->material >> 24) == 0xFFu)) ? 1u : 0u;
    uint64_t rp_t3 = rp_t2;

    /* Ultra-fast O(1) merge when NO GE state command executed since prev draw:
     * skips texture hash, CLUT hash, AND all 45 comparisons in vk_cmd_non_tex_eq!
     * With SSBO + per-vertex a_xidx, is_raw16 draws merge even across DIFFERENT matrices! */
    if (g_mc3_cfg.draw_merge_en && s_last_cmd_ds_valid &&
        g_psp_ge_ds_gen == s_last_cmd_ds_gen && g_stage.cmd_count > 0u) {
        vk_cmd *prev = &g_stage.cmds[g_stage.cmd_count - 1u];
        if (prev->is_raw && prev->is_raw16 == (uint8_t)is_raw16 &&
            prev->opaque_alpha == opq_a &&
            prev->target_addr == g_fb_addr && prev->mt_count == 0 &&
            (is_raw16 || prev->xform_idx == xidx) && prev->raw_lit == raw_lit && prev->prim_topo == topo &&
            prev->raw_first_idx + prev->vert_count == first_idx &&
            vbase >= prev->raw_vbase && (vbase - prev->raw_vbase) + nverts <= 65535u) {
            uint32_t vdelta = vbase - prev->raw_vbase;
            if (vdelta != 0u) {
                uint16_t vd16 = (uint16_t)vdelta;
                uint32_t k = 0;
#if defined(__aarch64__)
                uint16x8_t vdv = vdupq_n_u16(vd16);
                for (; k + 8u <= out_idx_count; k += 8u) {
                    vst1q_u16(idst + k, vaddq_u16(vld1q_u16(idst + k), vdv));
                }
#endif
                for (; k < out_idx_count; k++) idst[k] = (uint16_t)(idst[k] + vd16);
            }
            prev->vert_count += out_idx_count;
            if (rp) g_rp_cmd_us += vk_now_us() - rp_t3;
            return;
        }
    }

    /* 1024-slot O(1) direct-mapped per-frame texture hash cache + 256-slot CLUT dedup
     * (zero memset per frame, zero linear scan, eliminates 32-slot thrashing on 766-tex scenes). */
    static struct {
        uint32_t addr, hash, gen;
        uint16_t w, h, bw;
        uint8_t  fmt;
    } s_thash[1024];
    static struct {
        uint32_t hash, clut_offset, gen;
        uint16_t off, hlen;
    } s_cdedup[256];
    static uint32_t s_thash_gen = 1u;
    if (g_stage.cmd_count == 0u) {
        if (++s_thash_gen == 0u) {
            memset(s_thash, 0, sizeof(s_thash));
            memset(s_cdedup, 0, sizeof(s_cdedup));
            s_thash_gen = 1u;
        }
    }

    uint32_t cmd_data_hash = 0;
    if (st->tex_enable && st->tex_addr) {
        uint32_t tphys = st->tex_addr & 0x1FFFFFFFu;
        if (tphys >= 0x08000000u) {
            uint32_t ts = ((st->tex_addr >> 4) ^ (st->tex_addr >> 14)) & 1023u;
            if (s_thash[ts].gen == s_thash_gen && s_thash[ts].addr == st->tex_addr &&
                s_thash[ts].w == (uint16_t)st->tex_w && s_thash[ts].h == (uint16_t)st->tex_h &&
                s_thash[ts].bw == (uint16_t)st->tex_bw && s_thash[ts].fmt == (uint8_t)st->tex_fmt) {
                cmd_data_hash = s_thash[ts].hash;
            } else {
                cmd_data_hash = hash_tex_sample(st->tex_addr, st->tex_w, st->tex_h, st->tex_bw, st->tex_fmt);
                s_thash[ts].addr = st->tex_addr;
                s_thash[ts].hash = cmd_data_hash;
                s_thash[ts].w = (uint16_t)st->tex_w;
                s_thash[ts].h = (uint16_t)st->tex_h;
                s_thash[ts].bw = (uint16_t)st->tex_bw;
                s_thash[ts].fmt = (uint8_t)st->tex_fmt;
                s_thash[ts].gen = s_thash_gen;
            }
        }
    }

    /* Compute hardware-CRC32 CLUT hash with O(1) st->clut_gen cache (zero hash when CLUT unchanged!) */
    int has_clut = (st->tex_enable && st->clut &&
                    (st->tex_fmt == PSP_TPSM_T4 || st->tex_fmt == PSP_TPSM_T8 ||
                     st->tex_fmt == PSP_TPSM_T16 || st->tex_fmt == PSP_TPSM_T32));
    uint32_t cmd_clut_hash = 0;
    uint32_t clut_off = 0, clut_hlen = 0;
    if (has_clut) {
        static uint32_t s_raw_clut_gen = UINT32_MAX, s_raw_clut_off = 0, s_raw_clut_hlen = 0, s_raw_clut_hash = 0;
        uint32_t esz = (st->clut_fmt == 3) ? 4u : 2u;
        clut_off = ((uint32_t)st->clut_start << 4) * esz;
        clut_hlen = (st->tex_fmt == PSP_TPSM_T4) ? (16u * esz) : (((uint32_t)st->clut_mask + 1u) * esz);
        if (clut_off >= 1024u) { clut_off = 0u; clut_hlen = 1024u; }
        else if (clut_off + clut_hlen > 1024u) { clut_hlen = 1024u - clut_off; }
        if (st->clut_gen == s_raw_clut_gen && clut_off == s_raw_clut_off && clut_hlen == s_raw_clut_hlen) {
            cmd_clut_hash = s_raw_clut_hash;
        } else {
            cmd_clut_hash = fnv1a_32(st->clut + clut_off, clut_hlen);
            s_raw_clut_gen = st->clut_gen;
            s_raw_clut_off = clut_off;
            s_raw_clut_hlen = clut_hlen;
            s_raw_clut_hash = cmd_clut_hash;
        }
    }

    uint64_t rp_t4 = rp ? vk_now_us() : 0;
    if (rp) g_rp_hash_us += rp_t4 - rp_t3;

    /* Zero-copy merge fast-path: test prev BEFORE copying 180 B new_st & zeroing 240 B tmp! */
    if (g_mc3_cfg.draw_merge_en && g_stage.cmd_count > 0u) {
        vk_cmd *prev = &g_stage.cmds[g_stage.cmd_count - 1u];
        if (prev->is_raw && prev->is_raw16 == (uint8_t)is_raw16 &&
            prev->opaque_alpha == opq_a &&
            prev->target_addr == g_fb_addr && prev->mt_count == 0 &&
            vbase >= prev->raw_vbase &&
            (vbase - prev->raw_vbase) + nverts <= 65535u &&
            (is_raw16 || prev->xform_idx == xidx) &&
            prev->raw_lit == raw_lit && prev->prim_topo == topo &&
            prev->raw_first_idx + prev->vert_count == first_idx &&
            prev->st.clear == st->clear && prev->st.tex_enable == st->tex_enable &&
            (!st->tex_enable || (
                prev->data_hash == cmd_data_hash && prev->clut_hash == cmd_clut_hash &&
                prev->st.tex_addr == st->tex_addr &&
                prev->st.tex_w == st->tex_w && prev->st.tex_h == st->tex_h &&
                prev->st.tex_bw == st->tex_bw && prev->st.tex_fmt == st->tex_fmt &&
                prev->st.tex_swizzle == st->tex_swizzle &&
                prev->st.tex_clamp_u == st->tex_clamp_u && prev->st.tex_clamp_v == st->tex_clamp_v &&
                prev->st.clut_fmt == st->clut_fmt && prev->st.clut_shift == st->clut_shift &&
                prev->st.clut_mask == st->clut_mask && prev->st.clut_start == st->clut_start)) &&
            vk_cmd_non_tex_eq(&prev->st, st)) {
            uint32_t vdelta = vbase - prev->raw_vbase;
            if (vdelta != 0u) {
                uint16_t vd16 = (uint16_t)vdelta;
                uint32_t k = 0;
#if defined(__aarch64__)
                uint16x8_t vdv = vdupq_n_u16(vd16);
                for (; k + 8u <= out_idx_count; k += 8u) {
                    vst1q_u16(idst + k, vaddq_u16(vld1q_u16(idst + k), vdv));
                }
#endif
                for (; k < out_idx_count; k++) idst[k] = (uint16_t)(idst[k] + vd16);
            }
            prev->vert_count += out_idx_count;
            s_last_cmd_ds_gen = g_psp_ge_ds_gen;
            s_last_cmd_ds_valid = 1;
            if (rp) g_rp_cmd_us += vk_now_us() - rp_t4;
            return;
        }
        /* 14-slot Multi-Texture + cross-matrix SSBO batching for raw16 GPU T&L!
         * Packs tex_slot (0..13) into free vk_raw_vert16._npad (offset 19). */
        if (is_raw16 && !st->clear &&
            st->tex_enable && st->tex_addr && st->tex_func == 0 &&
            (st->tex_addr & 0x1FFFFFFFu) >= 0x08000000u &&
            prev->is_raw && prev->is_raw16 && prev->opaque_alpha == opq_a &&
            prev->target_addr == g_fb_addr && !prev->st.clear &&
            prev->st.tex_enable && prev->st.tex_addr && prev->st.tex_func == 0 &&
            (prev->st.tex_addr & 0x1FFFFFFFu) >= 0x08000000u &&
            prev->raw_lit == raw_lit && prev->prim_topo == topo &&
            prev->raw_first_idx + prev->vert_count == first_idx &&
            vbase >= prev->raw_vbase &&
            (vbase - prev->raw_vbase) + nverts <= 65535u &&
            vk_cmd_non_tex_eq(&prev->st, st)) {
            uint32_t mt_clut_off = UINT32_MAX, mt_clut_len = 0;
            if (has_clut) {
                uint32_t cslot = cmd_clut_hash & 255u;
                if (s_cdedup[cslot].gen == s_thash_gen && s_cdedup[cslot].hash == cmd_clut_hash &&
                    s_cdedup[cslot].off == (uint16_t)clut_off && s_cdedup[cslot].hlen == (uint16_t)clut_hlen &&
                    s_cdedup[cslot].clut_offset + 1024u <= g_stage.clut_bytes &&
                    memcmp(g_stage.cluts + s_cdedup[cslot].clut_offset + clut_off, st->clut + clut_off,
                           clut_hlen < 8u ? clut_hlen : 8u) == 0) {
                    mt_clut_off = s_cdedup[cslot].clut_offset;
                    mt_clut_len = 1024u;
                } else {
                    uint32_t clut_sz = 1024u;
                    if (g_stage.clut_bytes + clut_sz > g_stage.clut_cap) {
                        uint32_t ncap = g_stage.clut_cap ? g_stage.clut_cap * 2u : 65536u;
                        while (ncap < g_stage.clut_bytes + clut_sz) ncap *= 2u;
                        uint8_t *cp = (uint8_t *)realloc(g_stage.cluts, ncap);
                        if (cp) { g_stage.cluts = cp; g_stage.clut_cap = ncap; }
                    }
                    if (g_stage.clut_bytes + clut_sz <= g_stage.clut_cap) {
                        memcpy(g_stage.cluts + g_stage.clut_bytes, st->clut, clut_sz);
                        mt_clut_off = g_stage.clut_bytes;
                        mt_clut_len = clut_sz;
                        s_cdedup[cslot].hash = cmd_clut_hash;
                        s_cdedup[cslot].clut_offset = g_stage.clut_bytes;
                        s_cdedup[cslot].off = (uint16_t)clut_off;
                        s_cdedup[cslot].hlen = (uint16_t)clut_hlen;
                        s_cdedup[cslot].gen = s_thash_gen;
                        g_stage.clut_bytes += clut_sz;
                    }
                }
            }
            vk_mt_slot cs;
            cs.tex_addr = st->tex_addr; cs.tex_w = st->tex_w; cs.tex_h = st->tex_h;
            cs.tex_bw = st->tex_bw; cs.tex_fmt = st->tex_fmt; cs.tex_swizzle = st->tex_swizzle;
            cs.tex_clamp_u = st->tex_clamp_u; cs.tex_clamp_v = st->tex_clamp_v;
            cs.clut_offset = mt_clut_off; cs.clut_len = mt_clut_len;
            cs.clut_hash = cmd_clut_hash; cs.data_hash = cmd_data_hash;
            cs.clut_fmt = st->clut_fmt; cs.clut_shift = st->clut_shift;
            cs.clut_mask = st->clut_mask; cs.clut_start = st->clut_start;
            int found = -1;
            if (prev->mt_count == 0) {
                vk_mt_slot s0;
                vk_fill_mt_slot(&s0, prev);
                if (vk_mt_slot_eq(&s0, &cs)) {
                    found = 0;
                } else if (!hit) {
                    if (g_stage.mt_count + 2u > g_stage.mt_cap) {
                        uint32_t ncap = g_stage.mt_cap ? g_stage.mt_cap * 2u : 2048u;
                        while (ncap < g_stage.mt_count + 2u) ncap *= 2u;
                        vk_mt_slot *mp = (vk_mt_slot *)realloc(g_stage.mt_slots, (size_t)ncap * sizeof(*mp));
                        if (mp) { g_stage.mt_slots = mp; g_stage.mt_cap = ncap; }
                    }
                    if (g_stage.mt_count + 2u <= g_stage.mt_cap && g_stage.mt_count <= 65535u) {
                        prev->mt_start = (uint16_t)g_stage.mt_count;
                        prev->mt_count = 2;
                        g_stage.mt_slots[g_stage.mt_count++] = s0;
                        g_stage.mt_slots[g_stage.mt_count++] = cs;
                        found = 1;
                    }
                }
            } else {
                for (uint8_t s = 0; s < prev->mt_count; s++) {
                    if (vk_mt_slot_eq(&g_stage.mt_slots[prev->mt_start + s], &cs)) { found = s; break; }
                }
                if (!hit && found < 0 && prev->mt_count < VK_MT_MAX &&
                    (uint32_t)prev->mt_start + prev->mt_count == g_stage.mt_count) {
                    if (g_stage.mt_count + 1u > g_stage.mt_cap) {
                        uint32_t ncap = g_stage.mt_cap ? g_stage.mt_cap * 2u : 2048u;
                        while (ncap < g_stage.mt_count + 1u) ncap *= 2u;
                        vk_mt_slot *mp = (vk_mt_slot *)realloc(g_stage.mt_slots, (size_t)ncap * sizeof(*mp));
                        if (mp) { g_stage.mt_slots = mp; g_stage.mt_cap = ncap; }
                    }
                    if (g_stage.mt_count + 1u <= g_stage.mt_cap) {
                        found = prev->mt_count++;
                        g_stage.mt_slots[g_stage.mt_count++] = cs;
                    }
                }
            }
            if (found >= 0 && (!hit || found == 0)) {
                if (found > 0) {
                    vk_raw_vert16 *dv = &g_stage.raw16_verts[vbase];
                    int8_t ts8 = (int8_t)found;
                    for (uint32_t k = 0; k < nverts; k++) dv[k]._npad = ts8;
                    s_rvcache[rv_slot].gen = 0u; /* do not reuse non-zero tex_slot verts */
                }
                uint32_t vdelta = vbase - prev->raw_vbase;
                if (vdelta != 0u) {
                    uint16_t vd16 = (uint16_t)vdelta;
                    uint32_t k = 0;
#if defined(__aarch64__)
                    uint16x8_t vdv = vdupq_n_u16(vd16);
                    for (; k + 8u <= out_idx_count; k += 8u) {
                        vst1q_u16(idst + k, vaddq_u16(vld1q_u16(idst + k), vdv));
                    }
#endif
                    for (; k < out_idx_count; k++) idst[k] = (uint16_t)(idst[k] + vd16);
                }
                prev->vert_count += out_idx_count;
                s_last_cmd_ds_gen = g_psp_ge_ds_gen;
                s_last_cmd_ds_valid = 1;
                if (rp) g_rp_cmd_us += vk_now_us() - rp_t4;
                return;
            }
        }
    }

    if (g_stage.cmd_count >= g_stage.cmd_cap) {
        uint32_t ncap = g_stage.cmd_cap ? g_stage.cmd_cap * 2u : 1024u;
        vk_cmd *p = (vk_cmd *)realloc(g_stage.cmds, (size_t)ncap * sizeof(*p));
        if (!p) return;
        g_stage.cmds = p; g_stage.cmd_cap = ncap;
    }

    vk_cmd *dst_cmd = &g_stage.cmds[g_stage.cmd_count++];
    dst_cmd->target_addr = g_fb_addr;
    dst_cmd->first_vert = 0;
    dst_cmd->vert_count = out_idx_count;
    dst_cmd->prim_topo = topo;
    dst_cmd->mt_count = 0;
    dst_cmd->mt_start = 0;
    dst_cmd->st = *st;
    dst_cmd->st.clut = NULL;
    if (!dst_cmd->st.tex_enable) {
        dst_cmd->st.tex_addr = 0; dst_cmd->st.tex_w = 0; dst_cmd->st.tex_h = 0; dst_cmd->st.tex_bw = 0;
        dst_cmd->st.tex_fmt = 0; dst_cmd->st.tex_swizzle = 0;
        dst_cmd->st.tex_clamp_u = 0; dst_cmd->st.tex_clamp_v = 0;
    }
    dst_cmd->clut_offset = UINT32_MAX;
    dst_cmd->clut_len = 0;
    dst_cmd->clut_hash = cmd_clut_hash;
    dst_cmd->data_hash = cmd_data_hash;
    dst_cmd->is_raw = 1;
    dst_cmd->is_raw16 = (uint8_t)is_raw16;
    dst_cmd->opaque_alpha = opq_a;
    dst_cmd->raw_lit = raw_lit;
    dst_cmd->xform_idx = xidx;
    dst_cmd->raw_vbase = vbase;
    dst_cmd->raw_first_idx = first_idx;

    /* Deduplicate 1024-byte CLUT copies per frame (cuts ~1 MB/frame of redundant memcpy!) */
    if (has_clut) {
        uint32_t cs = cmd_clut_hash & 255u;
        if (s_cdedup[cs].gen == s_thash_gen && s_cdedup[cs].hash == cmd_clut_hash &&
            s_cdedup[cs].off == (uint16_t)clut_off && s_cdedup[cs].hlen == (uint16_t)clut_hlen &&
            s_cdedup[cs].clut_offset + 1024u <= g_stage.clut_bytes &&
            memcmp(g_stage.cluts + s_cdedup[cs].clut_offset + clut_off, st->clut + clut_off,
                   clut_hlen < 8u ? clut_hlen : 8u) == 0) {
            dst_cmd->clut_offset = s_cdedup[cs].clut_offset;
            dst_cmd->clut_len = 1024u;
        } else {
            uint32_t clut_sz = 1024u;
            if (g_stage.clut_bytes + clut_sz > g_stage.clut_cap) {
                uint32_t ncap = g_stage.clut_cap ? g_stage.clut_cap * 2u : 65536u;
                while (ncap < g_stage.clut_bytes + clut_sz) ncap *= 2u;
                uint8_t *cp = (uint8_t *)realloc(g_stage.cluts, ncap);
                if (cp) { g_stage.cluts = cp; g_stage.clut_cap = ncap; }
            }
            if (g_stage.clut_bytes + clut_sz <= g_stage.clut_cap) {
                memcpy(g_stage.cluts + g_stage.clut_bytes, st->clut, clut_sz);
                dst_cmd->clut_offset = g_stage.clut_bytes;
                dst_cmd->clut_len = clut_sz;
                s_cdedup[cs].hash = cmd_clut_hash;
                s_cdedup[cs].clut_offset = g_stage.clut_bytes;
                s_cdedup[cs].off = (uint16_t)clut_off;
                s_cdedup[cs].hlen = (uint16_t)clut_hlen;
                s_cdedup[cs].gen = s_thash_gen;
                g_stage.clut_bytes += clut_sz;
            }
        }
    }
    s_last_cmd_ds_gen = g_psp_ge_ds_gen;
    s_last_cmd_ds_valid = 1;
    if (rp) g_rp_cmd_us += vk_now_us() - rp_t4;
}
#endif

static void vk_set_target(uint32_t addr, uint32_t stride, int fmt) {
    g_fb_addr = addr;
    g_fb_stride = stride;
    g_fb_fmt = fmt;
}

static void vk_finish(void) {
    /* Let stage_worker (Core 3) run asynchronously with ge_worker (Core 2);
     * vk_present() drains the ring once at end-of-frame (matches render_gles.c). */
}

static void vk_swap_frame_lists(vk_frame_list *a, vk_frame_list *b) {
    vk_frame_list tmp = *a;
    *a = *b;
    *b = tmp;
}

static void vk_present(void) {
    vk_stage_worker_drain();
    g_sw_vpos = 0;
    vk_stage_batch_multipass(&g_stage);
    g_stage_tex_epoch++;
    uint32_t disp_addr = psp_display_framebuffer();
    uint32_t fb_addr = disp_addr ? disp_addr : g_fb_addr;
    uint32_t frame_draws = g_stage.cmd_count;
    uint32_t frame_verts = g_stage.vert_count + g_stage.raw_vert_count + g_stage.raw16_vert_count;

    if (g_stage.cmd_count > 0) {
        g_ever_had_ge_draws = 1;
        g_stage.disp_addr = fb_addr;
        pthread_mutex_lock(&g_vram_mutex);
        vk_swap_frame_lists(&g_stage, &g_front);
        g_stage.fmv_valid = 0;
        g_stage.fmv_tex_addr = 0;
        g_front_has_cmds = 1;
        g_front_ready = 1;
        pthread_cond_signal(&g_frame_cond);
        pthread_mutex_unlock(&g_vram_mutex);
        if (g_stage.vert_cap > 262144u && g_stage.vert_count < 131072u) {
            free(g_stage.verts);
            g_stage.verts = NULL;
            g_stage.vert_cap = 0;
        }
        g_stage.cmd_count = 0;
        g_stage.vert_count = 0;
        g_stage.clut_bytes = 0;
        g_stage.mt_count = 0;
        g_stage.raw_vert_count = 0;
        g_stage.raw16_vert_count = 0;
        g_stage.raw_idx_count = 0;
        g_stage.raw_ubo_count = 0;
    } else if (!g_ever_had_ge_draws) {
        uint32_t stride = (uint32_t)psp_display_fb_width();
        int fmt = psp_display_fb_format();
        if (!stride) stride = g_fb_stride ? g_fb_stride : 512;
        if (fmt < 0) fmt = g_fb_fmt;
        if (fb_addr) {
            pthread_mutex_lock(&g_vram_mutex);
            for (int y = 0; y < 272; y++) {
                uint32_t row = fb_addr + (uint32_t)y * stride * (fmt == PSP_TPSM_8888 ? 4u : 2u);
                uint32_t *dst = &g_front_pixels[y * 480];
                if (fmt == PSP_TPSM_8888) {
                    for (int x = 0; x < 480; x++) dst[x] = psp_read32(row + (uint32_t)x * 4u) | 0xFF000000u;
                } else {
                    for (int x = 0; x < 480; x++) {
                        uint16_t p = psp_read16(row + (uint32_t)x * 2u);
                        uint32_t r = ((p & 0x1Fu) * 255u) / 31u;
                        uint32_t g = (((p >> 5) & 0x3Fu) * 255u) / 63u;
                        uint32_t b = (((p >> 11) & 0x1Fu) * 255u) / 31u;
                        dst[x] = 0xFF000000u | (b << 16) | (g << 8) | r;
                    }
                }
            }
            g_front_has_cmds = 0;
            g_front_ready = 1;
            pthread_cond_signal(&g_frame_cond);
            pthread_mutex_unlock(&g_vram_mutex);
        }
    }
    uint64_t vb = psp_display_vblanks();
    static uint64_t last_tel_vb = UINT64_MAX;
    int is_new_vb = (vb != last_tel_vb);
    if (is_new_vb) last_tel_vb = vb;
    int had_draws = (frame_draws > 0);

    double pace_wait_ms = 0.0;
    static int s_unpaced = -1;
    if (s_unpaced < 0) s_unpaced = (getenv("MC3_UNPACED") != NULL);
    if (!s_unpaced) {
        static uint64_t next_present_us = 0;
        static uint64_t last_paced_vblank = UINT64_MAX;
        static uint64_t last_draw_vb = UINT64_MAX;
        int should_pace = 0;
        if (is_new_vb && vb != last_paced_vblank) {
            should_pace = 1;
            last_paced_vblank = vb;
        } else if (had_draws) {
            if (vb == last_draw_vb) should_pace = 1;
            last_draw_vb = vb;
        }
        if (should_pace) {
            /* Lock 3D gameplay (frame_draws > 200) cleanly to 30.00 Hz (33,333 us = 2x 60Hz)
             * so frames finishing in 25-31ms sleep cleanly instead of running uncapped at
             * 35-39 gfps (which caused frame-drop judder, wasted GPU work and extra CPU heat).
             * Menus/garage (< 200 draws) stay at 60 Hz (16,667 us). */
            const uint64_t target_us = (had_draws && frame_draws > 200u) ? 33333ULL : 16667ULL;
            int in_ge_worker = psp_ge_in_worker();
            uint64_t now_us = vk_now_us();
            if (next_present_us == 0) {
                next_present_us = now_us + target_us;
            } else {
                uint64_t w0 = now_us;
                int yielded = 0;
                while (now_us < next_present_us && !psp_exit_requested()) {
                    uint64_t rem = next_present_us - now_us;
                    if (in_ge_worker) {
                        if (rem > 200ULL) {
                            uint64_t wake_us = next_present_us - 150ULL;
                            struct timespec ts;
                            ts.tv_sec  = (time_t)(wake_us / 1000000ULL);
                            ts.tv_nsec = (long)((wake_us % 1000000ULL) * 1000ULL);
                            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
                        } else {
                            /* Short spin (< 200 us) for sub-50 us framepacing accuracy */
                            while (vk_now_us() < next_present_us && !psp_exit_requested()) {
#if defined(__aarch64__)
                                __asm__ volatile("yield");
#endif
                            }
                            now_us = vk_now_us();
                            break;
                        }
                    } else if (rem > 2000ULL) {
                        psp_threadman_yield();
                    } else if (rem > 200ULL) {
                        psp_threadman_sleep_us(rem - 150ULL);
                    } else {
                        psp_threadman_yield_now();
                        while (vk_now_us() < next_present_us && !psp_exit_requested()) {
#if defined(__aarch64__)
                            __asm__ volatile("yield");
#endif
                        }
                        now_us = vk_now_us();
                        break;
                    }
                    yielded = 1;
                    now_us = vk_now_us();
                }
                if (!yielded && !in_ge_worker) psp_threadman_yield_now();
                pace_wait_ms = (double)(now_us - w0) / 1000.0;
                next_present_us += target_us;
                if (next_present_us + target_us < now_us) {
                    next_present_us = now_us + target_us;
                }
            }
        }
    }

    if (had_draws || (is_new_vb && !g_ever_had_ge_draws)) {
        static uint64_t prev_pres_us = 0, prev_ge_us = 0, prev_lists = 0, prev_bb_t = 0, prev_bb_c = 0;
        uint64_t now_p = vk_now_us();
        double ft_ms = prev_pres_us ? ((double)(now_p - prev_pres_us) / 1000.0) : 16.667;
        prev_pres_us = now_p;
        uint64_t cur_ge_us = psp_ge_run_list_us();
        uint64_t cur_lists = psp_ge_lists();
        uint64_t cur_bb_t = psp_ge_bbox_tested();
        uint64_t cur_bb_c = psp_ge_bbox_culled();
        mc3_telemetry_on_guest_frame(ft_ms, (double)(cur_ge_us - prev_ge_us) / 1000.0, pace_wait_ms,
                                     frame_draws, frame_verts,
                                     cur_lists - prev_lists, cur_bb_t - prev_bb_t, cur_bb_c - prev_bb_c);
        prev_ge_us = cur_ge_us; prev_lists = cur_lists; prev_bb_t = cur_bb_t; prev_bb_c = cur_bb_c;
    }
}

/* ---- Vulkan 1.3 frame execution ----------------------------------------- */

static void vk_begin_fbo_pass(VkCommandBuffer cmd, vk_fbo_slot *fbo,
                              int do_clear_color, const float clear_rgba[4],
                              int do_clear_depth, float clear_z,
                              int do_clear_stencil, uint32_t clear_stencil,
                              int discard_depth_on_store, int color_dont_care) {
    vk_transition_image(cmd, fbo->color_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                        fbo->color_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    fbo->color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkRenderingAttachmentInfo color_att = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    color_att.imageView = fbo->color_view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = do_clear_color ? VK_ATTACHMENT_LOAD_OP_CLEAR :
                       (color_dont_care ? VK_ATTACHMENT_LOAD_OP_DONT_CARE :
                        (fbo->has_ge_draws ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE));
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (do_clear_color && clear_rgba) {
        color_att.clearValue.color.float32[0] = clear_rgba[0];
        color_att.clearValue.color.float32[1] = clear_rgba[1];
        color_att.clearValue.color.float32[2] = clear_rgba[2];
        color_att.clearValue.color.float32[3] = clear_rgba[3];
    }

    VkRenderingAttachmentInfo depth_att = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    VkRenderingAttachmentInfo sten_att  = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    if (fbo->depth_img) {
        vk_transition_image(cmd, fbo->depth_img,
                            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1,
                            fbo->depth_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        fbo->depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        depth_att.imageView = fbo->depth_view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = do_clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR :
                           (fbo->has_ge_draws ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        depth_att.storeOp = discard_depth_on_store ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil.depth = clear_z;

        sten_att.imageView = fbo->depth_view;
        sten_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        sten_att.loadOp = do_clear_stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR :
                          (fbo->has_ge_draws ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        sten_att.storeOp = discard_depth_on_store ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        sten_att.clearValue.depthStencil.stencil = clear_stencil;
    }

    VkRenderingInfo ri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
    ri.renderArea.offset.x = 0;
    ri.renderArea.offset.y = 0;
    ri.renderArea.extent.width = (uint32_t)fbo->w;
    ri.renderArea.extent.height = (uint32_t)fbo->h;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color_att;
    if (fbo->depth_img) {
        ri.pDepthAttachment = &depth_att;
        ri.pStencilAttachment = &sten_att;
    }
    p_vkCmdBeginRendering(cmd, &ri);

    VkViewport vp = { 0.0f, 0.0f, (float)fbo->w, (float)fbo->h, 0.0f, 1.0f };
    p_vkCmdSetViewport(cmd, 0, 1, &vp);
    if (g_gpu_prof_en) g_gp_fbo_cnt++;
}

static void vk_on_sigusr1(int sig) { (void)sig; g_vk_sigusr1_dump = 1; }

static void vk_exec_frame(VkCommandBuffer cmd, vk_frame_res *fr, const vk_frame_list *fl) {
    if (fl->cmd_count == 0) return;

    /* Apply live anisotropy change from FN dev menu (after fence wait, safe to update descriptors) */
    if (g_aniso_dirty) {
        int ai = g_mc3_cfg.aniso_idx;
        if (ai < 0 || ai > 2) ai = 1;
        for (int cu = 0; cu < 2; cu++)
            for (int cv = 0; cv < 2; cv++)
                if (g_samplers_aniso[ai][cu][cv]) g_samplers[cu][cv] = g_samplers_aniso[ai][cu][cv];
        for (uint32_t ti = 0; ti < VK_TEX_CACHE_SLOTS; ti++) {
            vk_tex_entry *te = &g_tex_cache[ti];
            if (!te->valid || !te->view) continue;
            for (int cu = 0; cu < 2; cu++) {
                for (int cv = 0; cv < 2; cv++) {
                    if (!te->ds[cu][cv]) continue;
                    VkDescriptorImageInfo ii = { g_samplers[cu][cv], te->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                    VkWriteDescriptorSet wd = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
                    wd.dstSet = te->ds[cu][cv]; wd.dstBinding = 0; wd.descriptorCount = 1;
                    wd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wd.pImageInfo = &ii;
                    p_vkUpdateDescriptorSets(g_dev, 1, &wd, 0, NULL);
                }
            }
        }
        g_aniso_dirty = 0;
    }

    uint64_t gp_t0 = g_gpu_prof_en ? vk_now_us() : 0;
    g_gp_fbo_cnt = 0; g_gp_pipe_cnt = 0;
    g_gp_sh_t1 = 0; g_gp_sh_mt = 0; g_gp_sh_nt = 0; g_gp_sh_at = 0;

    /* 1. Copy vertices (CPU-staged + raw GPU T&L) into persistently mapped GPU buffers. */
    uint32_t vbytes = fl->vert_count * (uint32_t)sizeof(vk_vert);
    if (vbytes > VK_VBUF_BYTES) vbytes = VK_VBUF_BYTES;
    if (vbytes > 0) memcpy(fr->vbuf_mapped, fl->verts, vbytes);
    uint32_t rvbytes = fl->raw_vert_count * (uint32_t)sizeof(vk_raw_vert);
    if (rvbytes > VK_RAW_VBUF_BYTES) rvbytes = VK_RAW_VBUF_BYTES;
    if (rvbytes > 0) memcpy(fr->raw_vbuf_mapped, fl->raw_verts, rvbytes);
    uint32_t rv16bytes = fl->raw16_vert_count * (uint32_t)sizeof(vk_raw_vert16);
    if (rv16bytes > VK_RAW_VBUF_BYTES) rv16bytes = VK_RAW_VBUF_BYTES;
    if (rv16bytes > 0) memcpy(fr->raw16_vbuf_mapped, fl->raw16_verts, rv16bytes);
    uint32_t ribytes = fl->raw_idx_count * (uint32_t)sizeof(uint16_t);
    if (ribytes > VK_RAW_IBUF_BYTES) ribytes = VK_RAW_IBUF_BYTES;
    if (ribytes > 0) memcpy(fr->raw_ibuf_mapped, fl->raw_idxs, ribytes);
    uint32_t rubytes = fl->raw_ubo_count * (uint32_t)sizeof(vk_raw_ubo);
    if (rubytes > VK_RAW_UBO_MAX * (uint32_t)sizeof(vk_raw_ubo)) rubytes = VK_RAW_UBO_MAX * (uint32_t)sizeof(vk_raw_ubo);
    if (rubytes > 0) memcpy(fr->raw_ubuf_mapped, fl->raw_ubos, rubytes);
    uint64_t gp_t1 = g_gpu_prof_en ? vk_now_us() : 0;

    /* 2. Reset per-frame staging offset & mt descriptor pool. */
    g_stg_off = 0;
    p_vkResetDescriptorPool(g_dev, fr->mt_pool, 0);

    /* 3. Pre-upload FMV texture + all frame textures BEFORE any vkCmdBeginRendering
     *    (Vulkan forbids vkCmdCopyBufferToImage inside an active render pass). */
    if (fl->fmv_valid && fl->fmv_buf) {
        if (!g_fmv_img) {
            vk_create_image_2d(512, 512, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                               &g_fmv_img, &g_fmv_mem, &g_fmv_view);
            g_fmv_ds = vk_alloc_tex1_ds(g_fmv_view, g_samplers[1][1]);
            g_fmv_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        uint32_t fmv_sz = 512u * 272u * 4u;
        memcpy(g_stg_mapped + g_stg_off, fl->fmv_buf, fmv_sz);
        vk_transition_image(cmd, g_fmv_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            g_fmv_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy reg;
        memset(&reg, 0, sizeof(reg));
        reg.bufferOffset = g_stg_off;
        reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        reg.imageSubresource.layerCount = 1;
        reg.imageExtent.width = 512; reg.imageExtent.height = 272; reg.imageExtent.depth = 1;
        p_vkCmdCopyBufferToImage(cmd, g_stg_buf, g_fmv_img,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        vk_transition_image(cmd, g_fmv_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        g_fmv_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        g_stg_off += fmv_sz;
    }

    /* Pre-resolve every command's texture(s) into a side array so the draw loop
     * never has to break a render pass for texture uploads. */
    static VkDescriptorSet *s_cmd_ds = NULL;
    static uint32_t s_cmd_ds_cap = 0;
    if (fl->cmd_count > s_cmd_ds_cap) {
        uint32_t nc = s_cmd_ds_cap ? s_cmd_ds_cap * 2u : 1024u;
        while (nc < fl->cmd_count) nc *= 2u;
        VkDescriptorSet *p = (VkDescriptorSet *)realloc(s_cmd_ds, (size_t)nc * sizeof(*p));
        if (p) { s_cmd_ds = p; s_cmd_ds_cap = nc; }
    }

    static int s_sigusr1_installed = 0;
    if (!s_sigusr1_installed) {
        s_sigusr1_installed = 1;
        signal(SIGUSR1, vk_on_sigusr1);
    }
    if (g_vk_sigusr1_dump) {
        g_vk_sigusr1_dump = 0;
        FILE *df = fopen("/tmp/mc3_frame_dump.txt", "w");
        if (df) {
            fprintf(df, "=== LIVE FRAME DUMP cmds=%u verts=%u disp=0x%08x ===\n",
                    fl->cmd_count, fl->vert_count, fl->disp_addr);
            for (uint32_t k = 0; k < fl->cmd_count; k++) {
                const vk_cmd *kc = &fl->cmds[k];
                const psp_draw_state *ks = &kc->st;
                uint32_t toff = kc->target_addr ? (kc->target_addr & 0x001FFFFFu) : 0u;
                uint32_t tphys = ks->tex_enable ? (ks->tex_addr & 0x1FFFFFFFu) : 0u;
                float x0 = 9.0f, x1 = -9.0f, y0 = 9.0f, y1 = -9.0f, z0 = 9.0f, z1 = -9.0f;
                if (!kc->is_raw && kc->vert_count) {
                    for (uint32_t j = 0; j < kc->vert_count; j++) {
                        const vk_vert *vv = &fl->verts[kc->first_vert + j];
                        if (vv->x < x0) x0 = vv->x; if (vv->x > x1) x1 = vv->x;
                        if (vv->y < y0) y0 = vv->y; if (vv->y > y1) y1 = vv->y;
                        if (vv->z < z0) z0 = vv->z; if (vv->z > z1) z1 = vv->z;
                    }
                }
                const vk_vert *v0 = (!kc->is_raw && kc->vert_count) ? &fl->verts[kc->first_vert] : NULL;
                fprintf(df,
                        "C%03u tgt=%06x clr=%d v=%u mt=%u box=(%.2f,%.2f..%.2f,%.2f z=%.3f..%.3f) tex=%d(%08x fmt=%d %dx%d fn=%d a=%d d=%d cu=%d cv=%d) bl=%d(op=%d s=%d d=%d sf=%06x df=%06x) z=%d/%d/%d st=%d(fn=%d ref=%02x %d/%d/%d) cull=%d/%d col0=%08x\n",
                        k, toff, ks->clear, kc->vert_count, kc->mt_count,
                        x0, y0, x1, y1, z0, z1,
                        ks->tex_enable, tphys, ks->tex_fmt, ks->tex_w, ks->tex_h,
                        ks->tex_func, ks->tex_alpha, ks->tex_double, ks->tex_clamp_u, ks->tex_clamp_v,
                        ks->blend, ks->blend_op, ks->blend_src, ks->blend_dst,
                        ks->blend_sfix & 0xFFFFFFu, ks->blend_dfix & 0xFFFFFFu,
                        ks->ztest, ks->zwrite, ks->zfunc,
                        ks->stencil_enable, ks->stencil_func, ks->stencil_ref,
                        ks->stencil_sfail, ks->stencil_zfail, ks->stencil_zpass,
                        ks->cull_enable, ks->cull_dir,
                        v0 ? v0->rgba : 0u);
            }
            fclose(df);
        }
    }
    static int s_dump_pp_done = 0;
    static uint32_t s_dump_pp_fr = 0;
    if (!s_dump_pp_done && getenv("MC3_DUMP_PP") && fl->cmd_count > 120u) {
        if (++s_dump_pp_fr == 60u) {
            s_dump_pp_done = 1;
            fprintf(stderr, "=== MC3_DUMP_PP frame cmds=%u disp=0x%08x ===\n", fl->cmd_count, fl->disp_addr);
            for (uint32_t k = 0; k < fl->cmd_count; k++) {
                const vk_cmd *kc = &fl->cmds[k];
                const psp_draw_state *ks = &kc->st;
                uint32_t toff = kc->target_addr ? (kc->target_addr & 0x001FFFFFu) : 0u;
                uint32_t tphys = ks->tex_enable ? (ks->tex_addr & 0x1FFFFFFFu) : 0u;
                int is_vram_tex = (tphys >= 0x04000000u && tphys < 0x04800000u);
                if (toff >= 0x154000u || is_vram_tex || ks->clear || ks->stencil_enable) {
                    const vk_vert *v0 = kc->vert_count ? &fl->verts[kc->first_vert] : NULL;
                    fprintf(stderr,
                            "C%03u tgt=%06x clr=%d(%d%d%d) v=%u raw=%d sc=(%d,%d-%d,%d) tex=%d(%08x fmt=%d %dx%d bw=%d fn=%d a=%d d=%d) bl=%d(op=%d s=%d d=%d sf=%06x df=%06x) z=%d/%d/%d st=%d(fn=%d ref=%02x m=%02x %d/%d/%d ma=%02x) col0=%08x\n",
                            k, toff, ks->clear, ks->clear_color, ks->clear_alpha, ks->clear_depth,
                            kc->vert_count, kc->is_raw, ks->sc_x0, ks->sc_y0, ks->sc_x1, ks->sc_y1,
                            ks->tex_enable, tphys, ks->tex_fmt, ks->tex_w, ks->tex_h, ks->tex_bw,
                            ks->tex_func, ks->tex_alpha, ks->tex_double,
                            ks->blend, ks->blend_op, ks->blend_src, ks->blend_dst,
                            ks->blend_sfix & 0xFFFFFFu, ks->blend_dfix & 0xFFFFFFu,
                            ks->ztest, ks->zwrite, ks->zfunc,
                            ks->stencil_enable, ks->stencil_func, ks->stencil_ref, ks->stencil_mask,
                            ks->stencil_sfail, ks->stencil_zfail, ks->stencil_zpass, ks->mask_alpha,
                            v0 ? v0->rgba : 0u);
                }
            }
            fprintf(stderr, "=== END MC3_DUMP_PP ===\n");
            fflush(stderr);
        }
    }

    /* Snapshot dev menu toggles ONCE per frame into non-volatile locals (zero overhead in inner loop!) */
    static uint32_t s_pp_frame_idx = 0;
    static int s_fbo_154_primed = 0;
    const int fast_pp_en    = !g_mc3_cfg.pp_en;
    const int refl_mode     = g_mc3_cfg.refl_mode;
    const int skip_early_154 = g_mc3_cfg.skip_early_154;
    const int cfg_tex_en    = g_mc3_cfg.tex_en;
    const int cfg_shadows_en = g_mc3_cfg.shadows_en;
    const int cfg_bloom_mode = g_mc3_cfg.bloom_mode;
    const int cfg_atest_en  = g_mc3_cfg.atest_en;
    const int cfg_blend_en  = g_mc3_cfg.blend_en;
    const int cfg_cull_en   = g_mc3_cfg.cull_en;
    const int cfg_fog_en    = g_mc3_cfg.fog_en;
    int skip_154_this_frame = (refl_mode == 0) ||
                              (refl_mode == 1 && s_fbo_154_primed && ((s_pp_frame_idx & 1u) != 0u));
    s_pp_frame_idx++;

    vk_mt_slot s_prev_ms;
    vk_tex_entry *s_prev_te = NULL;
    memset(&s_prev_ms, 0, sizeof(s_prev_ms));

    for (uint32_t i = 0; i < fl->cmd_count; i++) {
        s_cmd_ds[i] = g_white_ds;
        const vk_cmd *c = &fl->cmds[i];
        const psp_draw_state *st = &c->st;
        if (st->clear || !st->tex_enable || !cfg_tex_en) continue;
        uint32_t target_off = c->target_addr ? (c->target_addr & 0x001FFFFFu) : 0u;
        if (fast_pp_en && (target_off == 0x15e000u || target_off == 0x156000u)) continue;
        if (target_off == 0x15e000u) continue;
        if (target_off == 0x154000u && (skip_154_this_frame || (skip_early_154 && s_fbo_154_primed && (i * 2u < fl->cmd_count)))) continue;

        uint32_t tphys = st->tex_addr & 0x1FFFFFFFu;
        if (tphys >= 0x04000000u && tphys < 0x04800000u) {
            s_cmd_ds[i] = VK_NULL_HANDLE; /* resolved as FBO src in draw loop */
            continue;
        }
        if (fl->fmv_valid && st->tex_addr == fl->fmv_tex_addr &&
            st->tex_fmt == PSP_TPSM_8888 && st->tex_w == 512 && st->tex_h == 512) {
            s_cmd_ds[i] = g_fmv_ds ? g_fmv_ds : g_white_ds;
            continue;
        }
        if (c->mt_count > 1) {
            s_cmd_ds[i] = VK_NULL_HANDLE; /* Never fall back to 1-slot g_white_ds on 14-slot g_pl_mt */
            VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            dai.descriptorPool = fr->mt_pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &g_dsl_mt;
            VkDescriptorSet mds = VK_NULL_HANDLE;
            if (p_vkAllocateDescriptorSets(g_dev, &dai, &mds) == VK_SUCCESS) {
                VkDescriptorImageInfo imgs[VK_MT_MAX];
                for (int s = 0; s < VK_MT_MAX; s++) {
                    if (s < c->mt_count) {
                        const vk_mt_slot *ms = &fl->mt_slots[c->mt_start + s];
                        const uint8_t *sc = (ms->clut_offset != UINT32_MAX && fl->cluts)
                                          ? (fl->cluts + ms->clut_offset) : NULL;
                        vk_tex_entry *te = vk_get_cached_tex(cmd, ms, sc);
                        imgs[s].sampler = g_samplers[ms->tex_clamp_u ? 1 : 0][ms->tex_clamp_v ? 1 : 0];
                        imgs[s].imageView = te ? te->view : g_white_view;
                        imgs[s].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    } else {
                        imgs[s].sampler = g_samplers[0][0];
                        imgs[s].imageView = g_white_view;
                        imgs[s].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    }
                }
                VkWriteDescriptorSet wd = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
                wd.dstSet = mds;
                wd.dstBinding = 0;
                wd.descriptorCount = VK_MT_MAX;
                wd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                wd.pImageInfo = imgs;
                p_vkUpdateDescriptorSets(g_dev, 1, &wd, 0, NULL);
                s_cmd_ds[i] = mds;
            }
        } else {
            vk_mt_slot ms;
            vk_fill_mt_slot(&ms, c);
            vk_tex_entry *te = NULL;
            if (s_prev_te && s_prev_te->valid &&
                ms.tex_addr == s_prev_ms.tex_addr && ms.data_hash == s_prev_ms.data_hash &&
                ms.clut_hash == s_prev_ms.clut_hash && ms.tex_fmt == s_prev_ms.tex_fmt &&
                ms.tex_w == s_prev_ms.tex_w && ms.tex_h == s_prev_ms.tex_h &&
                ms.clut_start == s_prev_ms.clut_start && ms.clut_mask == s_prev_ms.clut_mask) {
                te = s_prev_te;
                g_exec_tex_hits++;
            } else {
                const uint8_t *sc = (c->clut_offset != UINT32_MAX && fl->cluts)
                                  ? (fl->cluts + c->clut_offset) : NULL;
                te = vk_get_cached_tex(cmd, &ms, sc);
                if (te) { s_prev_ms = ms; s_prev_te = te; }
            }
            if (te) {
                s_cmd_ds[i] = te->ds[st->tex_clamp_u ? 1 : 0][st->tex_clamp_v ? 1 : 0];
            }
        }
    }

    /* 4. Execute draws inside Vulkan 1.3 dynamic rendering passes. */
    vk_fbo_slot *cur_fbo = NULL;
    uint32_t cur_off = UINT32_MAX;
    int in_pass = 0;
    int fbo_154_needs_clear = 0;
    int main_self_read_primed = 0;

    VkPipeline cur_pipe = VK_NULL_HANDLE;
    VkDescriptorSet cur_ds = VK_NULL_HANDLE;
    int cur_layout_kind = -1; /* 0=tex1, 1=mt, 2=raw */
    int cur_vb_raw = -1;
    uint32_t cur_ubo_idx = UINT32_MAX;
    int c_sx0 = -1, c_sy0 = -1, c_sw = -1, c_sh = -1;
    int c_ztest = -1, c_zwrite = -1, c_zfunc = -1;
    int c_cull = -1, c_cdir = -1, c_topo = -1;
    int c_sten = -1, c_sfunc = -1, c_sref = -1, c_smask = -1, c_swmask = -1;
    int c_sf = -1, c_szf = -1, c_szp = -1;
    uint32_t c_bfix = UINT32_MAX;
    vk_push_const c_pc;
    int c_pc_valid = 0;
    VkDeviceSize vb_off = 0;

    int bloom_l1_done = 0;
    for (uint32_t i = 0; i < fl->cmd_count; i++) {
        const vk_cmd *c = &fl->cmds[i];
        const psp_draw_state *st = &c->st;
        uint32_t target_off = c->target_addr ? (c->target_addr & 0x001FFFFFu) : 0u;

        /* Zero-copy display blit (C000): swap 088000 <-> 000000 color images. */
        if (i == 0u && target_off == 0u && i + 1u < fl->cmd_count &&
            !st->clear && !st->blend && !st->ztest && !st->stencil_enable &&
            st->tex_enable && (st->mask_rgb & 0xFFFFFFu) == 0u &&
            st->sc_x0 <= 0 && st->sc_y0 <= 0 && st->sc_x1 >= 479 && st->sc_y1 >= 271) {
            uint32_t tphys = st->tex_addr & 0x1FFFFFFFu;
            if (tphys >= 0x04000000u && tphys < 0x04800000u) {
                uint32_t src_off = tphys & 0x001FFFFFu;
                const vk_cmd *nxt = &fl->cmds[1];
                uint32_t nxt_off = nxt->target_addr ? (nxt->target_addr & 0x001FFFFFu) : 0u;
                if (src_off != 0u && src_off < 0x154000u && nxt_off == src_off &&
                    nxt->st.clear && nxt->st.clear_color) {
                    vk_fbo_slot *src_fbo = vk_get_fbo(src_off, 0);
                    vk_fbo_slot *dst_fbo = vk_get_fbo(0u, 1);
                    if (src_fbo && src_fbo->has_ge_draws && dst_fbo &&
                        src_fbo->w == dst_fbo->w && src_fbo->h == dst_fbo->h) {
                        VkImage ti = dst_fbo->color_img; dst_fbo->color_img = src_fbo->color_img; src_fbo->color_img = ti;
                        VkDeviceMemory tm = dst_fbo->color_mem; dst_fbo->color_mem = src_fbo->color_mem; src_fbo->color_mem = tm;
                        VkImageView tv = dst_fbo->color_view; dst_fbo->color_view = src_fbo->color_view; src_fbo->color_view = tv;
                        VkDescriptorSet td = dst_fbo->color_ds; dst_fbo->color_ds = src_fbo->color_ds; src_fbo->color_ds = td;
                        VkImageLayout tl = dst_fbo->color_layout; dst_fbo->color_layout = src_fbo->color_layout; src_fbo->color_layout = tl;
                        dst_fbo->has_ge_draws = 1;
                        g_last_fbo = dst_fbo;
                        continue;
                    }
                }
            }
        }

        /* Full 30fps 0x154000 reflections (including initial skybox pass C015..C017)
         * and full 3-level 0x156000 bloom by default on Vulkan.
         * Skip only the broken 0x15e000 pass that reads raw PSP VRAM depth 0x04710000. */
        if (target_off == 0x154000u) {
            if (skip_154_this_frame || (skip_early_154 && s_fbo_154_primed && (i * 2u < fl->cmd_count))) continue;
            s_fbo_154_primed = 1;
        }
        if (!st->clear) {
            if (!cfg_shadows_en && st->stencil_enable && !st->through && !st->ortho) continue;
            uint32_t tphys_pp = st->tex_addr & 0x1FFFFFFFu;
            if (target_off == 0x15e000u) continue;
            if (target_off == 0x156000u && st->tex_enable && tphys_pp == 0x04710000u) continue;
            if (target_off < 0x154000u && st->tex_enable && tphys_pp == 0x0415e000u) continue;
            if (target_off < 0x154000u && st->tex_enable && tphys_pp == 0x04156000u &&
                st->stencil_enable && st->blend && st->blend_src == 10 && (st->blend_sfix & 0xFFFFFFu) == 0u) {
                continue; /* C096: shadow-mask composite paired with broken 0x04710000 depth read */
            }
            if (fast_pp_en || cfg_bloom_mode == 0) {
                if (target_off == 0x156000u) continue;
                if (target_off < 0x154000u && st->tex_enable && tphys_pp == 0x04156000u) continue;
            }
        }
        if (cfg_bloom_mode == 1 && !st->clear && !st->ztest && !st->stencil_enable) {
            uint32_t tphys_b = st->tex_addr & 0x1FFFFFFFu;
            if (target_off == 0x156000u && st->sc_x1 < 200 && st->sc_y1 < 120) {
                continue; /* skip C103/C104/C106/C107 bloom levels 2 & 3 */
            }
            if (target_off < 0x154000u && st->tex_enable && tphys_b == 0x04156000u &&
                st->blend && st->blend_op == 0 && st->blend_dst == 10 &&
                (st->blend_dfix & 0x00FFFFFFu) == 0x00FFFFFFu) {
                if (bloom_l1_done) continue; /* skip C105 & C108 level 2/3 composites */
                bloom_l1_done = 1;
            }
        }

        /* Resolve VRAM FBO texture source if any. */
        vk_fbo_slot *fbo_src = NULL;
        float uv_off_x = 0.0f, uv_off_y = 0.0f;
        if (!st->clear && st->tex_enable && s_cmd_ds[i] == VK_NULL_HANDLE) {
            uint32_t tex_off = st->tex_addr & 0x001FFFFFu;
            fbo_src = vk_get_fbo(tex_off, 0);
            if (!fbo_src) {
                uint32_t bpp = (st->tex_fmt == PSP_TPSM_8888) ? 4u : 2u;
                uint32_t bw = (st->tex_bw > 0) ? (uint32_t)st->tex_bw : 512u;
                uint32_t span = bw * 272u * bpp;
                for (int sidx = 0; sidx < VK_FBO_SLOTS; sidx++) {
                    vk_fbo_slot *cand = &g_fbos[sidx];
                    if (cand->valid && cand->has_ge_draws &&
                        tex_off > cand->target_off && tex_off < cand->target_off + span) {
                        uint32_t px_off = (tex_off - cand->target_off) / bpp;
                        uv_off_x = (float)(px_off % bw) / 480.0f;
                        uv_off_y = (float)(px_off / bw) / 272.0f;
                        fbo_src = cand;
                        break;
                    }
                }
            }
        }

        /* Check if this command is a fullscreen clear we can fold into LOAD_OP_CLEAR! */
        int is_full_clear = 0;
        float clr_rgba[4] = { 0, 0, 0, 1 };
        float clr_z = 0.0f;
        uint32_t clr_stencil = 0u;
        if (st->clear && c->vert_count >= 3 &&
            st->sc_x0 <= 0 && st->sc_y0 <= 0 && st->sc_x1 >= 479 && st->sc_y1 >= 271) {
            const vk_vert *cv = &fl->verts[c->first_vert];
            uint32_t c0 = cv[0].rgba;
            float z0 = cv[0].z;
            int uniform = 1;
            float minx = cv[0].x, maxx = cv[0].x, miny = cv[0].y, maxy = cv[0].y;
            for (uint32_t k = 1; k < c->vert_count; k++) {
                if (cv[k].rgba != c0 || cv[k].z != z0) { uniform = 0; break; }
                if (cv[k].x < minx) minx = cv[k].x; if (cv[k].x > maxx) maxx = cv[k].x;
                if (cv[k].y < miny) miny = cv[k].y; if (cv[k].y > maxy) maxy = cv[k].y;
            }
            if (uniform && minx <= -0.99f && maxx >= 0.99f && miny <= -0.99f && maxy >= 0.99f) {
                is_full_clear = 1;
                clr_rgba[0] = (float)(c0 & 0xFFu) / 255.0f;
                clr_rgba[1] = (float)((c0 >> 8) & 0xFFu) / 255.0f;
                clr_rgba[2] = (float)((c0 >> 16) & 0xFFu) / 255.0f;
                clr_rgba[3] = (float)((c0 >> 24) & 0xFFu) / 255.0f;
                clr_z = z0 * 0.5f + 0.5f;
                /* PSP stencil buffer IS the framebuffer alpha byte (e.g. C001 0xFF)! */
                clr_stencil = (c0 >> 24) & 0xFFu;
            }
        }

        /* Handle FBO switch, fullscreen clear pass start, or self-read ping-pong!
         * Coalesce consecutive self-reads on the main 640x480 FBO (e.g. raindrop screen
         * refraction quads) into a SINGLE ping-pong + copy instead of flushing 640x480
         * color+depth+stencil to LPDDR3 per raindrop! Keep per-draw ping-pong on PP FBOs
         * (0x156000 bloom cascade reads the previous pass's downsampled output). */
        int need_switch = (!in_pass || target_off != cur_off || !cur_fbo);
        if (need_switch) main_self_read_primed = 0;
        int raw_self_read = (fbo_src && fbo_src->has_ge_draws && cur_fbo && fbo_src == cur_fbo);
        int is_self_read = raw_self_read && (!main_self_read_primed || cur_fbo->is_pp);
        int need_fbo_read_barrier = (fbo_src && fbo_src->has_ge_draws && fbo_src != cur_fbo &&
                                     fbo_src->color_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        if (need_switch || is_full_clear || is_self_read || need_fbo_read_barrier) {
            if (in_pass) {
                p_vkCmdEndRendering(cmd);
                in_pass = 0;
            }
            if (need_switch) {
                cur_fbo = vk_get_fbo(target_off, 1);
                if (!cur_fbo) continue;
                cur_off = target_off;
                main_self_read_primed = 0;
            }
            if (is_self_read) {
                if (!cur_fbo->is_pp) main_self_read_primed = 1;
                if (!cur_fbo->scratch_img) {
                    VkImageUsageFlags cusage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    vk_create_image_2d(cur_fbo->w, cur_fbo->h, cur_fbo->color_fmt, cusage,
                                       VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                                       &cur_fbo->scratch_img, &cur_fbo->scratch_mem, &cur_fbo->scratch_view);
                    cur_fbo->scratch_ds = vk_alloc_tex1_ds(cur_fbo->scratch_view, g_fbo_sampler);
                    cur_fbo->scratch_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                }
                /* Ping-pong color_img <-> scratch_img */
                VkImage ti = cur_fbo->color_img; cur_fbo->color_img = cur_fbo->scratch_img; cur_fbo->scratch_img = ti;
                VkDeviceMemory tm = cur_fbo->color_mem; cur_fbo->color_mem = cur_fbo->scratch_mem; cur_fbo->scratch_mem = tm;
                VkImageView tv = cur_fbo->color_view; cur_fbo->color_view = cur_fbo->scratch_view; cur_fbo->scratch_view = tv;
                VkDescriptorSet td = cur_fbo->color_ds; cur_fbo->color_ds = cur_fbo->scratch_ds; cur_fbo->scratch_ds = td;
                VkImageLayout tl = cur_fbo->color_layout; cur_fbo->color_layout = cur_fbo->scratch_layout; cur_fbo->scratch_layout = tl;

                vk_transition_image(cmd, cur_fbo->scratch_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    cur_fbo->scratch_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                cur_fbo->scratch_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                if (st->blend || st->ztest || st->stencil_enable) {
                    /* Prime new color attachment with 1 fullscreen triangle copy of old (scratch_ds),
                     * while PRESERVING the existing depth & stencil buffers (color_dont_care=1)! */
                    vk_begin_fbo_pass(cmd, cur_fbo, 0, NULL, 0, 0.0f, 0, 0u, 0, 1);
                    VkRect2D sc = { {0, 0}, {(uint32_t)cur_fbo->w, (uint32_t)cur_fbo->h} };
                    p_vkCmdSetScissor(cmd, 0, 1, &sc);
                    p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        cur_fbo->is_pp ? g_quad_pipe_565 : g_quad_pipe_rgba);
                    p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pl_tex1,
                                              0, 1, &cur_fbo->scratch_ds, 0, NULL);
                    p_vkCmdDraw(cmd, 3, 1, 0, 0);
                    cur_fbo->has_ge_draws = 1;
                    in_pass = 1;
                    p_vkCmdBindVertexBuffers(cmd, 0, 1, &fr->vbuf, &vb_off);
                    cur_pipe = VK_NULL_HANDLE; cur_ds = VK_NULL_HANDLE; cur_layout_kind = -1;
                    cur_vb_raw = 0; cur_ubo_idx = UINT32_MAX;
                    c_sx0 = -1; c_ztest = -1; c_zwrite = -1; c_zfunc = -1;
                    c_cull = -1; c_cdir = -1; c_topo = -1;
                    c_sten = -1; c_sfunc = -1; c_smask = -1; c_sref = -1; c_swmask = -1;
                    c_pc_valid = 0;
                }
            } else if (fbo_src && fbo_src->has_ge_draws && fbo_src != cur_fbo) {
                vk_transition_image(cmd, fbo_src->color_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    fbo_src->color_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                fbo_src->color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }

            if (!in_pass) {
                int do_clr_c = is_full_clear && (st->clear_color || st->clear_alpha);
                int do_clr_d = is_full_clear && st->clear_depth;
                int do_clr_s = is_full_clear && st->clear_alpha;
                if (target_off == 0x154000u && fbo_154_needs_clear) {
                    do_clr_c = 1;
                    clr_rgba[0] = clr_rgba[1] = clr_rgba[2] = clr_rgba[3] = 0.0f;
                    fbo_154_needs_clear = 0;
                }
                /* If fast_pp_en and this is the main FBO, we never switch back to it
                 * for depth readback, so discard depth on store when no later target switches
                 * back — safe to discard depth whenever fast_pp_en && !cur_fbo->is_pp! */
                int discard_z = 0;
                vk_begin_fbo_pass(cmd, cur_fbo, do_clr_c, clr_rgba, do_clr_d, clr_z, do_clr_s, clr_stencil, discard_z, 0);
                in_pass = 1;
                p_vkCmdBindVertexBuffers(cmd, 0, 1, &fr->vbuf, &vb_off);
                cur_pipe = VK_NULL_HANDLE; cur_ds = VK_NULL_HANDLE; cur_layout_kind = -1;
                cur_vb_raw = 0; cur_ubo_idx = UINT32_MAX;
                c_sx0 = -1; c_ztest = -1; c_zwrite = -1; c_zfunc = -1;
                c_cull = -1; c_cdir = -1; c_topo = -1;
                c_sten = -1; c_sfunc = -1; c_smask = -1; c_sref = -1; c_swmask = -1;
                c_pc_valid = 0;
                if (is_full_clear) {
                    cur_fbo->has_ge_draws = 1;
                    g_last_fbo = cur_fbo;
                    continue;
                }
            }
        }

        /* Alpha-test no-op elimination (re-enables Mali-G31 Early-Z / FPK!) */
        int eff_atest = 0;
        int eff_tex_en = st->tex_enable && (cfg_tex_en || st->through);
        if (!st->clear && st->atest && cfg_atest_en) {
            int am = st->atest_mask & 0xFF;
            int ar = st->atest_ref & am;
            int af = st->atest_func;
            if (af == 0 || (af == 4 && ar == 0) || (af == 6 && ar == am)) continue;
            if (!(af == 1 || (af == 7 && ar == 0) || (af == 5 && ar == am))) {
                /* If both vertex alpha and sampled texture alpha are guaranteed 0xFF,
                 * evaluate alpha test on CPU to avoid fragment discard and unlock Early-Z! */
                int tex_a_opaque = (!eff_tex_en || !st->tex_alpha || st->tex_fmt == PSP_TPSM_565);
                if (c->is_raw && c->opaque_alpha && tex_a_opaque) {
                    int a255 = 255 & am;
                    int pass = (af == 2) ? (a255 == ar) :
                               (af == 3) ? (a255 != ar) :
                               (af == 4) ? (a255 <  ar) :
                               (af == 5) ? (a255 <= ar) :
                               (af == 6) ? (a255 >  ar) :
                                           (a255 >= ar);
                    if (!pass) continue;
                    eff_atest = 0;
                } else {
                    eff_atest = 1;
                }
            }
        }

        int sh_id;
        if (st->clear || (!eff_tex_en && !eff_atest)) {
            sh_id = VK_SH_NOTEX;
            if (g_gpu_prof_en) g_gp_sh_nt++;
        } else if (c->mt_count > 1) {
            sh_id = eff_atest ? VK_SH_ATEST_MT : VK_SH_MT;
            if (g_gpu_prof_en) { if (eff_atest) g_gp_sh_at++; else g_gp_sh_mt++; }
        } else {
            sh_id = eff_atest ? VK_SH_ATEST_TEX1 : VK_SH_TEX1;
            if (g_gpu_prof_en) { if (eff_atest) g_gp_sh_at++; else g_gp_sh_t1++; }
        }

        /* Compute blend & color-mask state for pipeline lookup */
        int blend_en = (!st->clear && st->blend && (cfg_blend_en || st->through)) ? 1 : 0;
        VkBlendOp bop = blend_en ? vk_map_blend_op(st->blend_op) : VK_BLEND_OP_ADD;
        VkBlendFactor bsrc = blend_en ? vk_map_blend_factor(st->blend_src, 1, st->blend_sfix) : VK_BLEND_FACTOR_ONE;
        VkBlendFactor bdst = blend_en ? vk_map_blend_factor(st->blend_dst, 0, st->blend_dfix) : VK_BLEND_FACTOR_ZERO;
        /* PSP GE allows independent SFIX and DFIX (e.g. C089 0x154000 reflection
         * temporal blend: sf=0xCCCCCC 80% + df=0x333333 20%). Vulkan has a single
         * blendConstants register, so map complementary dfix to ONE_MINUS_CONSTANT_COLOR
         * instead of double-counting 0.8 + 0.8 = 1.6x (which blew reflections to white!). */
        if (blend_en && bsrc == VK_BLEND_FACTOR_CONSTANT_COLOR && bdst == VK_BLEND_FACTOR_CONSTANT_COLOR) {
            uint32_t sr = st->blend_sfix & 0xFFu, dr = st->blend_dfix & 0xFFu;
            if (sr + dr >= 0xF0u && sr + dr <= 0x10Fu) {
                bdst = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
            }
        }
        uint32_t cmask;
        if (st->clear) {
            cmask = (st->clear_color ? 7u : 0u) | (st->clear_alpha ? 8u : 0u);
        } else {
            cmask = (((st->mask_rgb & 0x0000FFu) != 0x0000FFu) ? 1u : 0u) |
                    (((st->mask_rgb & 0x00FF00u) != 0x00FF00u) ? 2u : 0u) |
                    (((st->mask_rgb & 0xFF0000u) != 0xFF0000u) ? 4u : 0u) |
                    ((st->mask_alpha != 0xFFu) ? 8u : 0u);
        }

        int raw_mode = c->is_raw ? (c->is_raw16 ? (c->raw_lit ? 4 : 3) : (c->raw_lit ? 2 : 1)) : 0;
        uint32_t pkey = ((uint32_t)(sh_id & 7)) |
                        ((uint32_t)(blend_en ? 1 : 0) << 3) |
                        ((uint32_t)(bop & 7) << 4) |
                        ((uint32_t)(bsrc & 15) << 7) |
                        ((uint32_t)(bdst & 15) << 11) |
                        ((cmask & 15u) << 15) |
                        ((uint32_t)(raw_mode & 7) << 23);
        static uint32_t s_last_pkey = ~0u;
        static VkPipeline s_last_pipe_val = VK_NULL_HANDLE;
        VkPipeline pipe = (pkey == s_last_pkey && s_last_pipe_val != VK_NULL_HANDLE)
                        ? s_last_pipe_val
                        : vk_get_pipeline(sh_id, blend_en, bop, bsrc, bdst, cmask, 0, raw_mode);
        if (!pipe) continue;
        s_last_pkey = pkey; s_last_pipe_val = pipe;
        if (pipe != cur_pipe) {
            p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            cur_pipe = pipe;
            if (g_gpu_prof_en) g_gp_pipe_cnt++;
        }

        if (blend_en && (bsrc == VK_BLEND_FACTOR_CONSTANT_COLOR || bdst == VK_BLEND_FACTOR_CONSTANT_COLOR)) {
            uint32_t fix = (bsrc == VK_BLEND_FACTOR_CONSTANT_COLOR) ? st->blend_sfix : st->blend_dfix;
            if (fix != c_bfix) {
                float bc[4] = { (float)(fix & 0xFFu) / 255.0f,
                                (float)((fix >> 8) & 0xFFu) / 255.0f,
                                (float)((fix >> 16) & 0xFFu) / 255.0f, 1.0f };
                p_vkCmdSetBlendConstants(cmd, bc);
                c_bfix = fix;
            }
        }

        /* Scissor (Vulkan top-left origin matches PSP top-left!) */
        if (st->sc_x0 != c_sx0 || st->sc_y0 != c_sy0 || st->sc_x1 != c_sw || st->sc_y1 != c_sh) {
            int sx0 = st->sc_x0 < 0 ? 0 : st->sc_x0;
            int sy0 = st->sc_y0 < 0 ? 0 : st->sc_y0;
            int sx1 = st->sc_x1 > 479 ? 479 : st->sc_x1;
            int sy1 = st->sc_y1 > 271 ? 271 : st->sc_y1;
            int vsx = (sx0 * cur_fbo->w) / 480;
            int vsy = (sy0 * cur_fbo->h) / 272;
            int vsw = ((sx1 + 1) * cur_fbo->w + 479) / 480 - vsx;
            int vsh = ((sy1 + 1) * cur_fbo->h + 271) / 272 - vsy;
            if (vsw < 1) vsw = 1;
            if (vsh < 1) vsh = 1;
            if (vsx + vsw > cur_fbo->w) vsw = cur_fbo->w - vsx;
            if (vsy + vsh > cur_fbo->h) vsh = cur_fbo->h - vsy;
            VkRect2D sc = { {vsx, vsy}, {(uint32_t)vsw, (uint32_t)vsh} };
            p_vkCmdSetScissor(cmd, 0, 1, &sc);
            c_sx0 = st->sc_x0; c_sy0 = st->sc_y0; c_sw = st->sc_x1; c_sh = st->sc_y1;
        }

        /* Dynamic primitive topology */
        if ((int)c->prim_topo != c_topo) {
            VkPrimitiveTopology pt = (c->prim_topo == 0) ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST :
                                     (c->prim_topo == 1) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST :
                                                           VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            p_vkCmdSetPrimitiveTopology(cmd, pt);
            c_topo = (int)c->prim_topo;
        }

        /* Dynamic cull mode:
         * - CPU-staged draws are already culled in 2D by vk_tri_culled_2d -> CULL_NONE.
         * - Raw GPU T&L draws use Mali-G31 hardware culling (no -clip.y flip in raw VS). */
        int want_cull = (c->is_raw && !st->clear && st->cull_enable && cfg_cull_en) ? 1 : 0;
        if (want_cull != c_cull || (want_cull && st->cull_dir != c_cdir)) {
            p_vkCmdSetCullMode(cmd, want_cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE);
            if (want_cull) {
                p_vkCmdSetFrontFace(cmd, st->cull_dir ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
                c_cdir = st->cull_dir;
            }
            c_cull = want_cull;
        }

        /* Dynamic depth & stencil */
        int want_zt = cur_fbo->depth_img ? (st->clear ? (st->clear_depth ? 1 : 0) : (st->ztest ? 1 : 0)) : 0;
        int want_zw = cur_fbo->depth_img ? (st->clear ? (st->clear_depth ? 1 : 0) : (st->zwrite ? 1 : 0)) : 0;
        int want_zf = st->clear ? 1 : st->zfunc;
        if (want_zt != c_ztest) { p_vkCmdSetDepthTestEnable(cmd, want_zt ? VK_TRUE : VK_FALSE); c_ztest = want_zt; }
        if (want_zw != c_zwrite) { p_vkCmdSetDepthWriteEnable(cmd, want_zw ? VK_TRUE : VK_FALSE); c_zwrite = want_zw; }
        if (want_zt && want_zf != c_zfunc) { p_vkCmdSetDepthCompareOp(cmd, vk_map_cmp(want_zf)); c_zfunc = want_zf; }

        int want_st = (cur_fbo->depth_img && !st->clear && st->stencil_enable) ? 1 : 0;
        if (want_st != c_sten) { p_vkCmdSetStencilTestEnable(cmd, want_st ? VK_TRUE : VK_FALSE); c_sten = want_st; }
        if (want_st) {
            if (st->stencil_func != c_sfunc || st->stencil_sfail != c_sf ||
                st->stencil_zfail != c_szf || st->stencil_zpass != c_szp) {
                p_vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                    vk_map_stencil_op(st->stencil_sfail),
                                    vk_map_stencil_op(st->stencil_zpass),
                                    vk_map_stencil_op(st->stencil_zfail),
                                    vk_map_cmp(st->stencil_func));
                c_sfunc = st->stencil_func; c_sf = st->stencil_sfail;
                c_szf = st->stencil_zfail; c_szp = st->stencil_zpass;
            }
            if (st->stencil_mask != c_smask) {
                p_vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, st->stencil_mask);
                c_smask = st->stencil_mask;
            }
            uint32_t want_swm = (st->mask_alpha != 0xFFu) ? 0xFFu : 0x00u;
            if ((int)want_swm != c_swmask) {
                p_vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, want_swm);
                c_swmask = (int)want_swm;
            }
            if (st->stencil_ref != c_sref) {
                p_vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, st->stencil_ref);
                c_sref = st->stencil_ref;
            }
        }

        /* Bind texture & SSBO descriptor sets (invalidate on incompatible PipelineLayout switch!) */
        int is_mt = (sh_id == VK_SH_MT || sh_id == VK_SH_ATEST_MT);
        int is_raw_mt = (c->is_raw && is_mt);
        int layout_kind = is_raw_mt ? 3 : (c->is_raw ? 2 : (is_mt ? 1 : 0));
        VkPipelineLayout active_pl = is_raw_mt ? g_pl_raw_mt : (c->is_raw ? g_pl_raw : (is_mt ? g_pl_mt : g_pl_tex1));
        if (layout_kind != cur_layout_kind) {
            cur_ds = VK_NULL_HANDLE;
            cur_ubo_idx = UINT32_MAX;
            c_pc_valid = 0;
            cur_layout_kind = layout_kind;
        }
        if (sh_id != VK_SH_NOTEX) {
            VkDescriptorSet ds = s_cmd_ds[i];
            if (is_mt) {
                if (ds == VK_NULL_HANDLE) continue;
            } else {
                if (fbo_src && fbo_src->has_ge_draws) {
                    ds = (fbo_src == cur_fbo) ? cur_fbo->scratch_ds : fbo_src->color_ds;
                }
                if (!ds) ds = g_white_ds;
            }
            if (ds != cur_ds) {
                p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                          active_pl, 0, 1, &ds, 0, NULL);
                cur_ds = ds;
            }
        }
        if (c->is_raw && cur_ubo_idx == UINT32_MAX) {
            p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      active_pl, 1, 1, &fr->ubo_ds, 0, NULL);
            cur_ubo_idx = 1u;
        }

        /* 64-byte Push Constants (only when changed!) */
        vk_push_const pc;
        if (fbo_src && fbo_src->has_ge_draws) {
            pc.fbo_uv[0] = (st->tex_w > 0) ? ((float)st->tex_w / 480.0f) : 1.0f;
            pc.fbo_uv[1] = (st->tex_h > 0) ? ((float)st->tex_h / 272.0f) : 1.0f;
            pc.fbo_uv[2] = uv_off_x;
            pc.fbo_uv[3] = uv_off_y;
        } else {
            pc.fbo_uv[0] = 1.0f; pc.fbo_uv[1] = 1.0f; pc.fbo_uv[2] = 0.0f; pc.fbo_uv[3] = 0.0f;
        }
        int fog_en = (cfg_fog_en && !st->clear && st->fog_enable) ? 1 : 0;
        pc.fog_col_en[0] = (float)(st->fog_color & 0xFFu) / 255.0f;
        pc.fog_col_en[1] = (float)((st->fog_color >> 8) & 0xFFu) / 255.0f;
        pc.fog_col_en[2] = (float)((st->fog_color >> 16) & 0xFFu) / 255.0f;
        pc.fog_col_en[3] = fog_en ? 1.0f : 0.0f;
        pc.tex_env_at[0] = (float)(st->tex_env & 0xFFu) / 255.0f;
        pc.tex_env_at[1] = (float)((st->tex_env >> 8) & 0xFFu) / 255.0f;
        pc.tex_env_at[2] = (float)((st->tex_env >> 16) & 0xFFu) / 255.0f;
        pc.tex_env_at[3] = (fbo_src && fbo_src->has_ge_draws &&
                            (pc.fbo_uv[0] < 0.999f || pc.fbo_uv[1] < 0.999f))
                         ? (float)(1 + (st->tex_clamp_u ? 2 : 0) + (st->tex_clamp_v ? 4 : 0))
                         : 0.0f;
        pc.flags[0] = st->tex_func;
        pc.flags[1] = st->tex_alpha;
        pc.flags[2] = st->tex_double;
        pc.flags[3] = eff_atest ? ((st->atest_func & 7) | ((st->atest_ref & 255) << 8) | ((st->atest_mask & 255) << 16)) : 1;

        if (!c_pc_valid || memcmp(&pc, &c_pc, sizeof(pc)) != 0) {
            p_vkCmdPushConstants(cmd, active_pl,
                                 VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            c_pc = pc;
            c_pc_valid = 1;
        }

        if (c->is_raw) {
            int want_vb = c->is_raw16 ? 2 : 1;
            if (cur_vb_raw != want_vb) {
                VkBuffer vb = c->is_raw16 ? fr->raw16_vbuf : fr->raw_vbuf;
                p_vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                if (cur_vb_raw == 0) {
                    p_vkCmdBindIndexBuffer(cmd, fr->raw_ibuf, 0, VK_INDEX_TYPE_UINT16);
                }
                cur_vb_raw = want_vb;
            }
            p_vkCmdDrawIndexed(cmd, c->vert_count, 1, c->raw_first_idx, (int32_t)c->raw_vbase,
                               c->is_raw16 ? 0u : (uint32_t)c->xform_idx);
        } else {
            if (cur_vb_raw != 0) {
                p_vkCmdBindVertexBuffers(cmd, 0, 1, &fr->vbuf, &vb_off);
                cur_vb_raw = 0;
            }
            p_vkCmdDraw(cmd, c->vert_count, 1, c->first_vert, 0);
        }
        cur_fbo->has_ge_draws = 1;
        g_last_fbo = cur_fbo;
    }

    if (in_pass) p_vkCmdEndRendering(cmd);

    if (g_gpu_prof_en) {
        uint64_t gp_t2 = vk_now_us();
        g_gp_vbo_us = gp_t1 - gp_t0;
        g_gp_draw_us = (gp_t2 - gp_t1 > g_exec_tex_up_us) ? (gp_t2 - gp_t1 - g_exec_tex_up_us) : 0;
    }
}

/* ---- Vulkan init / shutdown --------------------------------------------- */

static VkShaderModule vk_make_shader(const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    ci.codeSize = bytes;
    ci.pCode = code;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (p_vkCreateShaderModule(g_dev, &ci, NULL, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
    return sm;
}

static int vk_create_swapchain(void) {
    VkSurfaceCapabilitiesKHR caps;
    p_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g_phys, g_surface, &caps);

    uint32_t fc = 0;
    p_vkGetPhysicalDeviceSurfaceFormatsKHR(g_phys, g_surface, &fc, NULL);
    VkSurfaceFormatKHR fmts[32];
    if (fc > 32) fc = 32;
    p_vkGetPhysicalDeviceSurfaceFormatsKHR(g_phys, g_surface, &fc, fmts);
    VkSurfaceFormatKHR chosen = fmts[0];
    for (uint32_t i = 0; i < fc; i++) {
        if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM || fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM) {
            chosen = fmts[i]; break;
        }
    }
    g_swap_fmt = chosen.format;

    uint32_t pmc = 0;
    p_vkGetPhysicalDeviceSurfacePresentModesKHR(g_phys, g_surface, &pmc, NULL);
    VkPresentModeKHR pms[16];
    if (pmc > 16) pmc = 16;
    p_vkGetPhysicalDeviceSurfacePresentModesKHR(g_phys, g_surface, &pmc, pms);
    int vsync = 0; /* VSync OFF by default: prefer IMMEDIATE, then MAILBOX, FIFO_RELAXED, FIFO */
    const char *ve = getenv("MC3_VSYNC");
    if (ve && *ve) vsync = atoi(ve);
    VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync) {
        int has_mb = 0, has_imm = 0, has_fr = 0;
        for (uint32_t i = 0; i < pmc; i++) {
            if (pms[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) has_imm = 1;
            else if (pms[i] == VK_PRESENT_MODE_MAILBOX_KHR) has_mb = 1;
            else if (pms[i] == VK_PRESENT_MODE_FIFO_RELAXED_KHR) has_fr = 1;
        }
        if (has_imm) pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (has_mb) pm = VK_PRESENT_MODE_MAILBOX_KHR;
        else if (has_fr) pm = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    }
    static int s_pm_logged = 0;
    if (!s_pm_logged) {
        s_pm_logged = 1;
        const char *pmn = (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) ? "IMMEDIATE" :
                          (pm == VK_PRESENT_MODE_MAILBOX_KHR) ? "MAILBOX" :
                          (pm == VK_PRESENT_MODE_FIFO_RELAXED_KHR) ? "FIFO_RELAXED" : "FIFO";
        fprintf(stderr, "vk: swapchain presentMode=%s (vsync=%d, avail=%u)\n", pmn, vsync, pmc);
    }

    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0) {
        g_swap_extent = caps.currentExtent;
    } else {
        g_swap_extent.width = (uint32_t)g_window_w;
        g_swap_extent.height = (uint32_t)g_window_h;
    }
    vk_update_viewport((int)g_swap_extent.width, (int)g_swap_extent.height);

    uint32_t img_cnt = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && img_cnt > caps.maxImageCount) img_cnt = caps.maxImageCount;
    if (img_cnt > VK_MAX_SWAP_IMAGES) img_cnt = VK_MAX_SWAP_IMAGES;

    VkSwapchainCreateInfoKHR sci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
    sci.surface = g_surface;
    sci.minImageCount = img_cnt;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = g_swap_extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = pm;
    sci.clipped = VK_TRUE;
    if (p_vkCreateSwapchainKHR(g_dev, &sci, NULL, &g_swapchain) != VK_SUCCESS) return -1;

    g_swap_count = VK_MAX_SWAP_IMAGES;
    p_vkGetSwapchainImagesKHR(g_dev, g_swapchain, &g_swap_count, g_swap_imgs);
    for (uint32_t i = 0; i < g_swap_count; i++) {
        VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vi.image = g_swap_imgs[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = g_swap_fmt;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange.levelCount = 1;
        vi.subresourceRange.layerCount = 1;
        p_vkCreateImageView(g_dev, &vi, NULL, &g_swap_views[i]);
        g_swap_layouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    return 0;
}

extern void mc3_audio_init_sdl(void);
extern void mc3_audio_shutdown_sdl(void);

static int vk_recreate_swapchain(void) {
    p_vkDeviceWaitIdle(g_dev);
    SDL_Vulkan_GetDrawableSize(g_window, &g_window_w, &g_window_h);
    if (g_window_w <= 0 || g_window_h <= 0) return -1;
    for (uint32_t i = 0; i < g_swap_count; i++) {
        if (g_swap_views[i]) p_vkDestroyImageView(g_dev, g_swap_views[i], NULL);
        g_swap_views[i] = VK_NULL_HANDLE;
    }
    if (g_swapchain) {
        p_vkDestroySwapchainKHR(g_dev, g_swapchain, NULL);
        g_swapchain = VK_NULL_HANDLE;
    }
    return vk_create_swapchain();
}

static void vk_shutdown(void) {
    mc3_audio_shutdown_sdl();
    if (g_sw_started) {
        pthread_mutex_lock(&g_sw_mtx);
        g_sw_stop = 1;
        pthread_cond_signal(&g_sw_cv);
        pthread_mutex_unlock(&g_sw_mtx);
        pthread_join(g_sw_tid, NULL);
        g_sw_started = 0;
        g_sw_stop = 0;
    }
    if (g_dev) {
        p_vkDeviceWaitIdle(g_dev);
        /* Persist Vulkan pipeline cache to disk to eliminate shader compilation stutter. */
        if (g_vk_pcache) {
            size_t csz = 0;
            if (p_vkGetPipelineCacheData(g_dev, g_vk_pcache, &csz, NULL) == VK_SUCCESS && csz > 0) {
                void *cbuf = malloc(csz);
                if (cbuf && p_vkGetPipelineCacheData(g_dev, g_vk_pcache, &csz, cbuf) == VK_SUCCESS) {
                    FILE *cf = fopen("vk_pipeline_cache.bin", "wb");
                    if (cf) { fwrite(cbuf, 1, csz, cf); fclose(cf); }
                }
                free(cbuf);
            }
            p_vkDestroyPipelineCache(g_dev, g_vk_pcache, NULL);
            g_vk_pcache = VK_NULL_HANDLE;
        }
        for (int i = 0; i < g_pipe_count; i++) p_vkDestroyPipeline(g_dev, g_pipe_cache[i].pipe, NULL);
        g_pipe_count = 0;
        if (g_quad_pipe_swap) p_vkDestroyPipeline(g_dev, g_quad_pipe_swap, NULL);
        if (g_quad_pipe_565)  p_vkDestroyPipeline(g_dev, g_quad_pipe_565, NULL);
        if (g_quad_pipe_rgba) p_vkDestroyPipeline(g_dev, g_quad_pipe_rgba, NULL);
        if (g_hud_pipe)       p_vkDestroyPipeline(g_dev, g_hud_pipe, NULL);
        if (g_hud_vbuf)       p_vkDestroyBuffer(g_dev, g_hud_vbuf, NULL);
        if (g_hud_vbuf_mem)   p_vkFreeMemory(g_dev, g_hud_vbuf_mem, NULL);
        for (uint32_t i = 0; i < g_swap_count; i++) p_vkDestroyImageView(g_dev, g_swap_views[i], NULL);
        if (g_swapchain) p_vkDestroySwapchainKHR(g_dev, g_swapchain, NULL);
        for (int i = 0; i < VK_MAX_FRAMES_IN_FLIGHT; i++) {
            if (g_frames[i].fence) p_vkDestroyFence(g_dev, g_frames[i].fence, NULL);
            if (g_frames[i].sem_avail) p_vkDestroySemaphore(g_dev, g_frames[i].sem_avail, NULL);
            if (g_frames[i].sem_done) p_vkDestroySemaphore(g_dev, g_frames[i].sem_done, NULL);
            if (g_frames[i].cmd_pool) p_vkDestroyCommandPool(g_dev, g_frames[i].cmd_pool, NULL);
            if (g_frames[i].vbuf) p_vkDestroyBuffer(g_dev, g_frames[i].vbuf, NULL);
            if (g_frames[i].vbuf_mem) p_vkFreeMemory(g_dev, g_frames[i].vbuf_mem, NULL);
            if (g_frames[i].raw_vbuf) p_vkDestroyBuffer(g_dev, g_frames[i].raw_vbuf, NULL);
            if (g_frames[i].raw_vbuf_mem) p_vkFreeMemory(g_dev, g_frames[i].raw_vbuf_mem, NULL);
            if (g_frames[i].raw16_vbuf) p_vkDestroyBuffer(g_dev, g_frames[i].raw16_vbuf, NULL);
            if (g_frames[i].raw16_vbuf_mem) p_vkFreeMemory(g_dev, g_frames[i].raw16_vbuf_mem, NULL);
            if (g_frames[i].raw_ibuf) p_vkDestroyBuffer(g_dev, g_frames[i].raw_ibuf, NULL);
            if (g_frames[i].raw_ibuf_mem) p_vkFreeMemory(g_dev, g_frames[i].raw_ibuf_mem, NULL);
            if (g_frames[i].raw_ubuf) p_vkDestroyBuffer(g_dev, g_frames[i].raw_ubuf, NULL);
            if (g_frames[i].raw_ubuf_mem) p_vkFreeMemory(g_dev, g_frames[i].raw_ubuf_mem, NULL);
            if (g_frames[i].mt_pool) p_vkDestroyDescriptorPool(g_dev, g_frames[i].mt_pool, NULL);
            if (g_frames[i].stg_buf) p_vkDestroyBuffer(g_dev, g_frames[i].stg_buf, NULL);
            if (g_frames[i].stg_mem) p_vkFreeMemory(g_dev, g_frames[i].stg_mem, NULL);
        }
        p_vkDestroyDevice(g_dev, NULL);
        g_dev = VK_NULL_HANDLE;
    }
    if (g_surface && g_inst) { p_vkDestroySurfaceKHR(g_inst, g_surface, NULL); g_surface = VK_NULL_HANDLE; }
    if (g_inst) { p_vkDestroyInstance(g_inst, NULL); g_inst = VK_NULL_HANDLE; }
    if (g_gamepad) { SDL_GameControllerClose(g_gamepad); g_gamepad = NULL; }
    if (g_joystick) { SDL_JoystickClose(g_joystick); g_joystick = NULL; }
    if (g_window) { SDL_DestroyWindow(g_window); g_window = NULL; }
    SDL_QuitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER | SDL_INIT_JOYSTICK);
}

static int vk_init(int w, int h) {
    mc3_dev_cfg_defaults(&g_mc3_cfg);
    if (getenv("MC3_FAST_PP"))    g_mc3_cfg.pp_en = 0;
    if (getenv("MC3_FULL_BLOOM")) g_mc3_cfg.bloom_mode = 2;
    if (getenv("MC3_NO_REFL"))    g_mc3_cfg.refl_mode = 0;
    else if (getenv("MC3_HALF_REFL")) g_mc3_cfg.refl_mode = 1;
    if (getenv("MC3_NO_AABB"))    g_mc3_cfg.aabb_cull_en = 0;
    if (getenv("MC3_MENU_OPEN"))  g_mc3_menu_open = 1;
    g_mc3_audio_mute   = g_mc3_cfg.audio_mute;
    g_mc3_lighting_en  = g_mc3_cfg.lighting_en;
    g_mc3_aabb_cull_en = g_mc3_cfg.aabb_cull_en;
#ifdef PSP_RENDER_HAS_DRAW_RAW
    {
        const char *ge_tl = getenv("MC3_GPU_TL");
        if (getenv("MC3_NO_GPU_TL") || (ge_tl && ge_tl[0] == '0')) {
            g_mc3_cfg.gpu_tl = 0;
            psp_render_vulkan.draw_raw = NULL;
        }
    }
#endif
    if (SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER | SDL_INIT_JOYSTICK) != 0) {
        fprintf(stderr, "vk: SDL_InitSubSystem failed: %s\n", SDL_GetError());
        return -1;
    }
    Uint32 wflags = SDL_WINDOW_VULKAN | SDL_WINDOW_SHOWN;
#if defined(__aarch64__)
    wflags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
#else
    wflags |= SDL_WINDOW_RESIZABLE;
#endif
    g_window = SDL_CreateWindow("Midnight Club: L.A. Remix (Vulkan 1.3)",
                                SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, w, h, wflags);
    if (!g_window) {
        fprintf(stderr, "vk: SDL_CreateWindow failed: %s\n", SDL_GetError());
        return -1;
    }
    SDL_ShowCursor(SDL_DISABLE);
    SDL_Vulkan_GetDrawableSize(g_window, &g_window_w, &g_window_h);
    vk_update_viewport(g_window_w, g_window_h);

    if (vk_load_global() != 0) { vk_shutdown(); return -1; }

    unsigned int ext_cnt = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(g_window, &ext_cnt, NULL) || ext_cnt == 0) {
        fprintf(stderr, "vk: SDL_Vulkan_GetInstanceExtensions failed: %s\n", SDL_GetError());
        vk_shutdown(); return -1;
    }
    const char **exts = (const char **)malloc((size_t)ext_cnt * sizeof(const char *));
    SDL_Vulkan_GetInstanceExtensions(g_window, &ext_cnt, exts);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "mc3";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = ext_cnt;
    ici.ppEnabledExtensionNames = exts;
    VkResult r = p_vkCreateInstance(&ici, NULL, &g_inst);
    free(exts);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkCreateInstance failed (%d)\n", (int)r);
        vk_shutdown(); return -1;
    }
    if (vk_load_instance(g_inst) != 0) { vk_shutdown(); return -1; }

    if (!SDL_Vulkan_CreateSurface(g_window, g_inst, &g_surface)) {
        fprintf(stderr, "vk: SDL_Vulkan_CreateSurface failed: %s\n", SDL_GetError());
        vk_shutdown(); return -1;
    }

    uint32_t pd_cnt = 0;
    p_vkEnumeratePhysicalDevices(g_inst, &pd_cnt, NULL);
    if (pd_cnt == 0) { fprintf(stderr, "vk: no Vulkan physical devices\n"); vk_shutdown(); return -1; }
    VkPhysicalDevice pds[8];
    if (pd_cnt > 8) pd_cnt = 8;
    p_vkEnumeratePhysicalDevices(g_inst, &pd_cnt, pds);
    g_phys = pds[0];

    VkPhysicalDeviceProperties props;
    p_vkGetPhysicalDeviceProperties(g_phys, &props);
    VkPhysicalDeviceFeatures feats;
    p_vkGetPhysicalDeviceFeatures(g_phys, &feats);
    p_vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem_props);

    /* Find graphics + present queue family */
    uint32_t qfc = 0;
    p_vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qfc, NULL);
    VkQueueFamilyProperties qfps[16];
    if (qfc > 16) qfc = 16;
    p_vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qfc, qfps);
    int found_q = 0;
    for (uint32_t i = 0; i < qfc; i++) {
        VkBool32 psup = VK_FALSE;
        p_vkGetPhysicalDeviceSurfaceSupportKHR(g_phys, i, g_surface, &psup);
        if ((qfps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && psup) {
            g_queue_family = i; found_q = 1; break;
        }
    }
    if (!found_q) { fprintf(stderr, "vk: no graphics+present queue\n"); vk_shutdown(); return -1; }

    /* Check depth/stencil & RGB565 support */
    VkFormatProperties fp;
    p_vkGetPhysicalDeviceFormatProperties(g_phys, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
        g_depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    } else {
        g_depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
    /* Full RGBA8888 on PP/reflection FBOs (0x154000/0x156000/0x15e000) so
     * alpha channels (shadow mask, reflection alpha, bloom) are preserved and
     * pipelines are shared with the main RGBA8888 FBO without recompilation. */
    g_pp_fmt = VK_FORMAT_R8G8B8A8_UNORM;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = g_queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkPhysicalDeviceFeatures en_feats;
    memset(&en_feats, 0, sizeof(en_feats));
    if (feats.samplerAnisotropy) {
        en_feats.samplerAnisotropy = VK_TRUE;
        float want_a = 2.0f;
        const char *ae = getenv("MC3_ANISO");
        if (ae && *ae) { float v = strtof(ae, NULL); if (v >= 1.0f) want_a = v; }
        g_max_aniso = (props.limits.maxSamplerAnisotropy < want_a) ? props.limits.maxSamplerAnisotropy : want_a;
    }

    VkPhysicalDeviceVulkan13Features v13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    v13.dynamicRendering = VK_TRUE;
    v13.synchronization2 = VK_TRUE;

    const char *dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
    dci.pEnabledFeatures = &en_feats;
    r = p_vkCreateDevice(g_phys, &dci, NULL, &g_dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vk: vkCreateDevice failed (%d)\n", (int)r);
        vk_shutdown(); return -1;
    }
    if (vk_load_device(g_dev) != 0) { vk_shutdown(); return -1; }
    p_vkGetDeviceQueue(g_dev, g_queue_family, 0, &g_queue);

    if (vk_create_swapchain() != 0) { fprintf(stderr, "vk: swapchain failed\n"); vk_shutdown(); return -1; }

    /* FBO resolution (matches native 640x480 4:3 or MC3_RES_SCALE) */
    const char *rs = getenv("MC3_RES_SCALE");
    if (rs && *rs) {
        float sc = strtof(rs, NULL);
        if (sc < 1.0f) sc = 1.0f; if (sc > 4.0f) sc = 4.0f;
        g_fbo_w = (int)(480.0f * sc + 0.5f);
        if (g_viewport_w > 0 && g_viewport_h > 0 && g_viewport_w * 272 < g_viewport_h * 480)
            g_fbo_h = (int)((float)g_fbo_w * (float)g_viewport_h / (float)g_viewport_w + 0.5f);
        else
            g_fbo_h = (int)(272.0f * sc + 0.5f);
    } else {
        g_fbo_w = (g_viewport_w >= 480) ? (g_viewport_w <= 1920 ? g_viewport_w : 1920) : 480;
        g_fbo_h = (g_viewport_h >= 272) ? (g_viewport_h <= 1088 ? g_viewport_h : 1088) : 272;
    }

    /* Samplers: pre-create 1x, 2x, 4x anisotropy tiers for instant live switching in FN menu */
    {
        static const float ANISO_LEVELS[3] = { 1.0f, 2.0f, 4.0f };
        g_mc3_cfg.aniso_idx = (g_max_aniso <= 1.1f) ? 0 : (g_max_aniso >= 3.5f ? 2 : 1);
        for (int ai = 0; ai < 3; ai++) {
            float a = ANISO_LEVELS[ai];
            if (a > props.limits.maxSamplerAnisotropy) a = props.limits.maxSamplerAnisotropy;
            if (!feats.samplerAnisotropy) a = 1.0f;
            for (int cu = 0; cu < 2; cu++) {
                for (int cv = 0; cv < 2; cv++) {
                    VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
                    si.magFilter = VK_FILTER_LINEAR;
                    si.minFilter = VK_FILTER_LINEAR;
                    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    si.addressModeU = cu ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
                    si.addressModeV = cv ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
                    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                    si.anisotropyEnable = (a > 1.0f) ? VK_TRUE : VK_FALSE;
                    si.maxAnisotropy = a;
                    si.maxLod = 12.0f;
                    p_vkCreateSampler(g_dev, &si, NULL, &g_samplers_aniso[ai][cu][cv]);
                }
            }
        }
        for (int cu = 0; cu < 2; cu++)
            for (int cv = 0; cv < 2; cv++)
                g_samplers[cu][cv] = g_samplers_aniso[g_mc3_cfg.aniso_idx][cu][cv];
    }
    {
        VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        si.magFilter = VK_FILTER_LINEAR;
        si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        p_vkCreateSampler(g_dev, &si, NULL, &g_fbo_sampler);
    }

    /* Descriptor set layouts & pipeline layouts */
    {
        VkDescriptorSetLayoutBinding b1 = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo ci1 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        ci1.bindingCount = 1; ci1.pBindings = &b1;
        p_vkCreateDescriptorSetLayout(g_dev, &ci1, NULL, &g_dsl_tex1);

        VkDescriptorSetLayoutBinding bm = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_MT_MAX, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo cim = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        cim.bindingCount = 1; cim.pBindings = &bm;
        p_vkCreateDescriptorSetLayout(g_dev, &cim, NULL, &g_dsl_mt);

        VkDescriptorSetLayoutBinding bu = { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo ciu = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        ciu.bindingCount = 1; ciu.pBindings = &bu;
        p_vkCreateDescriptorSetLayout(g_dev, &ciu, NULL, &g_dsl_ubo);

        VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(vk_push_const) };
        VkPipelineLayoutCreateInfo pl1 = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pl1.setLayoutCount = 1; pl1.pSetLayouts = &g_dsl_tex1;
        pl1.pushConstantRangeCount = 1; pl1.pPushConstantRanges = &pcr;
        p_vkCreatePipelineLayout(g_dev, &pl1, NULL, &g_pl_tex1);

        VkPipelineLayoutCreateInfo plm = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plm.setLayoutCount = 1; plm.pSetLayouts = &g_dsl_mt;
        plm.pushConstantRangeCount = 1; plm.pPushConstantRanges = &pcr;
        p_vkCreatePipelineLayout(g_dev, &plm, NULL, &g_pl_mt);

        VkDescriptorSetLayout raw_dsls[2] = { g_dsl_tex1, g_dsl_ubo };
        VkPipelineLayoutCreateInfo plr = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plr.setLayoutCount = 2; plr.pSetLayouts = raw_dsls;
        plr.pushConstantRangeCount = 1; plr.pPushConstantRanges = &pcr;
        p_vkCreatePipelineLayout(g_dev, &plr, NULL, &g_pl_raw);

        VkDescriptorSetLayout raw_mt_dsls[2] = { g_dsl_mt, g_dsl_ubo };
        VkPipelineLayoutCreateInfo plrm = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plrm.setLayoutCount = 2; plrm.pSetLayouts = raw_mt_dsls;
        plrm.pushConstantRangeCount = 1; plrm.pPushConstantRanges = &pcr;
        p_vkCreatePipelineLayout(g_dev, &plrm, NULL, &g_pl_raw_mt);

        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (VK_TEX_CACHE_SLOTS * 4) + 64 };
        VkDescriptorPoolCreateInfo pci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pci.maxSets = (VK_TEX_CACHE_SLOTS * 4) + 64;
        pci.poolSizeCount = 1; pci.pPoolSizes = &ps;
        p_vkCreateDescriptorPool(g_dev, &pci, NULL, &g_tex1_pool);

        VkDescriptorPoolSize ups = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_MAX_FRAMES_IN_FLIGHT };
        VkDescriptorPoolCreateInfo upci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        upci.maxSets = VK_MAX_FRAMES_IN_FLIGHT;
        upci.poolSizeCount = 1; upci.pPoolSizes = &ups;
        p_vkCreateDescriptorPool(g_dev, &upci, NULL, &g_ubo_pool);
    }

    /* Shader modules & quad pipelines */
    g_sm_vs_simple    = vk_make_shader(vk_vs_simple_spv, sizeof(vk_vs_simple_spv));
    g_sm_vs_mt        = vk_make_shader(vk_vs_mt_spv, sizeof(vk_vs_mt_spv));
    g_sm_vs_raw_unlit      = vk_make_shader(vk_vs_raw_unlit_spv, sizeof(vk_vs_raw_unlit_spv));
    g_sm_vs_raw_lit        = vk_make_shader(vk_vs_raw_lit_spv, sizeof(vk_vs_raw_lit_spv));
    g_sm_vs_raw16_unlit    = vk_make_shader(vk_vs_raw16_unlit_spv, sizeof(vk_vs_raw16_unlit_spv));
    g_sm_vs_raw16_lit      = vk_make_shader(vk_vs_raw16_lit_spv, sizeof(vk_vs_raw16_lit_spv));
    g_sm_vs_raw16_unlit_mt = vk_make_shader(vk_vs_raw16_unlit_mt_spv, sizeof(vk_vs_raw16_unlit_mt_spv));
    g_sm_vs_raw16_lit_mt   = vk_make_shader(vk_vs_raw16_lit_mt_spv, sizeof(vk_vs_raw16_lit_mt_spv));
    g_sm_fs[VK_SH_NOTEX]      = vk_make_shader(vk_fs_notex_spv, sizeof(vk_fs_notex_spv));
    g_sm_fs[VK_SH_TEX1]       = vk_make_shader(vk_fs_tex1_spv, sizeof(vk_fs_tex1_spv));
    g_sm_fs[VK_SH_MT]         = vk_make_shader(vk_fs_mt_spv, sizeof(vk_fs_mt_spv));
    g_sm_fs[VK_SH_ATEST_TEX1] = vk_make_shader(vk_fs_atest_tex1_spv, sizeof(vk_fs_atest_tex1_spv));
    g_sm_fs[VK_SH_ATEST_MT]   = vk_make_shader(vk_fs_atest_mt_spv, sizeof(vk_fs_atest_mt_spv));
    g_sm_vs_quad   = vk_make_shader(vk_vs_quad_spv, sizeof(vk_vs_quad_spv));
    g_sm_fs_quad   = vk_make_shader(vk_fs_quad_spv, sizeof(vk_fs_quad_spv));
    g_sm_vs_hud    = vk_make_shader(vk_vs_hud_spv, sizeof(vk_vs_hud_spv));
    g_sm_fs_hud    = vk_make_shader(vk_fs_hud_spv, sizeof(vk_fs_hud_spv));

    /* Load persistent Vulkan pipeline cache (eliminates 1-3s shader stutter on Mali-G31). */
    {
        void *cdata = NULL;
        size_t csz = 0;
        FILE *cf = fopen("vk_pipeline_cache.bin", "rb");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            long l = ftell(cf);
            if (l > 0 && l < 16 * 1024 * 1024) {
                fseek(cf, 0, SEEK_SET);
                cdata = malloc((size_t)l);
                if (cdata && fread(cdata, 1, (size_t)l, cf) == (size_t)l) csz = (size_t)l;
                else { free(cdata); cdata = NULL; }
            }
            fclose(cf);
        }
        VkPipelineCacheCreateInfo pcci = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        pcci.initialDataSize = csz;
        pcci.pInitialData = cdata;
        p_vkCreatePipelineCache(g_dev, &pcci, NULL, &g_vk_pcache);
        free(cdata);
    }

    g_quad_pipe_swap = vk_create_quad_pipeline(g_swap_fmt, 0);
    g_quad_pipe_565  = vk_create_quad_pipeline(g_pp_fmt, 1);
    g_quad_pipe_rgba = vk_create_quad_pipeline(VK_FORMAT_R8G8B8A8_UNORM, 1);
    g_hud_pipe       = vk_create_hud_pipeline(g_swap_fmt);

    /* Pre-warm common Mali-G31 pipelines (CPU-staged + GPU T&L unlit/lit) at init. */
    for (int sh = 0; sh < VK_SH_COUNT; sh++) {
        vk_get_pipeline(sh, 0, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, 0xF, 0, 0);
        vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, 0xF, 0, 0);
        vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, 0xF, 0, 0);
        if (sh != VK_SH_MT && sh != VK_SH_ATEST_MT) {
            for (int rm = 1; rm <= 4; rm++) {
                vk_get_pipeline(sh, 0, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, 0xF, 0, rm);
                vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, 0xF, 0, rm);
                vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, 0xF, 0, rm);
            }
        } else {
            for (int rm = 3; rm <= 4; rm++) {
                vk_get_pipeline(sh, 0, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, 0xF, 0, rm);
                vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, 0xF, 0, rm);
                vk_get_pipeline(sh, 1, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, 0xF, 0, rm);
            }
        }
    }

    /* Per-frame-in-flight resources */
    for (int i = 0; i < VK_MAX_FRAMES_IN_FLIGHT; i++) {
        vk_frame_res *fr = &g_frames[i];
        VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpci.queueFamilyIndex = g_queue_family;
        cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        p_vkCreateCommandPool(g_dev, &cpci, NULL, &fr->cmd_pool);

        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbai.commandPool = fr->cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        p_vkAllocateCommandBuffers(g_dev, &cbai, &fr->cmd);

        VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        p_vkCreateSemaphore(g_dev, &sci, NULL, &fr->sem_avail);
        p_vkCreateSemaphore(g_dev, &sci, NULL, &fr->sem_done);

        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        p_vkCreateFence(g_dev, &fci, NULL, &fr->fence);

        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bci.size = VK_VBUF_BYTES;
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        p_vkCreateBuffer(g_dev, &bci, NULL, &fr->vbuf);
        VkMemoryRequirements req;
        p_vkGetBufferMemoryRequirements(g_dev, fr->vbuf, &req);
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        p_vkAllocateMemory(g_dev, &mai, NULL, &fr->vbuf_mem);
        p_vkBindBufferMemory(g_dev, fr->vbuf, fr->vbuf_mem, 0);
        p_vkMapMemory(g_dev, fr->vbuf_mem, 0, VK_VBUF_BYTES, 0, &fr->vbuf_mapped);

        /* Raw GPU T&L vertex, index, and dynamic UBO buffers */
        {
            VkBufferCreateInfo rbci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
            rbci.size = VK_RAW_VBUF_BYTES; rbci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            p_vkCreateBuffer(g_dev, &rbci, NULL, &fr->raw_vbuf);
            p_vkGetBufferMemoryRequirements(g_dev, fr->raw_vbuf, &req);
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            p_vkAllocateMemory(g_dev, &mai, NULL, &fr->raw_vbuf_mem);
            p_vkBindBufferMemory(g_dev, fr->raw_vbuf, fr->raw_vbuf_mem, 0);
            p_vkMapMemory(g_dev, fr->raw_vbuf_mem, 0, VK_RAW_VBUF_BYTES, 0, &fr->raw_vbuf_mapped);

            rbci.size = VK_RAW_VBUF_BYTES; rbci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            p_vkCreateBuffer(g_dev, &rbci, NULL, &fr->raw16_vbuf);
            p_vkGetBufferMemoryRequirements(g_dev, fr->raw16_vbuf, &req);
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            p_vkAllocateMemory(g_dev, &mai, NULL, &fr->raw16_vbuf_mem);
            p_vkBindBufferMemory(g_dev, fr->raw16_vbuf, fr->raw16_vbuf_mem, 0);
            p_vkMapMemory(g_dev, fr->raw16_vbuf_mem, 0, VK_RAW_VBUF_BYTES, 0, &fr->raw16_vbuf_mapped);

            rbci.size = VK_RAW_IBUF_BYTES; rbci.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
            p_vkCreateBuffer(g_dev, &rbci, NULL, &fr->raw_ibuf);
            p_vkGetBufferMemoryRequirements(g_dev, fr->raw_ibuf, &req);
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            p_vkAllocateMemory(g_dev, &mai, NULL, &fr->raw_ibuf_mem);
            p_vkBindBufferMemory(g_dev, fr->raw_ibuf, fr->raw_ibuf_mem, 0);
            p_vkMapMemory(g_dev, fr->raw_ibuf_mem, 0, VK_RAW_IBUF_BYTES, 0, &fr->raw_ibuf_mapped);

            VkDeviceSize ubo_bytes = (VkDeviceSize)VK_RAW_UBO_MAX * sizeof(vk_raw_ubo);
            rbci.size = ubo_bytes; rbci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            p_vkCreateBuffer(g_dev, &rbci, NULL, &fr->raw_ubuf);
            p_vkGetBufferMemoryRequirements(g_dev, fr->raw_ubuf, &req);
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            p_vkAllocateMemory(g_dev, &mai, NULL, &fr->raw_ubuf_mem);
            p_vkBindBufferMemory(g_dev, fr->raw_ubuf, fr->raw_ubuf_mem, 0);
            p_vkMapMemory(g_dev, fr->raw_ubuf_mem, 0, ubo_bytes, 0, &fr->raw_ubuf_mapped);

            VkDescriptorSetAllocateInfo udai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            udai.descriptorPool = g_ubo_pool; udai.descriptorSetCount = 1; udai.pSetLayouts = &g_dsl_ubo;
            p_vkAllocateDescriptorSets(g_dev, &udai, &fr->ubo_ds);
            VkDescriptorBufferInfo bi = { fr->raw_ubuf, 0, ubo_bytes };
            VkWriteDescriptorSet wd = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            wd.dstSet = fr->ubo_ds; wd.dstBinding = 0; wd.descriptorCount = 1;
            wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo = &bi;
            p_vkUpdateDescriptorSets(g_dev, 1, &wd, 0, NULL);
        }

        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_MT_DESC_PER_FRAME * VK_MT_MAX };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpci.maxSets = VK_MT_DESC_PER_FRAME;
        dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
        p_vkCreateDescriptorPool(g_dev, &dpci, NULL, &fr->mt_pool);

        /* Per-frame texture staging buffer (race-free with VK_MAX_FRAMES_IN_FLIGHT > 1) */
        VkBufferCreateInfo sbci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        sbci.size = VK_TEX_STAGING_BYTES;
        sbci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        p_vkCreateBuffer(g_dev, &sbci, NULL, &fr->stg_buf);
        p_vkGetBufferMemoryRequirements(g_dev, fr->stg_buf, &req);
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vk_find_mem_type(req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        p_vkAllocateMemory(g_dev, &mai, NULL, &fr->stg_mem);
        p_vkBindBufferMemory(g_dev, fr->stg_buf, fr->stg_mem, 0);
        void *smp = NULL;
        p_vkMapMemory(g_dev, fr->stg_mem, 0, VK_TEX_STAGING_BYTES, 0, &smp);
        fr->stg_mapped = (uint8_t *)smp;
    }

    /* Point active staging buffer at frame 0 for init uploads */
    g_stg_buf = g_frames[0].stg_buf;
    g_stg_mem = g_frames[0].stg_mem;
    g_stg_mapped = g_frames[0].stg_mapped;

    /* 1x1 white fallback texture + 480x272 SW fallback texture */
    {
        vk_create_image_2d(1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                           &g_white_img, &g_white_mem, &g_white_view);
        g_white_ds = vk_alloc_tex1_ds(g_white_view, g_samplers[1][1]);

        vk_create_image_2d(480, 272, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                           &g_fb_img, &g_fb_mem, &g_fb_view);
        g_fb_ds = vk_alloc_tex1_ds(g_fb_view, g_samplers[1][1]);
        g_fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;

        /* Upload 1x1 white pixel immediately */
        uint32_t wp = 0xFFFFFFFFu;
        memcpy(g_stg_mapped, &wp, 4);
        VkCommandBuffer cmd = g_frames[0].cmd;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        p_vkBeginCommandBuffer(cmd, &bi);
        vk_transition_image(cmd, g_white_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy reg;
        memset(&reg, 0, sizeof(reg));
        reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        reg.imageSubresource.layerCount = 1;
        reg.imageExtent.width = 1; reg.imageExtent.height = 1; reg.imageExtent.depth = 1;
        p_vkCmdCopyBufferToImage(cmd, g_stg_buf, g_white_img,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
        vk_transition_image(cmd, g_white_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        p_vkEndCommandBuffer(cmd);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
        p_vkQueueWaitIdle(g_queue);
        p_vkResetCommandPool(g_dev, g_frames[0].cmd_pool, 0);
    }

    /* Initialize Vulkan telemetry HUD (font atlas 1024x8 + persistent VBO) */
    {
        const char *he = getenv("MC3_HUD");
        g_vk_hud_enabled = (he && strcmp(he, "0") == 0) ? 0 : 1;

        VkSamplerCreateInfo hsi = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        hsi.magFilter = VK_FILTER_NEAREST; hsi.minFilter = VK_FILTER_NEAREST;
        hsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        hsi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hsi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hsi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        p_vkCreateSampler(g_dev, &hsi, NULL, &g_hud_sampler);

        vk_create_image_2d(1024, 8, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, 1, 0,
                           &g_hud_img, &g_hud_mem, &g_hud_view);
        g_hud_ds = vk_alloc_tex1_ds(g_hud_view, g_hud_sampler);

        uint32_t *font_rgba = (uint32_t *)g_stg_mapped;
        memset(font_rgba, 0, 1024u * 8u * 4u);
        for (int g = 0; g < 95; g++) {
            for (int col = 0; col < 5; col++) {
                uint8_t bits = mc3_hud_font_5x7[g][col];
                int gx = g * 6 + col;
                for (int row = 0; row < 7; row++) {
                    if (bits & (1u << row)) font_rgba[row * 1024 + gx] = 0xFFFFFFFFu;
                }
            }
        }
        VkCommandBuffer cmd = g_frames[0].cmd;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        p_vkBeginCommandBuffer(cmd, &bi);
        vk_transition_image(cmd, g_hud_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy hreg;
        memset(&hreg, 0, sizeof(hreg));
        hreg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        hreg.imageSubresource.layerCount = 1;
        hreg.imageExtent.width = 1024; hreg.imageExtent.height = 8; hreg.imageExtent.depth = 1;
        p_vkCmdCopyBufferToImage(cmd, g_stg_buf, g_hud_img,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hreg);
        vk_transition_image(cmd, g_hud_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        p_vkEndCommandBuffer(cmd);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        p_vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
        p_vkQueueWaitIdle(g_queue);
        p_vkResetCommandPool(g_dev, g_frames[0].cmd_pool, 0);

        VkBufferCreateInfo hbci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        hbci.size = (VkDeviceSize)VK_MAX_HUD_VERTS * sizeof(vk_hud_vert);
        hbci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        p_vkCreateBuffer(g_dev, &hbci, NULL, &g_hud_vbuf);
        VkMemoryRequirements hreq;
        p_vkGetBufferMemoryRequirements(g_dev, g_hud_vbuf, &hreq);
        VkMemoryAllocateInfo hmai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        hmai.allocationSize = hreq.size;
        hmai.memoryTypeIndex = vk_find_mem_type(hreq.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        p_vkAllocateMemory(g_dev, &hmai, NULL, &g_hud_vbuf_mem);
        p_vkBindBufferMemory(g_dev, g_hud_vbuf, g_hud_vbuf_mem, 0);
        p_vkMapMemory(g_dev, g_hud_vbuf_mem, 0, hbci.size, 0, &g_hud_vbuf_mapped);
    }

    /* Open first gamepad/joystick & shared SDL audio mixer */
    mc3_audio_init_sdl();
    int nj = SDL_NumJoysticks();
    for (int i = 0; i < nj; i++) {
        if (SDL_IsGameController(i)) {
            g_gamepad = SDL_GameControllerOpen(i);
            if (g_gamepad) {
                fprintf(stderr, "vk: opened game controller: %s\n", SDL_GameControllerName(g_gamepad));
                break;
            }
        }
    }
    if (!g_gamepad && nj > 0) {
        g_joystick = SDL_JoystickOpen(0);
        if (g_joystick) fprintf(stderr, "vk: opened joystick: %s\n", SDL_JoystickName(g_joystick));
    }

    /* Launch async stage_worker on Core 3 */
    if (!getenv("MC3_NO_STAGE_THREAD")) {
        g_sw_stop = 0; g_sw_head = 0; g_sw_tail = 0;
        if (pthread_create(&g_sw_tid, NULL, vk_stage_worker_main, NULL) == 0) {
            g_sw_started = 1;
        }
    }

    {
        char vk_ver[32];
        snprintf(vk_ver, sizeof(vk_ver), "Vulkan %u.%u.%u",
                 VK_API_VERSION_MAJOR(props.apiVersion),
                 VK_API_VERSION_MINOR(props.apiVersion),
                 VK_API_VERSION_PATCH(props.apiVersion));
        mc3_telemetry_log_video((int)g_swap_extent.width, (int)g_swap_extent.height,
                                g_viewport_w, g_viewport_h,
                                0, props.deviceName, vk_ver);
    }
    fprintf(stderr, "vk: initialized Vulkan 1.3 on %s (API %u.%u.%u, swap=%ux%u, fbo=%dx%d, aniso=%.0fx)\n",
            props.deviceName,
            VK_API_VERSION_MAJOR(props.apiVersion),
            VK_API_VERSION_MINOR(props.apiVersion),
            VK_API_VERSION_PATCH(props.apiVersion),
            g_swap_extent.width, g_swap_extent.height, g_fbo_w, g_fbo_h, g_max_aniso);
    fflush(stderr);
    return 0;
}

/* ---- Main-thread presentation & SDL2 event loop ------------------------- */

static int vk_scale_axis(int raw) {
    const int dz = 2048; /* ~6% deadzone with smooth linear rescaling */
    if (raw > -dz && raw < dz) return 128;
    int sign = (raw < 0) ? -1 : 1;
    int mag = (raw < 0) ? -raw : raw;
    if (mag > 32767) mag = 32767;
    int scaled = ((mag - dz) * 127) / (32767 - dz);
    int v = 128 + sign * scaled;
    if (v < 0) v = 0; else if (v > 255) v = 255;
    return v;
}

void vulkan_present_loop(void) {
    if (!g_window || !g_dev) return;
    if (g_gpu_prof_en < 0) g_gpu_prof_en = (getenv("MC3_GPU_PROF") != NULL);

    uint32_t kbd_buttons = 0;
    int kbd_steer_left = 0, kbd_steer_right = 0;
    VkDescriptorSet cur_present_ds = g_fb_ds;
    int use_fbo_tex = 0;

    while (!psp_exit_requested()) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) { psp_exit_requested_set(1); return; }
            else if (ev.type == SDL_KEYDOWN || ev.type == SDL_KEYUP) {
                uint32_t mask = 0;
                switch (ev.key.keysym.sym) {
                case SDLK_UP:        mask = 0x0010; break;
                case SDLK_DOWN:      mask = 0x0040; break;
                case SDLK_RIGHT:     mask = 0x0020; kbd_steer_right = (ev.type == SDL_KEYDOWN); break;
                case SDLK_LEFT:      mask = 0x0080; kbd_steer_left  = (ev.type == SDL_KEYDOWN); break;
                case SDLK_q:         mask = 0x0100; break;
                case SDLK_e:         mask = 0x0200; break;
                case SDLK_t:         mask = 0x1000; break;
                case SDLK_c:
                case SDLK_BACKSPACE: mask = 0x2000; break;
                case SDLK_w: case SDLK_x: case SDLK_z: mask = 0x4000; break;
                case SDLK_s:         mask = 0x8000; break;
                case SDLK_a:         kbd_steer_left  = (ev.type == SDL_KEYDOWN); break;
                case SDLK_d:         kbd_steer_right = (ev.type == SDL_KEYDOWN); break;
                case SDLK_RETURN:    mask = 0x0008; break;
                case SDLK_SPACE:     mask = 0x0001; break;
                case SDLK_F3:
                    if (ev.type == SDL_KEYDOWN) g_vk_hud_enabled = !g_vk_hud_enabled;
                    break;
                case SDLK_ESCAPE:
                    if (ev.type == SDL_KEYDOWN) { psp_exit_requested_set(1); return; }
                    break;
                default: break;
                }
                if (mask) {
                    if (ev.type == SDL_KEYDOWN) kbd_buttons |= mask;
                    else kbd_buttons &= ~mask;
                }
            }
        }

        /* Poll gamepad / joystick */
        uint32_t pad_buttons = 0;
        int lx = 128, ly = 128;
        if (g_gamepad) {
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_DPAD_UP))       pad_buttons |= 0x0010;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_DPAD_RIGHT))    pad_buttons |= 0x0020;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_DPAD_DOWN))     pad_buttons |= 0x0040;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_DPAD_LEFT))     pad_buttons |= 0x0080;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_LEFTSHOULDER))  pad_buttons |= 0x0100;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER)) pad_buttons |= 0x0200;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_Y))             pad_buttons |= 0x1000;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_B))             pad_buttons |= 0x2000;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_A))             pad_buttons |= 0x4000;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_X))             pad_buttons |= 0x8000;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_START))         pad_buttons |= 0x0008;
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_BACK))          pad_buttons |= 0x0001;
            int ax = SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTX);
            int ay = SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTY);
            lx = vk_scale_axis(ax);
            ly = vk_scale_axis(ay);
            if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_START) &&
                SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_BACK)) {
                psp_exit_requested_set(1); return;
            }
        } else if (g_joystick) {
            if (SDL_JoystickGetButton(g_joystick, 1)) pad_buttons |= 0x4000; /* A / Cross */
            if (SDL_JoystickGetButton(g_joystick, 0)) pad_buttons |= 0x2000; /* B / Circle */
            if (SDL_JoystickGetButton(g_joystick, 2)) pad_buttons |= 0x8000; /* X / Square */
            if (SDL_JoystickGetButton(g_joystick, 3)) pad_buttons |= 0x1000; /* Y / Triangle */
            if (SDL_JoystickGetButton(g_joystick, 4)) pad_buttons |= 0x0100; /* L1 */
            if (SDL_JoystickGetButton(g_joystick, 5)) pad_buttons |= 0x0200; /* R1 */
            if (SDL_JoystickGetButton(g_joystick, 8)) pad_buttons |= 0x0001; /* SELECT */
            if (SDL_JoystickGetButton(g_joystick, 9)) pad_buttons |= 0x0008; /* START */
            if (SDL_JoystickGetButton(g_joystick, 13)) pad_buttons |= 0x0010; /* DPAD UP */
            if (SDL_JoystickGetButton(g_joystick, 14)) pad_buttons |= 0x0040; /* DPAD DOWN */
            if (SDL_JoystickGetButton(g_joystick, 15)) pad_buttons |= 0x0080; /* DPAD LEFT */
            if (SDL_JoystickGetButton(g_joystick, 16)) pad_buttons |= 0x0020; /* DPAD RIGHT */
            Uint8 hat = SDL_JoystickGetHat(g_joystick, 0);
            if (hat & SDL_HAT_UP)    pad_buttons |= 0x0010;
            if (hat & SDL_HAT_RIGHT) pad_buttons |= 0x0020;
            if (hat & SDL_HAT_DOWN)  pad_buttons |= 0x0040;
            if (hat & SDL_HAT_LEFT)  pad_buttons |= 0x0080;
            if (SDL_JoystickNumAxes(g_joystick) >= 2) {
                lx = vk_scale_axis(SDL_JoystickGetAxis(g_joystick, 0));
                ly = vk_scale_axis(SDL_JoystickGetAxis(g_joystick, 1));
            }
            if ((pad_buttons & 0x0009u) == 0x0009u) {
                psp_exit_requested_set(1); return;
            }
        }
        if (kbd_steer_left && !kbd_steer_right) lx = 0;
        else if (kbd_steer_right && !kbd_steer_left) lx = 255;
        if (lx < 0) lx = 0; if (lx > 255) lx = 255;
        if (ly < 0) ly = 0; if (ly > 255) ly = 255;

        uint32_t all_buttons = kbd_buttons | pad_buttons;
        {
            /* Toggle HUD on R36S with SELECT + R1 (edge-triggered) */
            static int prev_hud_combo = 0;
            int hud_combo = ((pad_buttons & 0x0201u) == 0x0201u);
            if (hud_combo && !prev_hud_combo) g_vk_hud_enabled = !g_vk_hud_enabled;
            prev_hud_combo = hud_combo;

            /* Toggle FN Dev/Graphics Submenu on R36S FN button (GUIDE / raw btn 10) or F1/Tab */
            static int prev_fn = 0;
            int fn_now = 0;
            if (g_gamepad) {
                if (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_GUIDE)) fn_now = 1;
                SDL_Joystick *gj = SDL_GameControllerGetJoystick(g_gamepad);
                if (gj && SDL_JoystickNumButtons(gj) > 10 && SDL_JoystickGetButton(gj, 10)) fn_now = 1;
            } else if (g_joystick) {
                if (SDL_JoystickNumButtons(g_joystick) > 10 && SDL_JoystickGetButton(g_joystick, 10)) fn_now = 1;
            }
            const Uint8 *ks = SDL_GetKeyboardState(NULL);
            if (ks && (ks[SDL_SCANCODE_F1] || ks[SDL_SCANCODE_TAB])) fn_now = 1;
            if (fn_now && !prev_fn) g_mc3_menu_open = !g_mc3_menu_open;
            prev_fn = fn_now;

            /* Navigate submenu when open (blocks game input so car doesn't move) */
            static uint32_t prev_mbtn = 0;
            if (g_mc3_menu_open) {
                uint32_t mbtn = all_buttons;
                uint32_t edge = mbtn & ~prev_mbtn;
                int cnt = vk_menu_tab_count(g_mc3_menu_tab);
                if (edge & 0x0010u) { g_mc3_menu_cur = (g_mc3_menu_cur + cnt - 1) % cnt; } /* UP */
                if (edge & 0x0040u) { g_mc3_menu_cur = (g_mc3_menu_cur + 1) % cnt; }       /* DOWN */
                if (edge & 0x0100u) { g_mc3_menu_tab = (g_mc3_menu_tab + 3) % 4; g_mc3_menu_cur = 0; } /* L1 */
                if (edge & 0x0200u) { g_mc3_menu_tab = (g_mc3_menu_tab + 1) % 4; g_mc3_menu_cur = 0; } /* R1 */
                if (edge & 0x0080u) { vk_menu_apply_item(g_mc3_menu_tab, g_mc3_menu_cur, -1); }        /* LEFT */
                if (edge & (0x0020u | 0x4000u)) { vk_menu_apply_item(g_mc3_menu_tab, g_mc3_menu_cur, +1); } /* RIGHT / A */
                if (edge & 0x2000u) { g_mc3_menu_open = 0; } /* B / Circle closes menu */
                prev_mbtn = mbtn;
                all_buttons = 0;
                lx = 128; ly = 128;
            } else {
                prev_mbtn = all_buttons;
            }
        }
        if (getenv("MC3_AUTO_CROSS")) {
            static uint32_t auto_tick = 0;
            auto_tick++;
            if ((auto_tick & 7u) < 4u) all_buttons |= 0x4000u;
        }
        psp_ctrl_set(all_buttons, (int)lx, (int)ly);

        /* Wait for next guest frame (up to 16ms so SDL events stay responsive) */
        int dirty = 0, has_cmds = 0;
        pthread_mutex_lock(&g_vram_mutex);
        if (!g_front_ready) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 16000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&g_frame_cond, &g_vram_mutex, &ts);
        }
        if (g_front_ready) {
            has_cmds = g_front_has_cmds;
            if (has_cmds) vk_swap_frame_lists(&g_front, &g_exec);
            else memcpy(g_upload_buf, g_front_pixels, sizeof(g_upload_buf));
            g_front_ready = 0;
            dirty = 1;
        }
        pthread_mutex_unlock(&g_vram_mutex);

        /* Only acquire/blit/present to Wayland when a new guest frame arrived
         * (matches GLES g_front_dirty), avoiding 60Hz duplicate blits during
         * 30fps FMV/gameplay and cutting Mali-G31 + Sway compositor heat. */
        static uint64_t last_present_us = 0;
        uint64_t now_loop_us = vk_now_us();
        if (!dirty) {
            if (!g_ever_had_ge_draws || (last_present_us && (now_loop_us - last_present_us) < 250000ULL)) {
                continue;
            }
        }
        last_present_us = now_loop_us;

        vk_frame_res *fr = &g_frames[g_cur_frame];
        uint64_t t_wait0 = vk_now_us();
        if (p_vkWaitForFences(g_dev, 1, &fr->fence, VK_TRUE, 100000000ULL) != VK_SUCCESS) continue;
        uint32_t img_idx = 0;
        VkResult ar = p_vkAcquireNextImageKHR(g_dev, g_swapchain, 50000000ULL, fr->sem_avail, VK_NULL_HANDLE, &img_idx);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            vk_recreate_swapchain();
            continue;
        }
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) continue;
        p_vkResetFences(g_dev, 1, &fr->fence);
        p_vkResetCommandPool(g_dev, fr->cmd_pool, 0);
        g_stg_buf = fr->stg_buf;
        g_stg_mapped = fr->stg_mapped;
        g_stg_off = 0;

        VkCommandBuffer cmd = fr->cmd;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        p_vkBeginCommandBuffer(cmd, &bi);

        double gpu_exec_ms = 0.0, tex_up_ms = 0.0;
        uint32_t frame_hits = 0, frame_misses = 0;

        if (dirty) {
            if (has_cmds) {
                if (g_exec.cmd_count > 0) {
                    g_exec_tex_hits = 0; g_exec_tex_misses = 0; g_exec_tex_up_us = 0;
                    uint64_t tg0 = vk_now_us();
                    vk_exec_frame(cmd, fr, &g_exec);
                    gpu_exec_ms = (double)(vk_now_us() - tg0) / 1000.0;
                    tex_up_ms = (double)g_exec_tex_up_us / 1000.0;
                    frame_hits = g_exec_tex_hits; frame_misses = g_exec_tex_misses;
                }
                uint32_t disp_off = g_exec.disp_addr ? (g_exec.disp_addr & 0x001FFFFFu) : 0u;
                vk_fbo_slot *disp_slot = vk_get_fbo(disp_off, 0);
                vk_fbo_slot *show_slot = (disp_slot && disp_slot->has_ge_draws) ? disp_slot : g_last_fbo;
                if (show_slot && show_slot->color_img) {
                    vk_transition_image(cmd, show_slot->color_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                        show_slot->color_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    show_slot->color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    cur_present_ds = show_slot->color_ds;
                    use_fbo_tex = 1;
                }
            } else {
                memcpy(g_stg_mapped, g_upload_buf, sizeof(g_upload_buf));
                vk_transition_image(cmd, g_fb_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    g_fb_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy reg;
                memset(&reg, 0, sizeof(reg));
                reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                reg.imageSubresource.layerCount = 1;
                reg.imageExtent.width = 480; reg.imageExtent.height = 272; reg.imageExtent.depth = 1;
                p_vkCmdCopyBufferToImage(cmd, g_stg_buf, g_fb_img,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
                vk_transition_image(cmd, g_fb_img, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                g_fb_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                cur_present_ds = g_fb_ds;
                use_fbo_tex = 0;
            }
        }

        /* Blit presented texture onto swapchain image */
        vk_transition_image(cmd, g_swap_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            g_swap_layouts[img_idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo sw_att = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        sw_att.imageView = g_swap_views[img_idx];
        sw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sw_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo sri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        sri.renderArea.extent = g_swap_extent;
        sri.layerCount = 1;
        sri.colorAttachmentCount = 1;
        sri.pColorAttachments = &sw_att;
        p_vkCmdBeginRendering(cmd, &sri);

        int vx = g_viewport_x, vy = g_viewport_y, vw = g_viewport_w, vh = g_viewport_h;
        if (!use_fbo_tex && vw * 272 < vh * 480) {
            int qh = (vw * 272) / 480;
            vy = vy + (vh - qh) / 2;
            vh = qh;
        }
        VkViewport vp = { (float)vx, (float)vy, (float)vw, (float)vh, 0.0f, 1.0f };
        VkRect2D sc = { {vx, vy}, {(uint32_t)vw, (uint32_t)vh} };
        p_vkCmdSetViewport(cmd, 0, 1, &vp);
        p_vkCmdSetScissor(cmd, 0, 1, &sc);
        p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_quad_pipe_swap);
        p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pl_tex1, 0, 1, &cur_present_ds, 0, NULL);
        p_vkCmdDraw(cmd, 3, 1, 0, 0);
        vk_render_hud(cmd);
        p_vkCmdEndRendering(cmd);

        /* Optional PPM screenshot dump */
        int do_ppm = 0;
        static uint32_t s_ppm_frame = 0;
        const char *ppm_dir = getenv("MC3_DUMP_PPM");
        if (dirty && ppm_dir && (s_ppm_frame % 30u) == 0u) do_ppm = 1;
        if (do_ppm) {
            vk_transition_image(cmd, g_swap_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy creg;
            memset(&creg, 0, sizeof(creg));
            creg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            creg.imageSubresource.layerCount = 1;
            creg.imageExtent.width = g_swap_extent.width;
            creg.imageExtent.height = g_swap_extent.height;
            creg.imageExtent.depth = 1;
            p_vkCmdCopyImageToBuffer(cmd, g_swap_imgs[img_idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     g_stg_buf, 1, &creg);
            vk_transition_image(cmd, g_swap_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        } else {
            vk_transition_image(cmd, g_swap_imgs[img_idx], VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        }
        g_swap_layouts[img_idx] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        p_vkEndCommandBuffer(cmd);

        uint64_t t_sub0 = vk_now_us();
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo sub = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        sub.waitSemaphoreCount = 1; sub.pWaitSemaphores = &fr->sem_avail;
        sub.pWaitDstStageMask = &wait_stage;
        sub.commandBufferCount = 1; sub.pCommandBuffers = &cmd;
        sub.signalSemaphoreCount = 1; sub.pSignalSemaphores = &fr->sem_done;
        p_vkQueueSubmit(g_queue, 1, &sub, fr->fence);

        if (do_ppm) {
            p_vkWaitForFences(g_dev, 1, &fr->fence, VK_TRUE, UINT64_MAX);
            char path[512];
            snprintf(path, sizeof(path), "%s/frame_%04u.ppm", ppm_dir, s_ppm_frame);
            FILE *fp = fopen(path, "wb");
            if (fp) {
                int pw = (int)g_swap_extent.width, ph = (int)g_swap_extent.height;
                int is_bgra = (g_swap_fmt == VK_FORMAT_B8G8R8A8_UNORM);
                fprintf(fp, "P6\n%d %d\n255\n", pw, ph);
                for (int y = 0; y < ph; y++) {
                    const uint8_t *row = g_stg_mapped + (size_t)y * (size_t)pw * 4u;
                    for (int x = 0; x < pw; x++) {
                        uint8_t rgb[3] = {
                            is_bgra ? row[x * 4 + 2] : row[x * 4 + 0],
                            row[x * 4 + 1],
                            is_bgra ? row[x * 4 + 0] : row[x * 4 + 2]
                        };
                        fwrite(rgb, 1, 3, fp);
                    }
                }
                fclose(fp);
            }
        }
        if (dirty && ppm_dir) s_ppm_frame++;

        VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &fr->sem_done;
        pi.swapchainCount = 1; pi.pSwapchains = &g_swapchain;
        pi.pImageIndices = &img_idx;
        VkResult pr = p_vkQueuePresentKHR(g_queue, &pi);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
            vk_recreate_swapchain();
        }
        g_gp_submit_us = vk_now_us() - t_sub0;
        double swap_ms = (double)(t_sub0 - t_wait0) / 1000.0;

        g_cur_frame = (g_cur_frame + 1u) % VK_MAX_FRAMES_IN_FLIGHT;

        if (g_gpu_prof_en && dirty && has_cmds && g_exec.cmd_count > 0) {
            static uint64_t gp_last = 0, s_vbo = 0, s_draw = 0, s_sub = 0, s_tex = 0;
            static uint64_t s_fbo = 0, s_pipe = 0, s_cmds = 0, s_verts = 0;
            static uint64_t s_t1 = 0, s_mt = 0, s_nt = 0, s_at = 0;
            static double s_wait = 0.0;
            static uint32_t s_fr = 0;
            s_vbo += g_gp_vbo_us; s_draw += g_gp_draw_us; s_sub += g_gp_submit_us;
            s_tex += g_exec_tex_up_us;
            s_fbo += g_gp_fbo_cnt; s_pipe += g_gp_pipe_cnt;
            s_cmds += g_exec.cmd_count; s_verts += g_exec.vert_count;
            s_t1 += g_gp_sh_t1; s_mt += g_gp_sh_mt; s_nt += g_gp_sh_nt; s_at += g_gp_sh_at;
            s_wait += swap_ms;
            s_fr++;
            uint64_t now = vk_now_us();
            if (!gp_last) gp_last = now;
            else if (now - gp_last >= 5000000ULL) {
                double inv = 1.0 / (double)s_fr;
                fprintf(stderr,
                        "vk_prof: frames=%u vbo=%.2fms tex=%.2fms rec=%.2fms(fbo=%u pipe=%u) sub=%.2fms wait=%.2fms cmds=%u verts=%u sh[t1=%u mt=%u nt=%u at=%u]\n",
                        s_fr,
                        (double)s_vbo * inv / 1000.0,
                        (double)s_tex * inv / 1000.0,
                        (double)s_draw * inv / 1000.0,
                        (uint32_t)(s_fbo / s_fr), (uint32_t)(s_pipe / s_fr),
                        (double)s_sub * inv / 1000.0,
                        s_wait * inv,
                        (uint32_t)(s_cmds / s_fr), (uint32_t)(s_verts / s_fr),
                        (uint32_t)(s_t1 / s_fr), (uint32_t)(s_mt / s_fr),
                        (uint32_t)(s_nt / s_fr), (uint32_t)(s_at / s_fr));
                if (g_rp_calls > 0) {
                    double rinv = 1.0 / (double)s_fr;
                    fprintf(stderr,
                            "raw_prof: calls=%.0f/f vhits=%.0f/f fb_v=%.0f/f(vt=%x,n=%u) unp=%.2fms idx=%.2fms ubo=%.2fms hash=%.2fms cmd=%.2fms\n",
                            (double)g_rp_calls * rinv, (double)g_rp_vhits * rinv, (double)g_rp_fbv * rinv,
                            g_rp_fb_vtype, g_rp_fb_nrm,
                            (double)g_rp_unp_us * rinv / 1000.0, (double)g_rp_idx_us * rinv / 1000.0,
                            (double)g_rp_ubo_us * rinv / 1000.0, (double)g_rp_hash_us * rinv / 1000.0,
                            (double)g_rp_cmd_us * rinv / 1000.0);
                    g_rp_frames = g_rp_calls = g_rp_vhits = g_rp_fbv = 0;
                    g_rp_unp_us = g_rp_idx_us = g_rp_ubo_us = g_rp_hash_us = g_rp_cmd_us = 0;
                }
                fflush(stderr);
                gp_last = now;
                s_vbo = s_draw = s_sub = s_tex = 0;
                s_fbo = s_pipe = s_cmds = s_verts = 0;
                s_t1 = s_mt = s_nt = s_at = 0;
                s_wait = 0.0; s_fr = 0;
            }
        }

        {
            static uint64_t prev_h_us = 0;
            uint64_t now_h = vk_now_us();
            double host_ft_ms = prev_h_us ? ((double)(now_h - prev_h_us) / 1000.0) : 16.667;
            prev_h_us = now_h;
            mc3_telemetry_on_gpu_frame(host_ft_ms, dirty ? gpu_exec_ms : 0.0, tex_up_ms, swap_ms,
                                       frame_hits, frame_misses, g_tex_slots_used, VK_TEX_CACHE_SLOTS);
        }
    }
    fprintf(stderr, "vk: present loop exiting\n");
    fflush(stderr);
}

psp_render_backend psp_render_vulkan = {
    .name        = "vulkan",
    .init        = vk_init,
    .shutdown    = vk_shutdown,
    .set_target  = vk_set_target,
    .draw        = vk_draw,
    .finish      = vk_finish,
    .present     = vk_present,
#ifdef PSP_RENDER_HAS_DRAW_RAW
    .draw_raw    = vk_draw_raw,
#else
    .draw_raw    = NULL,
#endif
    .alloc_verts = vk_alloc_verts,
};
