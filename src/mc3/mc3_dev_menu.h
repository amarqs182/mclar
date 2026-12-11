#ifndef MC3_DEV_MENU_H
#define MC3_DEV_MENU_H

#include <stdint.h>

typedef struct {
    /* Graphics */
    volatile int gpu_tl;          /* 0=CPU NEON T&L, 1=Vulkan GPU T&L (default 1) */
    volatile int aniso_idx;       /* 0=1x, 1=2x (default), 2=4x */
    volatile int tex_en;          /* 0=untextured debug, 1=ON */
    volatile int lighting_en;     /* 0=disable GE lighting/indirect light, 1=ON */
    volatile int shadows_en;      /* 0=disable 3D stencil shadows, 1=ON */
    volatile int fog_en;          /* 0=disable fog, 1=ON */
    volatile int bloom_mode;      /* 0=OFF, 1=1-Nivel (default), 2=3-Niveis */
    volatile int refl_mode;       /* 0=OFF, 1=Half 15fps, 2=ON 30fps (default) */
    volatile int pp_en;           /* 0=OFF (skip 0x156000), 1=ON */
    volatile int atest_en;        /* 0=disable alpha test discard, 1=ON */
    volatile int blend_en;        /* 0=disable 3D blending, 1=ON */
    volatile int cull_en;         /* 0=disable HW backface culling, 1=ON */
    /* Audio */
    volatile int audio_mute;      /* 0=ON, 1=MUDO */
    /* Log & HUD */
    volatile int telemetry_log;   /* 0=OFF, 1=ON */
    /* Advanced / Dev */
    volatile int aabb_cull_en;    /* 0=OFF, 1=ON */
    volatile int draw_merge_en;   /* 0=OFF, 1=ON */
    volatile int skip_early_154;  /* 0=OFF (fbo=10), 1=ON (fbo=7) */
} mc3_dev_cfg;

extern mc3_dev_cfg g_mc3_cfg;

static inline void mc3_dev_cfg_defaults(mc3_dev_cfg *c) {
    c->gpu_tl         = 1;
    c->aniso_idx      = 0; /* 1x (doubles Mali-G31 tex throughput; 2x/4x selectable in FN menu) */
    c->tex_en         = 1;
    c->lighting_en    = 1;
    c->shadows_en     = 1;
    c->fog_en         = 1;
    c->bloom_mode     = 1; /* 1-Nivel */
    c->refl_mode      = 2; /* ON 30fps */
    c->pp_en          = 1;
    c->atest_en       = 1;
    c->blend_en       = 1;
    c->cull_en        = 1;
    c->audio_mute     = 0;
    c->telemetry_log  = 1;
    c->aabb_cull_en   = 1;
    c->draw_merge_en  = 1;
    c->skip_early_154 = 1;
}

#endif /* MC3_DEV_MENU_H */
