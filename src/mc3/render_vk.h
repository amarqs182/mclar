/* render_vk.h -- SDL2 + Vulkan 1.3 render backend for mc3.
 *
 * Implements the psp_render_backend interface using Vulkan 1.3 dynamic
 * rendering, extended dynamic state, precompiled SPIR-V shaders, and
 * dynamic function loading via SDL_Vulkan_GetVkGetInstanceProcAddr().
 */
#ifndef MC3_RENDER_VK_H
#define MC3_RENDER_VK_H

#include "psprecomp/render.h"

extern const psp_render_backend psp_render_vulkan;

/* Main-thread presentation + SDL2 event loop for the Vulkan backend. */
void vulkan_present_loop(void);

#endif /* MC3_RENDER_VK_H */
