# Midnight Club: L.A. Remix (USA) — Native AArch64 Static Recompilation (R36S)

Statically recompiled native **aarch64** port of *Midnight Club: L.A. Remix (USA)* (PSP) targeting the **R36S** (Rockchip RK3326, 4× Cortex-A35, Mali-G31 MP2, 1 GB RAM, **ArchR Linux** / Vulkan 1.3) using [psprecomp](https://github.com/sp00nznet/psprecomp), packaged for **PortMaster**.

> Interactive engineering & performance report: [`docs/mc3_r36s_relatorio_evolucao.html`](docs/mc3_r36s_relatorio_evolucao.html)

---

## Current Status & Verified Performance (R36S / ArchR / Vulkan 1.3)

Measured across full real-hardware gameplay sessions on R36S (`RK3326` @ `816–1200 MHz` `schedutil`, `Mali-G31` @ `480 MHz`, `Vulkan 1.3.303`, `PipeWire 48 kHz / 1024 samples`, VSync OFF / `MAILBOX` + 30.00 FPS software frame limiter):

| Workload / Metric | Verified Result | Notes |
|---|---|---|
| **FMV Cinematics (H.264)** | **29.3–30.0 FPS** (`0` underruns) | `FF_THREAD_SLICE` (2 threads, zero latency) + 16.67 ms vblank pace |
| **Garage / Menus** | **30.0 FPS locked** (`76.0°C`) | Adaptive GE sync (`ortho >= 6`) + RAM texture decode handshake |
| **LA City / Races (Dry)** | **27–30.0 FPS** (`ft_avg = 33.3 ms`) | `ge = 10–15 ms`, `gpu = 5–7.8 ms`, `252–444 draws/frame` |
| **GPU Execution Avg** | **7.07 ms** | Down from ~35 ms initial GLES/VK (`-80%`) |
| **Texture Cache Hit Rate** | **99.96%** | 2048-slot LRU + hardware `crc32w` hashing + Aniso 1× L1 unlock |
| **Audio Underruns (Normal)** | **0.04 / sec** (`9` in 3m15s) | Async ATRAC3 worker + NEON `sceSasCore` 32-voice mixer + DRC |
| **Heavy Rain Races (P0 WIP)** | **17.3–21.6 FPS** (`599 draws`) | Main remaining target: batching the +347 extra rain draws |

---

## Key Architecture & Optimizations

### Graphics & Vulkan 1.3 (`src/mc3/render_vk.c`, `tools/gen_vk_shaders.py`)
- **Native Vulkan 1.3 backend (`-r vulkan`)**: Dynamic rendering, persistent `vk_pipeline_cache.bin`, zero-copy `C000` FBO swap, Early-Z opaque alpha unlock, clean 30 fps `240×136` reflections (no road slabs), and raindrop self-read coalescing.
- **GPU T&L + Compact 20-byte Vertices (`vk_raw_vert16`)**: Direct `int16`/`uint16` hardware vertex input with 10 specialized **AArch64 inline Assembly** unpackers (`0` fallback vertices, including `vt=0x19e` and `vt=0x19f`).
- **SSBO Cross-Matrix + 14-Slot Multi-Texture Batching (`raw16_mt`)**: Packs `xform_idx` (`R16_UINT`) and `tex_slot` (`R8_UINT`) into free vertex padding bytes (`0` extra vertex bytes), cutting draw calls by **-57% to -74%** (`990–1,558 → 252–444`), plus small `s_rvcache` hit cloning (`<= 256` verts).
- **Mali-G31 L1 Texture Cache Unlock**: `1×` anisotropy default and `0.0` mip LOD bias (`-5.6 ms` GPU submit in heavy scenes).
- **Native 4:3 Aspect Ratio**: True 4:3 3D projection (`psp_ge_set_aspect`) paired with uniform centered 2D UI scaling and pixel-accurate minimap stencil scissor (`ceilf`/`floorf`).
- **Race-Free Menu / UI Rendering**: `vk_present()` waits for new-texture RAM decode (`g_tex_done_cond`) before returning while Mali-G31 executes asynchronously; 2D UI draws run inline; `tex_map_mode=2/1` normal-less leaks fixed in `ge.c`.

### CPU, Runtime & Recompiler (`src/psprecomp` — branch `mc3-on-v060`)
- **AArch64 NEON VFPU**: Vectorized `psp_vmmul`, `vtfm_core`, `matrix_read`/`matrix_write` (`vtrn` + `vfmaq_laneq_f32`).
- **Fast Dispatch & Culling**: 16,384-entry `DCACHE`, `_Thread_local` yield tick, inlined fast-path `psp_call_guest_addr`, and AABB frustum culling (`>= 12` verts).
- **Adaptive GE Worker Sync**: Full parallel GE pipelining (`MC3_PIPE_GE=1`) during 3D races, automatically switching to exact `psp_ge_wait_idle()` in menus (`ortho >= 6`) to prevent single-buffered UI overwrites.
- **Native R36S PGO**: Profile-Guided Optimization `.gcda` collected directly on Cortex-A35 hardware (`build-r36s-pgo-data/`).

### Audio, FMV & Thermal Pacing
- **Async ATRAC3 Worker Thread**: Pre-decodes 2 packets ahead on a free core with NEON `FLTP → S16` conversion and reusable packet buffers.
- **NEON `sceSasCore` 32-Voice Mixer**: Direct `psp_mem_ptr` ADPCM block decode and vectorized NEON stereo mixing/clamping.
- **PipeWire Alignment + Audio DRC**: Exact `48000 Hz / 1024 samples` matching `PIPEWIRE_LATENCY=1024/48000`, with smooth Dynamic Rate Control (`0.78×–1.04×`).
- **Thermal & Frame Pacing**: Global 30.00 FPS software limiter (`33,333 µs` for 3D, `16,667 µs` per vblank for FMV/2D, VSync OFF / `MAILBOX`) and `schedutil` `816–1200 MHz` CPU / `480 MHz` GPU cap in `ports/mclar/mclar.sh` (restored on exit).

---

## Project Layout

```text
.
├── CMakeLists.txt                       # Top-level build: psprecomp + mc3 host
├── docs/
│   └── mc3_r36s_relatorio_evolucao.html # Interactive HTML evolution & benchmark report
├── src/
│   ├── psprecomp/                       # PSP recompiler/HLE submodule (branch mc3-on-v060)
│   └── mc3/
│       ├── main.c                       # ELF loader, boot thread, CLI & frame loop
│       ├── render_vk.c                  # Native Vulkan 1.3 backend (default on ArchR)
│       ├── render_gles.c                # GLES 3.2 backend + SDL2/PipeWire audio & DRC
│       ├── vk_shaders.h                 # Precompiled SPIR-V shaders (from gen_vk_shaders.py)
│       ├── mc3_telemetry.c/.h           # Live HUD & optional file telemetry
│       └── mc3_dev_menu.h               # Render configuration defaults
├── tools/
│   ├── gen_vk_shaders.py                # GLSL -> SPIR-V shader generator for Vulkan 1.3
│   └── ...                              # RE / helper scripts
└── ports/
    └── mclar/                           # PortMaster package (launcher + scripts + metadata)
        ├── mclar.sh                     # R36S/ArchR launch script (Vulkan + thermal/audio setup)
        └── ...
```

> **Note:** Game files (ISO, decrypted `EBOOT.ELF`, PRX, disc assets) and generated C sources (`scratch/`) are **never** committed to this repository.

---

## Controls, HUD & Environment Variables

- **`SELECT + R1`** (or **`F3`** on keyboard): Toggle the live performance telemetry HUD (OFF by default in release builds).
- **Analog Stick**: Smooth linear deadzone rescaling with automatic `r36s_Gamepad` joystick axis fallback.
- **Optional environment variables**:
  - `MC3_RENDER=vulkan|gles32|software|null` — Force renderer backend (defaults to `vulkan` when `libvulkan.so.1` is present).
  - `MC3_HUD=1` — Start with the performance HUD visible.
  - `MC3_TELEMETRY=1` (or `MC3_LOG=<path>`) — Enable writing per-second telemetry to `mc3_telemetry.log` (OFF by default to avoid SD card I/O).
  - `MC3_ASPECT=4:3` / `MC3_LETTERBOX=1` — Aspect ratio override (auto-detects native 4:3 on 640×480 screens).

---

## Building

### Cross-build for R36S (AArch64 + PGO)

```sh
ln -sfn "$PWD/build-r36s-pgo-data" /tmp/mc3_pgo_data
ninja -C build-r36s-test mc3
aarch64-linux-gnu-strip -s -o /tmp/mc3_stripped build-r36s-test/src/mc3/mc3
```

### Host build (x86_64 testing)

```sh
cmake -S . -B build -G Ninja -DPSPRECOMP_REAL_THREADS=ON
cmake --build build -j8 --target mc3
./build/src/mc3/mc3 -e <path/to/EBOOT.ELF> -d <path/to/data> -r vulkan
```

---

## PortMaster Installation (R36S / ArchR)

1. Place the launch wrapper `/roms/ports/Midnight Club - L.a. Remix.sh` and port folder `/roms/ports/mclar/` (containing `mclar.sh` and the stripped `mc3` binary).
2. Supply your own decrypted `EBOOT.ELF` and disc files under `/roms/ports/mclar/data/disc/PSP_GAME/`.
3. Launch **Midnight Club - L.a. Remix** from the Ports menu.

---

## Roadmap

- **P0 — Heavy Rain Optimization (`17.3 → 25–30 FPS`)**: Capture live `SIGUSR1` frame dump in rain races to batch the +347 extra rain draws, and run `perf` with symbols in dense races to optimize top recompiled CPU hotspots.
- **P1 — Final PGO & Packaging**: Re-run PGO training including heavy rain + menus + city, and finalize the clean PortMaster distribution archive.
- **P2 — Secondary 4:3 UI Sweep**: Verify remaining secondary screens (full map, customization shop, post-race summary) for 4:3 polish.
