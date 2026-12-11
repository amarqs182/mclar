#!/bin/sh
# Midnight Club - L.a. Remix (USA) — PortMaster launch script
#
# This script launches the statically-recompiled PSP port on PortMaster.
# The user must supply their own decrypted EBOOT.ELF (see README.md).
#
# The decrypted EBOOT.ELF is expected at one of the following locations
# (first match wins):
#   $PORT_ROOT/../userdata/EBOOT.ELF
#   $PORT_ROOT/../bios/EBOOT.ELF
#   $MC3_EBOOT (environment variable)
#   ~/mc3/EBOOT.ELF
#
# The game is launched with:
#   mc3 -e <path-to-EBOOT.ELF> [-r software|gles32|null]

set -eu

# Resolve the port root directory (works whether this script sits in
# /roms/ports/ or inside /roms/ports/mclar/).
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ -x "$SCRIPT_DIR/mc3" ]; then
    PORT_ROOT="$SCRIPT_DIR"
elif [ -x "$SCRIPT_DIR/mclar/mc3" ]; then
    PORT_ROOT="$SCRIPT_DIR/mclar"
else
    PORT_ROOT="$SCRIPT_DIR"
fi

# The recompiled binary lives next to this script.
BINARY="$PORT_ROOT/mc3"

# Optional: override the EBOOT location via environment.
MC3_EBOOT="${MC3_EBOOT:-}"

find_eboot() {
    # 1. Environment variable
    if [ -n "$MC3_EBOOT" ] && [ -f "$MC3_EBOOT" ]; then
        echo "$MC3_EBOOT"
        return 0
    fi
    # 2. Common PortMaster locations (relative to port root)
    for cand in \
        "$PORT_ROOT/data/disc/PSP_GAME/SYSDIR/EBOOT.ELF" \
        "$PORT_ROOT/data/PSP_GAME/SYSDIR/EBOOT.ELF" \
        "$PORT_ROOT/../userdata/EBOOT.ELF" \
        "$PORT_ROOT/../bios/EBOOT.ELF" \
        "$PORT_ROOT/EBOOT.ELF" \
        "$HOME/mc3/EBOOT.ELF"; do
        if [ -f "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

EBOOT_PATH="$(find_eboot || true)"

if [ -z "$EBOOT_PATH" ]; then
    echo "Error: decrypted EBOOT.ELF not found." >&2
    echo "Place your decrypted EBOOT.ELF at one of:" >&2
    echo "  \$MC3_EBOOT (environment variable)" >&2
    echo "  \$PORT_ROOT/../userdata/EBOOT.ELF" >&2
    echo "  \$PORT_ROOT/../bios/EBOOT.ELF" >&2
    echo "  ~/mc3/EBOOT.ELF" >&2
    echo "See README.md for decryption instructions." >&2
    exit 1
fi

if [ ! -x "$BINARY" ]; then
    echo "Error: recompiled binary not found at $BINARY" >&2
    echo "Build the port first (see README.md)." >&2
    exit 1
fi

# Library path: PortMaster shared runtime (if declared) + port-local libs.
export LD_LIBRARY_PATH="$PORT_ROOT/../libs:$PORT_ROOT/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Default to Vulkan 1.3 when libvulkan is available (ArchR / Mali-G31 VK 1.3),
# falling back to GLES 3.2 otherwise; override with MC3_RENDER.
if [ -z "${MC3_RENDER:-}" ]; then
    if [ -e /usr/lib/libvulkan.so.1 ] || [ -e /usr/lib/aarch64-linux-gnu/libvulkan.so.1 ]; then
        MC3_RENDER="vulkan"
    else
        MC3_RENDER="gles32"
    fi
fi

# PSP disc paths (disc0:/..., umd0:) are resolved under <data root>/.
MC3_DATA="${MC3_DATA:-$PORT_ROOT/data}"

# Cap CPU at 1.200 GHz with schedutil (lower voltage step than 1.296 GHz so RK3326
# stays below the 83-85C thermal throttle cliff instead of oscillating down to 816 MHz;
# min 816 MHz keeps FMVs/menus smooth without pre-heating) and cap GPU at 480 MHz.
if [ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    echo 816000 > /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null || true
    echo 1200000 > /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || true
    echo schedutil > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || \
        echo ondemand > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
    echo simple_ondemand > /sys/class/devfreq/ff400000.gpu/governor 2>/dev/null || true
    echo 480000000 > /sys/class/devfreq/ff400000.gpu/max_freq 2>/dev/null || true
    echo performance > /sys/class/devfreq/dmc/governor 2>/dev/null || true
elif command -v perfmax >/dev/null 2>&1; then
    sudo perfmax performance >/dev/null 2>&1 || true
fi

# Ensure Wayland SDL video driver is used when running under Sway (ArchR).
if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -z "${SDL_VIDEODRIVER:-}" ]; then
    export SDL_VIDEODRIVER=wayland
fi

# runemu.sh launches ports at nice -19, which starves PipeWire (nice -11) and
# causes audio crackling; BusyBox renice takes priority directly (no -n flag).
renice 0 $$ >/dev/null 2>&1 || true
export SDL_AUDIODRIVER="${SDL_AUDIODRIVER:-pipewire}"
export PIPEWIRE_LATENCY="${PIPEWIRE_LATENCY:-1024/48000}"

# Run from PORT_ROOT so vk_pipeline_cache.bin is always loaded/saved persistently.
cd "$PORT_ROOT"

RC=0
"$BINARY" -e "$EBOOT_PATH" -d "$MC3_DATA" -r "$MC3_RENDER" || RC=$?

if [ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    echo 408000 > /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null || true
    echo 1416000 > /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || true
    echo ondemand > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
    echo 650000000 > /sys/class/devfreq/ff400000.gpu/max_freq 2>/dev/null || true
    echo simple_ondemand > /sys/class/devfreq/ff400000.gpu/governor 2>/dev/null || true
    echo simple_ondemand > /sys/class/devfreq/dmc/governor 2>/dev/null || true
elif command -v perfmax >/dev/null 2>&1; then
    sudo perfmax ondemand >/dev/null 2>&1 || true
fi
exit $RC
