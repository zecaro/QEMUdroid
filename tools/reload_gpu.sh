#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARM="${ROOT}/qemu/hw/arm"
TS="$(date +%s)_$$"
OUT="/tmp/libqemudroid_mali_${TS}.dylib"
TMP_PATH="/tmp/qemudroid_mali.path.tmp"
DEST_PATH="/tmp/qemudroid_mali.path"

clang -O3 -shared -fPIC -DMALI_EMU_DYLIB -Wall -Wno-unused-function \
    -I"${ARM}" \
    "${ARM}/mt6768_mali_exec.c" \
    "${ARM}/mt6768_mali_bifrost.c" \
    "${ARM}/mt6768_mali_mem.c" \
    "${ARM}/mt6768_mali_raster.c" \
    -fobjc-arc "${ARM}/mt6768_mali_metal.m" \
    -framework Metal -framework Foundation \
    -lm -lpthread \
    -o "${OUT}"

echo "${OUT}" > "${TMP_PATH}"
mv "${TMP_PATH}" "${DEST_PATH}"
# Keep only the 3 newest dylibs in /tmp
ls -t /tmp/libqemudroid_mali_*.dylib 2>/dev/null | tail -n +4 | xargs rm -f 2>/dev/null || true
echo "[reload_gpu] Built & armed ${OUT}"
