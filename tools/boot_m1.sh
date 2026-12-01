#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"

SMP="${SMP:-8}"
EXTRA_ARGS=("$@")

exec "$ROOT/qemu/build/qemu-system-aarch64" \
  -M mt6768-a05m \
  -smp "$SMP" \
  -m 4G \
  -kernel "$ROOT/unpacked/extracted/Image" \
  -initrd "$ROOT/unpacked/extracted/ramdisk.raw" \
  -dtb "$ROOT/unpacked/extracted/boot_dtb_0.dtb" \
  -append "earlycon=uart8250,mmio32,0x11002000 keep_bootcon console=ttyS0,921600n1 root=/dev/ram vmalloc=400M loglevel=8 ignore_loglevel initcall_debug loop.max_part=7 printk.devkmsg=on androidboot.hardware=mt6768" \
  -nographic \
  -serial stdio \
  -monitor none \
  -d unimp,guest_errors \
  -D "$ROOT/logs/m1_qemu.log" \
  "${EXTRA_ARGS[@]}"
