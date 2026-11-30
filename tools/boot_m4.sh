#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/joe/Research/QEMUdroid"
QEMU="${ROOT}/qemu/build/qemu-system-aarch64"
EMMC="${ROOT}/emmc/a05m_emmc.raw"
EXTRACTED="${ROOT}/unpacked/extracted"
ATF="${EXTRACTED}/tee-verified_0_atf.bin"
TEE="${EXTRACTED}/tee-verified_3_tee.bin"
TZAR="${ROOT}/unpacked/tzar.img"
SMP="${SMP:-8}"
DISPLAY_MODE="${DISPLAY_MODE:-cocoa}"
EXTRA_ARGS=("$@")

if [[ ! -f "${EMMC}" ]]; then
    echo "eMMC image not found at ${EMMC}. Run: python3 ${ROOT}/tools/build_emmc.py" >&2
    exit 1
fi

mkdir -p "${ROOT}/logs"

exec "${QEMU}" \
    -M "mt6768-a05m,atf=${ATF},tee=${TEE},tzar=${TZAR}" \
    -smp "${SMP}" \
    -m 4G \
    -kernel "${EXTRACTED}/Image" \
    -initrd "${EXTRACTED}/ramdisk.raw" \
    -dtb "${EXTRACTED}/boot_dtb_0.dtb" \
    -drive "if=none,id=emmc,format=raw,file=${EMMC}" \
    -append "earlycon=uart8250,mmio32,0x11002000 keep_bootcon console=ttyS0,921600n1 root=/dev/ram vmalloc=400M loglevel=7 ignore_loglevel loop.max_part=7 printk.devkmsg=on cpuidle.off=1 androidboot.hardware=mt6768 androidboot.boot_devices=bootdevice androidboot.verifiedbootstate=orange androidboot.vbmeta.device_state=unlocked androidboot.vbmeta.avb_version=1.0 androidboot.vbmeta.hash_alg=sha256" \
    -display "${DISPLAY_MODE}" \
    -serial mon:stdio \
    "${EXTRA_ARGS[@]}"
