#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QEMU="${ROOT}/qemu/build/qemu-system-aarch64"
EMMC="${ROOT}/emmc/a05m_emmc.raw"
EXTRACTED="${ROOT}/unpacked/extracted"
ATF="${EXTRACTED}/tee-verified_0_atf.bin"
TEE="${EXTRACTED}/tee-verified_3_tee.bin"
TZAR="${ROOT}/unpacked/tzar.img"
SMP="${SMP:-8}"
DISPLAY_MODE="${DISPLAY_MODE:-cocoa,show-cursor=on}"
SNAP="${SNAP:-}"
QMP_SOCK="${QMP_SOCK:-/tmp/qemudroid.qmp}"
EXTRA_ARGS=("$@")

DRIVE_FMT="raw"
LOADVM_ARGS=()
if [[ -n "${SNAP}" ]]; then
    EMMC="${ROOT}/emmc/a05m_snap.qcow2"
    DRIVE_FMT="qcow2"
    LOADVM_ARGS=(-loadvm "${SNAP}")
fi

if [[ ! -f "${EMMC}" ]]; then
    echo "eMMC image not found at ${EMMC}. Run: python3 ${ROOT}/tools/build_emmc.py" >&2
    exit 1
fi

USB_NET="${USB_NET:-1}"
NET_ARGS=()
if [[ "${USB_NET}" == "1" && -z "${SNAP}" ]]; then
    NET_ARGS=(-netdev "user,id=net0" -device "usb-net,netdev=net0,port=1")
fi

mkdir -p "${ROOT}/logs"

exec "${QEMU}" \
    -name "QEMUdroid" \
    -accel tcg,thread=multi,tb-size=1024 \
    -M "mt6768-a05m,atf=${ATF},tee=${TEE},tzar=${TZAR}" \
    -smp "${SMP}" \
    -m 4G \
    -kernel "${EXTRACTED}/Image" \
    -initrd "${EXTRACTED}/ramdisk.raw" \
    -dtb "${EXTRACTED}/boot_dtb_0.dtb" \
    -drive "if=none,id=emmc,format=${DRIVE_FMT},file=${EMMC}" \
    "${NET_ARGS[@]}" \
    "${LOADVM_ARGS[@]}" \
    -append "console=ttyS0,921600n1 root=/dev/ram vmalloc=400M loglevel=3 loop.max_part=7 cpuidle.off=1 androidboot.hardware=mt6768 androidboot.boot_devices=bootdevice androidboot.verifiedbootstate=orange androidboot.vbmeta.device_state=unlocked androidboot.vbmeta.avb_version=1.0 androidboot.vbmeta.hash_alg=sha256 androidboot.un=W1541303000001234567 tp_lcm=n28_ft8057s_dsi_vdo_hdp_dsbj_mantix" \
    -display "${DISPLAY_MODE}" \
    -qmp "unix:${QMP_SOCK},server=on,wait=off" \
    -serial mon:stdio \
    "${EXTRA_ARGS[@]}"
