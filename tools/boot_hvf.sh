#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QEMU="${ROOT}/qemu/build/qemu-system-aarch64"
QEMU_IMG="${QEMU_IMG:-$(command -v qemu-img || echo "${ROOT}/qemu/build/qemu-img")}"
EXTRACTED="${ROOT}/unpacked/extracted"
ATF="${EXTRACTED}/tee-verified_0_atf.bin"
TEE="${EXTRACTED}/tee-verified_3_tee.bin"
TZAR="${ROOT}/unpacked/tzar.img"

EMMC="${EMMC:-${ROOT}/emmc/a05m_hvf.qcow2}"
SDCARD="${SDCARD:-${ROOT}/emmc/sdcard.img}"
DRIVE_FMT="${DRIVE_FMT:-qcow2}"
SMP="${SMP:-8}"
DISPLAY_MODE="${DISPLAY_MODE:-cocoa,show-cursor=on}"
QMP_SOCK="${QMP_SOCK:-/tmp/qemudroid.qmp}"
TEE_SOCK="${TEE_SOCK:-/tmp/qemudroid_tee.sock}"
SHM_RAM="${SHM_RAM:-/tmp/qemudroid_hvf_ram.bin}"
SIDECAR_LOG="${SIDECAR_LOG:-${ROOT}/logs/hvf_sidecar_serial.log}"
EXTRA_ARGS=("$@")

if [[ ! -f "${EMMC}" ]]; then
    BASE_EMMC="${BASE_EMMC:-${ROOT}/emmc/a05m_provisioned.raw}"
    if [[ ! -f "${BASE_EMMC}" ]]; then
        BASE_EMMC="${ROOT}/emmc/a05m_emmc.raw"
    fi
    if [[ ! -f "${BASE_EMMC}" ]]; then
        echo "eMMC base image not found. Run: python3 ${ROOT}/tools/build_emmc.py" >&2
        exit 1
    fi
    echo "Creating HVF overlay ${EMMC} backed by $(basename "${BASE_EMMC}")..."
    "${QEMU_IMG}" create -f qcow2 -b "${BASE_EMMC}" -F raw "${EMMC}"
fi

mkdir -p "${ROOT}/logs"
rm -f "${TEE_SOCK}" "${SHM_RAM}"

SIDECAR_PID=""
cleanup() {
    if [[ -n "${SIDECAR_PID}" ]]; then
        kill "${SIDECAR_PID}" 2>/dev/null || true
        wait "${SIDECAR_PID}" 2>/dev/null || true
    fi
    rm -f "${TEE_SOCK}" "${SHM_RAM}"
}
trap cleanup EXIT INT TERM

echo "[boot_hvf] Starting TCG-TEE Sidecar (ATF 1.6_s + Samsung TEEGRIS 4.2.0.0)..."
"${QEMU}" \
    -name "QEMUdroid-TEE-Sidecar" \
    -accel tcg,thread=multi \
    -M "mt6768-a05m,atf=${ATF},tee=${TEE},tzar=${TZAR},tee-sidecar=${TEE_SOCK},memory-backend=ram" \
    -object "memory-backend-file,id=ram,mem-path=${SHM_RAM},size=4G,share=on" \
    -smp "${SMP}" \
    -m 4G \
    -display none \
    -monitor none \
    -serial "file:${SIDECAR_LOG}" \
    2>&1 &
SIDECAR_PID=$!

for _ in $(seq 1 100); do
    if [[ -S "${TEE_SOCK}" ]]; then
        break
    fi
    if ! kill -0 "${SIDECAR_PID}" 2>/dev/null; then
        echo "[boot_hvf] ERROR: TEE sidecar exited prematurely!" >&2
        tail -n 30 "${SIDECAR_LOG}" >&2 || true
        exit 1
    fi
    sleep 0.1
done

if [[ ! -S "${TEE_SOCK}" ]]; then
    echo "[boot_hvf] ERROR: Timed out waiting for TEE sidecar socket ${TEE_SOCK}" >&2
    exit 1
fi

SD_ARGS=()
if [[ -f "${SDCARD}" ]]; then
    SD_ARGS=(-drive "if=none,id=sdcard,format=raw,file=${SDCARD}")
fi

USB_NET="${USB_NET:-1}"
LOGLEVEL="${LOGLEVEL:-4}"
NET_ARGS=()
if [[ "${USB_NET}" == "1" ]]; then
    NET_ARGS=(-netdev "user,id=net0" -device "usb-net,netdev=net0,port=1")
fi

echo "[boot_hvf] TEE Sidecar READY! Launching 8-core native Apple Silicon HVF..."
"${QEMU}" \
    -name "QEMUdroid (HVF)" \
    -accel hvf \
    -M "mt6768-a05m,tee-client=${TEE_SOCK},memory-backend=ram" \
    -object "memory-backend-file,id=ram,mem-path=${SHM_RAM},size=4G,share=on" \
    -smp "${SMP}" \
    -m 4G \
    -kernel "${EXTRACTED}/Image" \
    -initrd "${EXTRACTED}/ramdisk.raw" \
    -dtb "${EXTRACTED}/boot_dtb_0.dtb" \
    -drive "if=none,id=emmc,format=${DRIVE_FMT},file=${EMMC}" \
    "${SD_ARGS[@]}" \
    "${NET_ARGS[@]}" \
    -append "console=ttyS0,921600n1 earlycon=uart8250,mmio32,0x11002000 root=/dev/ram vmalloc=400M loglevel=${LOGLEVEL} loop.max_part=7 cpuidle.off=1 androidboot.hardware=mt6768 androidboot.boot_devices=bootdevice androidboot.verifiedbootstate=orange androidboot.vbmeta.device_state=unlocked androidboot.vbmeta.avb_version=1.0 androidboot.vbmeta.hash_alg=sha256 androidboot.un=W1541303000001234567 tp_lcm=n28_ft8057s_dsi_vdo_hdp_dsbj_mantix" \
    -display "${DISPLAY_MODE}" \
    -qmp "unix:${QMP_SOCK},server=on,wait=off" \
    "${EXTRA_ARGS[@]}"
