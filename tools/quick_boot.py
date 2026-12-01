#!/usr/bin/env python3
"""Fast build + boot + live-detect helper for QEMUdroid round trips."""
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QEMU = f"{ROOT}/qemu/build/qemu-system-aarch64"
SERIAL_LOG = f"{ROOT}/logs/quick_serial.log"
QEMU_LOG = f"{ROOT}/logs/quick_qemu.log"

SMP = os.environ.get("SMP", "8")
MAX_WAIT = float(os.environ.get("MAX_WAIT", "15"))
STOP_ON_INIT = os.environ.get("STOP_ON_INIT", "1") == "1"


def main():
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    # 1. Incremental ninja rebuild
    t0 = time.time()
    r = subprocess.run(
        ["ninja", "-C", f"{ROOT}/qemu/build", "qemu-system-aarch64"],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        print("BUILD FAILED:\n", r.stdout, r.stderr)
        sys.exit(1)
    print(f"[build] ok in {time.time() - t0:.2f}s")

    for p in (SERIAL_LOG, QEMU_LOG):
        if os.path.exists(p):
            os.unlink(p)

    # 2. Boot QEMU with stdio monitor so we can inspect PC on stall and quit cleanly
    emmc_img = f"{ROOT}/emmc/a05m_emmc.raw"
    machine = "mt6768-a05m"
    if os.environ.get("TEE", "0") == "1":
        atf_bin = f"{ROOT}/unpacked/extracted/tee-verified_0_atf.bin"
        tee_bin = f"{ROOT}/unpacked/extracted/tee-verified_3_tee.bin"
        tzar_bin = f"{ROOT}/unpacked/tzar.img"
        machine = f"mt6768-a05m,atf={atf_bin},tee={tee_bin},tzar={tzar_bin}"
    cmd = [
        QEMU, "-M", machine, "-smp", SMP, "-m", "4G",
        "-kernel", f"{ROOT}/unpacked/extracted/Image",
        "-initrd", f"{ROOT}/unpacked/extracted/ramdisk.raw",
        "-dtb", f"{ROOT}/unpacked/extracted/boot_dtb_0.dtb",
        "-append", (
            "earlycon=uart8250,mmio32,0x11002000 keep_bootcon "
            "console=ttyS0,921600n1 root=/dev/ram vmalloc=400M "
            "loglevel=7 ignore_loglevel loop.max_part=7 printk.devkmsg=on cpuidle.off=1 "
            "androidboot.hardware=mt6768 androidboot.boot_devices=bootdevice "
            "androidboot.verifiedbootstate=orange androidboot.vbmeta.device_state=unlocked "
            "androidboot.vbmeta.avb_version=1.0 androidboot.vbmeta.hash_alg=sha256"
        ),
        "-display", "none",
        "-serial", f"file:{SERIAL_LOG}",
        "-monitor", "stdio",
        "-d", "unimp,guest_errors",
        "-D", QEMU_LOG,
    ]
    if os.path.exists(emmc_img) and os.environ.get("NO_EMMC", "0") != "1":
        snap = ",snapshot=on" if os.environ.get("PERSIST_EMMC", "0") != "1" else ""
        cmd += ["-drive", f"if=none,id=emmc,format=raw,file={emmc_img}{snap}"]
    stderr_f = open(f"{ROOT}/logs/quick_stderr.log", "wb")
    t_boot = time.time()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_f
    )

    reason = "timeout"
    last_pid1_time = t_boot
    last_pid1_line = ""
    seen_size = 0
    saw_init = False
    init_time = 0.0

    try:
        while time.time() - t_boot < MAX_WAIT:
            time.sleep(0.2)
            if not os.path.exists(SERIAL_LOG):
                continue
            sz = os.path.getsize(SERIAL_LOG)
            if sz > seen_size:
                with open(SERIAL_LOG, "rb") as f:
                    f.seek(seen_size)
                    chunk = f.read(sz - seen_size).decode(errors="ignore")
                seen_size = sz
                for line in chunk.splitlines():
                    if "[1:" in line or "init:" in line or "Freeing unused" in line:
                        last_pid1_time = time.time()
                        last_pid1_line = line
                    if "Kernel panic" in line or "Internal error:" in line:
                        time.sleep(0.5)
                        reason = "panic"
                        break
                    if ("init first stage started" in line or "[1:init]" in line) and not saw_init:
                        saw_init = True
                        init_time = time.time()
                if reason == "panic":
                    break
            if saw_init and STOP_ON_INIT and (time.time() - init_time > 2.5):
                reason = "reached_init"
                break
            if not saw_init and (time.time() - last_pid1_time > 3.5) and seen_size > 1000:
                reason = "stall"
                break

        # Grab monitor registers if stalled or timed out
        mon_cmds = ""
        if reason in ("stall", "timeout"):
            for c in range(int(SMP)):
                mon_cmds += f"cpu {c}\ninfo registers\n"
        mon_cmds += "quit\n"
        out, _ = proc.communicate(mon_cmds.encode(), timeout=5)
    except Exception:
        proc.kill()
        out = b""

    elapsed = time.time() - t_boot
    print(f"[boot] finished ({reason}) in {elapsed:.2f}s | last PID1: {last_pid1_line}")

    if os.path.exists(SERIAL_LOG):
        lines = open(SERIAL_LOG, errors="ignore").read().splitlines()
        print(f"[serial] total lines: {len(lines)}")
        if reason == "panic":
            for l in lines[-45:]:
                print("  ", l)
        elif reason == "reached_init":
            print("=== INIT / POST-KERNEL OUTPUT ===")
            idx = 0
            for i, l in enumerate(lines):
                if "Freeing unused" in l or "Run /init" in l or "init first stage" in l:
                    idx = max(0, i - 3)
                    break
            for l in lines[idx:]:
                if not any(x in l for x in ("mdrt_thread", "teegris rpmb", "sensorHub", "SCP A not ready")):
                    print("  ", l)
        else:
            print("=== LAST NON-NOISE LINES ===")
            clean = [l for l in lines if not any(x in l for x in ("mdrt_thread", "teegris rpmb", "sensorHub", "SCP A not ready"))]
            for l in clean[-25:]:
                print("  ", l)
            if reason in ("stall", "timeout"):
                print("=== CPU PCs ===")
                for l in out.decode(errors="ignore").splitlines():
                    if "PC=" in l or "X30=" in l:
                        print("  ", l)


if __name__ == "__main__":
    main()
