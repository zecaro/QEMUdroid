#!/usr/bin/env python3
import gzip
import subprocess
from pathlib import Path

EXT = Path("/Users/joe/Research/QEMUdroid/unpacked/extracted")


def analyze_dts(path: Path):
    dts = path.read_text()
    lines = dts.splitlines()
    print(f"=== {path.name} ({len(lines)} lines) ===")
    stack = []
    nodes = {}

    for line in lines:
        s = line.strip()
        if s.endswith("{"):
            name = s[:-1].strip()
            stack.append(name)
            p = "/" + "/".join(stack[1:])
            nodes[p] = {"compat": "", "reg": "", "status": "", "extra": []}
        elif s == "};":
            if stack:
                stack.pop()
        elif stack:
            p = "/" + "/".join(stack[1:])
            if p not in nodes:
                continue
            if s.startswith("compatible ="):
                nodes[p]["compat"] = s[len("compatible ="):].strip().rstrip(";")
            elif s.startswith("reg ="):
                nodes[p]["reg"] = s[len("reg ="):].strip().rstrip(";")[:120]
            elif s.startswith("status ="):
                nodes[p]["status"] = s[len("status ="):].strip().rstrip(";")
            elif any(s.startswith(k) for k in ("bootargs =", "model =", "stdout-path =", "interrupts =", "method =")):
                nodes[p]["extra"].append(s[:120])

    # Key architectural sections
    keywords = [
        "chosen", "memory", "cpus", "interrupt-controller", "timer", "psci",
        "uart", "apuart", "serial", "msdc", "mmc", "ufs",
        "mali", "gpu", "mfg", "disp", "dsi", "ovl", "rdma", "fb",
        "tzdev", "tee", "teegris", "gz", "mtee", "trustzone",
        "watchdog", "rgu", "toprgu", "spm", "sspm", "scp",
        "systimer", "gpt", "apxgpt", "clk", "topckgen", "infracfg", "pericfg",
        "pmic", "pwrap", "rtc", "i2c", "spi", "usb", "musb", "ssusb",
        "touch", "input", "keypad", "kpd", "gpio", "pinctrl",
        "reserved-memory", "firmware", "android"
    ]

    print("\n--- KEY NODES ---")
    for p, info in nodes.items():
        depth = p.count("/")
        if depth <= 2 or any(k in p.lower() or k in info["compat"].lower() for k in keywords):
            if info["status"] == '"disabled"':
                continue
            if info["compat"] or info["reg"] or info["extra"]:
                c = info["compat"][:55]
                r = info["reg"][:55]
                print(f"{p:48s} | {c:55s} | {r}")
                for e in info["extra"][:3]:
                    if any(x in p.lower() for x in ("chosen", "psci", "uart", "interrupt-controller", "timer", "mali", "msdc", "tzdev", "android")):
                        print(f"    -> {e}")


def inspect_ramdisk():
    print("\n=== RAMDISK CONTENTS ===")
    raw = (EXT / "ramdisk.raw").read_bytes()
    cpio = gzip.decompress(raw)
    (EXT / "ramdisk.cpio").write_bytes(cpio)
    res = subprocess.run(["cpio", "-t"], input=cpio, capture_output=True)
    files = res.stdout.decode(errors="replace").splitlines()
    print(f"Total entries: {len(files)}")
    for f in files[:80]:
        print(" ", f)
    if len(files) > 80:
        print(f"  ... ({len(files) - 80} more)")


def inspect_tzar_and_gz():
    print("\n=== TZAR PAYLOAD ===")
    tzar = Path("/Users/joe/Research/QEMUdroid/unpacked/tzar.img").read_bytes()
    payload = tzar[512:]
    print("TZAR payload[:64]:", payload[:64])
    res = subprocess.run(["file", "-"], input=payload[:4096], capture_output=True)
    print("file(tzar[512:]):", res.stdout.decode().strip())
    if payload[:2] == b"\x1f\x8b" or b"ustar" in payload[:512]:
        print("TZAR looks like tar/gzip!")

    print("\n=== GZ PAYLOAD ===")
    gz = (EXT / "gz-verified_0_gz.bin").read_bytes()
    print("GZ[:64] hex:", gz[:64].hex())
    print("GZ[:64] ascii:", gz[:64])
    res = subprocess.run(["file", "-"], input=gz[:4096], capture_output=True)
    print("file(gz):", res.stdout.decode().strip())

    print("\n=== ATF & TEE HEADERS ===")
    for name in ("tee-verified_0_atf.bin", "tee-verified_3_tee.bin", "lk-verified_0_lk.bin"):
        b = (EXT / name).read_bytes()
        res = subprocess.run(["file", "-"], input=b[:4096], capture_output=True)
        print(f"{name:28s}: size=0x{len(b):x} magic={b[:16].hex()} | {res.stdout.decode().strip()}")


if __name__ == "__main__":
    analyze_dts(EXT / "boot_dtb_0.dts")
    inspect_ramdisk()
    inspect_tzar_and_gz()
