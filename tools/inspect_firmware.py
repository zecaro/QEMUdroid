#!/usr/bin/env python3
import os
import struct
import gzip
import subprocess
from pathlib import Path

UNPACKED = Path("/Users/joe/Research/QEMUdroid/unpacked")
OUT = Path("/Users/joe/Research/QEMUdroid/unpacked/extracted")
OUT.mkdir(parents=True, exist_ok=True)


def parse_boot_img(path: Path):
    print(f"\n=== {path.name} ===")
    data = path.read_bytes()
    magic = data[:8]
    print(f"Magic: {magic}")
    if magic != b"ANDROID!":
        return

    (
        kernel_size,
        kernel_addr,
        ramdisk_size,
        ramdisk_addr,
        second_size,
        second_addr,
        tags_addr,
        page_size,
        header_version,
        os_version,
    ) = struct.unpack_from("<10I", data, 8)
    name = data[48:64].split(b"\x00", 1)[0].decode(errors="replace")
    cmdline = data[64:576].split(b"\x00", 1)[0].decode(errors="replace")
    extra_cmdline = data[608:1632].split(b"\x00", 1)[0].decode(errors="replace")

    print(f"Header version: {header_version}")
    print(f"OS version raw: 0x{os_version:08x}")
    print(f"Page size: {page_size}")
    print(f"Kernel:  size={kernel_size} (0x{kernel_size:x}) addr=0x{kernel_addr:08x}")
    print(f"Ramdisk: size={ramdisk_size} (0x{ramdisk_size:x}) addr=0x{ramdisk_addr:08x}")
    print(f"Second:  size={second_size} addr=0x{second_addr:08x}")
    print(f"Tags:    addr=0x{tags_addr:08x}")
    print(f"Name:    {name!r}")
    print(f"Cmdline: {(cmdline + ' ' + extra_cmdline).strip()}")

    def align(n):
        return ((n + page_size - 1) // page_size) * page_size

    off = page_size
    kernel = data[off : off + kernel_size]
    off += align(kernel_size)
    ramdisk = data[off : off + ramdisk_size]
    off += align(ramdisk_size)
    second = data[off : off + second_size]
    off += align(second_size)

    recovery_dtbo_size = 0
    dtb_size = 0
    dtb_addr = 0
    if header_version >= 1:
        recovery_dtbo_size, recovery_dtbo_offset = struct.unpack_from("<IQ", data, 1632)
        header_size = struct.unpack_from("<I", data, 1644)[0]
        print(f"Recovery DTBO: size={recovery_dtbo_size}, header_size={header_size}")
        off += align(recovery_dtbo_size)
    if header_version >= 2:
        dtb_size, dtb_addr = struct.unpack_from("<IQ", data, 1648)
        print(f"DTB: size={dtb_size} (0x{dtb_size:x}) addr=0x{dtb_addr:016x}")
        dtb = data[off : off + dtb_size]
        (OUT / "boot.dtb").write_bytes(dtb)
        print(f"Wrote {OUT / 'boot.dtb'} (magic={dtb[:4].hex()})")

    (OUT / "kernel.raw").write_bytes(kernel)
    (OUT / "ramdisk.raw").write_bytes(ramdisk)
    print(f"Kernel magic:  {kernel[:16].hex()}")
    print(f"Ramdisk magic: {ramdisk[:16].hex()}")

    # Check if kernel is gzipped
    if kernel[:2] == b"\x1f\x8b":
        k_uncomp = gzip.decompress(kernel)
        (OUT / "Image").write_bytes(k_uncomp)
        print(f"Decompressed gzip kernel -> Image ({len(k_uncomp)} bytes), magic={k_uncomp[:64].hex()[:32]}")
        # Find Linux version string
        idx = k_uncomp.find(b"Linux version ")
        if idx != -1:
            end = k_uncomp.find(b"\x00", idx)
            print(f"Kernel banner: {k_uncomp[idx:end].decode(errors='replace').strip()}")
        # Check for appended DTB inside kernel or ARM64 header
        arm64_magic = k_uncomp[56:60]
        print(f"ARM64 Image magic at +0x38: {arm64_magic!r}")
    else:
        idx = kernel.find(b"Linux version ")
        if idx != -1:
            end = kernel.find(b"\x00", idx)
            print(f"Kernel banner: {kernel[idx:end].decode(errors='replace').strip()}")


def parse_mkimg(path: Path):
    print(f"\n=== MTK MKIMG: {path.name} ({path.stat().st_size} bytes) ===")
    data = path.read_bytes()
    off = 0
    count = 0
    while off + 512 <= len(data):
        magic, dsize = struct.unpack_from("<II", data, off)
        if magic != 0x58881688:
            # try scanning next 16-byte aligned if padding
            nxt = data.find(struct.pack("<I", 0x58881688), off + 1)
            if nxt == -1:
                break
            off = nxt
            magic, dsize = struct.unpack_from("<II", data, off)
        name = data[off + 8 : off + 40].split(b"\x00", 1)[0].decode(errors="replace")
        maddr, mode = struct.unpack_from("<II", data, off + 40)
        magic2, hdr_size, hdr_ver, img_type, img_list_end, align_size, dsize_ext, maddr_ext = struct.unpack_from(
            "<8I", data, off + 48
        )
        full_maddr = maddr | (maddr_ext << 32)
        full_dsize = dsize | (dsize_ext << 32)
        print(
            f"  [{count}] off=0x{off:x} name={name!r:20s} dsize=0x{full_dsize:x} maddr=0x{full_maddr:016x} mode=0x{mode:x} type=0x{img_type:x} align={align_size}"
        )
        seg = data[off + 512 : off + 512 + full_dsize]
        safe_name = f"{path.stem}_{count}_{name.replace('/', '_')}.bin"
        (OUT / safe_name).write_bytes(seg)
        step = 512 + full_dsize
        if align_size > 1:
            step = ((step + align_size - 1) // align_size) * align_size
        off += step
        count += 1


def parse_dtbo(path: Path):
    print(f"\n=== DTBO: {path.name} ===")
    data = path.read_bytes()
    magic, total_size, header_size, dt_entry_size, dt_entry_count, dt_entries_offset, page_size, version = (
        struct.unpack_from(">8I", data, 0)
    )
    print(
        f"Magic=0x{magic:08x} total_size={total_size} count={dt_entry_count} version={version}"
    )
    if magic != 0xD7B7AB1E:
        return
    for i in range(dt_entry_count):
        eo = dt_entries_offset + i * dt_entry_size
        dt_size, dt_offset, dt_id, dt_rev = struct.unpack_from(">4I", data, eo)
        custom = struct.unpack_from(">4I", data, eo + 16)
        print(
            f"  [{i}] id={dt_id} rev={dt_rev} off=0x{dt_offset:x} size=0x{dt_size:x} custom={[hex(x) for x in custom]}"
        )
        (OUT / f"dtbo_{i}_id{dt_id}_rev{dt_rev}.dtb").write_bytes(
            data[dt_offset : dt_offset + dt_size]
        )


def parse_pit(path: Path):
    print(f"\n=== PIT: {path.name} ===")
    data = path.read_bytes()
    magic, count = struct.unpack_from("<II", data, 0)
    print(f"Magic=0x{magic:08x} entries={count}")
    if magic != 0x12349876:
        return
    off = 28
    for i in range(count):
        if off + 132 > len(data):
            break
        (
            binary_type,
            device_type,
            identifier,
            attributes,
            update_attributes,
            block_size_or_offset,
            block_count,
            file_offset,
            file_size,
        ) = struct.unpack_from("<9I", data, off)
        part_name = data[off + 36 : off + 68].split(b"\x00", 1)[0].decode(errors="replace")
        flash_name = data[off + 68 : off + 100].split(b"\x00", 1)[0].decode(errors="replace")
        fota_name = data[off + 100 : off + 132].split(b"\x00", 1)[0].decode(errors="replace")
        print(
            f"  id={identifier:3d} dev={device_type} off={block_size_or_offset:10d} cnt={block_count:10d} ({block_count*512/1048576:8.2f} MiB) part={part_name:20s} flash={flash_name}"
        )
        off += 132


def inspect_tzar(path: Path):
    print(f"\n=== TZAR: {path.name} ===")
    data = path.read_bytes()
    print(f"Header hex: {data[:64].hex()}")
    print(f"Header ascii: {data[:64]!r}")


if __name__ == "__main__":
    parse_boot_img(UNPACKED / "boot.img")
    parse_dtbo(UNPACKED / "dtbo.img")
    for name in ["tee-verified.img", "gz-verified.img", "lk-verified.img", "spmfw-verified.img", "scp-verified.img", "sspm-verified.img"]:
        parse_mkimg(UNPACKED / name)
    inspect_tzar(UNPACKED / "tzar.img")
    parse_pit(UNPACKED / "A05M_EUR_OPEN.pit")
