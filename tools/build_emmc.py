#!/usr/bin/env python3
"""Build a sparse raw GPT eMMC disk image for Samsung Galaxy A05 (SM-A055M)
directly from A05M_EUR_OPEN.pit and unmodified stock firmware archives.

Streams tar -> lz4 -d -> Android sparse (simg) decoder directly into exact
PIT sector offsets using APFS sparse holes (zero temporary multi-GB files).
"""
import binascii
import glob
import hashlib
import os
import struct
import subprocess
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIT_PATH = f"{ROOT}/unpacked/A05M_EUR_OPEN.pit"
OUT_PATH = f"{ROOT}/emmc/a05m_emmc.raw"
SECTOR_SIZE = 512
# 16 GiB total eMMC user area (33,554,432 sectors; userdata gets ~5.5 GiB)
TOTAL_SECTORS = 33554432

SPARSE_MAGIC = 0xED26FF3A
CHUNK_RAW = 0xCAC1
CHUNK_FILL = 0xCAC2
CHUNK_DONT_CARE = 0xCAC3
CHUNK_CRC32 = 0xCAC4


def parse_pit(path):
    data = open(path, "rb").read()
    magic, count = struct.unpack_from("<II", data, 0)
    assert magic == 0x12349876, f"Bad PIT magic 0x{magic:x}"
    parts = []
    for i in range(count):
        off = 28 + i * 132
        (bin_type, dev_type, part_id, attrs, update_attr,
         blk_off, blk_cnt, file_off, file_sz) = struct.unpack_from("<9I", data, off)
        name = data[off + 36:off + 68].split(b"\x00", 1)[0].decode("ascii", "ignore")
        fname = data[off + 68:off + 100].split(b"\x00", 1)[0].decode("ascii", "ignore")
        # Real GPT partitions have part_id 1..50 (skip bootloader/pgpt/pit/md5hdr/sgpt)
        if 1 <= part_id <= 50:
            if name == "userdata" and blk_cnt == 0:
                blk_cnt = (TOTAL_SECTORS - 34) - blk_off
            parts.append({
                "id": part_id,
                "name": name,
                "fname": fname,
                "start": blk_off,
                "count": blk_cnt,
            })
    parts.sort(key=lambda p: p["id"])
    return parts


def build_gpt(parts):
    # Protective MBR at LBA 0
    mbr = bytearray(512)
    # Partition entry 0: type 0xEE covering disk
    struct.pack_into("<BBBBBBBBII", mbr, 446,
                     0x00, 0x00, 0x02, 0x00,
                     0xEE, 0xFF, 0xFF, 0xFF,
                     1, min(0xFFFFFFFF, TOTAL_SECTORS - 1))
    mbr[510] = 0x55
    mbr[511] = 0xAA

    # GPT Partition Entries (128 entries * 128 bytes = 16384 bytes = 32 sectors)
    num_entries = 128
    entry_size = 128
    entries = bytearray(num_entries * entry_size)
    # Standard Linux filesystem data GUID: 0FC63DAF-8483-4772-8E79-3D69D8477DE4
    type_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    disk_guid = uuid.UUID("A0550000-6768-4A05-8000-53414D53554E").bytes_le

    for idx, p in enumerate(parts):
        off = idx * entry_size
        part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, f"a05m.gpt.{p['name']}").bytes_le
        first_lba = p["start"]
        last_lba = p["start"] + p["count"] - 1
        name_u16 = p["name"].encode("utf-16le")[:72].ljust(72, b"\x00")
        entries[off:off + 16] = type_guid
        entries[off + 16:off + 32] = part_guid
        struct.pack_into("<QQQ", entries, off + 32, first_lba, last_lba, 0)
        entries[off + 56:off + 128] = name_u16

    entries_crc = binascii.crc32(entries) & 0xFFFFFFFF

    def make_header(cur_lba, backup_lba, entries_lba):
        hdr = bytearray(512)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII", hdr, 0,
            b"EFI PART",
            0x00010000,   # Revision 1.0
            92,           # HeaderSize
            0,            # HeaderCRC32 placeholder
            0,            # Reserved
            cur_lba,
            backup_lba,
            34,           # FirstUsableLBA
            TOTAL_SECTORS - 34,  # LastUsableLBA
            disk_guid,
            entries_lba,
            num_entries,
            entry_size,
            entries_crc,
        )
        crc = binascii.crc32(hdr[:92]) & 0xFFFFFFFF
        struct.pack_into("<I", hdr, 16, crc)
        return bytes(hdr)

    primary_hdr = make_header(1, TOTAL_SECTORS - 1, 2)
    backup_hdr = make_header(TOTAL_SECTORS - 1, 1, TOTAL_SECTORS - 33)
    return bytes(mbr), primary_hdr, bytes(entries), backup_hdr


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF: needed {n}, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def write_stream_to_part(out_f, stream, part_offset, part_size, label):
    """Write either an Android sparse (simg) stream or a raw stream into out_f."""
    first4 = stream.read(4)
    if len(first4) < 4:
        return 0
    magic = struct.unpack("<I", first4)[0]
    if magic != SPARSE_MAGIC:
        # Raw binary image
        out_f.seek(part_offset)
        out_f.write(first4)
        written = 4
        while True:
            buf = stream.read(4 * 1024 * 1024)
            if not buf:
                break
            if written + len(buf) > part_size:
                buf = buf[:part_size - written]
            out_f.write(buf)
            written += len(buf)
            if written >= part_size:
                break
        print(f"  [raw ] {label:16s} -> {written / 1048576:8.2f} MiB @ sector {part_offset // 512}")
        return written

    # Android sparse image (simg)
    rest_hdr = read_exact(stream, 24)
    (major, minor, file_hdr_sz, chunk_hdr_sz,
     blk_sz, total_blks, total_chunks, img_crc) = struct.unpack("<HHHHIIII", rest_hdr)
    if file_hdr_sz > 28:
        read_exact(stream, file_hdr_sz - 28)

    cur_off = part_offset
    real_written = 0
    for c in range(total_chunks):
        ch = read_exact(stream, 12)
        ctype, reserved, chunk_sz, total_sz = struct.unpack("<HHII", ch)
        if chunk_hdr_sz > 12:
            read_exact(stream, chunk_hdr_sz - 12)
        payload_sz = total_sz - chunk_hdr_sz
        out_bytes = chunk_sz * blk_sz

        if ctype == CHUNK_RAW:
            out_f.seek(cur_off)
            rem = payload_sz
            while rem > 0:
                buf = read_exact(stream, min(rem, 4 * 1024 * 1024))
                out_f.write(buf)
                rem -= len(buf)
            real_written += payload_sz
            cur_off += out_bytes
        elif ctype == CHUNK_FILL:
            fill_val = read_exact(stream, 4)
            if fill_val != b"\x00\x00\x00\x00":
                out_f.seek(cur_off)
                block = fill_val * (min(out_bytes, 1024 * 1024) // 4)
                rem = out_bytes
                while rem > 0:
                    w = min(rem, len(block))
                    out_f.write(block[:w])
                    rem -= w
                real_written += out_bytes
            cur_off += out_bytes
        elif ctype == CHUNK_DONT_CARE:
            # Leave sparse hole on disk!
            cur_off += out_bytes
        elif ctype == CHUNK_CRC32:
            read_exact(stream, payload_sz)
        else:
            raise ValueError(f"Unknown sparse chunk type 0x{ctype:x}")

    print(f"  [simg] {label:16s} -> {real_written / 1048576:8.2f} MiB data "
          f"({(cur_off - part_offset) / 1048576:8.2f} MiB logical) @ sector {part_offset // 512}")
    return real_written


def find_tar_sources():
    """Map image filename -> (tar_path, member_name)."""
    mapping = {}
    tars = sorted(glob.glob(f"{ROOT}/firmware/*.tar.md5"))
    # Skip HOME_CSC in favor of CSC (identical prism/optics/cache/omr)
    for tar_path in tars:
        if os.path.basename(tar_path).startswith("HOME_CSC"):
            continue
        out = subprocess.check_output(["tar", "-tf", tar_path], text=True)
        for member in out.splitlines():
            base = os.path.basename(member)
            if base.endswith(".lz4"):
                img_name = base[:-4]
                mapping[img_name] = (tar_path, member)
    return mapping


def format_factory_efs(out_f, parts):
    """Pre-format factory-blank efs/sec_efs as ext4 with SELinux efs_file label."""
    import tempfile

    mke2fs = "/opt/homebrew/opt/e2fsprogs/sbin/mke2fs"
    debugfs = "/opt/homebrew/opt/e2fsprogs/sbin/debugfs"
    if not (os.path.exists(mke2fs) and os.path.exists(debugfs)):
        print("  [warn] e2fsprogs not found; skipping factory efs/sec_efs ext4 formatting")
        return

    for p in parts:
        if p["name"] not in ("efs", "sec_efs"):
            continue
        part_off = p["start"] * SECTOR_SIZE
        part_sz = p["count"] * SECTOR_SIZE
        with tempfile.NamedTemporaryFile(suffix=f"_{p['name']}.ext4") as tf:
            tf.truncate(part_sz)
            subprocess.run(
                [mke2fs, "-t", "ext4", "-F", "-q", "-O", "^metadata_csum",
                 "-L", p["name"], tf.name],
                check=True,
            )
            subprocess.run(
                [debugfs, "-w", "-R",
                 'ea_set / security.selinux "u:object_r:efs_file:s0\\000"',
                 tf.name],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            tf.seek(0)
            out_f.seek(part_off)
            out_f.write(tf.read())
        print(f"  [ext4] {p['name']:16s} -> {part_sz / 1048576:8.2f} MiB (efs_file SELinux label)")


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    parts = parse_pit(PIT_PATH)
    print(f"Parsed {len(parts)} GPT partitions from PIT; total disk = {TOTAL_SECTORS * 512 / (1024**3):.1f} GiB")

    mbr, primary_hdr, entries, backup_hdr = build_gpt(parts)
    tar_map = find_tar_sources()

    with open(OUT_PATH, "wb") as out_f:
        # Allocate sparse file of exact eMMC size
        out_f.truncate(TOTAL_SECTORS * SECTOR_SIZE)

        # Write Protective MBR + Primary GPT (LBA 0..33)
        out_f.seek(0)
        out_f.write(mbr)
        out_f.write(primary_hdr)
        out_f.write(entries)

        # Write Backup GPT (LBA N-33..N-1)
        out_f.seek((TOTAL_SECTORS - 33) * SECTOR_SIZE)
        out_f.write(entries)
        out_f.write(backup_hdr)

        # Populate every partition that has a stock image (100% unmodified)
        for p in parts:
            fname = p["fname"]
            if not fname:
                continue
            part_off = p["start"] * SECTOR_SIZE
            part_sz = p["count"] * SECTOR_SIZE

            # Prefer already-unpacked raw file in unpacked/ if present
            local_path = f"{ROOT}/unpacked/{fname}"
            if os.path.exists(local_path):
                with open(local_path, "rb") as src_f:
                    write_stream_to_part(out_f, src_f, part_off, part_sz, p["name"])
            elif fname in tar_map:
                tar_path, member = tar_map[fname]
                p_tar = subprocess.Popen(["tar", "-xOf", tar_path, member], stdout=subprocess.PIPE)
                p_lz4 = subprocess.Popen(["lz4", "-d", "-c"], stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                p_tar.stdout.close()
                try:
                    write_stream_to_part(out_f, p_lz4.stdout, part_off, part_sz, p["name"])
                finally:
                    p_lz4.stdout.close()
                    p_lz4.wait()
                    p_tar.wait()
            else:
                print(f"  [skip] {p['name']:16s} ({fname} not in firmware archives)")

        format_factory_efs(out_f, parts)

    st = os.stat(OUT_PATH)
    print(f"\nDone! {OUT_PATH}: logical={st.st_size / (1024**3):.2f} GiB, "
          f"actual disk={st.st_blocks * 512 / (1024**3):.2f} GiB")


if __name__ == "__main__":
    main()
