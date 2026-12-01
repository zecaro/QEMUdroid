#!/usr/bin/env python3
"""Wrap a raw slice of AArch64 kernel Image in a minimal ELF64 and run objdump -d."""
import sys
import struct
import subprocess
import tempfile
from pathlib import Path

IMAGE = Path(__file__).resolve().parent.parent / "unpacked" / "extracted" / "Image"
KBASE = 0xFFFFFF8008080000


def make_elf64(code: bytes, vaddr: int) -> bytes:
    # Minimal ELF64 with 1 section (.text) + .shstrtab
    ehdr_size = 64
    shstr = b"\x00.text\x00.shstrtab\x00"
    text_off = ehdr_size
    shstr_off = text_off + len(code)
    shoff = (shstr_off + len(shstr) + 7) & ~7
    pad = b"\x00" * (shoff - (shstr_off + len(shstr)))

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,          # ET_EXEC
        183,        # EM_AARCH64
        1,
        vaddr,
        0,          # phoff
        shoff,      # shoff
        0,
        ehdr_size,
        0, 0,
        64,         # shentsize
        3,          # shnum
        2,          # shstrndx
    )
    sh_null = b"\x00" * 64
    sh_text = struct.pack(
        "<IIQQQQIIQQ",
        1, 1, 6, vaddr, text_off, len(code), 0, 0, 4, 0
    )
    sh_shstr = struct.pack(
        "<IIQQQQIIQQ",
        7, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0
    )
    return ehdr + code + shstr + pad + sh_null + sh_text + sh_shstr


if __name__ == "__main__":
    vaddr = int(sys.argv[1], 16)
    size = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0x100
    off = vaddr - KBASE
    img = IMAGE.read_bytes()
    elf = make_elf64(img[off : off + size], vaddr)
    with tempfile.NamedTemporaryFile(suffix=".elf") as tf:
        tf.write(elf)
        tf.flush()
        subprocess.run(["objdump", "-d", tf.name], check=True)
