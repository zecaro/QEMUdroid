#!/usr/bin/env python3
"""
Generate minimal 1-page (4096-byte) 64-bit ARM64 PIE ELFs for Android 13:
  1. `android.hardware.media.omx@1.0-service` -> registers stock 64-bit
     `IOmx/default` + `IOmxStore/default` via `libstagefright_omx.so`.
  2. `android.hardware.media.c2@1.2-mediatek` -> registers stock 64-bit
     `IComponentStore/default` + `default0` via `libcodec2_hidl@1.2.so` +
     `libcodec2_vndk.so`.

Used ONLY in RAM under Apple Silicon HVF so MediaCodec / MediaProvider
never stalls 10s waiting on 32-bit vendor media HALs (unblocking FUSE
internal storage & virtual microSD mounts cleanly with zero ROM mods).
"""
import struct
import subprocess
import tempfile
from pathlib import Path

PAGE = 0x1000
GOT_VADDR = 0x1000


def elf_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = ((h << 4) + b) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h


def assemble(asm_src: str) -> bytes:
    with tempfile.NamedTemporaryFile("w", suffix=".s") as sf:
        sf.write(asm_src)
        sf.flush()
        of = sf.name + ".o"
        subprocess.check_call(["clang", "-target", "aarch64-none-elf", "-c", sf.name, "-o", of])
        obj = Path(of).read_bytes()
        e_shoff = struct.unpack_from("<Q", obj, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", obj, 58)
        shstr_off = struct.unpack_from("<Q", obj, e_shoff + e_shstrndx * e_shentsize + 24)[0]
        for i in range(e_shnum):
            ent = e_shoff + i * e_shentsize
            sh_name = struct.unpack_from("<I", obj, ent)[0]
            name = obj[shstr_off + sh_name:].split(b"\x00", 1)[0]
            if name == b".text":
                sh_off, sh_sz = struct.unpack_from("<QQ", obj, ent + 24)
                return obj[sh_off:sh_off + sh_sz]
        raise RuntimeError(".text not found")


def build_pie_elf(needed: list[bytes], syms: list[bytes], asm_body: str, label: str) -> bytes:
    buf = bytearray(PAGE)

    def align(off: int, a: int) -> int:
        return (off + a - 1) & ~(a - 1)

    ehdr_sz = 64
    num_phdrs = 6  # PHDR, INTERP, LOAD(RX), LOAD(RW BSS), DYNAMIC, GNU_STACK
    phdr_off = ehdr_sz
    cur = phdr_off + num_phdrs * 56

    interp_str = b"/system/bin/linker64\x00"
    interp_off = cur
    buf[interp_off:interp_off + len(interp_str)] = interp_str
    cur = align(cur + len(interp_str), 8)

    strtab_off = cur
    dynstr = bytearray(b"\x00")
    needed_offs = []
    for lib in needed:
        needed_offs.append(len(dynstr))
        dynstr += lib + b"\x00"
    sym_offs = []
    for sym in syms:
        sym_offs.append(len(dynstr))
        dynstr += sym + b"\x00"
    buf[strtab_off:strtab_off + len(dynstr)] = dynstr
    cur = align(cur + len(dynstr), 8)

    symtab_off = cur
    num_syms = 1 + len(syms)
    cur += 24
    for so in sym_offs:
        struct.pack_into("<IBBHQQ", buf, cur, so, 0x12, 0, 0, 0, 0)
        cur += 24
    cur = align(cur, 8)

    hash_off = cur
    nbucket = 1
    nchain = num_syms
    struct.pack_into("<II", buf, cur, nbucket, nchain)
    cur += 8
    struct.pack_into("<I", buf, cur, 1)
    cur += 4
    struct.pack_into("<I", buf, cur, 0)
    cur += 4
    for i in range(1, num_syms):
        struct.pack_into("<I", buf, cur, i + 1 if i + 1 < num_syms else 0)
        cur += 4
    cur = align(cur, 8)

    rela_off = cur
    for i in range(len(syms)):
        sym_idx = i + 1
        r_offset = GOT_VADDR + i * 8
        r_info = (sym_idx << 32) | 1025  # R_AARCH64_GLOB_DAT
        struct.pack_into("<QQq", buf, cur, r_offset, r_info, 0)
        cur += 24
    rela_sz = len(syms) * 24
    cur = align(cur, 8)

    dyn_off = cur
    dyn_entries = []
    for no in needed_offs:
        dyn_entries.append((1, no))
    dyn_entries += [
        (4, hash_off),
        (5, strtab_off),
        (6, symtab_off),
        (7, rela_off),
        (8, rela_sz),
        (9, 24),
        (10, len(dynstr)),
        (11, 24),
        (30, 8),           # DT_FLAGS = DF_BIND_NOW
        (0x6ffffffb, 1),   # DT_FLAGS_1 = DF_1_NOW
        (0, 0),
    ]
    for tag, val in dyn_entries:
        struct.pack_into("<QQ", buf, cur, tag, val)
        cur += 16
    dyn_sz = len(dyn_entries) * 16

    text_off = align(cur, 16)
    code = assemble(asm_body)
    assert text_off + len(code) <= PAGE, f"{label} overflow: {text_off + len(code)} > {PAGE}"
    buf[text_off:text_off + len(code)] = code

    struct.pack_into(
        "<16sHHIQQQIHHHHHH", buf, 0,
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3, 183, 1, text_off, phdr_off, 0, 0, 64, 56, num_phdrs, 0, 0, 0,
    )
    phdrs = [
        (6, 4, phdr_off, phdr_off, phdr_off, num_phdrs * 56, num_phdrs * 56, 8),
        (3, 4, interp_off, interp_off, interp_off, len(interp_str), len(interp_str), 1),
        (1, 5, 0, 0, 0, PAGE, PAGE, PAGE),
        (1, 6, PAGE, GOT_VADDR, GOT_VADDR, 0, PAGE, PAGE),
        (2, 6, dyn_off, dyn_off, dyn_off, dyn_sz, dyn_sz, 8),
        (0x6474e551, 6, 0, 0, 0, 0, 0, 16),
    ]
    for i, ph in enumerate(phdrs):
        struct.pack_into("<IIQQQQQQ", buf, phdr_off + i * 56, *ph)

    print(f"Built 64-bit PIE {label}: {text_off + len(code)} bytes inside {PAGE}B")
    return bytes(buf)


def build_omx64() -> bytes:
    needed = [
        b"libstagefright_omx.so",
        b"android.hardware.media.omx@1.0.so",
        b"libhidlbase.so",
        b"libc++.so",
        b"libc.so",
    ]
    syms = [
        b"__libc_init",
        b"calloc",
        b"_ZN7android8hardware22configureRpcThreadpoolEmb",
        b"_ZN7android8hardware17joinRpcThreadpoolEv",
        b"_ZN7android8hardware5media3omx4V1_014implementation3OmxC1Ev",
        b"_ZN7android8hardware5media3omx4V1_04IOmx17registerAsServiceERKNSt3__112basic_stringIcNS5_11char_traitsIcEENS5_9allocatorIcEEEE",
        b"_ZN7android8hardware5media3omx4V1_014implementation8OmxStoreC1ERKNS_2spINS3_4IOmxEEEPKcRKNSt3__16vectorINSD_12basic_stringIcNSD_11char_traitsIcEENSD_9allocatorIcEEEENSI_ISK_EEEESO_SC_",
        b"_ZN7android8hardware5media3omx4V1_09IOmxStore17registerAsServiceERKNSt3__112basic_stringIcNS5_11char_traitsIcEENS5_9allocatorIcEEEE",
    ]
    # GOT slots: 0x00..0x38; structors at GOT+0x60
    asm = r"""
    .text
_start:
    mov  x29, #0
    mov  x30, #0
    mov  x0, sp
    mov  x1, #0
    adr  x2, main
    .inst 0xb0000003         // adrp x3, .+0x1000
    add  x3, x3, #0x60       // zeroed structors in BSS
    .inst 0xb0000008         // adrp x8, .+0x1000
    ldr  x8, [x8, #0x00]     // __libc_init
    blr  x8
1:  mov  x0, #0
    mov  x8, #94
    svc  #0
    b    1b

main:
    stp  x29, x30, [sp, #-144]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    .inst 0xb0000013         // adrp x19, .+0x1000

    // 1. configureRpcThreadpool(16, true)
    mov  x0, #16
    mov  x1, #1
    ldr  x8, [x19, #0x10]
    blr  x8

    // Build short std::string("default") at [sp + 48] (24 bytes)
    stp  xzr, xzr, [sp, #48]
    str  xzr, [sp, #64]
    mov  w8, #14
    strb w8, [sp, #48]
    mov  w9, #0x6564
    movk w9, #0x6166, lsl #16
    stur w9, [sp, #49]
    mov  w10, #0x6c75
    movk w10, #0x0074, lsl #16
    stur w10, [sp, #53]

    // Empty std::vector at [sp + 80] (24 zero bytes)
    stp  xzr, xzr, [sp, #80]
    str  xzr, [sp, #96]

    // 2. omx = new Omx()
    mov  x0, #1
    mov  x1, #4096
    ldr  x8, [x19, #0x08]    // calloc
    blr  x8
    mov  x20, x0
    ldr  x8, [x19, #0x20]    // Omx::Omx()
    blr  x8

    // 3. omx->registerAsService("default")
    mov  x0, x20
    add  x1, sp, #48
    ldr  x8, [x19, #0x28]
    blr  x8

    // 4. store = new OmxStore(sp<IOmx>(omx), "default", {}, {}, nullptr)
    str  x20, [sp, #112]     // sp<IOmx> wrapper holding raw omx ptr
    mov  x0, #1
    mov  x1, #4096
    ldr  x8, [x19, #0x08]    // calloc
    blr  x8
    mov  x21, x0
    add  x1, sp, #112        // const sp<IOmx>&
    adr  x2, s_default       // owner = "default"
    add  x3, sp, #80         // searchDirs = {}
    add  x4, sp, #80         // xmlNames = {}
    mov  x5, #0              // profilingResults = nullptr
    ldr  x8, [x19, #0x30]    // OmxStore::OmxStore
    blr  x8

    // 5. store->registerAsService("default")
    mov  x0, x21
    add  x1, sp, #48
    ldr  x8, [x19, #0x38]
    blr  x8

    // 6. joinRpcThreadpool()
    ldr  x8, [x19, #0x18]
    blr  x8

    mov  w0, #0
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #144
    ret

    .balign 8
s_default:
    .asciz "default"
"""
    return build_pie_elf(needed, syms, asm, "media.omx64")


def build_c2_64() -> bytes:
    needed = [
        b"libSecC2ComponentStore.so",
        b"libcodec2_hidl@1.2.so",
        b"android.hardware.media.c2@1.2.so",
        b"libhidlbase.so",
        b"libc++.so",
        b"libc.so",
    ]
    syms = [
        b"__libc_init",
        b"calloc",
        b"_ZN7android8hardware22configureRpcThreadpoolEmb",
        b"_ZN7android8hardware17joinRpcThreadpoolEv",
        b"_ZN7android26GetCodec2SecComponentStoreEv",
        b"_ZN7android8hardware5media2c24V1_25utils14ComponentStoreC1ERKNSt3__110shared_ptrI16C2ComponentStoreEE",
        b"_ZN7android8hardware5media2c24V1_215IComponentStore17registerAsServiceERKNSt3__112basic_stringIcNS5_11char_traitsIcEENS5_9allocatorIcEEEE",
    ]
    # GOT slots: 0x00..0x30; structors at GOT+0x60
    asm = r"""
    .text
_start:
    mov  x29, #0
    mov  x30, #0
    mov  x0, sp
    mov  x1, #0
    adr  x2, main
    .inst 0xb0000003         // adrp x3, .+0x1000
    add  x3, x3, #0x60       // zeroed structors in BSS
    .inst 0xb0000008         // adrp x8, .+0x1000
    ldr  x8, [x8, #0x00]     // __libc_init
    blr  x8
1:  mov  x0, #0
    mov  x8, #94
    svc  #0
    b    1b

main:
    stp  x29, x30, [sp, #-144]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    .inst 0xb0000013         // adrp x19, .+0x1000

    // 1. configureRpcThreadpool(16, true)
    mov  x0, #16
    mov  x1, #1
    ldr  x8, [x19, #0x10]
    blr  x8

    // 2. std::shared_ptr<C2ComponentStore> store = GetCodec2SecComponentStore()
    // Stock 64-bit vendor libSecC2ComponentStore.so! Non-trivial return in x8.
    stp  xzr, xzr, [sp, #96]
    add  x8, sp, #96
    ldr  x9, [x19, #0x20]
    blr  x9

    // 3. svc = new ComponentStore(store)
    mov  x0, #1
    mov  x1, #4096
    ldr  x8, [x19, #0x08]    // calloc
    blr  x8
    mov  x20, x0
    add  x1, sp, #96         // const std::shared_ptr<C2ComponentStore>&
    ldr  x8, [x19, #0x28]
    blr  x8

    // Build short std::string("default") at [sp + 48] (24 bytes)
    stp  xzr, xzr, [sp, #48]
    str  xzr, [sp, #64]
    mov  w8, #14
    strb w8, [sp, #48]
    mov  w9, #0x6564
    movk w9, #0x6166, lsl #16
    stur w9, [sp, #49]
    mov  w10, #0x6c75
    movk w10, #0x0074, lsl #16
    stur w10, [sp, #53]

    // 4. svc->registerAsService("default") (default0 is already registered by SEC_componentStore)
    mov  x0, x20
    add  x1, sp, #48
    ldr  x8, [x19, #0x30]
    blr  x8

    // 5. joinRpcThreadpool()
    ldr  x8, [x19, #0x18]
    blr  x8

    mov  w0, #0
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #144
    ret
"""
    return build_pie_elf(needed, syms, asm, "media.c2_64")


def main():
    omx_elf = build_omx64()
    c2_elf = build_c2_64()

    out_h = Path(__file__).resolve().parent.parent / "qemu/hw/arm/mt6768_media_hal64.h"
    lines = [
        "/* Auto-generated by tools/gen_media_hal64.py — 1-page ARM64 PIE shims for media.omx & media.c2 */",
        "#ifndef HW_ARM_MT6768_MEDIA_HAL64_H",
        "#define HW_ARM_MT6768_MEDIA_HAL64_H",
        "#include <stdint.h>",
        "",
        "static const uint8_t mt6768_media_omx64_elf[4096] = {",
    ]
    for off in range(0, len(omx_elf), 16):
        lines.append("    " + ",".join(f"0x{b:02x}" for b in omx_elf[off:off + 16]) + ",")
    lines += ["};", "", "static const uint8_t mt6768_media_c2_64_elf[4096] = {"]
    for off in range(0, len(c2_elf), 16):
        lines.append("    " + ",".join(f"0x{b:02x}" for b in c2_elf[off:off + 16]) + ",")
    lines += ["};", "#endif", ""]
    out_h.write_text("\n".join(lines))
    print(f"Wrote {out_h}")


if __name__ == "__main__":
    main()
