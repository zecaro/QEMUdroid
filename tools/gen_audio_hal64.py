#!/usr/bin/env python3
"""
Generate a minimal 1-page (4096-byte) 64-bit ARM64 PIE ELF for Android 13
vendor.audio-hal (`android.hardware.audio@7.0::IDevicesFactory/default` +
`android.hardware.audio.effect@7.0::IEffectsFactory/default`).

Used ONLY in RAM under Apple Silicon HVF (which lacks AArch32 EL0) so stock
64-bit `/vendor/lib64/hw/android.hardware.audio@7.0-impl-mediatek.so` and
`audio.primary.mt6768.so` run natively under `u:r:hal_audio_default:s0`
without modifying any ROM file on disk.
"""
import struct
import subprocess
import tempfile
from pathlib import Path

PAGE = 0x1000
GOT_VADDR = 0x1000  # Segment 1 (PF_R|PF_W, p_filesz=0, p_memsz=0x1000)

NEEDED = [
    b"android.hardware.audio@7.0.so",
    b"android.hardware.audio.effect@7.0.so",
    b"libhidlbase.so",
    b"libc++.so",
    b"libc.so",
]

SYMS = [
    b"__libc_init",
    b"_ZN7android8hardware22configureRpcThreadpoolEmb",
    b"_ZN7android8hardware40registerPassthroughServiceImplementationERKNSt3__112basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEES9_S9_",
    b"_ZN7android8hardware17joinRpcThreadpoolEv",
]

IFACE_DEV = b"android.hardware.audio@7.0::IDevicesFactory"
IFACE_EFF = b"android.hardware.audio.effect@7.0::IEffectsFactory"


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
        bf = sf.name + ".bin"
        subprocess.check_call(["clang", "-target", "aarch64-none-elf", "-c", sf.name, "-o", of])
        # Extract .text bytes directly from ELF64 object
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


def build_elf() -> bytes:
    buf = bytearray(PAGE)

    def align(off: int, a: int) -> int:
        return (off + a - 1) & ~(a - 1)

    ehdr_sz = 64
    num_phdrs = 6  # PHDR, INTERP, LOAD(RX), LOAD(RW BSS), DYNAMIC, GNU_STACK
    phdr_off = ehdr_sz
    cur = phdr_off + num_phdrs * 56

    # PT_INTERP
    interp_str = b"/system/bin/linker64\x00"
    interp_off = cur
    buf[interp_off:interp_off + len(interp_str)] = interp_str
    cur = align(cur + len(interp_str), 8)

    # .dynstr
    strtab_off = cur
    dynstr = bytearray(b"\x00")
    needed_offs = []
    for lib in NEEDED:
        needed_offs.append(len(dynstr))
        dynstr += lib + b"\x00"
    sym_offs = []
    for sym in SYMS:
        sym_offs.append(len(dynstr))
        dynstr += sym + b"\x00"
    buf[strtab_off:strtab_off + len(dynstr)] = dynstr
    cur = align(cur + len(dynstr), 8)

    # .dynsym (1 null + len(SYMS) undefined STB_GLOBAL STT_FUNC symbols)
    symtab_off = cur
    # Sym 0: STN_UNDEF
    cur += 24
    for so in sym_offs:
        # st_name(4), st_info(1)=0x12 (STB_GLOBAL|STT_FUNC), st_other(1)=0, st_shndx(2)=0, st_value(8)=0, st_size(8)=0
        struct.pack_into("<IBBHQQ", buf, cur, so, 0x12, 0, 0, 0, 0)
        cur += 24
    num_syms = 1 + len(SYMS)

    # DT_HASH (nbucket=1, nchain=num_syms, bucket[0]=0, chains=0)
    hash_off = cur
    struct.pack_into("<II", buf, cur, 1, num_syms)
    cur += 8 + 4 + num_syms * 4
    cur = align(cur, 8)

    # .rela.dyn: R_AARCH64_GLOB_DAT (1025) for each symbol -> GOT_VADDR + i*8
    rela_off = cur
    for i in range(len(SYMS)):
        r_offset = GOT_VADDR + i * 8
        r_info = ((i + 1) << 32) | 1025  # R_AARCH64_GLOB_DAT
        struct.pack_into("<QQq", buf, cur, r_offset, r_info, 0)
        cur += 24
    rela_sz = len(SYMS) * 24

    # .dynamic
    dyn_off = cur
    dyn_entries = []
    for no in needed_offs:
        dyn_entries.append((1, no))            # DT_NEEDED
    dyn_entries += [
        (4, hash_off),                         # DT_HASH
        (5, strtab_off),                       # DT_STRTAB
        (6, symtab_off),                       # DT_SYMTAB
        (7, rela_off),                         # DT_RELA
        (8, rela_sz),                          # DT_RELASZ
        (9, 24),                               # DT_RELAENT
        (10, len(dynstr)),                     # DT_STRSZ
        (11, 24),                              # DT_SYMENT
        (30, 0x8),                             # DT_FLAGS = DF_BIND_NOW
        (0x6ffffffb, 0x08000001),              # DT_FLAGS_1 = DF_1_NOW | DF_1_PIE
        (0, 0),                                # DT_NULL
    ]
    for tag, val in dyn_entries:
        struct.pack_into("<Qq", buf, cur, tag, val)
        cur += 16
    dyn_sz = len(dyn_entries) * 16

    # .text: _start + main + embedded strings (zero external relocations!)
    text_off = align(cur, 16)
    # GOT slots at GOT_VADDR (page 0x1000 = 1 page after page 0):
    #   [0x00] = __libc_init
    #   [0x08] = configureRpcThreadpool
    #   [0x10] = registerPassthroughServiceImplementation
    #   [0x18] = joinRpcThreadpool
    #   [0x20..0x3f] = empty init/fini structors (zeroed BSS!)
    # Exact ADRP to +1 page (+0x1000): op=1, immlo=1, 10000, immhi=0, Rd -> 0xb0000000 | Rd
    asm = f"""
    .text
_start:
    mov  x29, #0
    mov  x30, #0
    mov  x0, sp
    mov  x1, #0
    adr  x2, main
    .inst 0xb0000003         // adrp x3, .+0x1000 (GOT page)
    add  x3, x3, #0x20       // zeroed structors in BSS
    .inst 0xb0000008         // adrp x8, .+0x1000 (GOT page)
    ldr  x8, [x8, #0x00]     // __libc_init
    blr  x8
1:  mov  x0, #0
    mov  x8, #94             // __NR_exit_group
    svc  #0
    b    1b

main:
    stp  x29, x30, [sp, #-96]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    .inst 0xb0000013         // adrp x19, .+0x1000 (GOT page)

    // 1. configureRpcThreadpool(16, true)
    mov  x0, #16
    mov  x1, #1
    ldr  x8, [x19, #0x08]
    blr  x8

    // Build short std::string("default") at [sp + 32] (24 bytes):
    // byte0 = 14 (7 << 1), bytes 1..7 = "default", byte8 = 0
    stp  xzr, xzr, [sp, #32]
    str  xzr, [sp, #48]
    mov  w8, #14
    strb w8, [sp, #32]
    mov  w9, #0x6564         // "de"
    movk w9, #0x6166, lsl #16 // "fa"
    stur w9, [sp, #33]
    mov  w10, #0x6c75        // "ul"
    movk w10, #0x0074, lsl #16 // "t\\0"
    stur w10, [sp, #37]

    // 2. registerPassthroughServiceImplementation(IFACE_DEV, IFACE_DEV, "default")
    mov  x8, #{(len(IFACE_DEV) + 1) | 1}
    mov  x9, #{len(IFACE_DEV)}
    adr  x10, s_dev
    stp  x8, x9, [sp, #56]
    str  x10, [sp, #72]
    add  x0, sp, #56
    add  x1, sp, #56
    add  x2, sp, #32
    ldr  x8, [x19, #0x10]
    blr  x8

    // 3. registerPassthroughServiceImplementation(IFACE_EFF, IFACE_EFF, "default")
    mov  x8, #{(len(IFACE_EFF) + 1) | 1}
    mov  x9, #{len(IFACE_EFF)}
    adr  x10, s_eff
    stp  x8, x9, [sp, #56]
    str  x10, [sp, #72]
    add  x0, sp, #56
    add  x1, sp, #56
    add  x2, sp, #32
    ldr  x8, [x19, #0x10]
    blr  x8

    // 4. joinRpcThreadpool()
    ldr  x8, [x19, #0x18]
    blr  x8

    mov  w0, #0
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

    .balign 8
s_dev:
    .asciz "{IFACE_DEV.decode()}"
    .balign 8
s_eff:
    .asciz "{IFACE_EFF.decode()}"
"""
    code = assemble(asm)
    assert text_off + len(code) <= PAGE, f"Overflow: {text_off + len(code)} > {PAGE}"
    buf[text_off:text_off + len(code)] = code
    total_used = text_off + len(code)

    # ELF64 Header
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        buf,
        0,
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,          # ET_DYN (PIE)
        183,        # EM_AARCH64
        1,          # EV_CURRENT
        text_off,   # e_entry
        phdr_off,   # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        num_phdrs,  # e_phnum
        0, 0, 0,
    )

    # Program Headers
    phdrs = [
        # (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align)
        (6, 4, phdr_off, phdr_off, phdr_off, num_phdrs * 56, num_phdrs * 56, 8),           # PT_PHDR
        (3, 4, interp_off, interp_off, interp_off, len(interp_str), len(interp_str), 1),   # PT_INTERP
        (1, 5, 0, 0, 0, PAGE, PAGE, PAGE),                                                 # PT_LOAD RX
        (1, 6, PAGE, GOT_VADDR, GOT_VADDR, 0, PAGE, PAGE),                                 # PT_LOAD RW (BSS)
        (2, 4, dyn_off, dyn_off, dyn_off, dyn_sz, dyn_sz, 8),                              # PT_DYNAMIC
        (0x6474e551, 6, 0, 0, 0, 0, 0, 16),                                                # PT_GNU_STACK RW
    ]
    for i, ph in enumerate(phdrs):
        struct.pack_into("<IIQQQQQQ", buf, phdr_off + i * 56, *ph)

    print(f"Built 64-bit audio_hal_64 PIE ELF: {total_used} bytes used inside {PAGE}B (1 page!)")
    return bytes(buf)


def main():
    elf = build_elf()
    with tempfile.NamedTemporaryFile("wb", suffix=".elf") as tf:
        tf.write(elf)
        tf.flush()
        print(subprocess.check_output(["objdump", "-p", tf.name]).decode())

    out_h = Path(__file__).resolve().parent.parent / "qemu/hw/arm/mt6768_audio_hal64.h"
    lines = [
        "/* Auto-generated by tools/gen_audio_hal64.py — 1-page ARM64 PIE audio HAL launcher */",
        "#ifndef HW_ARM_MT6768_AUDIO_HAL64_H",
        "#define HW_ARM_MT6768_AUDIO_HAL64_H",
        "#include <stdint.h>",
        "",
        "/* Stock 32-bit /vendor/bin/hw/android.hardware.audio.service.mediatek page0 fingerprint */",
        "static const uint8_t mt6768_stock_audio_hal32_head[32] = {",
        "    0x7f,0x45,0x4c,0x46,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,",
        "    0x03,0x00,0x28,0x00,0x01,0x00,0x00,0x00,0x09,0x20,0x00,0x00,0x34,0x00,0x00,0x00",
        "};",
        "static const uint8_t mt6768_stock_audio_hal32_tail[32] = {",
        "    0x65,0x72,0x2e,0x65,0x6e,0x64,0x28,0x29,0x29,0x00,0x56,0x65,0x6e,0x64,0x6f,0x72,",
        "    0x20,0x42,0x6c,0x75,0x65,0x74,0x6f,0x6f,0x74,0x68,0x20,0x41,0x75,0x64,0x69,0x6f",
        "};",
        "",
        "static const uint8_t mt6768_audio_hal64_elf[4096] = {",
    ]
    for off in range(0, len(elf), 16):
        chunk = ",".join(f"0x{b:02x}" for b in elf[off:off + 16])
        lines.append(f"    {chunk},")
    lines += [
        "};",
        "#endif",
        "",
    ]
    out_h.write_text("\n".join(lines))
    print(f"Wrote {out_h}")


if __name__ == "__main__":
    main()
