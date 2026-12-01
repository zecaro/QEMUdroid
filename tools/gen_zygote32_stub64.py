#!/usr/bin/env python3
"""
Generate a minimal 1-page (4096-byte) static ARM64 ELF64 responder for
`zygote_secondary` (`/system/bin/app_process32`) under Apple Silicon HVF.

Answers Android's ZygoteProcess control protocol on ANDROID_SOCKET_zygote_secondary:
  - `--query-abi-list` -> 4-byte BE length 0 (empty ABI list)
  - `--boot-completed`, `--preload-default`, `--set-api-denylist-exemptions`,
    `--hidden-api-*`, `--usap-pool-enabled=*`, etc. -> 4-byte BE int32(0) (OK)
  - `--runtime-args` (32-bit app spawn) -> 4-byte BE int32(-1) (unsupported)

Zero external dependencies (pure Linux ARM64 syscalls, no PT_INTERP, strict W^X).
"""
import struct
import subprocess
import tempfile
from pathlib import Path

PAGE = 0x1000

C_SRC = r"""
typedef unsigned long uint64_t;
typedef long int64_t;
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;

static inline int64_t sys1(long n, long a0) {
    register long x0 __asm__("x0") = a0;
    register long x8 __asm__("x8") = n;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8) : "memory");
    return x0;
}

static inline int64_t sys2(long n, long a0, long a1) {
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x8 __asm__("x8") = n;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x8) : "memory");
    return x0;
}

static inline int64_t sys3(long n, long a0, long a1, long a2) {
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x2 __asm__("x2") = a2;
    register long x8 __asm__("x8") = n;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}

static inline int64_t sys4(long n, long a0, long a1, long a2, long a3) {
    register long x0 __asm__("x0") = a0;
    register long x1 __asm__("x1") = a1;
    register long x2 __asm__("x2") = a2;
    register long x3 __asm__("x3") = a3;
    register long x8 __asm__("x8") = n;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3), "r"(x8) : "memory");
    return x0;
}

enum {
    NR_close   = 57,
    NR_read    = 63,
    NR_write   = 64,
    NR_exitgrp = 94,
    NR_socket  = 198,
    NR_listen  = 201,
    NR_connect = 203,
    NR_accept4 = 242,
};

struct sockaddr_un_min {
    unsigned short sun_family;
    char sun_path[108];
};

static int str_eq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a++ != *b++) return 0;
    }
    return *a == 0 && *b == 0;
}

static int str_contains(const char *s, const char *sub) {
    for (; *s; s++) {
        const char *a = s, *b = sub;
        while (*a && *b && *a == *b) { a++; b++; }
        if (*b == 0) return 1;
    }
    return 0;
}

static int read_exact(int fd, void *buf, long len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        int64_t r = sys3(NR_read, fd, (long)p, len);
        if (r <= 0) return 0;
        p += r;
        len -= r;
    }
    return 1;
}

static int append_str(char *dst, int pos, int cap, const char *s) {
    while (*s && pos < cap - 2) {
        dst[pos++] = *s++;
    }
    return pos;
}

static void write_all(int fd, const void *buf, long len);

static int proxy_to_zygote64(const char *req, int req_len, uint8_t out5[5]) {
    int zfd = (int)sys3(NR_socket, 1 /* AF_UNIX */, 1 /* SOCK_STREAM */, 0);
    if (zfd < 0) {
        return 0;
    }
    struct sockaddr_un_min sa;
    for (int i = 0; i < (int)sizeof(sa); i++) ((char *)&sa)[i] = 0;
    sa.sun_family = 1; /* AF_UNIX */
    const char *path = "/dev/socket/zygote";
    int plen = 0;
    while (path[plen]) {
        sa.sun_path[plen] = path[plen];
        plen++;
    }
    if (sys3(NR_connect, zfd, (long)&sa, 2 + plen + 1) < 0) {
        sys1(NR_close, zfd);
        return 0;
    }
    write_all(zfd, req, req_len);
    int ok = read_exact(zfd, out5, 5);
    sys1(NR_close, zfd);
    return ok;
}

static int str_starts_with(const char *s, const char *p) {
    while (*p) {
        if (*s++ != *p++) return 0;
    }
    return 1;
}

static int parse_uint(const char *s) {
    int v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10 + (*s - '0');
        s++;
    }
    return v;
}

static int read_line(int fd, char *buf, int max_len) {
    int n = 0;
    while (n < max_len - 1) {
        char c = 0;
        int64_t r = sys3(NR_read, fd, (long)&c, 1);
        if (r <= 0) {
            return (n > 0) ? n : -1;
        }
        if (c == '\n') {
            break;
        }
        buf[n++] = c;
    }
    buf[n] = 0;
    return n;
}

static void write_all(int fd, const void *buf, long len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        int64_t r = sys3(NR_write, fd, (long)p, len);
        if (r <= 0) break;
        p += r;
        len -= r;
    }
}

void entry_main(uint64_t *sp) {
    uint64_t argc = sp[0];
    char **envp = (char **)&sp[1 + argc + 1];

    int listen_fd = -1;
    const char *key = "ANDROID_SOCKET_zygote_secondary=";
    for (int i = 0; envp[i]; i++) {
        if (str_starts_with(envp[i], key)) {
            listen_fd = parse_uint(envp[i] + 32);
            break;
        }
    }
    if (listen_fd < 0) {
        listen_fd = 3;
    }
    sys2(NR_listen, listen_fd, 16);

    char line[512];
    char req[4096];
    for (;;) {
        int cfd = (int)sys4(NR_accept4, listen_fd, 0, 0, 0);
        if (cfd < 0) {
            continue;
        }
        for (;;) {
            if (read_line(cfd, line, sizeof(line)) < 0) {
                break;
            }
            int nargs = parse_uint(line);
            if (nargs <= 0 || nargs > 4096) {
                break;
            }
            int is_spawn = 0;
            int is_abi = 0;
            int can_proxy = 0;
            int req_pos = append_str(req, 0, sizeof(req), line);
            req[req_pos++] = '\n';
            for (int a = 0; a < nargs; a++) {
                if (read_line(cfd, line, sizeof(line)) < 0) {
                    nargs = -1;
                    break;
                }
                const char *out_arg = line;
                if (str_starts_with(line, "--runtime-args")) {
                    is_spawn = 1;
                } else if (str_starts_with(line, "--query-abi-list")) {
                    is_abi = 1;
                } else if (str_eq(line, "--instruction-set=arm")) {
                    out_arg = "--instruction-set=arm64";
                } else if (str_starts_with(line, "--abi-list=")) {
                    out_arg = "--abi-list=arm64-v8a";
                } else if (str_starts_with(line, "--start-child-zygote")) {
                    can_proxy = 1;
                }
                if (str_contains(line, "webview") || str_contains(line, "WebView")) {
                    can_proxy = 1;
                }
                req_pos = append_str(req, req_pos, sizeof(req), out_arg);
                req[req_pos++] = '\n';
            }
            if (nargs < 0) {
                break;
            }
            if (is_abi) {
                /* 4-byte big-endian length (19) + "armeabi-v7a,armeabi" */
                const char abi_reply[23] = "\x00\x00\x00\x13" "armeabi-v7a,armeabi";
                write_all(cfd, abi_reply, 23);
            } else if (is_spawn) {
                uint8_t reply[5] = {0xff, 0xff, 0xff, 0xff, 0x00};
                if (can_proxy && req_pos < (int)sizeof(req) - 4) {
                    if (!proxy_to_zygote64(req, req_pos, reply)) {
                        reply[0] = 0xff; reply[1] = 0xff;
                        reply[2] = 0xff; reply[3] = 0xff;
                        reply[4] = 0x00;
                    }
                }
                write_all(cfd, reply, 5);
            } else {
                uint32_t resp = 0x00000000u;
                write_all(cfd, &resp, 4);
            }
        }
        sys1(NR_close, cfd);
    }
    sys1(NR_exitgrp, 0);
}

__asm__(
    ".section .text.start, \"ax\", %progbits\n"
    ".global _start\n"
    "_start:\n"
    "    mov x0, sp\n"
    "    bl entry_main\n"
    "    mov x0, #0\n"
    "    mov x8, #94\n"
    "    svc #0\n"
    "    b .\n"
);
"""


def build_elf() -> bytes:
    with tempfile.TemporaryDirectory() as td:
        c_file = Path(td) / "stub.c"
        o_file = Path(td) / "stub.o"
        elf_file = Path(td) / "stub.elf"
        ld_file = Path(td) / "link.ld"

        c_file.write_text(C_SRC)
        ld_file.write_text("""
ENTRY(_start)
SECTIONS {
    . = 0x100;
    .text : { *(.text.start) *(.text*) *(.rodata*) }
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
""")
        subprocess.check_call([
            "clang", "-target", "aarch64-none-elf", "-Os",
            "-ffreestanding", "-fno-stack-protector", "-fno-builtin",
            "-fPIE", "-c", str(c_file), "-o", str(o_file),
        ])
        # Extract linked flat binary using ld.lld if present, else manual raw from .o
        # Check if ld.lld is available via clang/brew/xcode; fallback: compile asm directly
        # Actually clang on macOS ships no GNU ld for ELF, so let's link using clang -fuse-ld=lld or check!
        lld = None
        for cand in ["ld.lld", "/opt/homebrew/opt/llvm/bin/ld.lld", "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld.lld"]:
            if subprocess.run(["which", cand], capture_output=True).returncode == 0 or Path(cand).exists():
                lld = cand
                break
        if lld:
            subprocess.check_call([lld, "-T", str(ld_file), "--oformat=binary", str(o_file), "-o", str(elf_file)])
            code = elf_file.read_bytes()
        else:
            # Assemble a single unified .o with all code+rodata in .text (zero relocations needed!)
            s_file = Path(td) / "stub.s"
            subprocess.check_call([
                "clang", "-target", "aarch64-none-elf", "-Os",
                "-ffreestanding", "-fno-stack-protector", "-fno-builtin",
                "-fPIE", "-S", str(c_file), "-o", str(s_file),
            ])
            # Rewrite rodata sections into .text and replace adrp+add with adr for single-page PIC!
            asm = s_file.read_text()
            lines = []
            for ln in asm.splitlines():
                if ".section\t.rodata" in ln or ".section .rodata" in ln:
                    lines.append("\t.text")
                    continue
                if ".section\t.text.start" in ln or ".section .text.start" in ln:
                    lines.append("\t.text")
                    continue
                if "adrp\t" in ln:
                    # Wait: check if clang emitted adrp + add :lo12:
                    parts = ln.strip().split()
                    reg = parts[1].rstrip(",")
                    sym = parts[2]
                    lines.append(f"\tadr\t{reg}, {sym}")
                    continue
                if ":lo12:" in ln:
                    # drop the redundant add reg, reg, :lo12:sym since adr already has full PC-relative addr!
                    continue
                lines.append(ln)
            s2 = Path(td) / "stub2.s"
            # Put _start at the very top of .text!
            s2.write_text("\t.text\n\t.globl _start\n_start:\n\tmov x0, sp\n\tbl entry_main\n\tmov x0, #0\n\tmov x8, #94\n\tsvc #0\n\tb .\n" + "\n".join(lines))
            # Remove duplicate _start block
            txt = s2.read_text()
            idx = txt.find("_start:", 40)
            if idx > 0:
                txt = txt[:idx]
            s2.write_text(txt)
            subprocess.check_call(["clang", "-target", "aarch64-none-elf", "-c", str(s2), "-o", str(o_file)])
            obj = o_file.read_bytes()
            e_shoff = struct.unpack_from("<Q", obj, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", obj, 58)
            shstr_off = struct.unpack_from("<Q", obj, e_shoff + e_shstrndx * e_shentsize + 24)[0]
            code = None
            for i in range(e_shnum):
                ent = e_shoff + i * e_shentsize
                sh_name = struct.unpack_from("<I", obj, ent)[0]
                name = obj[shstr_off + sh_name:].split(b"\x00", 1)[0]
                if name == b".text":
                    sh_off, sh_sz = struct.unpack_from("<QQ", obj, ent + 24)
                    code = obj[sh_off:sh_off + sh_sz]
                elif name == b".rela.text":
                    sh_off, sh_sz = struct.unpack_from("<QQ", obj, ent + 24)
                    assert sh_sz == 0, f"Unexpected relocations in .text: {sh_sz} bytes!"
            assert code is not None

    buf = bytearray(PAGE)
    code_off = 0x100
    assert code_off + len(code) <= PAGE, f"Overflow: {code_off + len(code)}"
    buf[code_off:code_off + len(code)] = code

    # Static PIE ELF64 (ET_DYN, EM_AARCH64, 2 PHDRs: LOAD RX + GNU_STACK RW)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        buf, 0,
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,          # ET_DYN (PIE)
        183,        # EM_AARCH64
        1,          # EV_CURRENT
        code_off,   # e_entry
        64,         # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        2,          # e_phnum
        0, 0, 0,
    )
    # PT_LOAD RX (entire 1 page)
    struct.pack_into("<IIQQQQQQ", buf, 64, 1, 5, 0, 0, 0, PAGE, PAGE, PAGE)
    # PT_GNU_STACK RW
    struct.pack_into("<IIQQQQQQ", buf, 64 + 56, 0x6474e551, 6, 0, 0, 0, 0, 0, 16)

    print(f"Built static 64-bit zygote_secondary PIE ELF: {code_off + len(code)} bytes inside {PAGE}B")
    return bytes(buf)


def main():
    elf = build_elf()
    with tempfile.NamedTemporaryFile("wb", suffix=".elf") as tf:
        tf.write(elf); tf.flush()
        print(subprocess.check_output(["objdump", "-p", tf.name]).decode())

    out_h = Path(__file__).resolve().parent.parent / "qemu/hw/arm/mt6768_zygote32_stub64.h"
    lines = [
        "/* Auto-generated by tools/gen_zygote32_stub64.py — static 1-page ARM64 zygote_secondary responder */",
        "#ifndef HW_ARM_MT6768_ZYGOTE32_STUB64_H",
        "#define HW_ARM_MT6768_ZYGOTE32_STUB64_H",
        "#include <stdint.h>",
        "",
        "/* Stock 32-bit /system/bin/app_process32 page0 fingerprint */",
        "static const uint8_t mt6768_stock_app_proc32_head[32] = {",
        "    0x7f,0x45,0x4c,0x46,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,",
        "    0x03,0x00,0x28,0x00,0x01,0x00,0x00,0x00,0x29,0x21,0x00,0x00,0x34,0x00,0x00,0x00",
        "};",
        "static const uint8_t mt6768_stock_app_proc32_tail[32] = {",
        "    0x73,0x20,0x6e,0x61,0x6d,0x65,0x20,0x6f,0x72,0x20,0x2d,0x2d,0x7a,0x79,0x67,0x6f,",
        "    0x74,0x65,0x20,0x73,0x75,0x70,0x70,0x6c,0x69,0x65,0x64,0x2e,0x00,0x45,0x52,0x52",
        "};",
        "",
        "static const uint8_t mt6768_zygote32_stub64_elf[4096] = {",
    ]
    for off in range(0, len(elf), 16):
        chunk = ",".join(f"0x{b:02x}" for b in elf[off:off + 16])
        lines.append(f"    {chunk},")
    lines += ["};", "#endif", ""]
    out_h.write_text("\n".join(lines))
    print(f"Wrote {out_h}")


if __name__ == "__main__":
    main()
