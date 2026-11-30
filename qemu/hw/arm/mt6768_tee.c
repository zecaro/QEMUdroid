/*
 * MediaTek MT6768 (SM-A055M) EL3 ATF 1.6_s + Samsung TEEGRIS 4.2.0.0 loader.
 *
 * Loads unmodified stock tee-verified_0_atf.bin and tee-verified_3_tee.bin
 * (stripping the 0x240-byte "TEE MTK " header in RAM), populates Preloader
 * handoff structures (mtk_bl_param_t, MTK boot_tags, atf_arg_t, TEEGRIS boot
 * config args, TZ_TAGS), installs a tiny AArch32 BL33 trampoline that invokes
 * MTK_SIP_KERNEL_BOOT_AARCH32 (0x82000115) so ATF transitions cleanly from LK
 * stage -> Kernel stage and ERETs into the stock 64-bit Linux kernel, and
 * resets CPU0 at EL3 entry (0x4CE01000).
 */

#include "qemu/osdep.h"
#include "qemu/error-report.h"
#include "qemu/bswap.h"
#include "system/reset.h"
#include "exec/address-spaces.h"
#include "target/arm/cpu.h"
#include "target/arm/internals.h"
#include "mt6768_tee.h"

#define TEE_MTK_MAGIC0  0x20544545u /* "EET " -> LE "TEE " */
#define TEE_MTK_MAGIC1  0x204d544bu /* "MTK " */
#define TEE_MTK_HDR_SZ  0x240u
#define MKIMG_MAGIC     0x58881688u
#define MKIMG_HDR_SZ    0x200u

static void write_guest_mem(hwaddr addr, const void *buf, size_t len)
{
    address_space_write(&address_space_memory, addr,
                        MEMTXATTRS_UNSPECIFIED, buf, len);
}

static size_t load_mtk_tee_bin(const char *path, hwaddr load_addr, size_t max_len)
{
    gchar *contents = NULL;
    gsize len = 0;
    GError *err = NULL;

    if (!g_file_get_contents(path, &contents, &len, &err)) {
        error_report("mt6768-tee: failed to read '%s': %s", path, err->message);
        g_error_free(err);
        exit(1);
    }

    size_t off = 0;
    if (len > TEE_MTK_HDR_SZ) {
        uint32_t m0 = ldl_le_p(contents);
        uint32_t m1 = ldl_le_p(contents + 4);
        uint32_t hdr_sz = ldl_le_p(contents + 8);
        if (m0 == TEE_MTK_MAGIC0 && m1 == TEE_MTK_MAGIC1 &&
            hdr_sz == TEE_MTK_HDR_SZ) {
            off = TEE_MTK_HDR_SZ;
        }
    }

    size_t payload_len = len - off;
    if (payload_len > max_len) {
        error_report("mt6768-tee: '%s' payload (%zu) exceeds max (%zu)",
                     path, payload_len, max_len);
        g_free(contents);
        exit(1);
    }

    write_guest_mem(load_addr, contents + off, payload_len);
    g_free(contents);
    return payload_len;
}

static size_t load_tzar_bin(const char *path, hwaddr load_addr, size_t max_len)
{
    gchar *contents = NULL;
    gsize len = 0;
    GError *err = NULL;

    if (!g_file_get_contents(path, &contents, &len, &err)) {
        error_report("mt6768-tee: failed to read tzar '%s': %s", path, err->message);
        g_error_free(err);
        exit(1);
    }

    size_t off = 0;
    size_t payload_len = len;
    if (len > MKIMG_HDR_SZ && ldl_le_p(contents) == MKIMG_MAGIC) {
        uint32_t dsize = ldl_le_p(contents + 4);
        off = MKIMG_HDR_SZ;
        payload_len = (dsize && off + dsize <= len) ? dsize : (len - off);
    }
    if (payload_len > max_len) {
        error_report("mt6768-tee: tzar payload (%zu) exceeds max (%zu)",
                     payload_len, max_len);
        g_free(contents);
        exit(1);
    }

    write_guest_mem(load_addr, contents + off, payload_len);
    g_free(contents);
    return payload_len;
}

static void mt6768_tee_populate_handoff(const Mt6768TeeConfig *cfg,
                                        size_t tzar_size)
{
    /* 1. mtk_bl_param_t @ 0x4C080000 (passed in x0 to BL31) */
    uint64_t bl_param[4] = {
        cpu_to_le64(MT6768_BOOT_TAGS_BASE), /* +0x00: bootarg_loc */
        cpu_to_le64(0x1000),                /* +0x08: bootarg_size */
        cpu_to_le64(MT6768_BL33_TRAMP_BASE),/* +0x10: bl33_start_addr */
        cpu_to_le64(MT6768_ATF_ARG_BASE),   /* +0x18: tee_info_addr (atf_arg_t) */
    };
    write_guest_mem(MT6768_BL_PARAM_BASE, bl_param, sizeof(bl_param));

    /* 2. MTK boot_tags @ 0x4C11DA80 (size in 32-bit words, tag, payload...) */
    uint32_t tags[64] = { 0 };
    size_t n = 0;
    /* BOOT_TAG_BOOT_REASON (0x88610001): boot_reason = 0 (BR_POWER_KEY) */
    tags[n++] = cpu_to_le32(3);
    tags[n++] = cpu_to_le32(0x88610001u);
    tags[n++] = cpu_to_le32(0);
    /* BOOT_TAG_LOG_COM (0x88610004): port, baud, log_enable=1 */
    tags[n++] = cpu_to_le32(5);
    tags[n++] = cpu_to_le32(0x88610004u);
    tags[n++] = cpu_to_le32(0x11002000u);
    tags[n++] = cpu_to_le32(921600u);
    tags[n++] = cpu_to_le32(1u); /* [x19 + 0x10] = log_enable */
    /* BOOT_TAG_IS_ABNORMAL_BOOT (0x8861001b): 0 (normal boot) */
    tags[n++] = cpu_to_le32(3);
    tags[n++] = cpu_to_le32(0x8861001bu);
    tags[n++] = cpu_to_le32(0);
    /* BOOT_TAG_RAM_CONSOLE_INFO (0x8861001c): 16 bytes */
    tags[n++] = cpu_to_le32(6);
    tags[n++] = cpu_to_le32(0x8861001cu);
    tags[n++] = cpu_to_le32(0x0010dc00u); /* sram_addr */
    tags[n++] = cpu_to_le32(0x00001000u); /* sram_size */
    tags[n++] = cpu_to_le32(0u);          /* def_type */
    tags[n++] = cpu_to_le32(0u);          /* memory_info_offset */
    /* Terminator */
    tags[n++] = 0;
    write_guest_mem(MT6768_BOOT_TAGS_BASE, tags, n * sizeof(uint32_t));

    /* 3. atf_arg_t @ 0x4CE00000 (0x98 = 152 bytes) */
    uint8_t atf_arg[0x100] = { 0 };
    stl_le_p(atf_arg + 0x00, 0x4D415446u);          /* atf_magic ("MATF") */
    stl_le_p(atf_arg + 0x04, 1u);                   /* tee_support */
    stq_le_p(atf_arg + 0x08, MT6768_TEE_BASE);      /* tee_entry (BL32 PC) */
    stq_le_p(atf_arg + 0x10, MT6768_TEE_BOOTARG_BASE); /* tee_boot_arg_addr */
    stl_le_p(atf_arg + 0x4c, 0x11002000u);          /* atf_log_port (APUART0) */
    stq_le_p(atf_arg + 0x58, MT6768_ATF_LOG_BASE);  /* atf_log_buf_start */
    stl_le_p(atf_arg + 0x60, MT6768_ATF_LOG_SIZE);  /* atf_log_buf_size */
    write_guest_mem(MT6768_ATF_ARG_BASE, atf_arg, sizeof(atf_arg));

    /* 4. TEEGRIS boot_arg @ 0x4CE00100 (read by teegris_fill_boot_cfg) */
    uint8_t tee_arg[0x60] = { 0 };
    stq_le_p(tee_arg + 0x10, 0x40000000ULL);        /* NS DRAM base */
    stq_le_p(tee_arg + 0x18, cfg->ram_size);        /* NS DRAM size */
    stq_le_p(tee_arg + 0x20, MT6768_TEE_BASE);      /* TEE secure RAM base */
    stq_le_p(tee_arg + 0x28, MT6768_TEE_SIZE);      /* TEE secure RAM size */
    write_guest_mem(MT6768_TEE_BOOTARG_BASE, tee_arg, sizeof(tee_arg));

    /* 5. TZ_TAGS @ 0x4CE00200: tag 0x535301 (len=8, u64 value) + "TAG\0" terminator */
    uint8_t tz_tags[32] = { 0 };
    tz_tags[0] = 0x01;
    tz_tags[1] = 0x53; /* 'S' */
    tz_tags[2] = 0x53; /* 'S' */
    tz_tags[3] = 0x08; /* payload length */
    stq_le_p(tz_tags + 4, 0x00020000ULL);
    tz_tags[12] = 'T';
    tz_tags[13] = 'A';
    tz_tags[14] = 'G';
    tz_tags[15] = 0;
    write_guest_mem(MT6768_TZ_TAGS_BASE, tz_tags, sizeof(tz_tags));

    /*
     * 6. Tiny AArch32 BL33 trampoline @ 0x4C400000:
     *   (a) If tzar is loaded, invoke TEEGRIS SMC 0xb2000014 ("start sp" from
     *       stock LK @ 0x4c429c68) with (r1 = MT6768_TZAR_BASE, r2 = tzar_size)
     *       so TEEGRIS mounts /startup.tzar.lz4 and launches root_task + TAs.
     *   (b) Invoke MTK_SIP_KERNEL_BOOT_AARCH32 (0x82000115) with
     *       (r1 = kernel_entry, r2 = dtb_addr, r3 = 0, r4 = 1) so ATF switches
     *       from LK stage -> Kernel stage and ERETs into 64-bit Linux.
     */
    uint32_t kernel_entry = cfg->proxy_entry
        ? (uint32_t)cfg->proxy_entry
        : (uint32_t)cfg->bootinfo->entry;
    uint32_t dtb_addr = cfg->proxy_entry
        ? 0u
        : (uint32_t)cfg->bootinfo->dtb_start;
    uint32_t tramp[] = {
        cpu_to_le32(tzar_size ? 0xe59f002cu : 0xe320f000u), /* 0x00: ldr r0, [pc, #0x2c] (or nop) */
        cpu_to_le32(tzar_size ? 0xe59f102cu : 0xe320f000u), /* 0x04: ldr r1, [pc, #0x2c] */
        cpu_to_le32(tzar_size ? 0xe59f202cu : 0xe320f000u), /* 0x08: ldr r2, [pc, #0x2c] */
        cpu_to_le32(0xe3a03000u),                           /* 0x0c: mov r3, #0 */
        cpu_to_le32(0xe3a04000u),                           /* 0x10: mov r4, #0 */
        cpu_to_le32(tzar_size ? 0xe1600070u : 0xe320f000u), /* 0x14: smc #0 (start sp) */
        cpu_to_le32(0xe59f0020u),                           /* 0x18: ldr r0, [pc, #0x20] -> 0x40 */
        cpu_to_le32(0xe59f1020u),                           /* 0x1c: ldr r1, [pc, #0x20] -> 0x44 */
        cpu_to_le32(0xe59f2020u),                           /* 0x20: ldr r2, [pc, #0x20] -> 0x48 */
        cpu_to_le32(0xe3a03000u),                           /* 0x24: mov r3, #0 */
        cpu_to_le32(0xe3a04001u),                           /* 0x28: mov r4, #1 (64-bit kernel) */
        cpu_to_le32(0xe1600070u),                           /* 0x2c: smc #0 (boot kernel) */
        cpu_to_le32(0xeafffffeu),                           /* 0x30: b . */
        cpu_to_le32(0xb2000014u),                           /* 0x34: TEEGRIS START_SP / DEPLOY_TZAR */
        cpu_to_le32((uint32_t)MT6768_TZAR_BASE),            /* 0x38: tzar_base */
        cpu_to_le32((uint32_t)tzar_size),                   /* 0x3c: tzar_size */
        cpu_to_le32(0x82000115u),                           /* 0x40: MTK_SIP_KERNEL_BOOT_AARCH32 */
        cpu_to_le32(kernel_entry),                          /* 0x44: kernel_entry */
        cpu_to_le32(dtb_addr),                              /* 0x48: dtb_addr */
    };
    write_guest_mem(MT6768_BL33_TRAMP_BASE, tramp, sizeof(tramp));

    /*
     * 7. In hybrid HVF tee-sidecar mode, install the 64-bit NS-EL1 SMC proxy
     *    loop at cfg->proxy_entry (0x4C401000). Each sidecar CPU blocks on its
     *    per-CPU mailbox @ 0x10290000 + (cpu_id << 8), loads x0..x7, invokes a
     *    real `smc #0` into ATF EL3 -> TEEGRIS S-EL1, stores x0..x7 back, and
     *    rings DONE_REPLY (+0x48).
     */
    if (cfg->proxy_entry) {
        static const uint32_t proxy_loop[] = {
            0xd53800a9u, /* mrs  x9, MPIDR_EL1 */
            0xd3483d29u, /* ubfx x9, x9, #8, #8 */
            0xd2a2052au, /* movz x10, #0x1029, lsl #16 */
            0x8b09214au, /* add  x10, x10, x9, lsl #8 */
            0xf940214bu, /* ldr  x11, [x10, #0x40] (WAIT_CMD) */
            0xb4ffffebu, /* cbz  x11, wait_loop */
            0xf9400140u, /* ldr  x0,  [x10, #0x00] */
            0xf9400541u, /* ldr  x1,  [x10, #0x08] */
            0xf9400942u, /* ldr  x2,  [x10, #0x10] */
            0xf9400d43u, /* ldr  x3,  [x10, #0x18] */
            0xf9401144u, /* ldr  x4,  [x10, #0x20] */
            0xf9401545u, /* ldr  x5,  [x10, #0x28] */
            0xf9401946u, /* ldr  x6,  [x10, #0x30] */
            0xf9401d47u, /* ldr  x7,  [x10, #0x38] */
            0xd4000003u, /* smc  #0 */
            0xd53800a9u, /* mrs  x9, MPIDR_EL1 */
            0xd3483d29u, /* ubfx x9, x9, #8, #8 */
            0xd2a2052au, /* movz x10, #0x1029, lsl #16 */
            0x8b09214au, /* add  x10, x10, x9, lsl #8 */
            0xf9000140u, /* str  x0,  [x10, #0x00] */
            0xf9000541u, /* str  x1,  [x10, #0x08] */
            0xf9000942u, /* str  x2,  [x10, #0x10] */
            0xf9000d43u, /* str  x3,  [x10, #0x18] */
            0xf9001144u, /* str  x4,  [x10, #0x20] */
            0xf9001545u, /* str  x5,  [x10, #0x28] */
            0xf9001946u, /* str  x6,  [x10, #0x30] */
            0xf9001d47u, /* str  x7,  [x10, #0x38] */
            0xf9002540u, /* str  x0,  [x10, #0x48] (DONE_REPLY) */
            0x17ffffe4u, /* b    loop */
        };
        uint32_t proxy_le[ARRAY_SIZE(proxy_loop)];
        for (size_t i = 0; i < ARRAY_SIZE(proxy_loop); i++) {
            proxy_le[i] = cpu_to_le32(proxy_loop[i]);
        }
        write_guest_mem(cfg->proxy_entry, proxy_le, sizeof(proxy_le));
    }
}

static void mt6768_tee_reset(void *opaque)
{
    Mt6768TeeConfig *cfg = opaque;
    ARMCPU *cpu = ARM_CPU(first_cpu);
    CPUARMState *env = &cpu->env;

    size_t atf_sz = load_mtk_tee_bin(cfg->atf_path, MT6768_ATF_BASE, 0x0007f000);
    size_t tee_sz = load_mtk_tee_bin(cfg->tee_path, MT6768_TEE_BASE, MT6768_TEE_SIZE);
    size_t tzar_sz = 0;
    if (cfg->tzar_path && cfg->tzar_path[0]) {
        tzar_sz = load_tzar_bin(cfg->tzar_path, MT6768_TZAR_BASE, MT6768_TZAR_MAX_SIZE);
    }
    mt6768_tee_populate_handoff(cfg, tzar_sz);

    /* Reset CPU0 back to native EL3 (undoing arm_load_kernel's EL1 drop) */
    cpu_reset(first_cpu);
    env->pc = MT6768_ATF_BASE;
    env->xregs[0] = MT6768_BL_PARAM_BASE;
    env->xregs[1] = 0;
    env->xregs[2] = 0;
    env->xregs[3] = 0;
    arm_rebuild_hflags(env);

    fprintf(stderr,
            "mt6768-tee: EL3 boot armed (ATF=%zuB @ 0x%" PRIx64
            ", TEE=%zuB @ 0x%" PRIx64
            ", TZAR=%zuB @ 0x%" PRIx64
            ", entry=0x%" PRIx64 ", dtb=0x%" PRIx64 ")\n",
            atf_sz, (uint64_t)MT6768_ATF_BASE,
            tee_sz, (uint64_t)MT6768_TEE_BASE,
            tzar_sz, (uint64_t)MT6768_TZAR_BASE,
            cfg->proxy_entry ? cfg->proxy_entry : (uint64_t)cfg->bootinfo->entry,
            cfg->proxy_entry ? 0ULL : (uint64_t)cfg->bootinfo->dtb_start);
}

void mt6768_tee_register_reset(Mt6768TeeConfig *cfg)
{
    qemu_register_reset(mt6768_tee_reset, cfg);
}

/*
 * Minimal ARM CryptoCell-312 / MediaTek DXCC (0x10210000) model for ATF HUK KDF.
 *
 * ATF reads NVM idle (0xabc), OTP fuse status/data (0xab4/0xaac), LCS (0xad4),
 * pushes 6-word descriptors (0xe80..0xe94 while polling 0xe9c free slots), and
 * waits on IRR bit 2 (0xa00) + completion status (0xba0).
 */
typedef struct {
    uint32_t regs[0x400];
    uint32_t desc[6];
} MtkDxccState;

static uint64_t mtk_dxcc_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkDxccState *s = opaque;

    switch (addr) {
    case 0xa00: /* HOST_IRR: bit 2 = AXIM_COMP_INT */
        return 0x4u;
    case 0xaac: /* AIB_FUSE_DATA: word 10 bits[19:16] == 3 */
        return 0x00030000u;
    case 0xab4: /* AIB_FUSE_PROG_COMPLETED */
    case 0xabc: /* NVM_IS_IDLE */
        return 0x1u;
    case 0xad4: /* LCS_REG: 0x5 = SEC (Secure Life Cycle State) */
        return 0x5u;
    case 0xba0: /* DSCRPTR_COMPLETION / AXI status */
        return 0x1u;
    case 0xe9c: /* DSCRPTR_QUEUE_CONTENT: free descriptor slots */
        return 0xfu;
    default:
        return (addr < sizeof(s->regs)) ? s->regs[addr >> 2] : 0;
    }
}

static void mtk_dxcc_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    MtkDxccState *s = opaque;
    uint32_t v = (uint32_t)val;

    if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = v;
    }
    if (addr >= 0xe80 && addr <= 0xe94) {
        s->desc[(addr - 0xe80) >> 2] = v;
        if (addr == 0xe94) {
            /*
             * Descriptor word0/word1 = DIN DMA addr/len, word2/word3 = DOUT DMA
             * addr/len, word5 = (dout_hi << 16) | din_hi. Derive a deterministic
             * HUK-bound key from DIN bytes so repeated KDF calls with the same
             * label/context always produce the exact same key (required for
             * TEEGRIS Keymint tz_wrap / tz_unwrap AES-256-GCM!).
             */
            uint64_t din_hi = (uint64_t)(s->desc[5] & 0xffffu) << 32;
            uint64_t din_addr = din_hi | s->desc[0];
            uint32_t din_len = (s->desc[1] >> 2) & 0x3ffffu;
            uint32_t w2 = s->desc[2];
            uint32_t w3 = s->desc[3];
            uint32_t w4 = s->desc[4];
            uint64_t dout_hi = (uint64_t)(s->desc[5] >> 16) << 32;
            uint64_t dout_addr = dout_hi | w2;
            uint32_t dout_len = (w3 >> 2) & 0x3ffffu;
            if (dout_addr >= 0x40000000ULL && dout_len >= 16 && dout_len <= 256 &&
                w3 != 0x08000012u && !(w4 & 0x100u)) {
                uint8_t dinbuf[256] = { 0 };
                uint32_t n_in = 0;
                if (din_addr >= 0x40000000ULL && din_len > 0) {
                    n_in = MIN(din_len, (uint32_t)sizeof(dinbuf));
                    address_space_read(&address_space_memory, din_addr,
                                       MEMTXATTRS_UNSPECIFIED, dinbuf, n_in);
                }
                /* Deterministic HUK PRF over (emulated_HUK || dinbuf[0..n_in]) */
                uint64_t h1 = 0x51454d5564726f69ULL; /* "QEMUdroi" */
                uint64_t h2 = 0x644130354d48554bULL; /* "dA05MHUK" */
                for (uint32_t i = 0; i < n_in; i++) {
                    h1 = (h1 ^ dinbuf[i]) * 0x100000001b3ULL;
                    h2 = ((h2 << 7) | (h2 >> 57)) ^ (dinbuf[i] * 0x9e3779b97f4a7c15ULL);
                }
                uint8_t keybuf[256];
                for (uint32_t i = 0; i < dout_len; i++) {
                    h1 ^= h1 >> 30;
                    h1 *= 0xbf58476d1ce4e5b9ULL;
                    h1 ^= h1 >> 27;
                    h1 *= 0x94d049bb133111ebULL;
                    h1 ^= h1 >> 31;
                    h2 = h2 * 6364136223846793005ULL + 1442695040888963407ULL;
                    keybuf[i] = (uint8_t)((h1 ^ (h2 >> 32)) & 0xffu);
                }
                write_guest_mem(dout_addr, keybuf, dout_len);
            }
        }
    }
}

static const MemoryRegionOps mtk_dxcc_ops = {
    .read = mtk_dxcc_read,
    .write = mtk_dxcc_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

void mt6768_dxcc_create(MemoryRegion *sysmem)
{
    MtkDxccState *s = g_new0(MtkDxccState, 1);
    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_dxcc_ops, s,
                          "mtk-dxcc", MT6768_DXCC_SIZE);
    memory_region_add_subregion(sysmem, MT6768_DXCC_BASE, mr);
}
