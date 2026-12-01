/*
 * MediaTek MT6768 Display Subsystem (dispsys @ 0x14000000..0x14017000)
 *
 * Models:
 *   - mmsys_config  (0x14000000, SPI 0xf0)
 *   - disp_mutex0   (0x14001000, SPI 0xdf) & mm_mutex (0x14016000)
 *   - disp_ovl0     (0x1400b000, SPI 0xe6) — 4-layer hardware overlay composer
 *   - disp_ovl0_2l  (0x1400c000, SPI 0xf2) — 2-layer secondary overlay
 *   - disp_rdma0    (0x1400d000, SPI 0xe7) — 60Hz VSYNC IRQ + memory scanout
 *   - disp_wdma0    (0x1400e000, SPI 0xe8)
 *   - color/ccorr/aal/gamma/dither/rsz (0x1400f000..0x14015000)
 *   - dsi0          (0x14014000, SPI 0xee) — DSI video-mode status/IRQ
 *   - QemuConsole   — 720x1600 RGBA/BGRA/RGB565 scanout to Cocoa / screendump
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "exec/address-spaces.h"
#include "ui/console.h"
#include "mt6768_soc.h"
#include "mt6768_disp.h"
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#define MT6768_DISPSYS_BASE     0x14000000
#define MT6768_DISPSYS_SIZE     0x00017000

/* Block offsets within 0x14000000 */
#define DISP_MMSYS_OFF          0x00000
#define DISP_MUTEX0_OFF         0x01000
#define DISP_OVL0_OFF           0x0b000
#define DISP_OVL0_2L_OFF        0x0c000
#define DISP_RDMA0_OFF          0x0d000
#define DISP_WDMA0_OFF          0x0e000
#define DISP_DITHER0_OFF        0x13000
#define DISP_DSI0_OFF           0x14000
#define DISP_MM_MUTEX_OFF       0x16000

/* SPIs from boot_dtb_0.dts */
#define MT6768_IRQ_MUTEX0       0xdf
#define MT6768_IRQ_OVL0         0xe6
#define MT6768_IRQ_RDMA0        0xe7
#define MT6768_IRQ_WDMA0        0xe8
#define MT6768_IRQ_DSI0         0xee
#define MT6768_IRQ_OVL0_2L      0xf2

/* OVL0 key register offsets */
#define OVL_INTEN               0x004
#define OVL_INTSTA              0x008
#define OVL_EN                  0x00c
#define OVL_ROI_SIZE            0x020
#define OVL_ROI_BGCLR           0x028
#define OVL_SRC_CON             0x02c
#define OVL_L_CON(n)            (0x030 + (n) * 0x20)
#define OVL_L_SRC_SIZE(n)       (0x038 + (n) * 0x20)
#define OVL_L_OFFSET(n)         (0x03c + (n) * 0x20)
#define OVL_L_ADDR_OLD(n)       (0x040 + (n) * 0x20)
#define OVL_L_PITCH(n)          (0x044 + (n) * 0x20)
#define OVL_L_CLR(n)            (0x25c + (n) * 4)
#define OVL_DATAPATH_EXT_CON    0x324
#define OVL_EL_CON(n)           (0x330 + (n) * 0x20)
#define OVL_EL_SRC_SIZE(n)      (0x338 + (n) * 0x20)
#define OVL_EL_OFFSET(n)        (0x33c + (n) * 0x20)
#define OVL_EL_PITCH(n)         (0x344 + (n) * 0x20)
#define OVL_EL_CLR(n)           (0x390 + (n) * 4)
#define OVL_L_ADDR(n)           (0xf40 + (n) * 0x20)
#define OVL_EL_ADDR(n)          (0xfb0 + (n) * 4)

/* RDMA0 key register offsets */
#define RDMA_INT_ENABLE         0x000
#define RDMA_INT_STATUS         0x004
#define RDMA_GLOBAL_CON         0x010
#define RDMA_SIZE_CON_0         0x014
#define RDMA_SIZE_CON_1         0x018
#define RDMA_MEM_CON            0x024
#define RDMA_MEM_SRC_PITCH      0x02c
#define RDMA_MEM_START_ADDR     0xf00

/* DSI0 key register offsets */
#define DSI_START               0x000
#define DSI_STATUS              0x004
#define DSI_INTEN               0x008
#define DSI_INTSTA              0x00c
#define DSI_CON_CTRL            0x010
#define DSI_MODE_CTRL           0x014

#define VSYNC_PERIOD_NS         16666667LL /* 60 Hz */

typedef struct {
    uint32_t *regs; /* 0x17000 bytes backing all dispsys pages */
    QemuConsole *con;
    QEMUTimer *vsync_timer;
    qemu_irq irq_mutex0;
    qemu_irq irq_ovl0;
    qemu_irq irq_ovl0_2l;
    qemu_irq irq_rdma0;
    qemu_irq irq_wdma0;
    qemu_irq irq_dsi0;
    uint32_t width;
    uint32_t height;
    bool dirty;
    bool ovl_pending;
    bool has_ovl_frame;
    uint32_t vsync_div;
    uint32_t regs_bytes;
    uint32_t fb_bytes;
    uint8_t *row_buf;
    uint32_t *fb_full; /* 720x1600 internal composite buffer -> 2x2 downscale to 360x800 */
} MtkDispState;

static inline uint32_t disp_reg_get(MtkDispState *s, uint32_t off)
{
    return s->regs[off >> 2];
}

static inline void disp_reg_set(MtkDispState *s, uint32_t off, uint32_t val)
{
    s->regs[off >> 2] = val;
}

static void disp_update_irqs(MtkDispState *s)
{
    uint32_t ovl_st = disp_reg_get(s, DISP_OVL0_OFF + OVL_INTSTA) &
                      disp_reg_get(s, DISP_OVL0_OFF + OVL_INTEN);
    qemu_set_irq(s->irq_ovl0, ovl_st ? 1 : 0);

    uint32_t ovl2_st = disp_reg_get(s, DISP_OVL0_2L_OFF + OVL_INTSTA) &
                       disp_reg_get(s, DISP_OVL0_2L_OFF + OVL_INTEN);
    qemu_set_irq(s->irq_ovl0_2l, ovl2_st ? 1 : 0);

    uint32_t rdma_st = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_INT_STATUS) &
                       disp_reg_get(s, DISP_RDMA0_OFF + RDMA_INT_ENABLE);
    qemu_set_irq(s->irq_rdma0, rdma_st ? 1 : 0);

    uint32_t dsi_st = (disp_reg_get(s, DISP_DSI0_OFF + DSI_INTSTA) & 0x7fffffffu) &
                      disp_reg_get(s, DISP_DSI0_OFF + DSI_INTEN);
    qemu_set_irq(s->irq_dsi0, dsi_st ? 1 : 0);

    uint32_t mtx_st = disp_reg_get(s, DISP_MUTEX0_OFF + 0x004) &
                      disp_reg_get(s, DISP_MUTEX0_OFF + 0x000);
    qemu_set_irq(s->irq_mutex0, mtx_st ? 1 : 0);
}

/* Convert one pixel from MTK OVL format to host PIXMAN_x8r8g8b8 (0x00RRGGBB) */
static inline uint32_t mtk_decode_pixel(const uint8_t *p, uint32_t fmt,
                                        bool btsw, bool rgb_swap,
                                        bool clrfmt_man, uint8_t *out_alpha)
{
    uint8_t r = 0, g = 0, b = 0, a = 0xff;
    switch (fmt) {
    case 0: { /* RGB565 / BGR565 */
        uint16_t v = p[0] | ((uint16_t)p[1] << 8);
        r = ((v >> 11) & 0x1f) << 3;
        g = ((v >> 5) & 0x3f) << 2;
        b = (v & 0x1f) << 3;
        if (btsw) {
            uint8_t t = r; r = b; b = t;
        }
        break;
    }
    case 1: /* RGB888 / BGR888 */
        if (btsw) {
            r = p[0]; g = p[1]; b = p[2];
        } else {
            b = p[0]; g = p[1]; r = p[2];
        }
        break;
    case 2: /* RGBA8888 (btsw=1) / BGRA8888 (btsw=0) */
        if (btsw) {
            r = p[0]; g = p[1]; b = p[2]; a = p[3];
        } else {
            b = p[0]; g = p[1]; r = p[2]; a = p[3];
        }
        break;
    case 3: /* ARGB/ABGR or premultiplied P* (clrfmt_man=1) from ddp_info.h */
        if (clrfmt_man) {
            if (!btsw && rgb_swap) {        /* UFMT_PRGBA8888: [R,G,B,A] */
                r = p[0]; g = p[1]; b = p[2]; a = p[3];
            } else if (!btsw && !rgb_swap) { /* UFMT_PBGRA8888: [B,G,R,A] */
                b = p[0]; g = p[1]; r = p[2]; a = p[3];
            } else if (btsw && !rgb_swap) {  /* UFMT_PARGB8888: [A,R,G,B] */
                a = p[0]; r = p[1]; g = p[2]; b = p[3];
            } else {                         /* UFMT_PABGR8888: [A,B,G,R] */
                a = p[0]; b = p[1]; g = p[2]; r = p[3];
            }
        } else {
            if (btsw) { /* UFMT_ARGB8888 */
                a = p[0]; r = p[1]; g = p[2]; b = p[3];
            } else {    /* UFMT_ABGR8888 */
                a = p[0]; b = p[1]; g = p[2]; r = p[3];
            }
        }
        break;
    default: /* Default 32-bit BGRA */
        b = p[0]; g = p[1]; r = p[2]; a = p[3];
        break;
    }
    *out_alpha = a;
    return ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
}

static inline uint32_t disp_div255(uint32_t x)
{
    uint32_t t = x + 128u;
    return (t + (t >> 8)) >> 8;
}

typedef struct {
    uint32_t mva_page;
    uint8_t *host_page;
    bool     valid;
} DispM4uPageCache;

static inline void disp_read_mem_fast(uint64_t addr, bool use_m4u,
                                      uint8_t *dst, size_t len,
                                      DispM4uPageCache *pc)
{
    if (!use_m4u) {
        uint8_t *ram = mt6768_ram_direct_ptr(addr, len);
        if (likely(ram != NULL)) {
            memcpy(dst, ram, len);
            return;
        }
        address_space_read(&address_space_memory, addr,
                           MEMTXATTRS_UNSPECIFIED, dst, len);
        return;
    }
    uint32_t mva = (uint32_t)addr;
    while (len > 0) {
        uint32_t off = mva & 0xfffu;
        size_t chunk = MIN(len, (size_t)(0x1000u - off));
        uint32_t page = mva >> 12;
        if (pc && pc->valid && pc->mva_page == page) {
            if (likely(pc->host_page != NULL)) {
                memcpy(dst, pc->host_page + off, chunk);
            } else {
                memset(dst, 0, chunk);
            }
        } else {
            hwaddr pa = 0;
            if (mt6768_m4u_translate(mva, &pa)) {
                uint8_t *ram = mt6768_ram_direct_ptr(pa & ~0xfffULL, 0x1000);
                if (likely(ram != NULL)) {
                    if (pc) {
                        pc->mva_page = page;
                        pc->host_page = ram;
                        pc->valid = true;
                    }
                    memcpy(dst, ram + off, chunk);
                } else {
                    address_space_read(&address_space_memory, pa,
                                       MEMTXATTRS_UNSPECIFIED, dst, chunk);
                }
            } else {
                if (pc) {
                    pc->mva_page = page;
                    pc->host_page = NULL;
                    pc->valid = true;
                }
                memset(dst, 0, chunk);
            }
        }
        mva += (uint32_t)chunk;
        dst += chunk;
        len -= chunk;
    }
}

static void disp_fill_const_layer(uint32_t *dst, uint32_t dst_w, uint32_t dst_h,
                                  uint32_t src_w, uint32_t src_h,
                                  uint32_t ox, uint32_t oy,
                                  uint32_t clr_argb, uint32_t lsrc,
                                  bool alpha_en, uint8_t const_alpha,
                                  bool const_bld)
{
    uint32_t copy_w = (ox < dst_w) ? MIN(src_w, dst_w - ox) : 0;
    uint32_t copy_h = (oy < dst_h) ? MIN(src_h, dst_h - oy) : 0;
    if (copy_w == 0 || copy_h == 0) {
        return;
    }
    uint32_t sr, sg, sb, sa;
    if (lsrc == 2u) { /* OVL_LAYER_SOURCE_DIM: black dim with const_alpha */
        sr = sg = sb = 0;
        sa = alpha_en ? const_alpha : 255u;
    } else {
        sr = (clr_argb >> 16) & 0xffu;
        sg = (clr_argb >> 8) & 0xffu;
        sb = clr_argb & 0xffu;
        if (!alpha_en) {
            sa = 255u;
        } else if (const_bld) {
            sa = const_alpha;
        } else {
            uint32_t ca = (clr_argb >> 24) & 0xffu;
            sa = (ca == 255u) ? const_alpha : disp_div255(ca * const_alpha);
        }
    }
    if (alpha_en && sa == 0) {
        return;
    }
    uint32_t inv = 255u - sa;
    uint32_t solid = (sr << 16) | (sg << 8) | sb;
    uint32_t sr_sa = sr * sa;
    uint32_t sg_sa = sg * sa;
    uint32_t sb_sa = sb * sa;

    for (uint32_t y = 0; y < copy_h; y++) {
        uint32_t *drow = dst + (oy + y) * dst_w + ox;
        if (!alpha_en || sa >= 255u) {
            if (solid == 0) {
                memset(drow, 0, copy_w * 4u);
            } else {
                uint32_t x = 0;
#ifdef __aarch64__
                uint32x4_t vsolid = vdupq_n_u32(solid);
                for (; x + 4u <= copy_w; x += 4u) {
                    vst1q_u32(drow + x, vsolid);
                }
#endif
                for (; x < copy_w; x++) {
                    drow[x] = solid;
                }
            }
        } else {
            for (uint32_t x = 0; x < copy_w; x++) {
                uint32_t bg = drow[x];
                uint32_t r = disp_div255(sr_sa + ((bg >> 16) & 0xffu) * inv);
                uint32_t g = disp_div255(sg_sa + ((bg >> 8) & 0xffu) * inv);
                uint32_t b = disp_div255(sb_sa + (bg & 0xffu) * inv);
                drow[x] = (r << 16) | (g << 8) | b;
            }
        }
    }
}

static void disp_blit_layer(MtkDispState *s, uint32_t *dst, uint32_t dst_w,
                            uint32_t dst_h, uint64_t pa, bool use_m4u,
                            uint32_t src_w, uint32_t src_h, uint32_t pitch,
                            uint32_t ox, uint32_t oy, uint32_t fmt,
                            bool btsw, bool rgb_swap, bool clrfmt_man,
                            bool alpha_en, uint8_t const_alpha,
                            bool const_bld)
{
    uint32_t bpp = (fmt == 0) ? 2 : (fmt == 1) ? 3 : 4;
    if (pitch == 0) {
        pitch = src_w * bpp;
    }
    if (src_w == 0 || src_h == 0 || pitch > 16384 || (!use_m4u && pa < 0x40000000ULL)) {
        return;
    }
    uint32_t copy_w = (ox < dst_w) ? MIN(src_w, dst_w - ox) : 0;
    uint32_t copy_h = (oy < dst_h) ? MIN(src_h, dst_h - oy) : 0;
    if (copy_w == 0 || copy_h == 0) {
        return;
    }
    if (alpha_en && const_alpha == 0) {
        return;
    }
    /* CONST_BLD (OVL_L_PITCH bit 28): ignore per-pixel alpha (treat as 0xff) */
    bool effective_opaque = !alpha_en || (const_bld && const_alpha == 255u);
    bool premul = (fmt == 3 && clrfmt_man) && !const_bld;

    /* Fast classification for 99% of Android layers: 32-bit BGRA or RGBA */
    bool is_bgra = (fmt == 2 && !btsw) ||
                   (fmt == 3 && clrfmt_man && !btsw && !rgb_swap) ||
                   (fmt > 3);
    bool is_rgba = (fmt == 2 && btsw) ||
                   (fmt == 3 && clrfmt_man && !btsw && rgb_swap);
    DispM4uPageCache pc = { 0 };

    if ((is_bgra || is_rgba) && effective_opaque) {
#ifdef __aarch64__
        uint32x4_t vmask = vdupq_n_u32(0x00ffffffu);
        uint8x16_t vzero = vdupq_n_u8(0);
#endif
        for (uint32_t y = 0; y < copy_h; y++) {
            disp_read_mem_fast(pa + (uint64_t)y * pitch, use_m4u, s->row_buf,
                               copy_w * 4u, &pc);
            uint32_t *drow = dst + (oy + y) * dst_w + ox;
            const uint8_t *srow = s->row_buf;
            uint32_t x = 0;
            if (is_bgra) {
#ifdef __aarch64__
                for (; x + 4u <= copy_w; x += 4u) {
                    uint32x4_t v = vld1q_u32((const uint32_t *)(srow + x * 4u));
                    vst1q_u32(drow + x, vandq_u32(v, vmask));
                }
#endif
                for (; x < copy_w; x++) {
                    uint32_t v;
                    memcpy(&v, srow + x * 4u, 4);
                    drow[x] = v & 0x00ffffffu;
                }
            } else { /* RGBA -> host 0x00RRGGBB ([B, G, R, 0]) */
#ifdef __aarch64__
                for (; x + 16u <= copy_w; x += 16u) {
                    uint8x16x4_t px = vld4q_u8(srow + x * 4u);
                    uint8x16x4_t out;
                    out.val[0] = px.val[2]; /* B */
                    out.val[1] = px.val[1]; /* G */
                    out.val[2] = px.val[0]; /* R */
                    out.val[3] = vzero;
                    vst4q_u8((uint8_t *)(drow + x), out);
                }
#endif
                for (; x < copy_w; x++) {
                    const uint8_t *p = srow + x * 4u;
                    drow[x] = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
                }
            }
        }
        return;
    }

    if (is_bgra || is_rgba) {
        /* Alpha-enabled 32-bit BGRA/RGBA fast-path (skips transparent runs, no udiv) */
        const uint32_t ca = const_alpha;
        for (uint32_t y = 0; y < copy_h; y++) {
            disp_read_mem_fast(pa + (uint64_t)y * pitch, use_m4u, s->row_buf,
                               copy_w * 4u, &pc);
            uint32_t *drow = dst + (oy + y) * dst_w + ox;
            const uint32_t *srow32 = (const uint32_t *)s->row_buf;
            for (uint32_t x = 0; x < copy_w; x++) {
                uint32_t raw = srow32[x];
                uint32_t a = const_bld ? 255u : (raw >> 24);
                if (a == 0) {
                    continue;
                }
                uint32_t sr, sg, sb;
                if (is_bgra) {
                    sb = raw & 0xffu;
                    sg = (raw >> 8) & 0xffu;
                    sr = (raw >> 16) & 0xffu;
                } else {
                    sr = raw & 0xffu;
                    sg = (raw >> 8) & 0xffu;
                    sb = (raw >> 16) & 0xffu;
                }
                uint32_t eff_a = (ca == 255u) ? a : disp_div255(a * ca);
                if (eff_a == 0) {
                    continue;
                }
                if (eff_a >= 255u && (!premul || ca == 255u)) {
                    drow[x] = (sr << 16) | (sg << 8) | sb;
                } else {
                    uint32_t bg = drow[x];
                    uint32_t inv = 255u - eff_a;
                    uint32_t r, g, b;
                    if (premul) {
                        if (ca == 255u) {
                            r = MIN(255u, sr + disp_div255(((bg >> 16) & 0xffu) * inv));
                            g = MIN(255u, sg + disp_div255(((bg >> 8) & 0xffu) * inv));
                            b = MIN(255u, sb + disp_div255((bg & 0xffu) * inv));
                        } else {
                            r = MIN(255u, disp_div255(sr * ca + ((bg >> 16) & 0xffu) * inv));
                            g = MIN(255u, disp_div255(sg * ca + ((bg >> 8) & 0xffu) * inv));
                            b = MIN(255u, disp_div255(sb * ca + (bg & 0xffu) * inv));
                        }
                    } else {
                        r = disp_div255(sr * eff_a + ((bg >> 16) & 0xffu) * inv);
                        g = disp_div255(sg * eff_a + ((bg >> 8) & 0xffu) * inv);
                        b = disp_div255(sb * eff_a + (bg & 0xffu) * inv);
                    }
                    drow[x] = (r << 16) | (g << 8) | b;
                }
            }
        }
        return;
    }

    for (uint32_t y = 0; y < copy_h; y++) {
        disp_read_mem_fast(pa + (uint64_t)y * pitch, use_m4u, s->row_buf,
                           copy_w * bpp, &pc);
        uint32_t *drow = dst + (oy + y) * dst_w + ox;
        for (uint32_t x = 0; x < copy_w; x++) {
            uint8_t a = 0xff;
            uint32_t pix = mtk_decode_pixel(s->row_buf + x * bpp, fmt,
                                            btsw, rgb_swap, clrfmt_man, &a);
            if (const_bld) {
                a = 0xff;
            }
            if (effective_opaque) {
                drow[x] = pix;
            } else {
                uint32_t eff_a = disp_div255((uint32_t)a * const_alpha);
                if (eff_a == 0) {
                    continue;
                }
                if (eff_a >= 255 && (!premul || const_alpha == 255)) {
                    drow[x] = pix;
                } else {
                    uint32_t bg = drow[x];
                    uint32_t inv = 255 - eff_a;
                    uint32_t sr = (pix >> 16) & 0xff;
                    uint32_t sg = (pix >> 8) & 0xff;
                    uint32_t sb = pix & 0xff;
                    uint32_t r, g, b;
                    if (premul) {
                        r = MIN(255u, disp_div255(sr * const_alpha + ((bg >> 16) & 0xff) * inv));
                        g = MIN(255u, disp_div255(sg * const_alpha + ((bg >> 8) & 0xff) * inv));
                        b = MIN(255u, disp_div255(sb * const_alpha + (bg & 0xff) * inv));
                    } else {
                        r = disp_div255(sr * eff_a + ((bg >> 16) & 0xff) * inv);
                        g = disp_div255(sg * eff_a + ((bg >> 8) & 0xff) * inv);
                        b = disp_div255(sb * eff_a + (bg & 0xff) * inv);
                    }
                    drow[x] = (r << 16) | (g << 8) | b;
                }
            }
        }
    }
}

static void disp_draw_ext_layer(MtkDispState *s, uint32_t base, int e,
                                uint32_t *dst, uint32_t full_w, uint32_t full_h,
                                bool *drew_any)
{
    uint32_t lcon = disp_reg_get(s, base + OVL_EL_CON(e));
    uint32_t sz = disp_reg_get(s, base + OVL_EL_SRC_SIZE(e));
    uint32_t off = disp_reg_get(s, base + OVL_EL_OFFSET(e));
    uint32_t lw = sz & 0x1fff;
    uint32_t lh = (sz >> 16) & 0x1fff;
    uint32_t lx = off & 0x1fff;
    uint32_t ly = (off >> 16) & 0x1fff;
    uint32_t lsrc = (lcon >> 28) & 0x3;
    bool alpha_en = (lcon >> 8) & 1;
    uint8_t const_alpha = lcon & 0xff;
    uint32_t pitch_reg = disp_reg_get(s, base + OVL_EL_PITCH(e));
    bool const_bld = (pitch_reg >> 28) & 1;
    if (!*drew_any) {
        memset(dst, 0, full_w * full_h * 4);
        *drew_any = true;
    }
    if (lsrc != 0) {
        uint32_t clr = disp_reg_get(s, base + OVL_EL_CLR(e));
        disp_fill_const_layer(dst, full_w, full_h, lw, lh, lx, ly,
                              clr, lsrc, alpha_en, const_alpha, const_bld);
        return;
    }
    uint32_t addr = disp_reg_get(s, base + OVL_EL_ADDR(e));
    if (addr == 0) {
        return;
    }
    uint32_t pitch = pitch_reg & 0xffff;
    uint32_t fmt = (lcon >> 12) & 0xf;
    bool clrfmt_man = (lcon >> 23) & 1;
    bool btsw = (lcon >> 24) & 1;
    bool rgb_swap = (lcon >> 25) & 1;
    disp_blit_layer(s, dst, full_w, full_h, addr, true, lw, lh, pitch,
                    lx, ly, fmt, btsw, rgb_swap, clrfmt_man, alpha_en,
                    const_alpha, const_bld);
}

static bool disp_latch_ovl_frame(MtkDispState *s)
{
    if (!s->fb_full) {
        return false;
    }
    uint32_t full_w = s->width;
    uint32_t full_h = s->height;
    uint32_t *dst = s->fb_full;
    bool drew_any = false;

    /*
     * Composite MT6768 OVL pipeline following hardware cascade bit (SRC_CON[4]
     * BG_IN): normally OVL0_2L (bg_in=0, L0..L1) -> OVL0 (bg_in=1, L0..L3).
     * If OVL0_2L has bg_in=1 and OVL0 has bg_in=0, reverse dynamically.
     */
    static uint32_t ovl_log_cnt;
    uint32_t ovl0_src = disp_reg_get(s, DISP_OVL0_OFF + OVL_SRC_CON);
    uint32_t ovl2_src = disp_reg_get(s, DISP_OVL0_2L_OFF + OVL_SRC_CON);
    bool ovl0_first = ((ovl2_src & 0x10u) != 0) && ((ovl0_src & 0x10u) == 0);
    uint32_t ovl_bases[2] = {
        ovl0_first ? DISP_OVL0_OFF : DISP_OVL0_2L_OFF,
        ovl0_first ? DISP_OVL0_2L_OFF : DISP_OVL0_OFF,
    };
    int ovl_layers[2] = { ovl0_first ? 4 : 2, ovl0_first ? 2 : 4 };
    for (int o = 0; o < 2; o++) {
        uint32_t base = ovl_bases[o];
        if (!(disp_reg_get(s, base + OVL_EN) & 1)) {
            continue;
        }
        uint32_t src_con = disp_reg_get(s, base + OVL_SRC_CON);
        uint32_t ext_con = disp_reg_get(s, base + OVL_DATAPATH_EXT_CON);
        if (!(src_con & 0xf) && !(ext_con & 0x7)) {
            continue;
        }
        uint32_t ext_drawn = 0;
        for (int n = 0; n < ovl_layers[o]; n++) {
            if (src_con & (1u << n)) {
                uint32_t lcon = disp_reg_get(s, base + OVL_L_CON(n));
                uint32_t sz = disp_reg_get(s, base + OVL_L_SRC_SIZE(n));
                uint32_t off = disp_reg_get(s, base + OVL_L_OFFSET(n));
                uint32_t lw = sz & 0x1fff;
                uint32_t lh = (sz >> 16) & 0x1fff;
                uint32_t lx = off & 0x1fff;
                uint32_t ly = (off >> 16) & 0x1fff;
                uint32_t lsrc = (lcon >> 28) & 0x3;
                bool alpha_en = (lcon >> 8) & 1;
                uint8_t const_alpha = lcon & 0xff;
                uint32_t pitch_reg = disp_reg_get(s, base + OVL_L_PITCH(n));
                bool const_bld = (pitch_reg >> 28) & 1;

                if (!drew_any) {
                    uint32_t bg = disp_reg_get(s, base + OVL_ROI_BGCLR) & 0x00ffffffu;
                    if (bg == 0) {
                        memset(dst, 0, full_w * full_h * 4);
                    } else {
                        for (uint32_t i = 0; i < full_w * full_h; i++) {
                            dst[i] = bg;
                        }
                    }
                    drew_any = true;
                }

                if (lsrc != 0) {
                    uint32_t clr = disp_reg_get(s, base + OVL_L_CLR(n));
                    disp_fill_const_layer(dst, full_w, full_h, lw, lh, lx, ly,
                                          clr, lsrc, alpha_en, const_alpha, const_bld);
                } else {
                    uint32_t addr = disp_reg_get(s, base + OVL_L_ADDR(n));
                    if (addr == 0) {
                        addr = disp_reg_get(s, base + OVL_L_ADDR_OLD(n));
                    }
                    if (addr != 0) {
                        uint32_t pitch = pitch_reg & 0xffff;
                        uint32_t fmt = (lcon >> 12) & 0xf;
                        bool clrfmt_man = (lcon >> 23) & 1;
                        bool btsw = (lcon >> 24) & 1;
                        bool rgb_swap = (lcon >> 25) & 1;
                        disp_blit_layer(s, dst, full_w, full_h, addr, true, lw, lh, pitch,
                                        lx, ly, fmt, btsw, rgb_swap, clrfmt_man, alpha_en,
                                        const_alpha, const_bld);
                        static uint32_t last_mva[2][4];
                        if (pitch != 1472 && addr != last_mva[o][n] && ovl_log_cnt < 10) {
                            last_mva[o][n] = addr;
                            ovl_log_cnt++;
                            hwaddr pa = 0;
                            bool ok = mt6768_m4u_translate(addr, &pa);
                            uint32_t nonblack = 0;
                            for (uint32_t i = 0; i < full_w * full_h; i += 16) {
                                if (dst[i] & 0x00ffffffu) {
                                    nonblack++;
                                }
                            }
                            qemu_log_mask(LOG_UNIMP,
                                          "mtk-disp: OVL%d(src=0x%x) L%d mva=0x%08x (m4u=%d pa=0x%" PRIx64
                                          ") %ux%u@(%u,%u) pitch=%u fmt=%u btsw=%d swap=%d aen=%d nonblack16=%u\n",
                                          o, src_con, n, addr, ok, (uint64_t)pa, lw, lh, lx, ly,
                                          pitch, fmt, btsw, rgb_swap, alpha_en, nonblack);
                        }
                    }
                }
            }
            /* Interleave any extended layer EL0..EL2 attached above physical layer n */
            if (ext_con & 0x7u) {
                for (int e = 0; e < 3; e++) {
                    if (!(ext_con & (1u << e)) || (ext_drawn & (1u << e))) {
                        continue;
                    }
                    uint32_t attach = (ext_con >> (16 + e * 4)) & 0xfu;
                    if (attach == (uint32_t)(n + 1)) {
                        disp_draw_ext_layer(s, base, e, dst, full_w, full_h, &drew_any);
                        ext_drawn |= (1u << e);
                    }
                }
            }
        }
        /* Draw any remaining enabled extended layers EL0..EL2 */
        for (int e = 0; e < 3; e++) {
            if (!(ext_con & (1u << e)) || (ext_drawn & (1u << e))) {
                continue;
            }
            disp_draw_ext_layer(s, base, e, dst, full_w, full_h, &drew_any);
        }
    }

    s->ovl_pending = false;
    if (drew_any) {
        s->has_ovl_frame = true;
        s->dirty = true;
    }
    return drew_any;
}

static void disp_composite_frame(MtkDispState *s)
{
    DisplaySurface *surface = qemu_console_surface(s->con);
    if (!surface || !s->fb_full) {
        return;
    }
    uint32_t full_w = s->width;
    uint32_t full_h = s->height;
    uint32_t *dst = s->fb_full;

    /* 1. Retain last latched OVL frame during disp_idlemgr (WDMA0 -> RDMA0
     *    memory mode) while DSI0 is active; clear only when DSI0 is powered off. */
    bool dsi_on = (disp_reg_get(s, DISP_DSI0_OFF + DSI_CON_CTRL) & 0x2) != 0;
    bool drew_any = false;
    if (!dsi_on) {
        s->has_ovl_frame = false;
        s->ovl_pending = false;
        memset(dst, 0, full_w * full_h * 4);
        drew_any = true;
    } else if ((s->ovl_pending && (disp_reg_get(s, DISP_OVL0_OFF + OVL_EN) & 1u)) ||
               !s->has_ovl_frame) {
        drew_any = disp_latch_ovl_frame(s);
        if (!drew_any && s->has_ovl_frame) {
            /* disp_idlemgr disabled OVL and switched to RDMA0 memory-mode copy */
            drew_any = true;
        }
    } else {
        /* Frame already freshly latched into fb_full (e.g. on MUTEX_EN or before disp_idlemgr) */
        s->ovl_pending = false;
        drew_any = true;
    }

    if (!drew_any) {
        uint32_t gcon = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_GLOBAL_CON);
        uint32_t raddr = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_MEM_START_ADDR);
        if ((gcon & 0x3) == 0x3 && raddr != 0) {
            uint32_t rw = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_SIZE_CON_0) & 0x1fff;
            uint32_t rh = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_SIZE_CON_1) & 0xfffff;
            uint32_t pitch = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_MEM_SRC_PITCH) & 0xffff;
            if (rw == 0) rw = full_w;
            if (rh == 0) rh = full_h;
            disp_blit_layer(s, dst, full_w, full_h, raddr, true, rw, rh, pitch,
                            0, 0, 2, false, false, false, false, 0xff, false);
            drew_any = true;
        }
    }

    /* 3. Fallback: direct LK / mtkfb framebuffer at 0x7c000000 (BGRA8888) */
    if (!drew_any) {
        disp_blit_layer(s, dst, full_w, full_h, MT6768_FB_BASE, false, full_w, full_h,
                        full_w * 4, 0, 0, 2, false, false, false, false, 0xff, false);
    }

    /* Downscale 720x1600 -> 360x800 (2x2 box filter) into Cocoa DisplaySurface */
    uint32_t out_w = surface_width(surface);
    uint32_t out_h = surface_height(surface);
    uint32_t *out = surface_data(surface);
    if (out_w * 2 == full_w && out_h * 2 == full_h) {
#ifdef __aarch64__
        uint8x8_t vzero8 = vdup_n_u8(0);
#endif
        for (uint32_t y = 0; y < out_h; y++) {
            const uint32_t *r0 = dst + (y * 2) * full_w;
            const uint32_t *r1 = r0 + full_w;
            uint32_t *drow = out + y * out_w;
            uint32_t x = 0;
#ifdef __aarch64__
            for (; x + 8u <= out_w; x += 8u) {
                uint8x16x4_t a = vld4q_u8((const uint8_t *)(r0 + x * 2u));
                uint8x16x4_t b = vld4q_u8((const uint8_t *)(r1 + x * 2u));
                uint16x8_t sb = vaddq_u16(vpaddlq_u8(a.val[0]), vpaddlq_u8(b.val[0]));
                uint16x8_t sg = vaddq_u16(vpaddlq_u8(a.val[1]), vpaddlq_u8(b.val[1]));
                uint16x8_t sr = vaddq_u16(vpaddlq_u8(a.val[2]), vpaddlq_u8(b.val[2]));
                uint8x8x4_t res;
                res.val[0] = vshrn_n_u16(sb, 2);
                res.val[1] = vshrn_n_u16(sg, 2);
                res.val[2] = vshrn_n_u16(sr, 2);
                res.val[3] = vzero8;
                vst4_u8((uint8_t *)(drow + x), res);
            }
#endif
            for (; x < out_w; x++) {
                uint32_t p00 = r0[x * 2], p01 = r0[x * 2 + 1];
                uint32_t p10 = r1[x * 2], p11 = r1[x * 2 + 1];
                uint32_t r = (((p00 >> 16) & 0xff) + ((p01 >> 16) & 0xff) +
                              ((p10 >> 16) & 0xff) + ((p11 >> 16) & 0xff)) >> 2;
                uint32_t g = (((p00 >> 8) & 0xff) + ((p01 >> 8) & 0xff) +
                              ((p10 >> 8) & 0xff) + ((p11 >> 8) & 0xff)) >> 2;
                uint32_t b = ((p00 & 0xff) + (p01 & 0xff) +
                              (p10 & 0xff) + (p11 & 0xff)) >> 2;
                drow[x] = (r << 16) | (g << 8) | b;
            }
        }
    } else {
        memcpy(out, dst, MIN(out_w * out_h, full_w * full_h) * 4);
    }

    dpy_gfx_update_full(s->con);
}

static void mtk_disp_vsync_cb(void *opaque)
{
    MtkDispState *s = opaque;
    static uint32_t vsync_cnt;
    vsync_cnt++;
    if (vsync_cnt == 60 || vsync_cnt == 600 || vsync_cnt == 1800) {
        qemu_log_mask(LOG_UNIMP,
                      "mtk-disp: vsync #%u rdma_en=0x%x ovl0_en=0x%x src_con=0x%x ovl1_en=0x%x src1=0x%x\n",
                      vsync_cnt,
                      disp_reg_get(s, DISP_RDMA0_OFF + RDMA_INT_ENABLE),
                      disp_reg_get(s, DISP_OVL0_OFF + OVL_EN),
                      disp_reg_get(s, DISP_OVL0_OFF + OVL_SRC_CON),
                      disp_reg_get(s, DISP_OVL0_2L_OFF + OVL_EN),
                      disp_reg_get(s, DISP_OVL0_2L_OFF + OVL_SRC_CON));
    }

    /* Raise RDMA0 VSYNC (frame_start | frame_end | target_line) */
    if (disp_reg_get(s, DISP_RDMA0_OFF + RDMA_INT_ENABLE)) {
        uint32_t st = disp_reg_get(s, DISP_RDMA0_OFF + RDMA_INT_STATUS);
        disp_reg_set(s, DISP_RDMA0_OFF + RDMA_INT_STATUS, st | 0x26);
    }
    /* Raise OVL0 frame-done IRQ if enabled */
    if (disp_reg_get(s, DISP_OVL0_OFF + OVL_INTEN)) {
        uint32_t st = disp_reg_get(s, DISP_OVL0_OFF + OVL_INTSTA);
        disp_reg_set(s, DISP_OVL0_OFF + OVL_INTSTA, st | 0x03);
    }
    /* Raise DSI0 VM_DONE / FRAME_DONE if enabled */
    if (disp_reg_get(s, DISP_DSI0_OFF + DSI_INTEN)) {
        uint32_t st = disp_reg_get(s, DISP_DSI0_OFF + DSI_INTSTA);
        disp_reg_set(s, DISP_DSI0_OFF + DSI_INTSTA, (st & 0x7fffffffu) | 0x18);
    }

    disp_update_irqs(s);
    /* Only poll early-boot LK/mtkfb at 10 Hz before Android OVL takes over;
     * once OVL is active, zero idle re-compositing (saves CPU & battery). */
    if (!s->has_ovl_frame && (++s->vsync_div % 6u) == 0) {
        s->dirty = true;
    }

    timer_mod(s->vsync_timer,
              qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + VSYNC_PERIOD_NS);
}

static uint64_t mtk_disp_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkDispState *s = opaque;
    if (addr >= MT6768_DISPSYS_SIZE) {
        return 0;
    }

    uint32_t blk = addr & ~0xfffu;
    uint32_t reg = addr & 0xfffu;

    if (blk == DISP_OVL0_OFF || blk == DISP_OVL0_2L_OFF) {
        if (reg == 0x200 || reg == 0x240) { /* FLOW_CTRL_DBG: idle */
            return 0x1;
        }
    } else if (blk == DISP_DITHER0_OFF) {
        if (reg == 0x028) { /* DISP_REG_DITHER_OUT_CNT: idle (0x10001) */
            return 0x10001u;
        }
    } else if (blk == DISP_DSI0_OFF) {
        if (reg == DSI_STATUS) {
            return 0; /* Not busy */
        }
        if (reg == DSI_INTSTA) {
            return disp_reg_get(s, addr) & 0x7fffffffu; /* Never BUSY (bit 31) */
        }
        if (reg >= 0x160 && reg <= 0x184) { /* DSI_STATE_DBG0..8: idle */
            return 0x1;
        }
    }

    return disp_reg_get(s, addr);
}

static void mtk_disp_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    MtkDispState *s = opaque;
    if (addr >= MT6768_DISPSYS_SIZE) {
        return;
    }

    uint32_t v = (uint32_t)val;
    uint32_t blk = addr & ~0xfffu;
    uint32_t reg = addr & 0xfffu;

    if (blk == DISP_OVL0_OFF || blk == DISP_OVL0_2L_OFF) {
        if (reg == OVL_INTSTA) {
            /* MTK DDP clears INTSTA by writing 0 or ~mask */
            uint32_t cur = disp_reg_get(s, addr);
            disp_reg_set(s, addr, v == 0 ? 0 : (cur & v));
            disp_update_irqs(s);
            return;
        }
        uint32_t cur = disp_reg_get(s, addr);
        bool is_disable = (reg == OVL_SRC_CON && (cur & 0xfu) && !(v & 0xfu)) ||
                          (reg == OVL_EN && (cur & 1u) && !(v & 1u));
        /* Latch active OVL frame ONCE right BEFORE disp_idlemgr disables OVL */
        if (is_disable) {
            if (s->ovl_pending && (disp_reg_get(s, DISP_OVL0_OFF + OVL_EN) & 1u)) {
                disp_latch_ovl_frame(s);
            }
            disp_reg_set(s, addr, v);
            s->ovl_pending = false;
            return;
        }
        disp_reg_set(s, addr, v);
        if (reg == OVL_INTEN) {
            disp_update_irqs(s);
            return;
        }
        /* Shadow register update only — defer composite until atomic commit! */
        if (v != cur || reg == OVL_SRC_CON || reg == OVL_EN ||
            (reg >= 0xf40 && reg <= 0xfbc)) {
            s->ovl_pending = true;
            s->dirty = true;
        }
        return;
    }

    if (blk == DISP_RDMA0_OFF) {
        if (reg == RDMA_INT_STATUS) {
            uint32_t cur = disp_reg_get(s, addr);
            disp_reg_set(s, addr, v == 0 ? 0 : (cur & v));
            disp_update_irqs(s);
            return;
        }
        if (reg == RDMA_GLOBAL_CON) {
            /* Mirror SOFT_RESET (bit 4) into RESET_STATE (bits 8..10):
             * MT6768 ddp_rdma_ex polls 0x400 while SOFT_RESET=1, then 0x100 when cleared. */
            v = (v & ~0x700u) | ((v & 0x10u) ? 0x400u : 0x100u);
        }
        disp_reg_set(s, addr, v);
        if (reg == RDMA_INT_ENABLE) {
            disp_update_irqs(s);
            return;
        }
        if (!s->has_ovl_frame) {
            s->dirty = true;
        }
        return;
    }

    if (blk == DISP_DSI0_OFF) {
        if (reg == DSI_INTSTA) {
            uint32_t cur = disp_reg_get(s, addr);
            disp_reg_set(s, addr, v == 0 ? 0 : (cur & v));
            disp_update_irqs(s);
            return;
        }
        uint32_t cur = disp_reg_get(s, addr);
        disp_reg_set(s, addr, v);
        if (reg == DSI_CON_CTRL && ((cur ^ v) & 0x2u)) {
            s->dirty = true;
        }
        if (reg == DSI_START && v) {
            uint32_t st = disp_reg_get(s, DISP_DSI0_OFF + DSI_INTSTA);
            if (v & 1) {
                st |= 0x1a; /* CMD_DONE | VM_DONE | FRAME_DONE */
            }
            if (v & (1u << 16)) {
                st |= (1u << 6); /* SLEEPOUT_DONE */
            }
            disp_reg_set(s, DISP_DSI0_OFF + DSI_INTSTA, st);
            disp_update_irqs(s);
        } else if (reg == DSI_INTEN) {
            disp_update_irqs(s);
        }
        return;
    }

    if (blk == DISP_MUTEX0_OFF || blk == DISP_MM_MUTEX_OFF) {
        if (reg == 0x004) { /* INTSTA clear */
            uint32_t cur = disp_reg_get(s, addr);
            disp_reg_set(s, addr, v == 0 ? 0 : (cur & v));
            disp_update_irqs(s);
            return;
        }
        disp_reg_set(s, addr, v);
        if (reg >= 0x020 && (reg & 0x1f) == 0 && (v & 1)) {
            /* MUTEX_EN set: GCE CMDQ atomic commit strobe — latch atomically ONCE */
            if (s->ovl_pending && (disp_reg_get(s, DISP_OVL0_OFF + OVL_EN) & 1u)) {
                disp_latch_ovl_frame(s);
            }
            s->dirty = true;
        }
        return;
    }

    /* MMSYS_CONFIG clock gate SET/CLR (0x104 SET, 0x108 CLR -> 0x100 CON0) */
    if (blk == DISP_MMSYS_OFF) {
        if (reg == 0x104) {
            disp_reg_set(s, 0x100, disp_reg_get(s, 0x100) | v);
            return;
        }
        if (reg == 0x108) {
            disp_reg_set(s, 0x100, disp_reg_get(s, 0x100) & ~v);
            return;
        }
        if (reg == 0x114) {
            disp_reg_set(s, 0x110, disp_reg_get(s, 0x110) | v);
            return;
        }
        if (reg == 0x118) {
            disp_reg_set(s, 0x110, disp_reg_get(s, 0x110) & ~v);
            return;
        }
    }

    disp_reg_set(s, addr, v);
}

static const MemoryRegionOps mtk_disp_ops = {
    .read = mtk_disp_read,
    .write = mtk_disp_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 4 },
};

static void mtk_disp_gfx_invalidate(void *opaque)
{
    MtkDispState *s = opaque;
    s->dirty = true;
}

static void mtk_disp_gfx_update(void *opaque)
{
    MtkDispState *s = opaque;
    if (!s->dirty) {
        return;
    }
    s->dirty = false;
    disp_composite_frame(s);
}

static const GraphicHwOps mtk_disp_gfx_ops = {
    .invalidate = mtk_disp_gfx_invalidate,
    .gfx_update = mtk_disp_gfx_update,
};

static int mtk_disp_post_load(void *opaque, int version_id)
{
    MtkDispState *s = opaque;
    s->dirty = true;
    disp_update_irqs(s);
    return 0;
}

static const VMStateDescription vmstate_mtk_disp = {
    .name = "mtk-dispsys",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = mtk_disp_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_VBUFFER_UINT32(regs, MtkDispState, 1, NULL, regs_bytes),
        VMSTATE_VBUFFER_UINT32(fb_full, MtkDispState, 1, NULL, fb_bytes),
        VMSTATE_BOOL(has_ovl_frame, MtkDispState),
        VMSTATE_UINT32(vsync_div, MtkDispState),
        VMSTATE_TIMER_PTR(vsync_timer, MtkDispState),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_disp_init(MemoryRegion *sysmem, DeviceState *gic)
{
    MtkDispState *s = g_new0(MtkDispState, 1);
    s->regs_bytes = MT6768_DISPSYS_SIZE;
    s->regs = g_malloc0(s->regs_bytes);
    s->row_buf = g_malloc0(16384);
    s->width = MT6768_DISP_WIDTH;
    s->height = MT6768_DISP_HEIGHT;
    s->fb_bytes = s->width * s->height * 4;
    s->fb_full = g_malloc0(s->fb_bytes);
    s->dirty = true;

    s->irq_mutex0  = qdev_get_gpio_in(gic, MT6768_IRQ_MUTEX0);
    s->irq_ovl0    = qdev_get_gpio_in(gic, MT6768_IRQ_OVL0);
    s->irq_ovl0_2l = qdev_get_gpio_in(gic, MT6768_IRQ_OVL0_2L);
    s->irq_rdma0   = qdev_get_gpio_in(gic, MT6768_IRQ_RDMA0);
    s->irq_wdma0   = qdev_get_gpio_in(gic, MT6768_IRQ_WDMA0);
    s->irq_dsi0    = qdev_get_gpio_in(gic, MT6768_IRQ_DSI0);

    /* Default DSI0 video burst mode & RDMA0 720x1600 as LK leaves it */
    disp_reg_set(s, DISP_DSI0_OFF + DSI_MODE_CTRL, 3); /* BURST_VDO_MODE */
    disp_reg_set(s, DISP_DSI0_OFF + DSI_CON_CTRL, 2);  /* DSI_EN */
    disp_reg_set(s, DISP_RDMA0_OFF + RDMA_SIZE_CON_0, s->width);
    disp_reg_set(s, DISP_RDMA0_OFF + RDMA_SIZE_CON_1, s->height);
    disp_reg_set(s, DISP_OVL0_OFF + OVL_ROI_SIZE,
                 (s->height << 16) | s->width);

    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_disp_ops, s, "mtk-dispsys",
                          MT6768_DISPSYS_SIZE);
    memory_region_add_subregion(sysmem, MT6768_DISPSYS_BASE, mr);

    /* Attach native QEMU graphic console (360x800 compact 9:20 phone window, 2x2 downscale) */
    s->con = graphic_console_init(NULL, 0, &mtk_disp_gfx_ops, s);
    qemu_console_resize(s->con, s->width / 2, s->height / 2);

    /* 60 Hz VSYNC timer */
    s->vsync_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, mtk_disp_vsync_cb, s);
    timer_mod(s->vsync_timer,
              qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + VSYNC_PERIOD_NS);

    vmstate_register_any(NULL, &vmstate_mtk_disp, s);
}
