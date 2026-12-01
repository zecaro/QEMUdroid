/*
 * ARM Mali-G52 MC2 (Bifrost v7) Geometry, Tiler & Rasterizer Pipeline
 *
 * Implements Bifrost v7 (genxml/v7.xml):
 *   - Attribute / Varying table resolution (1D, POT/NPOT/Modulus instancing)
 *   - Vertex shader output address & format conversion (LEA_ATTR / ST_CVT)
 *   - Standalone MALI_JOB_VERTEX execution (Invocation + Draw)
 *   - Render-pass execution for MALI_JOB_IDVS & MALI_JOB_TILER draws:
 *     per-draw vertex caching, primitive assembly (TRIANGLES, TRIANGLE_STRIP,
 *     TRIANGLE_FAN, POLYGON, QUADS), top-left edge-function rasterization,
 *     perspective-correct & flat varying interpolation, optional depth test,
 *     fragment shader dispatch, and RT load/clear/writeback.
 */

#ifndef MALI_EMU_DYLIB
#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/rcu.h"
#endif
#include "mt6768_mali_gpu.h"
#include <math.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#endif

/* Safety limits to prevent malformed guest descriptors from hanging QEMU */
#define MALI_MAX_FB_DIM         4096u
#define MALI_MAX_INDICES        65536u
#define MALI_MAX_VERTEX_INVOC   65536u

/* Bifrost v7 Attribute Types (v7.xml) */
#define MALI_ATTR_TYPE_1D                   1u
#define MALI_ATTR_TYPE_1D_POT_DIV           2u
#define MALI_ATTR_TYPE_1D_MODULUS           3u
#define MALI_ATTR_TYPE_1D_NPOT_DIV          4u
#define MALI_ATTR_TYPE_3D_LINEAR            5u
#define MALI_ATTR_TYPE_3D_INTERLEAVED       6u
#define MALI_ATTR_TYPE_1D_PRIM_IDX          7u
#define MALI_ATTR_TYPE_1D_POT_DIV_WR        10u
#define MALI_ATTR_TYPE_1D_MODULUS_WR        11u
#define MALI_ATTR_TYPE_1D_NPOT_DIV_WR       12u
#define MALI_ATTR_TYPE_CONTINUATION         32u

/* Bifrost v7 Format codes (bits 12..19 of 22-bit Pixel Format) */
#define MALI_FMT_RGB10_A2_UI    71u
#define MALI_FMT_A2_BGR10_UI    72u
#define MALI_FMT_RGB10_A2_I     73u
#define MALI_FMT_A2_BGR10_I     74u
#define MALI_FMT_SNAP4          94u
#define MALI_FMT_CONSTANT       95u
#define MALI_FMT_R8_SNORM       99u
#define MALI_FMT_R16_SNORM      100u
#define MALI_FMT_RG8_SNORM      107u
#define MALI_FMT_RG16_SNORM     108u
#define MALI_FMT_RGB8_SNORM     115u
#define MALI_FMT_RGB16_SNORM    116u
#define MALI_FMT_RGBA8_SNORM    123u
#define MALI_FMT_RGBA16_SNORM   124u
#define MALI_FMT_R8UI           131u
#define MALI_FMT_R16UI          132u
#define MALI_FMT_R32UI          133u
#define MALI_FMT_RG8UI          139u
#define MALI_FMT_RG16UI         140u
#define MALI_FMT_RG32UI         141u
#define MALI_FMT_RGB8UI         147u
#define MALI_FMT_RGB16UI        148u
#define MALI_FMT_RGB32UI        149u
#define MALI_FMT_RGBA8UI        155u
#define MALI_FMT_RGBA16UI       156u
#define MALI_FMT_RGBA32UI       157u
#define MALI_FMT_R8_UNORM       163u
#define MALI_FMT_R16_UNORM      164u
#define MALI_FMT_R32F           167u
#define MALI_FMT_RG8_UNORM      171u
#define MALI_FMT_RG16_UNORM     172u
#define MALI_FMT_RG32F          175u
#define MALI_FMT_RGB8_UNORM     179u
#define MALI_FMT_RGB16_UNORM    180u
#define MALI_FMT_RGB32F         183u
#define MALI_FMT_RGBA8_UNORM    187u
#define MALI_FMT_RGBA16_UNORM   188u
#define MALI_FMT_RGBA32F        191u
#define MALI_FMT_R8I            195u
#define MALI_FMT_R16I           196u
#define MALI_FMT_R32I           197u
#define MALI_FMT_R16F           199u
#define MALI_FMT_RG8I           203u
#define MALI_FMT_RG16I          204u
#define MALI_FMT_RG32I          205u
#define MALI_FMT_RG16F          207u
#define MALI_FMT_RGB8I          211u
#define MALI_FMT_RGB16I         212u
#define MALI_FMT_RGB32I         213u
#define MALI_FMT_RGB16F         215u
#define MALI_FMT_RGBA8I         219u
#define MALI_FMT_RGBA16I        220u
#define MALI_FMT_RGBA32I        221u
#define MALI_FMT_RGBA16F        223u
#define MALI_FMT_SNAP4_V        230u
#define MALI_FMT_R32F_RTZ       231u
#define MALI_FMT_RG32F_RTZ      239u
#define MALI_FMT_RGB32F_RTZ     247u
#define MALI_FMT_RGBA32F_RTZ    255u

/* Bifrost v7 RGB Component Order values */
#define MALI_ORDER_RGBA         0u
#define MALI_ORDER_GRBA         2u
#define MALI_ORDER_BGRA         4u
#define MALI_ORDER_ARGB         8u
#define MALI_ORDER_AGRB         10u
#define MALI_ORDER_ABGR         12u

/* Bifrost v7 Register File Format (Internal Conversion bits 24..26) */
#define MALI_ICVT_REGFMT_F16    0u
#define MALI_ICVT_REGFMT_F32    1u
#define MALI_ICVT_REGFMT_I32    2u
#define MALI_ICVT_REGFMT_U32    3u
#define MALI_ICVT_REGFMT_I16    4u
#define MALI_ICVT_REGFMT_U16    5u

/* Bifrost v7 Compare Func */
#define MALI_FUNC_NEVER         0u
#define MALI_FUNC_LESS          1u
#define MALI_FUNC_EQUAL         2u
#define MALI_FUNC_LEQUAL        3u
#define MALI_FUNC_GREATER       4u
#define MALI_FUNC_NOTEQUAL      5u
#define MALI_FUNC_GEQUAL        6u
#define MALI_FUNC_ALWAYS        7u

/* Active draw's DCD offset_start & instance_size (for Attribute 1D indexing) */
static int32_t  g_cur_offset_start;
static uint32_t g_cur_instance_size = 1;

/* =========================================================================
 * Low-level Bit / Float16 / Descriptor Helpers
 * ========================================================================= */
static inline uint64_t rd64(const uint32_t *w, unsigned idx)
{
    return (uint64_t)w[idx] | ((uint64_t)w[idx + 1] << 32);
}

static inline uint32_t f32_to_u32(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t decode_padded(uint32_t b)
{
    uint32_t shift = b & 0x1fu;
    uint32_t odd = (b >> 5) & 0x7u;
    return (2u * odd + 1u) << shift;
}

static inline uint32_t extract_bits(uint32_t word, uint32_t lo, uint32_t hi)
{
    if (lo >= 32 || hi <= lo) {
        return 0;
    }
    uint32_t w = hi - lo;
    if (w >= 32) {
        return word >> lo;
    }
    return (word >> lo) & ((1u << w) - 1u);
}

static inline uint16_t f32_to_f16(float f)
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf = (__fp16)f;
    uint16_t h;
    memcpy(&h, &hf, sizeof(h));
    return h;
#else
    uint32_t x = f32_to_u32(f);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;

    if (((x >> 23) & 0xffu) == 0xffu) {
        /* Inf or NaN */
        if (mant == 0) {
            return sign | 0x7c00u;
        }
        return sign | 0x7c00u | (uint16_t)((mant >> 13) ? (mant >> 13) : 1u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant = (mant | 0x800000u) >> (1 - exp);
        /* Round to nearest even */
        uint32_t round_bit = 1u << 12;
        if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
            mant += round_bit;
        }
        return sign | (uint16_t)(mant >> 13);
    }
    if (exp >= 31) {
        return sign | 0x7c00u;
    }
    /* Normal number: round to nearest even */
    uint32_t round_bit = 1u << 12;
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
        mant += round_bit;
        if (mant & 0x800000u) {
            mant = 0;
            exp++;
            if (exp >= 31) {
                return sign | 0x7c00u;
            }
        }
    }
    return sign | (uint16_t)((exp << 10) | (mant >> 13));
#endif
}

static inline float f16_to_f32(uint16_t h)
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf;
    memcpy(&hf, &h, sizeof(hf));
    return (float)hf;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;

    if (exp == 0) {
        if (mant == 0) {
            return u32_to_f32(sign);
        }
        /* Subnormal */
        exp = 127 - 14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x3ffu;
        return u32_to_f32(sign | (exp << 23) | (mant << 13));
    }
    if (exp == 31) {
        return u32_to_f32(sign | 0x7f800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 127 - 15) << 23) | (mant << 13));
#endif
}

static inline float clampf_01(float x)
{
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x >= 1.0f) {
        return 1.0f;
    }
    return x;
}

static inline float clampf_snorm(float x)
{
    if (!(x > -1.0f)) {
        return -1.0f;
    }
    if (x >= 1.0f) {
        return 1.0f;
    }
    return x;
}

static uint32_t infer_regfmt_from_pixel_fmt(uint32_t pixel_fmt, bool allow_f16)
{
    uint32_t fmt = (pixel_fmt >> 12) & 0xffu;
    switch (fmt) {
    case MALI_FMT_R16F:
    case MALI_FMT_RG16F:
    case MALI_FMT_RGB16F:
    case MALI_FMT_RGBA16F:
        return allow_f16 ? MALI_REGFMT_F16 : MALI_REGFMT_F32;

    case MALI_FMT_RGB10_A2_UI:
    case MALI_FMT_A2_BGR10_UI:
    case MALI_FMT_R8UI:
    case MALI_FMT_R16UI:
    case MALI_FMT_R32UI:
    case 138u: /* RG4UI */
    case MALI_FMT_RG8UI:
    case MALI_FMT_RG16UI:
    case MALI_FMT_RG32UI:
    case MALI_FMT_RGB8UI:
    case MALI_FMT_RGB16UI:
    case MALI_FMT_RGB32UI:
    case 153u: /* RGBA2UI */
    case 154u: /* RGBA4UI */
    case MALI_FMT_RGBA8UI:
    case MALI_FMT_RGBA16UI:
    case MALI_FMT_RGBA32UI:
        return MALI_REGFMT_U32;

    case MALI_FMT_RGB10_A2_I:
    case MALI_FMT_A2_BGR10_I:
    case MALI_FMT_R8I:
    case MALI_FMT_R16I:
    case MALI_FMT_R32I:
    case 202u: /* RG4I */
    case MALI_FMT_RG8I:
    case MALI_FMT_RG16I:
    case MALI_FMT_RG32I:
    case MALI_FMT_RGB8I:
    case MALI_FMT_RGB16I:
    case MALI_FMT_RGB32I:
    case 217u: /* RGBA2I */
    case 218u: /* RGBA4I */
    case MALI_FMT_RGBA8I:
    case MALI_FMT_RGBA16I:
    case MALI_FMT_RGBA32I:
        return MALI_REGFMT_S32;

    default:
        return MALI_REGFMT_F32;
    }
}

static uint64_t read_tls_base(MtkMaliState *s, unsigned as_nr,
                              uint64_t thread_storage_va)
{
    uint64_t ls_va = thread_storage_va & ~1ULL;
    if (!ls_va) {
        return 0;
    }
    uint32_t ls[8] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, ls_va, ls, sizeof(ls))) {
        return 0;
    }
    return rd64(ls, 2);
}

/* =========================================================================
 * Attribute / Varying Descriptor Address Resolution
 * ========================================================================= */
typedef struct {
    uint32_t buf_idx;
    bool     offset_en;
    uint32_t pixel_fmt;
    int32_t  offset;
} MaliAttrDesc;

static bool read_attr_desc(MtkMaliState *s, unsigned as_nr,
                           uint64_t attrs_va, uint32_t attr_idx,
                           MaliAttrDesc *out)
{
    if (!attrs_va) {
        return false;
    }
    uint32_t w[2] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, attrs_va + (uint64_t)attr_idx * 8u,
                             w, sizeof(w))) {
        return false;
    }
    out->buf_idx   = w[0] & 0x1ffu;
    out->offset_en = ((w[0] >> 9) & 1u) != 0;
    out->pixel_fmt = (w[0] >> 10) & 0x3fffffu;
    out->offset    = (int32_t)w[1];
    return true;
}

static bool resolve_attr_va(MtkMaliState *s, unsigned as_nr,
                            uint64_t attr_bufs_va, const MaliAttrDesc *attr,
                            uint32_t vtx_id, uint32_t inst_id,
                            int32_t offset_start, uint32_t inst_size,
                            uint64_t *out_va)
{
    if (!attr_bufs_va) {
        return false;
    }
    uint32_t ab[4] = { 0 };
    uint64_t ab_va = attr_bufs_va + (uint64_t)attr->buf_idx * 16u;
    if (!mt6768_mali_va_read(s, as_nr, ab_va, ab, sizeof(ab))) {
        return false;
    }

    uint64_t q0 = rd64(ab, 0);
    uint32_t type = (uint32_t)(q0 & 0x3fu);
    uint64_t ptr = q0 & 0x00ffffffffffffc0ULL;
    uint32_t div_byte = (uint32_t)((q0 >> 56) & 0xffu);
    uint32_t stride = ab[2];
    uint32_t size = ab[3];

    if (type == 0 || ptr == 0) {
        return false;
    }

    int64_t elem_idx = 0;
    switch (type) {
    case MALI_ATTR_TYPE_1D:
        elem_idx = (int64_t)vtx_id
                 + (attr->offset_en ? (int64_t)offset_start : 0)
                 + (int64_t)inst_id * (int64_t)(inst_size ? inst_size : 1u);
        break;

    case MALI_ATTR_TYPE_1D_POT_DIV:
    case MALI_ATTR_TYPE_1D_POT_DIV_WR: {
        uint32_t shift = div_byte & 0x1fu;
        elem_idx = (int64_t)(inst_id >> shift);
        break;
    }

    case MALI_ATTR_TYPE_1D_MODULUS:
    case MALI_ATTR_TYPE_1D_MODULUS_WR: {
        uint32_t mod = decode_padded(div_byte);
        int64_t base_idx = (int64_t)vtx_id
                         + (attr->offset_en ? (int64_t)offset_start : 0);
        if (base_idx < 0) {
            base_idx = 0;
        }
        elem_idx = (mod > 0) ? (base_idx % (int64_t)mod) : base_idx;
        break;
    }

    case MALI_ATTR_TYPE_1D_NPOT_DIV:
    case MALI_ATTR_TYPE_1D_NPOT_DIV_WR: {
        uint32_t cont[4] = { 0 };
        uint32_t divisor = 1;
        if (mt6768_mali_va_read(s, as_nr, ab_va + 16u, cont, sizeof(cont)) &&
            cont[3] != 0) {
            divisor = cont[3];
        }
        elem_idx = (int64_t)(inst_id / divisor);
        break;
    }

    case MALI_ATTR_TYPE_3D_LINEAR:
    case MALI_ATTR_TYPE_3D_INTERLEAVED:
    case MALI_ATTR_TYPE_1D_PRIM_IDX:
    default:
        elem_idx = (int64_t)vtx_id;
        break;
    }

    if (elem_idx < 0) {
        return false;
    }

    int64_t byte_off = elem_idx * (int64_t)stride + (int64_t)attr->offset;
    if (byte_off < 0) {
        return false;
    }
    if (size > 0 && (uint64_t)byte_off >= (uint64_t)size) {
        return false;
    }

    *out_va = ptr + (uint64_t)byte_off;
    return true;
}

static void pack_regs_from_decoded(uint32_t reg_fmt, const float f[4],
                                   const uint32_t u[4], uint32_t out_regs[4])
{
    switch (reg_fmt) {
    case MALI_REGFMT_F16:
        out_regs[0] = (uint32_t)f32_to_f16(f[0])
                    | ((uint32_t)f32_to_f16(f[1]) << 16);
        out_regs[1] = (uint32_t)f32_to_f16(f[2])
                    | ((uint32_t)f32_to_f16(f[3]) << 16);
        out_regs[2] = 0;
        out_regs[3] = 0;
        break;
    case MALI_REGFMT_S32:
    case MALI_REGFMT_U32:
        out_regs[0] = u[0];
        out_regs[1] = u[1];
        out_regs[2] = u[2];
        out_regs[3] = u[3];
        break;
    case MALI_REGFMT_F32:
    default:
        out_regs[0] = f32_to_u32(f[0]);
        out_regs[1] = f32_to_u32(f[1]);
        out_regs[2] = f32_to_u32(f[2]);
        out_regs[3] = f32_to_u32(f[3]);
        break;
    }
}

/* =========================================================================
 * Export 1: mali_raster_load_attr (LD_ATTR / LD_ATTR_IMM)
 * ========================================================================= */
void mali_raster_load_attr(MaliDrawCtx *ctx, uint32_t attr_idx,
                           uint32_t vtx_id, uint32_t inst_id,
                           uint32_t vecsize, uint32_t fmt, uint32_t out_regs[4])
{
    (void)vecsize;
    out_regs[0] = out_regs[1] = out_regs[2] = out_regs[3] = 0;
    if (!ctx || !ctx->mali) {
        return;
    }

    MaliAttrDesc attr;
    if (!read_attr_desc(ctx->mali, ctx->as_nr, ctx->attrs_va, attr_idx, &attr)) {
        return;
    }

    float f[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    uint32_t u[4] = { 0, 0, 0, 1 };
    uint32_t fmt_code = (attr.pixel_fmt >> 12) & 0xffu;

    if (fmt_code != MALI_FMT_CONSTANT) {
        uint64_t va = 0;
        if (!resolve_attr_va(ctx->mali, ctx->as_nr, ctx->attr_bufs_va, &attr,
                             vtx_id, inst_id, g_cur_offset_start,
                             g_cur_instance_size, &va)) {
            return;
        }
        uint32_t bpp = mali_mem_pixel_fmt_bpp(attr.pixel_fmt);
        if (bpp == 0) {
            return;
        }
        if (bpp > 16u) {
            bpp = 16u;
        }
        uint8_t raw[16] = { 0 };
        if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, raw, bpp)) {
            return;
        }
        mali_mem_decode_pixel_fmt(attr.pixel_fmt, raw, f, u);
    }

    uint32_t reg_fmt = (fmt == MALI_REGFMT_AUTO)
                     ? infer_regfmt_from_pixel_fmt(attr.pixel_fmt, false)
                     : fmt;
    pack_regs_from_decoded(reg_fmt, f, u, out_regs);
}

/* =========================================================================
 * Export 2: mali_raster_lea_attr (LEA_ATTR / LEA_ATTR_IMM)
 * ========================================================================= */
void mali_raster_lea_attr(MaliDrawCtx *ctx, uint32_t attr_idx,
                          uint32_t vtx_id, uint32_t inst_id,
                          uint32_t reg_fmt, uint32_t out_regs[3])
{
    out_regs[0] = out_regs[1] = out_regs[2] = 0;
    if (!ctx || !ctx->mali) {
        return;
    }

    /*
     * On Bifrost v7, vertex-shader LEA_ATTR_IMM defaults to the secondary
     * attribute table (Varyings / Varying buffers). Fall back to primary
     * Attributes if Varyings is unbound.
     */
    uint64_t table_attrs = ctx->vars_va ? ctx->vars_va : ctx->attrs_va;
    uint64_t table_bufs  = ctx->var_bufs_va ? ctx->var_bufs_va : ctx->attr_bufs_va;

    MaliAttrDesc attr;
    if (!read_attr_desc(ctx->mali, ctx->as_nr, table_attrs, attr_idx, &attr)) {
        return;
    }

    uint64_t va = 0;
    if (!resolve_attr_va(ctx->mali, ctx->as_nr, table_bufs, &attr,
                         vtx_id, inst_id, g_cur_offset_start,
                         g_cur_instance_size, &va)) {
        return;
    }

    uint32_t icvt_regfmt = (reg_fmt == MALI_REGFMT_AUTO)
        ? infer_regfmt_from_pixel_fmt(attr.pixel_fmt, true)
        : (reg_fmt & 0x7u);
    /* Internal Conversion: bits 0..21 = Pixel Format, bits 24..26 = Register Format */
    uint32_t fmt_desc = (attr.pixel_fmt & 0x3fffffu) | ((icvt_regfmt & 0x7u) << 24);

    out_regs[0] = (uint32_t)(va & 0xffffffffULL);
    out_regs[1] = (uint32_t)(va >> 32);
    out_regs[2] = fmt_desc;
}

/* =========================================================================
 * Export 3: mali_raster_st_cvt (ST_CVT)
 * ========================================================================= */
static void reorder_store_channels(uint32_t comp_order,
                                   const float in_f[4], const uint32_t in_u[4],
                                   float out_f[4], uint32_t out_u[4])
{
    static const uint8_t map_rgba[4] = { 0, 1, 2, 3 };
    static const uint8_t map_grba[4] = { 1, 0, 2, 3 };
    static const uint8_t map_bgra[4] = { 2, 1, 0, 3 };
    static const uint8_t map_argb[4] = { 3, 0, 1, 2 };
    static const uint8_t map_agrb[4] = { 3, 1, 0, 2 };
    static const uint8_t map_abgr[4] = { 3, 2, 1, 0 };
    const uint8_t *m = map_rgba;

    switch (comp_order) {
    case MALI_ORDER_GRBA: m = map_grba; break;
    case MALI_ORDER_BGRA: m = map_bgra; break;
    case MALI_ORDER_ARGB: m = map_argb; break;
    case MALI_ORDER_AGRB: m = map_agrb; break;
    case MALI_ORDER_ABGR: m = map_abgr; break;
    default:              m = map_rgba; break;
    }
    for (int i = 0; i < 4; i++) {
        out_f[i] = in_f[m[i]];
        out_u[i] = in_u[m[i]];
    }
}

void mali_raster_st_cvt(MaliDrawCtx *ctx, uint64_t addr, uint32_t fmt_desc,
                        uint32_t vecsize, const uint32_t in_regs[4])
{
    if (!ctx || !ctx->mali) {
        return;
    }

    /* Bifrost ST_CVT encodes 2-bit vecsize as 0..3 (1..4 components) */
    uint32_t ncomps = (vecsize < 4u) ? (vecsize + 1u) : 4u;
    uint32_t reg_fmt = (fmt_desc != 0) ? ((fmt_desc >> 24) & 0x7u)
                                       : MALI_ICVT_REGFMT_F32;

    float fv[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    uint32_t uv[4] = { 0, 0, 0, 0 };

    switch (reg_fmt) {
    case MALI_ICVT_REGFMT_F16:
        fv[0] = f16_to_f32((uint16_t)(in_regs[0] & 0xffffu));
        fv[1] = f16_to_f32((uint16_t)(in_regs[0] >> 16));
        fv[2] = f16_to_f32((uint16_t)(in_regs[1] & 0xffffu));
        fv[3] = f16_to_f32((uint16_t)(in_regs[1] >> 16));
        for (int i = 0; i < 4; i++) {
            uv[i] = (uint32_t)(int32_t)fv[i];
        }
        break;
    case MALI_ICVT_REGFMT_I32:
        for (int i = 0; i < 4; i++) {
            uv[i] = in_regs[i];
            fv[i] = (float)(int32_t)in_regs[i];
        }
        break;
    case MALI_ICVT_REGFMT_U32:
        for (int i = 0; i < 4; i++) {
            uv[i] = in_regs[i];
            fv[i] = (float)in_regs[i];
        }
        break;
    case MALI_ICVT_REGFMT_I16: {
        int16_t s16[4] = {
            (int16_t)(in_regs[0] & 0xffffu),
            (int16_t)(in_regs[0] >> 16),
            (int16_t)(in_regs[1] & 0xffffu),
            (int16_t)(in_regs[1] >> 16),
        };
        for (int i = 0; i < 4; i++) {
            uv[i] = (uint32_t)(int32_t)s16[i];
            fv[i] = (float)s16[i];
        }
        break;
    }
    case MALI_ICVT_REGFMT_U16: {
        uint16_t u16[4] = {
            (uint16_t)(in_regs[0] & 0xffffu),
            (uint16_t)(in_regs[0] >> 16),
            (uint16_t)(in_regs[1] & 0xffffu),
            (uint16_t)(in_regs[1] >> 16),
        };
        for (int i = 0; i < 4; i++) {
            uv[i] = (uint32_t)u16[i];
            fv[i] = (float)u16[i];
        }
        break;
    }
    case MALI_ICVT_REGFMT_F32:
    default:
        for (int i = 0; i < 4; i++) {
            fv[i] = u32_to_f32(in_regs[i]);
            uv[i] = in_regs[i];
        }
        break;
    }

    /* Capture direct IDVS / Position shader write to preloaded r58:r59 */
    if (ctx->pos_write_va && addr == ctx->pos_write_va) {
        ctx->out_pos[0] = fv[0];
        ctx->out_pos[1] = fv[1];
        ctx->out_pos[2] = fv[2];
        ctx->out_pos[3] = (ncomps >= 4u) ? fv[3] : 1.0f;
        ctx->out_pos_written = true;
    }

    if (!addr || (addr & ~0xffffffffULL) == 0x00dead0000000000ULL) {
        return;
    }

    uint32_t comp_order = fmt_desc & 0xfffu;
    uint32_t mem_fmt = (fmt_desc >> 12) & 0xffu;
    float sf[4];
    uint32_t su[4];
    reorder_store_channels(comp_order, fv, uv, sf, su);

    uint8_t buf[16] = { 0 };
    uint32_t store_bytes = 0;
    uint32_t ch = 0;

    switch (mem_fmt) {
    case MALI_FMT_SNAP4:
    case MALI_FMT_SNAP4_V:
    case MALI_FMT_RGBA32F:
    case MALI_FMT_RGBA32F_RTZ:
        ch = 4;
        goto store_f32;
    case MALI_FMT_RGB32F:
    case MALI_FMT_RGB32F_RTZ:
        ch = 3;
        goto store_f32;
    case MALI_FMT_RG32F:
    case MALI_FMT_RG32F_RTZ:
        ch = 2;
        goto store_f32;
    case MALI_FMT_R32F:
    case MALI_FMT_R32F_RTZ:
        ch = 1;
    store_f32:
        for (uint32_t i = 0; i < ch; i++) {
            uint32_t bits = f32_to_u32(sf[i]);
            memcpy(buf + i * 4u, &bits, 4u);
        }
        store_bytes = ch * 4u;
        break;

    case MALI_FMT_RGBA16F: ch = 4; goto store_f16;
    case MALI_FMT_RGB16F:  ch = 3; goto store_f16;
    case MALI_FMT_RG16F:   ch = 2; goto store_f16;
    case MALI_FMT_R16F:    ch = 1;
    store_f16:
        for (uint32_t i = 0; i < ch; i++) {
            uint16_t h = f32_to_f16(sf[i]);
            memcpy(buf + i * 2u, &h, 2u);
        }
        store_bytes = ch * 2u;
        break;

    case MALI_FMT_RGBA8_UNORM: ch = 4; goto store_unorm8;
    case MALI_FMT_RGB8_UNORM:  ch = 3; goto store_unorm8;
    case MALI_FMT_RG8_UNORM:   ch = 2; goto store_unorm8;
    case MALI_FMT_R8_UNORM:    ch = 1;
    store_unorm8:
        for (uint32_t i = 0; i < ch; i++) {
            buf[i] = (uint8_t)(clampf_01(sf[i]) * 255.0f + 0.5f);
        }
        store_bytes = ch;
        break;

    case MALI_FMT_RGBA16_UNORM: ch = 4; goto store_unorm16;
    case MALI_FMT_RGB16_UNORM:  ch = 3; goto store_unorm16;
    case MALI_FMT_RG16_UNORM:   ch = 2; goto store_unorm16;
    case MALI_FMT_R16_UNORM:    ch = 1;
    store_unorm16:
        for (uint32_t i = 0; i < ch; i++) {
            uint16_t v = (uint16_t)(clampf_01(sf[i]) * 65535.0f + 0.5f);
            memcpy(buf + i * 2u, &v, 2u);
        }
        store_bytes = ch * 2u;
        break;

    case MALI_FMT_RGBA8_SNORM: ch = 4; goto store_snorm8;
    case MALI_FMT_RGB8_SNORM:  ch = 3; goto store_snorm8;
    case MALI_FMT_RG8_SNORM:   ch = 2; goto store_snorm8;
    case MALI_FMT_R8_SNORM:    ch = 1;
    store_snorm8:
        for (uint32_t i = 0; i < ch; i++) {
            int8_t v = (int8_t)lrintf(clampf_snorm(sf[i]) * 127.0f);
            buf[i] = (uint8_t)v;
        }
        store_bytes = ch;
        break;

    case MALI_FMT_RGBA16_SNORM: ch = 4; goto store_snorm16;
    case MALI_FMT_RGB16_SNORM:  ch = 3; goto store_snorm16;
    case MALI_FMT_RG16_SNORM:   ch = 2; goto store_snorm16;
    case MALI_FMT_R16_SNORM:    ch = 1;
    store_snorm16:
        for (uint32_t i = 0; i < ch; i++) {
            int16_t v = (int16_t)lrintf(clampf_snorm(sf[i]) * 32767.0f);
            memcpy(buf + i * 2u, &v, 2u);
        }
        store_bytes = ch * 2u;
        break;

    case MALI_FMT_RGBA32UI:
    case MALI_FMT_RGBA32I: ch = 4; goto store_u32;
    case MALI_FMT_RGB32UI:
    case MALI_FMT_RGB32I:  ch = 3; goto store_u32;
    case MALI_FMT_RG32UI:
    case MALI_FMT_RG32I:   ch = 2; goto store_u32;
    case MALI_FMT_R32UI:
    case MALI_FMT_R32I:    ch = 1;
    store_u32:
        for (uint32_t i = 0; i < ch; i++) {
            memcpy(buf + i * 4u, &su[i], 4u);
        }
        store_bytes = ch * 4u;
        break;

    case MALI_FMT_RGBA16UI:
    case MALI_FMT_RGBA16I: ch = 4; goto store_u16;
    case MALI_FMT_RGB16UI:
    case MALI_FMT_RGB16I:  ch = 3; goto store_u16;
    case MALI_FMT_RG16UI:
    case MALI_FMT_RG16I:   ch = 2; goto store_u16;
    case MALI_FMT_R16UI:
    case MALI_FMT_R16I:    ch = 1;
    store_u16:
        for (uint32_t i = 0; i < ch; i++) {
            uint16_t v = (uint16_t)su[i];
            memcpy(buf + i * 2u, &v, 2u);
        }
        store_bytes = ch * 2u;
        break;

    case MALI_FMT_RGBA8UI:
    case MALI_FMT_RGBA8I: ch = 4; goto store_u8;
    case MALI_FMT_RGB8UI:
    case MALI_FMT_RGB8I:  ch = 3; goto store_u8;
    case MALI_FMT_RG8UI:
    case MALI_FMT_RG8I:   ch = 2; goto store_u8;
    case MALI_FMT_R8UI:
    case MALI_FMT_R8I:    ch = 1;
    store_u8:
        for (uint32_t i = 0; i < ch; i++) {
            buf[i] = (uint8_t)su[i];
        }
        store_bytes = ch;
        break;

    default:
        /* Fallback: direct raw store based on register format and vecsize */
        if (reg_fmt == MALI_ICVT_REGFMT_F16 ||
            reg_fmt == MALI_ICVT_REGFMT_I16 ||
            reg_fmt == MALI_ICVT_REGFMT_U16) {
            store_bytes = ncomps * 2u;
            memcpy(buf, in_regs, store_bytes);
        } else {
            store_bytes = ncomps * 4u;
            memcpy(buf, in_regs, store_bytes);
        }
        break;
    }

    if (store_bytes > 0) {
        mt6768_mali_va_write(ctx->mali, ctx->as_nr, addr, buf, store_bytes);
    }
}

/* =========================================================================
 * Export 4: mali_raster_load_var (LD_VAR / LD_VAR_FLAT / LD_VAR_IMM)
 * ========================================================================= */
void mali_raster_load_var(MaliDrawCtx *ctx, uint32_t var_idx, bool flat,
                          uint32_t vecsize, uint32_t reg_fmt,
                          uint32_t out_regs[4])
{
    (void)vecsize;
    out_regs[0] = out_regs[1] = out_regs[2] = out_regs[3] = 0;
    if (!ctx || var_idx >= MALI_MAX_VARYINGS) {
        return;
    }

    uint32_t eff_fmt = reg_fmt;
    if (eff_fmt == MALI_REGFMT_AUTO) {
        MaliAttrDesc desc;
        if (ctx->mali && ctx->vars_va &&
            read_attr_desc(ctx->mali, ctx->as_nr, ctx->vars_va, var_idx, &desc)) {
            eff_fmt = infer_regfmt_from_pixel_fmt(desc.pixel_fmt, true);
        } else {
            eff_fmt = MALI_REGFMT_F32;
        }
    }

    const float *fv = flat ? ctx->var_flat[var_idx] : ctx->var_interp[var_idx];
    const uint32_t *uv = ctx->var_flat_u32[var_idx];
    pack_regs_from_decoded(eff_fmt, fv, uv, out_regs);
}

/* =========================================================================
 * Export 5: mali_raster_exec_vertex (MALI_JOB_VERTEX, type = 5)
 * ========================================================================= */
void mali_raster_exec_vertex(MtkMaliState *s, unsigned as_nr, uint64_t jc)
{
    if (!s || !jc) {
        return;
    }

    /* Compute/Vertex Job layout (v7.xml): Header@0, Invocation@32, Params@40, Draw@64 */
    uint32_t job[48] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, jc, job, sizeof(job))) {
        return;
    }

    /* Decode Invocation @ +32 (job[8..9]) */
    uint32_t inv0 = job[8];
    uint32_t inv1 = job[9];
    uint32_t sy_sh  = inv1 & 0x1fu;
    uint32_t sz_sh  = (inv1 >> 5) & 0x1fu;
    uint32_t wgx_sh = (inv1 >> 10) & 0x3fu;
    uint32_t wgy_sh = (inv1 >> 16) & 0x3fu;
    uint32_t wgz_sh = (inv1 >> 22) & 0x3fu;

    uint32_t size_x   = extract_bits(inv0, 0, sy_sh) + 1u;
    uint32_t size_y   = extract_bits(inv0, sy_sh, sz_sh) + 1u;
    uint32_t size_z   = extract_bits(inv0, sz_sh, wgx_sh) + 1u;
    uint32_t groups_x = extract_bits(inv0, wgx_sh, wgy_sh) + 1u;
    uint32_t groups_y = extract_bits(inv0, wgy_sh, wgz_sh) + 1u;
    uint32_t groups_z = extract_bits(inv0, wgz_sh, 32u) + 1u;

    uint64_t vtx_cnt64  = (uint64_t)size_x * size_y * size_z * groups_x * groups_y;
    uint64_t inst_cnt64 = (uint64_t)groups_z;
    if (vtx_cnt64 == 0 || inst_cnt64 == 0) {
        return;
    }
    uint32_t vtx_count  = (uint32_t)MIN(vtx_cnt64, (uint64_t)MALI_MAX_VERTEX_INVOC);
    uint32_t inst_count = (uint32_t)MIN(inst_cnt64, 256ULL);

    /* Draw @ +64 (job[16..47]) */
    const uint32_t *d = &job[16];
    uint32_t dcd_flags    = d[0];
    int32_t  offset_start = (int32_t)d[1];
    uint32_t inst_size    = decode_padded((dcd_flags >> 16) & 0xffu);
    uint64_t pos_va       = rd64(d, 4);
    uint64_t state_va     = rd64(d, 14);
    if (!state_va) {
        return;
    }

    uint32_t v_rsd[16] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, state_va, v_rsd, sizeof(v_rsd))) {
        return;
    }
    uint64_t shader_va = rd64(v_rsd, 0) & ~0xfULL;
    if (!shader_va) {
        return;
    }

    MaliDrawCtx vctx;
    memset(&vctx, 0, sizeof(vctx));
    vctx.mali               = s;
    vctx.as_nr              = as_nr;
    vctx.ubos_va            = rd64(d, 6);
    vctx.ubo_count          = v_rsd[4] & 0xffu;
    vctx.textures_va        = rd64(d, 8);
    vctx.texture_count      = (v_rsd[2] >> 16) & 0xffffu;
    vctx.samplers_va        = rd64(d, 10);
    vctx.sampler_count      = v_rsd[2] & 0xffffu;
    vctx.push_uniforms_va   = rd64(d, 12);
    vctx.push_uniform_count = (v_rsd[12] >> 15) & 0x7fu;
    vctx.attr_bufs_va       = rd64(d, 16);
    vctx.attrs_va           = rd64(d, 18);
    vctx.attr_count         = v_rsd[3] & 0xffffu;
    vctx.var_bufs_va        = rd64(d, 20);
    vctx.vars_va            = rd64(d, 22);
    vctx.var_count          = (v_rsd[3] >> 16) & 0xffffu;
    vctx.tls_va             = read_tls_base(s, as_nr, rd64(d, 28));

    uint32_t pos_stride = (dcd_flags & 1u) ? 16u : 12u;
    uint32_t total_ran = 0;

    g_cur_offset_start  = offset_start;
    g_cur_instance_size = inst_size;
    mali_mem_invalidate_caches();
    mali_bifrost_invalidate_shaders();

    for (uint32_t inst = 0; inst < inst_count && total_ran < MALI_MAX_VERTEX_INVOC; inst++) {
        for (uint32_t v = 0; v < vtx_count && total_ran < MALI_MAX_VERTEX_INVOC; v++) {
            vctx.vertex_id = v;
            vctx.instance_id = inst;
            vctx.out_pos_written = false;
            if (pos_va) {
                uint64_t slot = (uint64_t)inst * inst_size + v;
                vctx.pos_write_va = pos_va + slot * pos_stride;
            } else {
                vctx.pos_write_va = 0;
            }
            mali_bifrost_run_shader(&vctx, shader_va, false, v_rsd);
            total_ran++;
        }
    }

    g_cur_offset_start  = 0;
    g_cur_instance_size = 1;
}

/* =========================================================================
 * Export 5b: mali_raster_exec_compute (MALI_JOB_COMPUTE, type = 4)
 * ========================================================================= */
#define MALI_MAX_COMPUTE_INVOC  (1024u * 1024u)
static uint32_t g_compute_log_count;

void mali_raster_exec_compute(MtkMaliState *s, unsigned as_nr, uint64_t jc)
{
    if (!s || !jc) {
        return;
    }

    /* Compute Job layout (v7.xml): Header@0, Invocation@32, Params@40, Draw@64 */
    uint32_t job[48] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, jc, job, sizeof(job))) {
        return;
    }

    /* Decode Invocation @ +32 (job[8..9]) */
    uint32_t inv0 = job[8];
    uint32_t inv1 = job[9];
    uint32_t sy_sh  = inv1 & 0x1fu;
    uint32_t sz_sh  = (inv1 >> 5) & 0x1fu;
    uint32_t wgx_sh = (inv1 >> 10) & 0x3fu;
    uint32_t wgy_sh = (inv1 >> 16) & 0x3fu;
    uint32_t wgz_sh = (inv1 >> 22) & 0x3fu;

    uint32_t size_x   = extract_bits(inv0, 0, sy_sh) + 1u;
    uint32_t size_y   = extract_bits(inv0, sy_sh, sz_sh) + 1u;
    uint32_t size_z   = extract_bits(inv0, sz_sh, wgx_sh) + 1u;
    uint32_t groups_x = extract_bits(inv0, wgx_sh, wgy_sh) + 1u;
    uint32_t groups_y = extract_bits(inv0, wgy_sh, wgz_sh) + 1u;
    uint32_t groups_z = extract_bits(inv0, wgz_sh, 32u) + 1u;

    /* Draw @ +64 (job[16..47]) */
    const uint32_t *d = &job[16];
    uint64_t state_va = rd64(d, 14);
    if (!state_va) {
        return;
    }

    uint32_t c_rsd[16] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, state_va, c_rsd, sizeof(c_rsd))) {
        return;
    }
    uint64_t shader_va = rd64(c_rsd, 0) & ~0xfULL;
    if (!shader_va) {
        return;
    }

    if (g_compute_log_count < 15u) {
        g_compute_log_count++;
        qemu_log_mask(LOG_UNIMP,
                      "mali-compute: #%u AS%u wg=(%u,%u,%u) local=(%u,%u,%u) "
                      "shader=0x%" PRIx64 " tex=%u ubo=%u\n",
                      g_compute_log_count, as_nr,
                      groups_x, groups_y, groups_z, size_x, size_y, size_z,
                      shader_va, (c_rsd[2] >> 16) & 0xffffu, c_rsd[4] & 0xffu);
    }

    MaliDrawCtx cctx;
    memset(&cctx, 0, sizeof(cctx));
    cctx.mali               = s;
    cctx.as_nr              = as_nr;
    cctx.is_compute         = true;
    cctx.ubos_va            = rd64(d, 6);
    cctx.ubo_count          = c_rsd[4] & 0xffu;
    cctx.textures_va        = rd64(d, 8);
    cctx.texture_count      = (c_rsd[2] >> 16) & 0xffffu;
    cctx.samplers_va        = rd64(d, 10);
    cctx.sampler_count      = c_rsd[2] & 0xffffu;
    cctx.push_uniforms_va   = rd64(d, 12);
    cctx.push_uniform_count = (c_rsd[12] >> 15) & 0x7fu;
    cctx.attr_bufs_va       = rd64(d, 16);
    cctx.attrs_va           = rd64(d, 18);
    cctx.attr_count         = c_rsd[3] & 0xffffu;
    cctx.var_bufs_va        = rd64(d, 20);
    cctx.vars_va            = rd64(d, 22);
    cctx.var_count          = (c_rsd[3] >> 16) & 0xffffu;
    cctx.tls_va             = read_tls_base(s, as_nr, rd64(d, 28));

    mali_mem_invalidate_caches();
    mali_bifrost_invalidate_shaders();

    uint32_t total_ran = 0;
    for (uint32_t wz = 0; wz < groups_z && total_ran < MALI_MAX_COMPUTE_INVOC; wz++) {
        for (uint32_t wy = 0; wy < groups_y && total_ran < MALI_MAX_COMPUTE_INVOC; wy++) {
            for (uint32_t wx = 0; wx < groups_x && total_ran < MALI_MAX_COMPUTE_INVOC; wx++) {
                cctx.wg_id[0] = wx;
                cctx.wg_id[1] = wy;
                cctx.wg_id[2] = wz;
                for (uint32_t lz = 0; lz < size_z && total_ran < MALI_MAX_COMPUTE_INVOC; lz++) {
                    for (uint32_t ly = 0; ly < size_y && total_ran < MALI_MAX_COMPUTE_INVOC; ly++) {
                        for (uint32_t lx = 0; lx < size_x && total_ran < MALI_MAX_COMPUTE_INVOC; lx++) {
                            cctx.local_id[0]  = lx;
                            cctx.local_id[1]  = ly;
                            cctx.local_id[2]  = lz;
                            cctx.global_id[0] = wx * size_x + lx;
                            cctx.global_id[1] = wy * size_y + ly;
                            cctx.global_id[2] = wz * size_z + lz;
                            mali_bifrost_run_shader(&cctx, shader_va, false, c_rsd);
                            total_ran++;
                        }
                    }
                }
            }
        }
    }

    mali_mem_invalidate_caches();
}

/* =========================================================================
 * Per-Draw Compact Vertex Cache (O(1) hash lookup by vertex_id)
 * ========================================================================= */
typedef struct {
    uint32_t vtx_id;
    float    pos[4];
    float    var_f[MALI_MAX_VARYINGS][4];
    uint32_t var_u[MALI_MAX_VARYINGS][4];
    uint16_t var_valid_mask;
    bool     valid;
} MaliCachedVertex;

typedef struct {
    MaliCachedVertex *verts;
    uint32_t          count;
    uint32_t          cap;
    int32_t          *ht_slots; /* -1 = empty, else index into verts[] */
    uint32_t          ht_mask;
} MaliVertexCache;

static void vcache_init(MaliVertexCache *vc, uint32_t max_verts)
{
    uint32_t ht_size = 16;
    while (ht_size < max_verts * 2u) {
        ht_size <<= 1;
    }
    vc->verts = g_new0(MaliCachedVertex, max_verts);
    vc->count = 0;
    vc->cap = max_verts;
    vc->ht_slots = g_new(int32_t, ht_size);
    for (uint32_t i = 0; i < ht_size; i++) {
        vc->ht_slots[i] = -1;
    }
    vc->ht_mask = ht_size - 1u;
}

static void vcache_free(MaliVertexCache *vc)
{
    g_free(vc->verts);
    g_free(vc->ht_slots);
    vc->verts = NULL;
    vc->ht_slots = NULL;
    vc->count = 0;
    vc->cap = 0;
}

static MaliCachedVertex *vcache_get_or_alloc(MaliVertexCache *vc,
                                             uint32_t vtx_id,
                                             bool *is_new)
{
    uint32_t h = (vtx_id * 2654435761u) & vc->ht_mask;
    while (true) {
        int32_t slot = vc->ht_slots[h];
        if (slot < 0) {
            if (vc->count >= vc->cap) {
                *is_new = false;
                return NULL;
            }
            int32_t idx = (int32_t)vc->count++;
            vc->ht_slots[h] = idx;
            MaliCachedVertex *v = &vc->verts[idx];
            v->vtx_id = vtx_id;
            v->valid = false;
            *is_new = true;
            return v;
        }
        if (vc->verts[slot].vtx_id == vtx_id) {
            *is_new = false;
            return &vc->verts[slot];
        }
        h = (h + 1u) & vc->ht_mask;
    }
}

static bool eval_depth_func(uint32_t func, float z, float ref)
{
    switch (func) {
    case MALI_FUNC_NEVER:    return false;
    case MALI_FUNC_LESS:     return z < ref;
    case MALI_FUNC_EQUAL:    return z == ref;
    case MALI_FUNC_LEQUAL:   return z <= ref;
    case MALI_FUNC_GREATER:  return z > ref;
    case MALI_FUNC_NOTEQUAL: return z != ref;
    case MALI_FUNC_GEQUAL:   return z >= ref;
    case MALI_FUNC_ALWAYS:
    default:                 return true;
    }
}

/* =========================================================================
 * Helper: Populate a single cached vertex (IDVS VS + Position + Varyings)
 * ========================================================================= */
static void populate_vertex(MtkMaliState *s, unsigned as_nr,
                            const MaliQueuedDraw *d,
                            bool run_idvs_vs,
                            MaliDrawCtx *vctx,
                            uint64_t v_shader_va, const uint32_t v_rsd[16],
                            uint64_t v_sec_shader_va, const uint32_t sec_rsd[16],
                            uint64_t pos_base_va, bool four_comp,
                            uint32_t frag_var_count,
                            const MaliAttrDesc var_descs[MALI_MAX_VARYINGS],
                            const bool var_desc_ok[MALI_MAX_VARYINGS],
                            int32_t offset_start, uint32_t inst_size,
                            uint32_t inst_id,
                            MaliCachedVertex *cv)
{
    uint32_t vtx_id = cv->vtx_id;
    uint32_t pos_stride = four_comp ? 16u : 12u;
    uint64_t slot = (uint64_t)inst_id * inst_size + vtx_id;

    cv->pos[0] = 0.0f;
    cv->pos[1] = 0.0f;
    cv->pos[2] = 0.0f;
    cv->pos[3] = 1.0f;
    cv->var_valid_mask = 0;

    bool got_pos = false;
    if (run_idvs_vs) {
        vctx->vertex_id = vtx_id;
        vctx->instance_id = inst_id;
        vctx->out_pos_written = false;
        vctx->pos_write_va = pos_base_va
            ? (pos_base_va + slot * pos_stride)
            : (0x00dead0000000000ULL + slot * 16ULL);

        g_cur_offset_start  = offset_start;
        g_cur_instance_size = inst_size;

        vctx->push_uniform_count = (v_rsd[12] >> 15) & 0x7fu;
        mali_bifrost_run_shader(vctx, v_shader_va, false, v_rsd);

        if (v_sec_shader_va) {
            vctx->push_uniform_count = (sec_rsd[12] >> 15) & 0x7fu;
            mali_bifrost_run_shader(vctx, v_sec_shader_va, false, sec_rsd);
        }

        g_cur_offset_start  = 0;
        g_cur_instance_size = 1;

        if (vctx->out_pos_written) {
            cv->pos[0] = vctx->out_pos[0];
            cv->pos[1] = vctx->out_pos[1];
            cv->pos[2] = vctx->out_pos[2];
            cv->pos[3] = four_comp ? vctx->out_pos[3] : 1.0f;
            got_pos = true;
        }
    }

    if (!got_pos && pos_base_va) {
        uint32_t pw[4] = { 0, 0, 0, 0x3f800000u };
        if (mt6768_mali_va_read(s, as_nr,
                                pos_base_va + slot * pos_stride,
                                pw, pos_stride)) {
            cv->pos[0] = u32_to_f32(pw[0]);
            cv->pos[1] = u32_to_f32(pw[1]);
            cv->pos[2] = u32_to_f32(pw[2]);
            cv->pos[3] = four_comp ? u32_to_f32(pw[3]) : 1.0f;
            got_pos = true;
        }
    }

    if (!isfinite(cv->pos[3]) || fabsf(cv->pos[3]) < 1e-12f) {
        cv->pos[3] = 1.0f;
    }

    /* Read per-vertex varyings from Fragment DCD's Varying buffers */
    uint64_t var_bufs_va = d->var_bufs_va ? d->var_bufs_va : d->v_var_bufs_va;
    for (uint32_t k = 0; k < frag_var_count; k++) {
        cv->var_f[k][0] = 0.0f;
        cv->var_f[k][1] = 0.0f;
        cv->var_f[k][2] = 0.0f;
        cv->var_f[k][3] = 1.0f;
        cv->var_u[k][0] = 0;
        cv->var_u[k][1] = 0;
        cv->var_u[k][2] = 0;
        cv->var_u[k][3] = 1;

        if (!var_desc_ok[k]) {
            continue;
        }
        uint32_t fmt_code = (var_descs[k].pixel_fmt >> 12) & 0xffu;
        if (fmt_code == MALI_FMT_CONSTANT) {
            cv->var_valid_mask |= (uint16_t)(1u << k);
            continue;
        }
        uint64_t va = 0;
        if (!resolve_attr_va(s, as_nr, var_bufs_va, &var_descs[k],
                             vtx_id, inst_id, offset_start, inst_size, &va)) {
            continue;
        }
        uint32_t bpp = mali_mem_pixel_fmt_bpp(var_descs[k].pixel_fmt);
        if (bpp == 0) {
            continue;
        }
        if (bpp > 16u) {
            bpp = 16u;
        }
        uint8_t raw[16] = { 0 };
        if (mt6768_mali_va_read(s, as_nr, va, raw, bpp)) {
            mali_mem_decode_pixel_fmt(var_descs[k].pixel_fmt, raw,
                                      cv->var_f[k], cv->var_u[k]);
            cv->var_valid_mask |= (uint16_t)(1u << k);
        }
    }

    cv->valid = got_pos;
}

/* =========================================================================
 * Multi-Threaded Scanline Rasterizer Worker Pool (P-Core Aware POSIX pthreads)
 * ========================================================================= */
#define MALI_RASTER_BG_WORKERS  10u /* + calling thread = up to 11 P-cores (leaves headroom for HVF + Cocoa) */

/* Persistent scratch buffers reused across passes (avoids 4.6MB mmap/munmap per pass!) */
static uint32_t *g_rt_scratch[MALI_MAX_RTS];
static size_t    g_rt_scratch_cap[MALI_MAX_RTS];
static uint8_t  *g_dirty_scratch[MALI_MAX_RTS];
static size_t    g_dirty_scratch_cap[MALI_MAX_RTS];
static float    *g_depth_scratch;
static size_t    g_depth_scratch_cap;

static uint32_t *mali_acquire_rt_buf(uint32_t rt, size_t pixels)
{
    if (g_rt_scratch_cap[rt] < pixels) {
        free(g_rt_scratch[rt]);
        g_rt_scratch[rt] = NULL;
        size_t bytes = pixels * sizeof(uint32_t);
        size_t aligned = (bytes + 16383u) & ~(size_t)16383u;
        void *p = NULL;
        if (posix_memalign(&p, 16384u, aligned) != 0 || !p) {
            p = malloc(aligned);
        }
        g_rt_scratch[rt] = (uint32_t *)p;
        g_rt_scratch_cap[rt] = p ? (aligned / sizeof(uint32_t)) : 0;
    }
    return g_rt_scratch[rt];
}

static uint8_t *mali_acquire_dirty_buf(uint32_t rt, size_t tiles)
{
    if (g_dirty_scratch_cap[rt] < tiles) {
        g_free(g_dirty_scratch[rt]);
        g_dirty_scratch[rt] = g_new(uint8_t, tiles);
        g_dirty_scratch_cap[rt] = tiles;
    }
    memset(g_dirty_scratch[rt], 0, tiles);
    return g_dirty_scratch[rt];
}

static float *mali_acquire_depth_buf(size_t pixels)
{
    if (g_depth_scratch_cap < pixels) {
        g_free(g_depth_scratch);
        g_depth_scratch = g_new(float, pixels);
        g_depth_scratch_cap = pixels;
    }
    return g_depth_scratch;
}

typedef struct {
    const MaliDrawCtx      *base_ctx;
    const uint32_t         *f_rsd;
    uint64_t                frag_shader_va;
    const void             *frag_sh_handle;
    const MaliCachedVertex *v0;
    const MaliCachedVertex *v1;
    const MaliCachedVertex *v2;
    uint32_t                frag_var_count;
    int                     tx0;
    int                     tx1;
    int                     ty0;
    bool                    inc0;
    bool                    inc1;
    bool                    inc2;
    float                   inv_area;
    float                   z0;
    float                   z1;
    float                   z2;
    float                   iw0;
    float                   iw1;
    float                   iw2;
    bool                    affine_w;
    float                   e0_row0;
    float                   e1_row0;
    float                   e2_row0;
    float                   de0_dx;
    float                   de0_dy;
    float                   de1_dx;
    float                   de1_dy;
    float                   de2_dx;
    float                   de2_dy;
    uint32_t                sample_mask;
    bool                    use_depth;
    uint32_t                depth_func;
    bool                    depth_write;
    float                  *depth_buf;
    uint32_t                num_rows;
    uint32_t                next_row;
    uint64_t                frags_shaded;
    uint32_t                rt_dirty_mask;
    uint8_t                *rt_dirty_tiles[MALI_MAX_RTS];
    uint32_t                tiles_x;
} MaliRasterJob;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    uint32_t        num_workers;
    pthread_t       tids[MALI_RASTER_BG_WORKERS];
    bool            initialized;
    bool            shutdown;
    uint64_t        job_gen;
    uint32_t        active_workers;
    MaliRasterJob  *cur_job;
} MaliRasterPool;

static MaliRasterPool g_raster_pool = {
    .lock    = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static void rasterize_scanline(MaliDrawCtx *fctx, const MaliRasterJob *job,
                               uint32_t row_idx, uint64_t *frags_out,
                               uint32_t *dirty_mask_out)
{
    int py = job->ty0 + (int)row_idx;
    float rf = (float)row_idx;
    float e0 = job->e0_row0 + rf * job->de0_dy;
    float e1 = job->e1_row0 + rf * job->de1_dy;
    float e2 = job->e2_row0 + rf * job->de2_dy;

    uint32_t fb_w = fctx->fb_width;
    uint32_t rt_count = fctx->rt_count;
    size_t row_off = (size_t)py * fb_w;
    bool entered = false;

    for (int px = job->tx0; px <= job->tx1; px++) {
        bool in0 = job->inc0 ? (e0 >= 0.0f) : (e0 > 0.0f);
        bool in1 = job->inc1 ? (e1 >= 0.0f) : (e1 > 0.0f);
        bool in2 = job->inc2 ? (e2 >= 0.0f) : (e2 > 0.0f);

        if (in0 && in1 && in2) {
            entered = true;
            float b0 = e0 * job->inv_area;
            float b1 = e1 * job->inv_area;
            float b2 = e2 * job->inv_area;
            float fz = b0 * job->z0 + b1 * job->z1 + b2 * job->z2;
            size_t pix_off = row_off + (size_t)px;

            if (job->use_depth && job->depth_buf) {
                if (!eval_depth_func(job->depth_func, fz,
                                     job->depth_buf[pix_off])) {
                    goto next_pixel;
                }
            }

            float inv_w, pw0, pw1, pw2;
            if (job->affine_w) {
                inv_w = 1.0f;
                pw0 = b0;
                pw1 = b1;
                pw2 = b2;
            } else {
                pw0 = b0 * job->iw0;
                pw1 = b1 * job->iw1;
                pw2 = b2 * job->iw2;
                inv_w = pw0 + pw1 + pw2;
                float inv_pw = (fabsf(inv_w) > 1e-12f) ? (1.0f / inv_w) : 1.0f;
                pw0 *= inv_pw;
                pw1 *= inv_pw;
                pw2 *= inv_pw;
            }

            for (uint32_t k = 0; k < job->frag_var_count; k++) {
                for (int c = 0; c < 4; c++) {
                    fctx->var_interp[k][c] = pw0 * job->v0->var_f[k][c]
                                           + pw1 * job->v1->var_f[k][c]
                                           + pw2 * job->v2->var_f[k][c];
                }
            }

            fctx->px = (uint32_t)px;
            fctx->py = (uint32_t)py;
            fctx->frag_z = fz;
            fctx->frag_w = inv_w;
            fctx->coverage = job->sample_mask;
            fctx->discarded = false;
            for (uint32_t r = 0; r < rt_count; r++) {
                fctx->out_rt_written[r] = false;
            }

            if (job->frag_sh_handle) {
                mali_bifrost_run_shader_handle(fctx, job->frag_sh_handle, true, job->f_rsd);
            } else {
                mali_bifrost_run_shader(fctx, job->frag_shader_va, true, job->f_rsd);
            }
            (*frags_out)++;

            if (!fctx->discarded) {
                if (job->use_depth && job->depth_write && job->depth_buf) {
                    job->depth_buf[pix_off] = fz;
                }
                for (uint32_t r = 0; r < rt_count; r++) {
                    if (fctx->out_rt_written[r] && fctx->rt_rgba[r]) {
                        fctx->rt_rgba[r][pix_off] = fctx->out_rt_rgba8[r];
                        *dirty_mask_out |= (1u << r);
                        if (job->rt_dirty_tiles[r]) {
                            job->rt_dirty_tiles[r][(uint32_t)(py >> 4) * job->tiles_x +
                                                   (uint32_t)(px >> 4)] = 1u;
                        }
                    }
                }
            }
        } else if (entered) {
            break;
        }

    next_pixel:
        e0 += job->de0_dx;
        e1 += job->de1_dx;
        e2 += job->de2_dx;
    }
}

static void mali_raster_run_job_rows(MaliRasterJob *job)
{
    MaliDrawCtx local_ctx = *job->base_ctx;
    uint64_t local_frags = 0;
    uint32_t local_dirty_mask = 0;
    const uint32_t chunk = (job->num_rows >= 64u) ? 4u : 2u;

    for (;;) {
        uint32_t start_row = __atomic_fetch_add(&job->next_row, chunk,
                                                __ATOMIC_RELAXED);
        if (start_row >= job->num_rows) {
            break;
        }
        uint32_t end_row = MIN(start_row + chunk, job->num_rows);
        for (uint32_t row_idx = start_row; row_idx < end_row; row_idx++) {
            rasterize_scanline(&local_ctx, job, row_idx,
                               &local_frags, &local_dirty_mask);
        }
    }

    if (local_frags) {
        __atomic_fetch_add(&job->frags_shaded, local_frags, __ATOMIC_RELAXED);
    }
    if (local_dirty_mask) {
        __atomic_fetch_or(&job->rt_dirty_mask, local_dirty_mask,
                          __ATOMIC_RELAXED);
    }
}

static void *mali_raster_worker_fn(void *arg)
{
    (void)arg;
    rcu_register_thread();
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    uint64_t seen_gen = 0;
    pthread_mutex_lock(&g_raster_pool.lock);
    for (;;) {
        while (g_raster_pool.job_gen == seen_gen && !g_raster_pool.shutdown) {
            pthread_cond_wait(&g_raster_pool.cv_work, &g_raster_pool.lock);
        }
        if (g_raster_pool.shutdown) {
            pthread_mutex_unlock(&g_raster_pool.lock);
            break;
        }
        seen_gen = g_raster_pool.job_gen;
        MaliRasterJob *job = g_raster_pool.cur_job;
        pthread_mutex_unlock(&g_raster_pool.lock);

        if (job) {
            mali_raster_run_job_rows(job);
        }

        pthread_mutex_lock(&g_raster_pool.lock);
        g_raster_pool.active_workers--;
        if (g_raster_pool.active_workers == 0) {
            pthread_cond_signal(&g_raster_pool.cv_done);
        }
    }
    rcu_unregister_thread();
    return NULL;
}

void mali_raster_shutdown_pool(void)
{
    pthread_mutex_lock(&g_raster_pool.lock);
    if (!g_raster_pool.initialized) {
        pthread_mutex_unlock(&g_raster_pool.lock);
        return;
    }
    g_raster_pool.shutdown = true;
    uint32_t n = g_raster_pool.num_workers;
    pthread_cond_broadcast(&g_raster_pool.cv_work);
    pthread_mutex_unlock(&g_raster_pool.lock);

    for (uint32_t i = 0; i < n; i++) {
        pthread_join(g_raster_pool.tids[i], NULL);
    }
    pthread_mutex_lock(&g_raster_pool.lock);
    g_raster_pool.num_workers = 0;
    g_raster_pool.initialized = false;
    g_raster_pool.shutdown = false;
    pthread_mutex_unlock(&g_raster_pool.lock);

    for (uint32_t r = 0; r < MALI_MAX_RTS; r++) {
        free(g_rt_scratch[r]);
        g_rt_scratch[r] = NULL;
        g_rt_scratch_cap[r] = 0;
        g_free(g_dirty_scratch[r]);
        g_dirty_scratch[r] = NULL;
        g_dirty_scratch_cap[r] = 0;
    }
    g_free(g_depth_scratch);
    g_depth_scratch = NULL;
    g_depth_scratch_cap = 0;
    mali_metal_shutdown();
}

static void mali_raster_pool_init_locked(void)
{
    if (g_raster_pool.initialized) {
        return;
    }
    g_raster_pool.initialized = true;
    g_raster_pool.shutdown = false;

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __APPLE__
    /* Use ONLY Apple Silicon Performance cores so slow E-cores never stall barriers */
    int pcores = 0;
    size_t plen = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &plen, NULL, 0) == 0 &&
        pcores > 1) {
        ncpu = (pcores > 2) ? (pcores - 1) : pcores;
    }
#endif
    uint32_t want = MALI_RASTER_BG_WORKERS;
    if (ncpu <= 1) {
        want = 0;
    } else if ((uint32_t)(ncpu - 1) < want) {
        want = (uint32_t)(ncpu - 1);
    }

    pthread_attr_t attr;
    bool has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        pthread_attr_setstacksize(&attr, 2u * 1024u * 1024u);
    }

    for (uint32_t i = 0; i < want; i++) {
        pthread_t tid;
        if (pthread_create(&tid, has_attr ? &attr : NULL,
                           mali_raster_worker_fn, NULL) == 0) {
            g_raster_pool.tids[g_raster_pool.num_workers++] = tid;
        }
    }

    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
}

static void mali_raster_pool_dispatch(MaliRasterJob *job)
{
    pthread_mutex_lock(&g_raster_pool.lock);
    if (!g_raster_pool.initialized) {
        mali_raster_pool_init_locked();
    }
    if (g_raster_pool.num_workers == 0) {
        pthread_mutex_unlock(&g_raster_pool.lock);
        mali_raster_run_job_rows(job);
        return;
    }
    while (g_raster_pool.active_workers > 0) {
        pthread_cond_wait(&g_raster_pool.cv_done, &g_raster_pool.lock);
    }
    g_raster_pool.cur_job = job;
    g_raster_pool.active_workers = g_raster_pool.num_workers;
    g_raster_pool.job_gen++;
    pthread_cond_broadcast(&g_raster_pool.cv_work);
    pthread_mutex_unlock(&g_raster_pool.lock);

    /* Calling thread participates alongside background workers */
    mali_raster_run_job_rows(job);

    pthread_mutex_lock(&g_raster_pool.lock);
    while (g_raster_pool.active_workers > 0) {
        pthread_cond_wait(&g_raster_pool.cv_done, &g_raster_pool.lock);
    }
    g_raster_pool.cur_job = NULL;
    pthread_mutex_unlock(&g_raster_pool.lock);
}

/* =========================================================================
 * Triangle Rasterizer (Top-Left Fill Rule + Perspective-Correct Varyings)
 * ========================================================================= */
static uint64_t rasterize_triangle(MaliDrawCtx *fctx,
                                   const uint32_t f_rsd[16],
                                   uint64_t frag_shader_va,
                                   const MaliCachedVertex *v0_in,
                                   const MaliCachedVertex *v1_in,
                                   const MaliCachedVertex *v2_in,
                                   const MaliCachedVertex *vp,
                                   uint32_t prim_id,
                                   uint32_t dcd_flags,
                                   uint32_t frag_var_count,
                                   int clip_x0, int clip_y0,
                                   int clip_x1, int clip_y1,
                                   uint32_t sample_mask,
                                   bool use_depth, uint32_t depth_func,
                                   bool depth_write, float *depth_buf,
                                   bool rt_dirty[MALI_MAX_RTS],
                                   uint8_t *rt_dirty_tiles[MALI_MAX_RTS],
                                   uint32_t tiles_x)
{
    if (!v0_in || !v1_in || !v2_in || !vp ||
        !v0_in->valid || !v1_in->valid || !v2_in->valid) {
        return 0;
    }

    const MaliCachedVertex *v0 = v0_in;
    const MaliCachedVertex *v1 = v1_in;
    const MaliCachedVertex *v2 = v2_in;

    float x0 = v0->pos[0], y0 = v0->pos[1];
    float x1 = v1->pos[0], y1 = v1->pos[1];
    float x2 = v2->pos[0], y2 = v2->pos[1];
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) ||
        !isfinite(x2) || !isfinite(y2)) {
        return 0;
    }

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 1e-6f) {
        return 0;
    }

    bool front_ccw  = ((dcd_flags >> 5) & 1u) != 0;
    bool cull_front = ((dcd_flags >> 6) & 1u) != 0;
    bool cull_back  = ((dcd_flags >> 7) & 1u) != 0;
    bool is_ccw     = (area > 0.0f);
    bool is_front   = (is_ccw == front_ccw);
    if ((is_front && cull_front) || (!is_front && cull_back)) {
        return 0;
    }

    /* Normalize to positive area by swapping v1 and v2 (keep provoking vp) */
    if (area < 0.0f) {
        const MaliCachedVertex *tmp = v1;
        v1 = v2;
        v2 = tmp;
        x1 = v1->pos[0]; y1 = v1->pos[1];
        x2 = v2->pos[0]; y2 = v2->pos[1];
        area = -area;
    }

    float min_xf = fminf(x0, fminf(x1, x2));
    float max_xf = fmaxf(x0, fmaxf(x1, x2));
    float min_yf = fminf(y0, fminf(y1, y2));
    float max_yf = fmaxf(y0, fmaxf(y1, y2));

    int tx0 = MAX(clip_x0, (int)floorf(min_xf));
    int ty0 = MAX(clip_y0, (int)floorf(min_yf));
    int tx1 = MIN(clip_x1, (int)ceilf(max_xf));
    int ty1 = MIN(clip_y1, (int)ceilf(max_yf));
    if (tx1 < tx0 || ty1 < ty0) {
        return 0;
    }

    float dx12 = x2 - x1, dy12 = y2 - y1;
    float dx20 = x0 - x2, dy20 = y0 - y2;
    float dx01 = x1 - x0, dy01 = y1 - y0;

    /* Populate flat varyings & per-triangle metadata once */
    fctx->prim_id = prim_id;
    for (uint32_t k = 0; k < frag_var_count; k++) {
        memcpy(fctx->var_flat[k], vp->var_f[k], sizeof(float) * 4u);
        memcpy(fctx->var_flat_u32[k], vp->var_u[k], sizeof(uint32_t) * 4u);
        fctx->var_valid[k] = ((vp->var_valid_mask >> k) & 1u) != 0;
    }

    float start_x = (float)tx0 + 0.5f;
    float start_y = (float)ty0 + 0.5f;
    int box_w = tx1 - tx0 + 1;
    int box_h = ty1 - ty0 + 1;

    MaliRasterJob job;
    job.base_ctx       = fctx;
    job.f_rsd          = f_rsd;
    job.frag_shader_va = frag_shader_va;
    job.frag_sh_handle = mali_bifrost_get_shader_handle(fctx->mali, fctx->as_nr, frag_shader_va);
    job.v0             = v0;
    job.v1             = v1;
    job.v2             = v2;
    job.frag_var_count = frag_var_count;
    job.tx0            = tx0;
    job.tx1            = tx1;
    job.ty0            = ty0;
    job.inc0           = (dy12 < 0.0f) || (dy12 == 0.0f && dx12 > 0.0f);
    job.inc1           = (dy20 < 0.0f) || (dy20 == 0.0f && dx20 > 0.0f);
    job.inc2           = (dy01 < 0.0f) || (dy01 == 0.0f && dx01 > 0.0f);
    job.inv_area       = 1.0f / area;
    job.z0             = v0->pos[2];
    job.z1             = v1->pos[2];
    job.z2             = v2->pos[2];
    job.iw0            = v0->pos[3];
    job.iw1            = v1->pos[3];
    job.iw2            = v2->pos[3];
    job.affine_w       = (job.iw0 == 1.0f && job.iw1 == 1.0f && job.iw2 == 1.0f);
    job.e0_row0        = dx12 * (start_y - y1) - dy12 * (start_x - x1);
    job.e1_row0        = dx20 * (start_y - y2) - dy20 * (start_x - x2);
    job.e2_row0        = dx01 * (start_y - y0) - dy01 * (start_x - x0);
    job.de0_dx         = -dy12;
    job.de0_dy         = dx12;
    job.de1_dx         = -dy20;
    job.de1_dy         = dx20;
    job.de2_dx         = -dy01;
    job.de2_dy         = dx01;
    job.sample_mask    = sample_mask;
    job.use_depth      = use_depth;
    job.depth_func     = depth_func;
    job.depth_write    = depth_write;
    job.depth_buf      = depth_buf;
    job.num_rows       = (uint32_t)box_h;
    job.next_row       = 0;
    job.frags_shaded   = 0;
    job.rt_dirty_mask  = 0;
    job.tiles_x        = tiles_x;
    for (uint32_t r = 0; r < MALI_MAX_RTS; r++) {
        job.rt_dirty_tiles[r] = rt_dirty_tiles ? rt_dirty_tiles[r] : NULL;
    }

    if ((int64_t)box_w * (int64_t)box_h >= 4096 && box_h >= 16) {
        /*
         * Warm up shader / descriptor / sRGB LUT caches on the calling thread
         * until at least one fragment executes, then fan remaining scanlines
         * across the persistent pthread worker pool.
         */
        uint32_t start_row = 0;
        uint64_t warm_frags = 0;
        uint32_t warm_dirty = 0;
        while (start_row < job.num_rows && warm_frags == 0) {
            rasterize_scanline(fctx, &job, start_row, &warm_frags, &warm_dirty);
            start_row++;
        }
        job.next_row = start_row;
        job.frags_shaded = warm_frags;
        job.rt_dirty_mask = warm_dirty;
        if (warm_frags > 0 && start_row < job.num_rows) {
            mali_raster_pool_dispatch(&job);
        }
    } else {
        uint64_t local_frags = 0;
        uint32_t local_dirty = 0;
        for (uint32_t row_idx = 0; row_idx < job.num_rows; row_idx++) {
            rasterize_scanline(fctx, &job, row_idx, &local_frags, &local_dirty);
        }
        job.frags_shaded = local_frags;
        job.rt_dirty_mask = local_dirty;
    }

    uint32_t rt_count = fctx->rt_count;
    for (uint32_t r = 0; r < rt_count; r++) {
        if (job.rt_dirty_mask & (1u << r)) {
            rt_dirty[r] = true;
        }
    }

    return job.frags_shaded;
}

static uint32_t g_fs_pass_count;
static uint32_t g_fs_pass_d2_count;
static uint32_t g_inst_log_count;
static uint32_t g_frame_sh_log_count;

/*
 * Execute a Bifrost v7 Pre-Frame (slot 0/1) or Post-Frame (slot 2) shader DCD.
 * On Mali-G52, libGLES_mali.so uses Pre-Frame 1 (draws=0, pre_frame1=1) to
 * upload linear textures into AFBC/TILED_U (e.g. 1600x1600 Wallpaper, One UI
 * icons, text surfaces) and Pre-Frame 0/1 (mode=2 Intersect) to reload tiles!
 */
/* Forward declaration for Metal fast-path used by Pre-Frame/Post-Frame & Draws */
static uint64_t g_fb_depth, g_fb_blend, g_fb_shader, g_fb_tex, g_fb_metal_ok, g_fb_preframe;
static bool mali_try_metal_draw(MaliMetalPass *mpass, MaliDrawCtx *fctx,
                                const uint32_t f_rsd[16], uint64_t frag_shader_va,
                                uint32_t draw_mode, uint32_t dcd_flags,
                                bool last_provoking, uint32_t frag_var_count,
                                const MaliAttrDesc var_descs[MALI_MAX_VARYINGS],
                                const bool var_desc_ok[MALI_MAX_VARYINGS],
                                MaliCachedVertex **vptrs, uint32_t idx_count,
                                int clip_x0, int clip_y0, int clip_x1, int clip_y1,
                                uint32_t sample_mask, bool rt_dirty[MALI_MAX_RTS],
                                uint8_t *rt_dirty_tiles[MALI_MAX_RTS],
                                uint32_t tiles_x, uint32_t *out_tris);

static void exec_frame_shader_dcd(MtkMaliState *s, unsigned as_nr,
                                  const MaliFbdInfo *fbd,
                                  uint32_t slot, uint32_t mode,
                                  uint32_t bx0, uint32_t by0,
                                  uint32_t bx1, uint32_t by1,
                                  uint32_t rt_count,
                                  uint32_t *rt_rgba[MALI_MAX_RTS],
                                  bool rt_dirty[MALI_MAX_RTS],
                                  uint8_t *rt_dirty_tiles[MALI_MAX_RTS],
                                  uint32_t tiles_x,
                                  uint32_t draw_count,
                                  MaliMetalPass *mpass)
{
    if (!fbd->frame_shader_dcds || mode == 0u || slot > 2u) {
        return;
    }
    /* Mode 2 = Intersect: only runs on tiles touched by queued draws */
    if (mode == 2u && draw_count == 0u) {
        return;
    }

    uint64_t dcd_va = fbd->frame_shader_dcds + (uint64_t)slot * 128u;
    uint32_t dcd[32] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, dcd_va, dcd, sizeof(dcd))) {
        return;
    }

    uint64_t state_va = rd64(dcd, 14);
    if (!state_va) {
        return;
    }

    uint32_t f_rsd[16] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, state_va, f_rsd, sizeof(f_rsd))) {
        return;
    }
    uint64_t frag_shader_va = rd64(f_rsd, 0) & ~0xfULL;
    if (!frag_shader_va) {
        return;
    }

    int clip_x0 = (int)bx0;
    int clip_y0 = (int)by0;
    int clip_x1 = (int)bx1;
    int clip_y1 = (int)by1;

    uint64_t viewport_va = rd64(dcd, 24);
    if (viewport_va) {
        uint32_t vp[8] = { 0 };
        if (mt6768_mali_va_read(s, as_nr, viewport_va, vp, sizeof(vp))) {
            int sc_x0 = (int)(vp[6] & 0xffffu);
            int sc_y0 = (int)((vp[6] >> 16) & 0xffffu);
            int sc_x1 = (int)(vp[7] & 0xffffu);
            int sc_y1 = (int)((vp[7] >> 16) & 0xffffu);
            if (sc_x1 >= sc_x0 && sc_y1 >= sc_y0) {
                if (sc_x0 > clip_x0) { clip_x0 = sc_x0; }
                if (sc_y0 > clip_y0) { clip_y0 = sc_y0; }
                if (sc_x1 < clip_x1) { clip_x1 = sc_x1; }
                if (sc_y1 < clip_y1) { clip_y1 = sc_y1; }
            }
        }
    }
    if (clip_x1 < clip_x0 || clip_y1 < clip_y0) {
        return;
    }

    uint32_t fb_w = fbd->width;
    uint32_t fb_h = fbd->height;

    MaliDrawCtx fctx;
    memset(&fctx, 0, sizeof(fctx));
    fctx.mali               = s;
    fctx.as_nr              = as_nr;
    fctx.fb_width           = fb_w;
    fctx.fb_height          = fb_h;
    fctx.rt_count           = rt_count;
    fctx.push_uniforms_va   = rd64(dcd, 12);
    fctx.push_uniform_count = (f_rsd[12] >> 15) & 0x7fu;
    fctx.ubos_va            = rd64(dcd, 6);
    fctx.ubo_count          = f_rsd[4] & 0xffu;
    fctx.textures_va        = rd64(dcd, 8);
    fctx.texture_count      = (f_rsd[2] >> 16) & 0xffffu;
    fctx.samplers_va        = rd64(dcd, 10);
    fctx.sampler_count      = f_rsd[2] & 0xffffu;
    fctx.attr_bufs_va       = rd64(dcd, 16);
    fctx.attrs_va           = rd64(dcd, 18);
    fctx.attr_count         = f_rsd[3] & 0xffffu;
    fctx.var_bufs_va        = rd64(dcd, 20);
    fctx.vars_va            = rd64(dcd, 22);
    fctx.var_count          = (f_rsd[3] >> 16) & 0xffffu;
    fctx.blend_descs_va     = state_va + 64u;
    fctx.tls_va             = read_tls_base(s, as_nr, rd64(dcd, 28) & ~1ULL);

    for (uint32_t r = 0; r < rt_count; r++) {
        fctx.rt_rgba[r] = rt_rgba[r];
        uint32_t bdesc[4] = { 0 };
        if (mt6768_mali_va_read(s, as_nr, state_va + 64u + r * 16u,
                                bdesc, sizeof(bdesc))) {
            fctx.blend_descs_raw[r] = rd64(bdesc, 2);
            memcpy(fctx.blend_descs[r], bdesc, sizeof(bdesc));
        }
    }
    fctx.blend_descs_valid = true;

    uint64_t f_push_u[128];
    if (fctx.push_uniforms_va) {
        uint32_t f_pu_cnt = MIN(fctx.push_uniform_count * 2u, 128u);
        if (f_pu_cnt == 0u) {
            f_pu_cnt = 128u;
        }
        memset(f_push_u, 0, sizeof(f_push_u));
        mt6768_mali_va_read(s, as_nr, fctx.push_uniforms_va,
                            f_push_u, f_pu_cnt * sizeof(uint64_t));
        fctx.push_u_ptr = f_push_u;
        fctx.push_u_len = 128u;
    }

    uint32_t frag_var_count = mali_bifrost_shader_var_count(s, as_nr, frag_shader_va, f_rsd);
    MaliAttrDesc var_descs[MALI_MAX_VARYINGS];
    bool var_desc_ok[MALI_MAX_VARYINGS] = { false };
    for (uint32_t k = 0; k < frag_var_count; k++) {
        var_desc_ok[k] = read_attr_desc(s, as_nr, fctx.vars_va, k, &var_descs[k]);
    }

    uint32_t dcd_flags  = dcd[0];
    int32_t  off_start  = (int32_t)dcd[1];
    uint32_t inst_size  = decode_padded((dcd_flags >> 16) & 0xffu);
    bool     four_comp  = (dcd_flags & 1u) != 0;
    uint64_t pos_va     = rd64(dcd, 4);
    uint32_t pos_stride = four_comp ? 16u : 12u;

    /* Build 4 quad vertices (from DCD position array if valid, else fullscreen clip rect) */
    MaliCachedVertex quad[4];
    memset(quad, 0, sizeof(quad));
    bool pos_valid = false;

    if (pos_va) {
        pos_valid = true;
        for (uint32_t i = 0; i < 4u; i++) {
            uint32_t pw[4] = { 0, 0, 0, 0x3f800000u };
            if (!mt6768_mali_va_read(s, as_nr, pos_va + (uint64_t)i * pos_stride,
                                     pw, pos_stride)) {
                pos_valid = false;
                break;
            }
            quad[i].vtx_id = i;
            quad[i].pos[0] = u32_to_f32(pw[0]);
            quad[i].pos[1] = u32_to_f32(pw[1]);
            quad[i].pos[2] = u32_to_f32(pw[2]);
            quad[i].pos[3] = four_comp ? u32_to_f32(pw[3]) : 1.0f;
            if (!isfinite(quad[i].pos[0]) || !isfinite(quad[i].pos[1])) {
                pos_valid = false;
                break;
            }
            if (!isfinite(quad[i].pos[3]) || fabsf(quad[i].pos[3]) < 1e-12f) {
                quad[i].pos[3] = 1.0f;
            }
            quad[i].valid = true;
        }
        if (pos_valid) {
            float a0 = (quad[1].pos[0] - quad[0].pos[0]) * (quad[2].pos[1] - quad[0].pos[1])
                     - (quad[1].pos[1] - quad[0].pos[1]) * (quad[2].pos[0] - quad[0].pos[0]);
            float a1 = (quad[2].pos[0] - quad[1].pos[0]) * (quad[3].pos[1] - quad[1].pos[1])
                     - (quad[2].pos[1] - quad[1].pos[1]) * (quad[3].pos[0] - quad[1].pos[0]);
            if (fabsf(a0) < 1e-3f && fabsf(a1) < 1e-3f) {
                pos_valid = false;
            }
        }
    }

    if (!pos_valid) {
        float fx0 = (float)clip_x0;
        float fy0 = (float)clip_y0;
        float fx1 = (float)(clip_x1 + 1);
        float fy1 = (float)(clip_y1 + 1);
        const float corners[4][2] = {
            { fx0, fy0 }, { fx0, fy1 }, { fx1, fy0 }, { fx1, fy1 },
        };
        for (uint32_t i = 0; i < 4u; i++) {
            quad[i].vtx_id = i;
            quad[i].pos[0] = corners[i][0];
            quad[i].pos[1] = corners[i][1];
            quad[i].pos[2] = 0.0f;
            quad[i].pos[3] = 1.0f;
            quad[i].valid  = true;
        }
    }

    /* Populate per-vertex varyings for the 4 quad corners if bound */
    for (uint32_t i = 0; i < 4u; i++) {
        quad[i].var_valid_mask = 0;
        for (uint32_t k = 0; k < frag_var_count; k++) {
            quad[i].var_f[k][0] = 0.0f; quad[i].var_f[k][1] = 0.0f;
            quad[i].var_f[k][2] = 0.0f; quad[i].var_f[k][3] = 1.0f;
            quad[i].var_u[k][0] = 0;    quad[i].var_u[k][1] = 0;
            quad[i].var_u[k][2] = 0;    quad[i].var_u[k][3] = 1;
            if (!var_desc_ok[k]) {
                continue;
            }
            uint32_t fmt_code = (var_descs[k].pixel_fmt >> 12) & 0xffu;
            if (fmt_code == MALI_FMT_CONSTANT) {
                quad[i].var_valid_mask |= (uint16_t)(1u << k);
                continue;
            }
            uint64_t va = 0;
            if (!resolve_attr_va(s, as_nr, fctx.var_bufs_va, &var_descs[k],
                                 i, 0u, off_start, inst_size, &va)) {
                continue;
            }
            uint32_t bpp = mali_mem_pixel_fmt_bpp(var_descs[k].pixel_fmt);
            if (bpp == 0) {
                continue;
            }
            if (bpp > 16u) {
                bpp = 16u;
            }
            uint8_t raw[16] = { 0 };
            if (mt6768_mali_va_read(s, as_nr, va, raw, bpp)) {
                mali_mem_decode_pixel_fmt(var_descs[k].pixel_fmt, raw,
                                          quad[i].var_f[k], quad[i].var_u[k]);
                quad[i].var_valid_mask |= (uint16_t)(1u << k);
            }
        }
    }

    uint32_t sample_mask = (f_rsd[8] & 0xffffu) ? (f_rsd[8] & 0xffffu) : 0xffffu;
    /* Never backface-cull frame shaders; only mark dirty tiles on Always/EarlyZS modes */
    uint32_t fs_flags = dcd_flags & ~(3u << 6);
    uint8_t **dirty_tiles_arg = (mode == 2u) ? NULL : rt_dirty_tiles;

    uint64_t frags = 0;
    bool ran_metal = false;
    if (mpass && rt_count == 1u) {
        MaliCachedVertex *qv[4] = { &quad[0], &quad[1], &quad[2], &quad[3] };
        uint32_t dummy_tris = 0;
        ran_metal = mali_try_metal_draw(mpass, &fctx, f_rsd, frag_shader_va,
                                        MALI_DRAW_TRIANGLE_STRIP, fs_flags,
                                        false, frag_var_count,
                                        var_descs, var_desc_ok, qv, 4u,
                                        clip_x0, clip_y0, clip_x1, clip_y1,
                                        sample_mask, rt_dirty, dirty_tiles_arg,
                                        tiles_x, &dummy_tris);
    }
    if (!ran_metal) {
        if (mpass) {
            g_fb_preframe++;
            mali_metal_pass_flush(mpass);
        }
        frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                    &quad[0], &quad[1], &quad[2], &quad[0],
                                    0u, fs_flags, frag_var_count,
                                    clip_x0, clip_y0, clip_x1, clip_y1,
                                    sample_mask, false, MALI_FUNC_ALWAYS, false,
                                    NULL, rt_dirty, dirty_tiles_arg, tiles_x);
        frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                    &quad[2], &quad[1], &quad[3], &quad[1],
                                    1u, fs_flags, frag_var_count,
                                    clip_x0, clip_y0, clip_x1, clip_y1,
                                    sample_mask, false, MALI_FUNC_ALWAYS, false,
                                    NULL, rt_dirty, dirty_tiles_arg, tiles_x);
        if (mpass) {
            mali_metal_pass_notify_cpu_write(mpass);
        }
    }

    if (g_frame_sh_log_count < 25u && (fb_w >= 120u || fb_h >= 120u)) {
        g_frame_sh_log_count++;
        uint32_t nonblack = 0;
        if (rt_rgba[0]) {
            size_t tot = (size_t)fb_w * fb_h;
            for (size_t i = 0; i < tot; i++) {
                if ((rt_rgba[0][i] & 0x00ffffffu) != 0) {
                    nonblack++;
                }
            }
        }
        qemu_log_mask(LOG_UNIMP,
                      "mali-frame-sh: #%u slot=%u mode=%u AS%u %ux%u sh=0x%" PRIx64
                      " pos=0x%" PRIx64 "(%u) tex=%u vars=%u frags=%" PRIu64 " nonblack=%u\n",
                      g_frame_sh_log_count, slot, mode, as_nr, fb_w, fb_h,
                      frag_shader_va, pos_va, pos_valid ? 1u : 0u,
                      fctx.texture_count, frag_var_count, frags, nonblack);
    }
}

/* =========================================================================
 * Apple Metal Fast-Path Draw Helper
 * ========================================================================= */
static MaliMetalVertex *g_metal_vtx_scratch;
static size_t           g_metal_vtx_scratch_cap;

static MaliMetalVertex *mali_acquire_metal_vtx(size_t count)
{
    if (g_metal_vtx_scratch_cap < count) {
        g_free(g_metal_vtx_scratch);
        size_t ncap = MAX(count, (size_t)1024u);
        g_metal_vtx_scratch = g_new(MaliMetalVertex, ncap);
        g_metal_vtx_scratch_cap = ncap;
    }
    return g_metal_vtx_scratch;
}

static inline void mali_fill_metal_vtx(MaliMetalVertex *mv,
                                       const MaliCachedVertex *cv,
                                       uint32_t var_cnt)
{
    memcpy(mv->pos, cv->pos, sizeof(float) * 4u);
    for (uint32_t k = 0; k < var_cnt && k < MALI_METAL_MAX_VARS; k++) {
        memcpy(mv->var[k], cv->var_f[k], sizeof(float) * 4u);
        memcpy(mv->var_u[k], cv->var_u[k], sizeof(uint32_t) * 4u);
    }
    for (uint32_t k = var_cnt; k < MALI_METAL_MAX_VARS; k++) {
        mv->var[k][0] = 0.0f; mv->var[k][1] = 0.0f;
        mv->var[k][2] = 0.0f; mv->var[k][3] = 0.0f;
        mv->var_u[k][0] = 0; mv->var_u[k][1] = 0;
        mv->var_u[k][2] = 0; mv->var_u[k][3] = 0;
    }
}

static bool mali_metal_push_tri(const MaliCachedVertex *v0,
                                const MaliCachedVertex *v1,
                                const MaliCachedVertex *v2,
                                const MaliCachedVertex *vp,
                                uint32_t dcd_flags, uint32_t var_cnt,
                                MaliMetalVertex *out, uint32_t *out_n,
                                int32_t *bb_x0, int32_t *bb_y0,
                                int32_t *bb_x1, int32_t *bb_y1)
{
    if (!v0 || !v1 || !v2) {
        return false;
    }
    float x0 = v0->pos[0], y0 = v0->pos[1];
    float x1 = v1->pos[0], y1 = v1->pos[1];
    float x2 = v2->pos[0], y2 = v2->pos[1];
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) ||
        !isfinite(x2) || !isfinite(y2)) {
        return false;
    }
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 1e-6f) {
        return false;
    }
    bool front_ccw  = ((dcd_flags >> 5) & 1u) != 0;
    bool cull_front = ((dcd_flags >> 6) & 1u) != 0;
    bool cull_back  = ((dcd_flags >> 7) & 1u) != 0;
    bool is_ccw     = (area > 0.0f);
    bool is_front   = (is_ccw == front_ccw);
    if ((is_front && cull_front) || (!is_front && cull_back)) {
        return false;
    }

    /* Rotate triangle so Metal's [[flat]] provoking vertex (vertex 0) == vp! */
    const MaliCachedVertex *o0 = v0, *o1 = v1, *o2 = v2;
    if (vp == v1) {
        o0 = v1; o1 = v2; o2 = v0;
    } else if (vp == v2) {
        o0 = v2; o1 = v0; o2 = v1;
    }

    uint32_t idx = *out_n;
    mali_fill_metal_vtx(&out[idx],     o0, var_cnt);
    mali_fill_metal_vtx(&out[idx + 1], o1, var_cnt);
    mali_fill_metal_vtx(&out[idx + 2], o2, var_cnt);
    if (vp && vp != o0) {
        for (uint32_t k = 0; k < var_cnt && k < MALI_METAL_MAX_VARS; k++) {
            memcpy(out[idx].var_u[k], vp->var_u[k], sizeof(uint32_t) * 4u);
        }
    }
    *out_n = idx + 3u;

    int32_t tmin_x = (int32_t)floorf(fminf(x0, fminf(x1, x2)));
    int32_t tmax_x = (int32_t)ceilf(fmaxf(x0, fmaxf(x1, x2)));
    int32_t tmin_y = (int32_t)floorf(fminf(y0, fminf(y1, y2)));
    int32_t tmax_y = (int32_t)ceilf(fmaxf(y0, fmaxf(y1, y2)));
    if (tmin_x < *bb_x0) *bb_x0 = tmin_x;
    if (tmin_y < *bb_y0) *bb_y0 = tmin_y;
    if (tmax_x > *bb_x1) *bb_x1 = tmax_x;
    if (tmax_y > *bb_y1) *bb_y1 = tmax_y;
    return true;
}

static bool mali_try_metal_draw(MaliMetalPass *mpass, MaliDrawCtx *fctx,
                                const uint32_t f_rsd[16], uint64_t frag_shader_va,
                                uint32_t draw_mode, uint32_t dcd_flags,
                                bool last_provoking, uint32_t frag_var_count,
                                const MaliAttrDesc var_descs[MALI_MAX_VARYINGS],
                                const bool var_desc_ok[MALI_MAX_VARYINGS],
                                MaliCachedVertex **vptrs, uint32_t idx_count,
                                int clip_x0, int clip_y0, int clip_x1, int clip_y1,
                                uint32_t sample_mask, bool rt_dirty[MALI_MAX_RTS],
                                uint8_t *rt_dirty_tiles[MALI_MAX_RTS],
                                uint32_t tiles_x, uint32_t *out_tris)
{
    if (!mpass || frag_var_count > MALI_METAL_MAX_VARS || idx_count < 3u) {
        return false;
    }

    const uint32_t *bw = fctx->blend_descs[0];
    MaliMetalBlendDesc mbd;
    memset(&mbd, 0, sizeof(mbd));
    mbd.enable       = (uint8_t)((bw[0] >> 9) & 1u);
    mbd.srgb         = (uint8_t)((bw[0] >> 10) & 1u);
    mbd.alpha_to_one = (uint8_t)((bw[0] >> 8) & 1u);
    mbd.constant     = (float)((bw[0] >> 16) & 0xffffu) / 65535.0f;
    mbd.rgb_func     = (uint16_t)(bw[1] & 0xfffu);
    mbd.alpha_func   = (uint16_t)((bw[1] >> 12) & 0xfffu);
    mbd.color_mask   = (uint8_t)((bw[1] >> 28) & 0xfu);
    mbd.mode         = (uint8_t)(bw[2] & 0x3u);
    /* Mode 3 = Blend Off (no color write); with !use_depth it is a pure no-op */
    if (mbd.mode == 3u) {
        g_fb_metal_ok++;
        return true;
    }
    if (!mali_metal_can_blend(&mbd)) {
        g_fb_blend++;
        return false;
    }

    uint32_t rt0_reg_fmt = (bw[3] >> 24) & 7u;
    uint32_t var_fmts_packed = 0;
    for (uint32_t k = 0; k < frag_var_count && k < MALI_METAL_MAX_VARS; k++) {
        uint32_t rf = var_desc_ok[k]
                    ? infer_regfmt_from_pixel_fmt(var_descs[k].pixel_fmt, true)
                    : MALI_REGFMT_F32;
        var_fmts_packed |= ((rf & 3u) << (k * 2u));
    }

    uint64_t sh_key = 0;
    uint32_t tex_mask = 0;
    uint8_t tex_samp[MALI_METAL_MAX_TEX] = { 0 };
    if (!mali_bifrost_get_metal_shader(fctx->mali, fctx->as_nr, frag_shader_va,
                                       f_rsd, rt0_reg_fmt, var_fmts_packed,
                                       &sh_key, &tex_mask, tex_samp)) {
        g_fb_shader++;
        return false;
    }

    MaliMetalDraw md;
    memset(&md, 0, sizeof(md));
    md.shader_key = sh_key;
    md.blend      = mbd;
    md.clip_x0    = clip_x0;
    md.clip_y0    = clip_y0;
    md.clip_x1    = clip_x1;
    md.clip_y1    = clip_y1;
    md.tex_mask   = tex_mask;

    MaliMetalUniforms uni;
    memset(&uni, 0, sizeof(uni));
    if (fctx->push_u_ptr) {
        uint32_t n64 = MIN(fctx->push_u_len, 128u);
        for (uint32_t i = 0; i < n64; i++) {
            uni.push_u[i * 2u]      = (uint32_t)fctx->push_u_ptr[i];
            uni.push_u[i * 2u + 1u] = (uint32_t)(fctx->push_u_ptr[i] >> 32);
        }
    }
    uni.fb_w     = fctx->fb_width;
    uni.fb_h     = fctx->fb_height;
    uni.prim_id  = 0;
    uni.coverage = sample_mask ? sample_mask : 0xffffu;

    for (uint32_t t = 0; t < MALI_METAL_MAX_TEX; t++) {
        if (tex_mask & (1u << t)) {
            if (!mali_mem_export_tex2d(fctx, t, tex_samp[t], &md.tex[t])) {
                g_fb_tex++;
                return false;
            }
            uni.tex_dims[t][0] = (float)md.tex[t].width;
            uni.tex_dims[t][1] = (float)md.tex[t].height;
            uni.tex_dims[t][2] = 1.0f / (float)md.tex[t].width;
            uni.tex_dims[t][3] = 1.0f / (float)md.tex[t].height;
        }
    }

    size_t max_verts = 0;
    switch (draw_mode) {
    case MALI_DRAW_TRIANGLES:      max_verts = (size_t)(idx_count / 3u) * 3u; break;
    case MALI_DRAW_TRIANGLE_STRIP: max_verts = (size_t)(idx_count - 2u) * 3u; break;
    case MALI_DRAW_TRIANGLE_FAN:
    case MALI_DRAW_POLYGON:        max_verts = (size_t)(idx_count - 2u) * 3u; break;
    case MALI_DRAW_QUADS:          max_verts = (size_t)(idx_count / 4u) * 6u; break;
    default: return false;
    }
    if (max_verts == 0) {
        return true;
    }

    MaliMetalVertex *mverts = mali_acquire_metal_vtx(max_verts);
    uint32_t vcnt = 0;
    int32_t bb_x0 = INT32_MAX, bb_y0 = INT32_MAX, bb_x1 = INT32_MIN, bb_y1 = INT32_MIN;

    switch (draw_mode) {
    case MALI_DRAW_TRIANGLES:
        for (uint32_t i = 0; i + 2u < idx_count; i += 3u) {
            const MaliCachedVertex *vp = last_provoking ? vptrs[i + 2u] : vptrs[i];
            mali_metal_push_tri(vptrs[i], vptrs[i + 1u], vptrs[i + 2u], vp,
                                dcd_flags, frag_var_count, mverts, &vcnt,
                                &bb_x0, &bb_y0, &bb_x1, &bb_y1);
        }
        break;
    case MALI_DRAW_TRIANGLE_STRIP:
        for (uint32_t i = 0; i + 2u < idx_count; i++) {
            const MaliCachedVertex *a = (i & 1u) ? vptrs[i + 1u] : vptrs[i];
            const MaliCachedVertex *b = (i & 1u) ? vptrs[i] : vptrs[i + 1u];
            const MaliCachedVertex *c = vptrs[i + 2u];
            const MaliCachedVertex *vp = last_provoking ? vptrs[i + 2u] : vptrs[i];
            mali_metal_push_tri(a, b, c, vp, dcd_flags, frag_var_count, mverts, &vcnt,
                                &bb_x0, &bb_y0, &bb_x1, &bb_y1);
        }
        break;
    case MALI_DRAW_TRIANGLE_FAN:
    case MALI_DRAW_POLYGON:
        for (uint32_t i = 1u; i + 1u < idx_count; i++) {
            const MaliCachedVertex *vp = last_provoking ? vptrs[i + 1u] : vptrs[i];
            mali_metal_push_tri(vptrs[0], vptrs[i], vptrs[i + 1u], vp,
                                dcd_flags, frag_var_count, mverts, &vcnt,
                                &bb_x0, &bb_y0, &bb_x1, &bb_y1);
        }
        break;
    case MALI_DRAW_QUADS:
        for (uint32_t i = 0; i + 3u < idx_count; i += 4u) {
            const MaliCachedVertex *vp = last_provoking ? vptrs[i + 3u] : vptrs[i];
            mali_metal_push_tri(vptrs[i], vptrs[i + 1u], vptrs[i + 2u], vp,
                                dcd_flags, frag_var_count, mverts, &vcnt,
                                &bb_x0, &bb_y0, &bb_x1, &bb_y1);
            mali_metal_push_tri(vptrs[i], vptrs[i + 2u], vptrs[i + 3u], vp,
                                dcd_flags, frag_var_count, mverts, &vcnt,
                                &bb_x0, &bb_y0, &bb_x1, &bb_y1);
        }
        break;
    default:
        return false;
    }

    if (vcnt == 0) {
        return true;
    }

    md.verts      = mverts;
    md.vert_count = vcnt;
    md.uniforms   = &uni;

    if (!mali_metal_pass_draw(mpass, &md)) {
        return false;
    }

    g_fb_metal_ok++;
    rt_dirty[0] = true;
    *out_tris += vcnt / 3u;

    if (rt_dirty_tiles && rt_dirty_tiles[0] && bb_x0 <= bb_x1 && bb_y0 <= bb_y1) {
        int32_t cx0 = MAX(clip_x0, bb_x0);
        int32_t cy0 = MAX(clip_y0, bb_y0);
        int32_t cx1 = MIN(clip_x1, bb_x1);
        int32_t cy1 = MIN(clip_y1, bb_y1);
        if (cx0 <= cx1 && cy0 <= cy1) {
            uint32_t tx0 = (uint32_t)cx0 >> 4;
            uint32_t tx1 = (uint32_t)cx1 >> 4;
            uint32_t ty0 = (uint32_t)cy0 >> 4;
            uint32_t ty1 = (uint32_t)cy1 >> 4;
            for (uint32_t ty = ty0; ty <= ty1; ty++) {
                memset(rt_dirty_tiles[0] + (size_t)ty * tiles_x + tx0,
                       1, (size_t)(tx1 - tx0 + 1u));
            }
        }
    }
    return true;
}

/* =========================================================================
 * Export 6: mali_raster_exec_pass (Full Render Pass Execution)
 * ========================================================================= */
void mali_raster_exec_pass(MtkMaliState *s, unsigned as_nr,
                           const MaliFbdInfo *fbd,
                           const MaliRtdInfo *rtds, uint32_t rt_count,
                           const MaliQueuedDraw *draws, uint32_t draw_count)
{
    if (!s || !fbd || !rtds || rt_count == 0) {
        return;
    }

    rt_count = MIN(rt_count, (uint32_t)MALI_MAX_RTS);
    uint32_t fb_w = fbd->width;
    uint32_t fb_h = fbd->height;
    if (fb_w == 0 || fb_h == 0 || fb_w > MALI_MAX_FB_DIM || fb_h > MALI_MAX_FB_DIM) {
        return;
    }

    uint32_t bx0 = MIN(fbd->bound_min_x, fb_w - 1u);
    uint32_t by0 = MIN(fbd->bound_min_y, fb_h - 1u);
    uint32_t bx1 = MIN(fbd->bound_max_x, fb_w - 1u);
    uint32_t by1 = MIN(fbd->bound_max_y, fb_h - 1u);
    if (bx1 < bx0 || by1 < by0) {
        return;
    }

    size_t fb_pixels = (size_t)fb_w * (size_t)fb_h;
    uint32_t tiles_x = (fb_w + 15u) >> 4;
    uint32_t tiles_y = (fb_h + 15u) >> 4;
    uint32_t *rt_rgba[MALI_MAX_RTS] = { NULL };
    uint8_t  *rt_dirty_tiles[MALI_MAX_RTS] = { NULL };
    bool rt_dirty[MALI_MAX_RTS] = { false };
    float *depth_buf = NULL;

    bool is_fullscreen = (fb_w >= 700u && fb_h >= 1000u && draw_count > 0u);
    uint32_t pass_tris = 0;
    uint64_t pass_frags = 0;
    float pass_v[3][4] = { { 0.0f } };
    bool pass_v_set = false;

    /* Invalidate cached texture/descriptor tiles & TLS shader gen so CPU uploads
     * and ring-buffer shader VA reuse are always detected (global decoded shader
     * cache stays warm via 16-byte binary signature match!). */
    mali_mem_invalidate_caches();
    mali_bifrost_invalidate_shaders();

    /* Acquire persistent RT working buffers (zero mmap/munmap page faults per pass!) */
    for (uint32_t rt = 0; rt < rt_count; rt++) {
        if (!rtds[rt].write_enable && rt != 0) {
            continue;
        }
        rt_rgba[rt] = mali_acquire_rt_buf(rt, fb_pixels);
        if (!rtds[rt].clean_tile_write) {
            rt_dirty_tiles[rt] = mali_acquire_dirty_buf(rt, (size_t)tiles_x * tiles_y);
        }

        if (fbd->pre_frame0 != 0 && !fbd->frame_shader_dcds) {
            /* Fallback reload when pre_frame0 is set without a Frame Shader DCD */
            if (bx0 > 0 || by0 > 0 || bx1 + 1u < fb_w || by1 + 1u < fb_h) {
                memset(rt_rgba[rt], 0, fb_pixels * 4u);
            }
            mali_mem_rt_load(s, as_nr, &rtds[rt], fb_w, fb_h,
                             bx0, by0, bx1, by1, rt_rgba[rt]);
        } else {
            /* Clear over bounding rectangle before Pre-Frame shaders & queued draws */
            uint32_t clr = rtds[rt].clear_rgba8;
            uint32_t span = bx1 - bx0 + 1u;
            if (clr == 0u) {
                if (bx0 == 0u && span == fb_w) {
                    memset(rt_rgba[rt] + (size_t)by0 * fb_w, 0,
                           (size_t)(by1 - by0 + 1u) * fb_w * 4u);
                } else {
                    for (uint32_t y = by0; y <= by1; y++) {
                        memset(rt_rgba[rt] + (size_t)y * fb_w + bx0, 0,
                               (size_t)span * 4u);
                    }
                }
            } else {
#ifdef __aarch64__
                uint32x4_t vclr = vdupq_n_u32(clr);
#endif
                for (uint32_t y = by0; y <= by1; y++) {
                    uint32_t *row = rt_rgba[rt] + (size_t)y * fb_w + bx0;
                    uint32_t x = 0;
#ifdef __aarch64__
                    for (; x + 4u <= span; x += 4u) {
                        vst1q_u32(row + x, vclr);
                    }
#endif
                    for (; x < span; x++) {
                        row[x] = clr;
                    }
                }
            }
            if (rtds[rt].clean_tile_write) {
                rt_dirty[rt] = true;
            }
        }
    }

    /* Begin batched Apple Metal render pass for single-RT passes (covers Pre-Frame + Draws + Post-Frame) */
    MaliMetalPass *mpass = NULL;
    if (rt_count == 1u && rt_rgba[0] != NULL && mali_metal_is_available() &&
        (draw_count > 0u || (fbd->frame_shader_dcds && (fbd->pre_frame0 || fbd->pre_frame1 || fbd->post_frame)))) {
        mpass = mali_metal_pass_begin(rt_rgba[0], fb_w, fb_h);
    }

    /* Execute Bifrost v7 Pre-Frame 0 & Pre-Frame 1 shaders (texture upload / tile reload) */
    if (fbd->frame_shader_dcds) {
        if (fbd->pre_frame0 != 0) {
            exec_frame_shader_dcd(s, as_nr, fbd, 0u, fbd->pre_frame0,
                                  bx0, by0, bx1, by1, rt_count,
                                  rt_rgba, rt_dirty, rt_dirty_tiles, tiles_x,
                                  draw_count, mpass);
        }
        if (fbd->pre_frame1 != 0) {
            exec_frame_shader_dcd(s, as_nr, fbd, 1u, fbd->pre_frame1,
                                  bx0, by0, bx1, by1, rt_count,
                                  rt_rgba, rt_dirty, rt_dirty_tiles, tiles_x,
                                  draw_count, mpass);
        }
    }

    /* Execute queued draws in submission order */
    for (uint32_t di = 0; di < draw_count && draws != NULL; di++) {
        const MaliQueuedDraw *d = &draws[di];
        if (d->draw_mode == MALI_DRAW_NONE || d->index_count == 0 || !d->state_va) {
            continue;
        }

        uint32_t idx_count = MIN(d->index_count, MALI_MAX_INDICES);

        /* Read Fragment RSD (64 bytes) */
        uint32_t f_rsd[16] = { 0 };
        if (!mt6768_mali_va_read(s, as_nr, d->state_va, f_rsd, sizeof(f_rsd))) {
            continue;
        }
        uint64_t frag_shader_va = rd64(f_rsd, 0) & ~0xfULL;
        if (!frag_shader_va) {
            continue;
        }

        /* Read Viewport & compute effective clip rect */
        int clip_x0 = (int)bx0;
        int clip_y0 = (int)by0;
        int clip_x1 = (int)bx1;
        int clip_y1 = (int)by1;

        if (d->viewport_va) {
            uint32_t vp[8] = { 0 };
            if (mt6768_mali_va_read(s, as_nr, d->viewport_va, vp, sizeof(vp))) {
                float vp_min_x = u32_to_f32(vp[0]);
                float vp_min_y = u32_to_f32(vp[1]);
                float vp_max_x = u32_to_f32(vp[2]);
                float vp_max_y = u32_to_f32(vp[3]);

                if (isfinite(vp_min_x)) {
                    int v = (int)ceilf(vp_min_x - 0.5f);
                    if (v > clip_x0) {
                        clip_x0 = v;
                    }
                }
                if (isfinite(vp_min_y)) {
                    int v = (int)ceilf(vp_min_y - 0.5f);
                    if (v > clip_y0) {
                        clip_y0 = v;
                    }
                }
                if (isfinite(vp_max_x)) {
                    int v = (int)floorf(vp_max_x - 0.5f);
                    if (v < clip_x1) {
                        clip_x1 = v;
                    }
                }
                if (isfinite(vp_max_y)) {
                    int v = (int)floorf(vp_max_y - 0.5f);
                    if (v < clip_y1) {
                        clip_y1 = v;
                    }
                }

                /* Scissor bounds are inclusive in Bifrost v7 */
                int sc_x0 = (int)(vp[6] & 0xffffu);
                int sc_y0 = (int)((vp[6] >> 16) & 0xffffu);
                int sc_x1 = (int)(vp[7] & 0xffffu);
                int sc_y1 = (int)((vp[7] >> 16) & 0xffffu);
                if (sc_x0 > clip_x0) { clip_x0 = sc_x0; }
                if (sc_y0 > clip_y0) { clip_y0 = sc_y0; }
                if (sc_x1 < clip_x1) { clip_x1 = sc_x1; }
                if (sc_y1 < clip_y1) { clip_y1 = sc_y1; }
            }
        }
        if (clip_x1 < clip_x0 || clip_y1 < clip_y0) {
            continue;
        }

        /* Read indices */
        uint32_t *indices = g_new(uint32_t, idx_count);
        bool idx_ok = true;

        if (d->index_type == MALI_INDEX_NONE) {
            for (uint32_t i = 0; i < idx_count; i++) {
                indices[i] = i;
            }
        } else if (!d->indices_va) {
            idx_ok = false;
        } else if (d->index_type == MALI_INDEX_UINT8) {
            uint8_t *raw = g_new(uint8_t, idx_count);
            idx_ok = mt6768_mali_va_read(s, as_nr, d->indices_va, raw, idx_count);
            if (idx_ok) {
                for (uint32_t i = 0; i < idx_count; i++) {
                    int32_t vid = (int32_t)raw[i] + d->base_vertex;
                    indices[i] = (vid > 0) ? (uint32_t)vid : 0u;
                }
            }
            g_free(raw);
        } else if (d->index_type == MALI_INDEX_UINT16) {
            uint16_t *raw = g_new(uint16_t, idx_count);
            idx_ok = mt6768_mali_va_read(s, as_nr, d->indices_va, raw,
                                         (size_t)idx_count * 2u);
            if (idx_ok) {
                for (uint32_t i = 0; i < idx_count; i++) {
                    int32_t vid = (int32_t)raw[i] + d->base_vertex;
                    indices[i] = (vid > 0) ? (uint32_t)vid : 0u;
                }
            }
            g_free(raw);
        } else if (d->index_type == MALI_INDEX_UINT32) {
            idx_ok = mt6768_mali_va_read(s, as_nr, d->indices_va, indices,
                                         (size_t)idx_count * 4u);
            if (idx_ok && d->base_vertex != 0) {
                for (uint32_t i = 0; i < idx_count; i++) {
                    int64_t vid = (int64_t)indices[i] + (int64_t)d->base_vertex;
                    indices[i] = (vid > 0) ? (uint32_t)vid : 0u;
                }
            }
        } else {
            idx_ok = false;
        }

        if (!idx_ok) {
            g_free(indices);
            continue;
        }

        /* Prepare Fragment MaliDrawCtx */
        MaliDrawCtx fctx;
        memset(&fctx, 0, sizeof(fctx));
        fctx.mali               = s;
        fctx.as_nr              = as_nr;
        fctx.fb_width           = fb_w;
        fctx.fb_height          = fb_h;
        fctx.rt_count           = rt_count;
        fctx.push_uniforms_va   = d->push_uniforms_va;
        fctx.push_uniform_count = (f_rsd[12] >> 15) & 0x7fu;
        fctx.ubos_va            = d->ubos_va;
        fctx.ubo_count          = f_rsd[4] & 0xffu;
        fctx.textures_va        = d->textures_va;
        fctx.texture_count      = (f_rsd[2] >> 16) & 0xffffu;
        fctx.samplers_va        = d->samplers_va;
        fctx.sampler_count      = f_rsd[2] & 0xffffu;
        fctx.attr_bufs_va       = d->attr_bufs_va;
        fctx.attrs_va           = d->attrs_va;
        fctx.attr_count         = f_rsd[3] & 0xffffu;
        fctx.var_bufs_va        = d->var_bufs_va;
        fctx.vars_va            = d->vars_va;
        fctx.var_count          = (f_rsd[3] >> 16) & 0xffffu;
        fctx.blend_descs_va     = d->state_va + 64u;
        fctx.atest_datum        = 0;
        fctx.tls_va             = read_tls_base(s, as_nr, d->thread_storage_va);

        for (uint32_t r = 0; r < rt_count; r++) {
            fctx.rt_rgba[r] = rt_rgba[r];
            uint32_t bdesc[4] = { 0 };
            if (mt6768_mali_va_read(s, as_nr, d->state_va + 64u + r * 16u,
                                    bdesc, sizeof(bdesc))) {
                /* FAU blend_descriptor_r = Blend.Internal (words 2..3) */
                fctx.blend_descs_raw[r] = rd64(bdesc, 2);
                memcpy(fctx.blend_descs[r], bdesc, sizeof(bdesc));
            }
        }
        fctx.blend_descs_valid = true;

        /* Preload push uniforms once per draw (eliminates millions of page walks/frame) */
        uint64_t f_push_u[128];
        if (fctx.push_uniforms_va) {
            uint32_t f_pu_cnt = MIN(fctx.push_uniform_count * 2u, 128u);
            if (f_pu_cnt == 0u) {
                f_pu_cnt = 128u;
            }
            memset(f_push_u, 0, sizeof(f_push_u));
            mt6768_mali_va_read(s, as_nr, fctx.push_uniforms_va,
                                f_push_u, f_pu_cnt * sizeof(uint64_t));
            fctx.push_u_ptr = f_push_u;
            fctx.push_u_len = 128u;
        }

        /* Optional IDVS Vertex Shader setup */
        bool run_idvs_vs = false;
        uint32_t v_rsd[16] = { 0 };
        uint32_t sec_rsd[16] = { 0 };
        uint64_t v_shader_va = 0;
        uint64_t v_sec_shader_va = 0;
        MaliDrawCtx vctx;
        memset(&vctx, 0, sizeof(vctx));

        if (d->job_type == MALI_JOB_IDVS && d->v_state_va) {
            if (mt6768_mali_va_read(s, as_nr, d->v_state_va, v_rsd, sizeof(v_rsd))) {
                v_shader_va = rd64(v_rsd, 0) & ~0xfULL;
                v_sec_shader_va = rd64(v_rsd, 14) & ~0xfULL;
                if (v_shader_va) {
                    run_idvs_vs = true;
                    vctx.mali               = s;
                    vctx.as_nr              = as_nr;
                    vctx.fb_width           = fb_w;
                    vctx.fb_height          = fb_h;
                    vctx.rt_count           = rt_count;
                    vctx.push_uniforms_va   = d->v_push_va;
                    vctx.push_uniform_count = (v_rsd[12] >> 15) & 0x7fu;
                    vctx.ubos_va            = d->v_ubos_va;
                    vctx.ubo_count          = v_rsd[4] & 0xffu;
                    vctx.textures_va        = d->v_textures_va;
                    vctx.texture_count      = (v_rsd[2] >> 16) & 0xffffu;
                    vctx.samplers_va        = d->v_samplers_va;
                    vctx.sampler_count      = v_rsd[2] & 0xffffu;
                    vctx.attr_bufs_va       = d->v_attr_bufs_va ? d->v_attr_bufs_va : d->attr_bufs_va;
                    vctx.attrs_va           = d->v_attrs_va ? d->v_attrs_va : d->attrs_va;
                    vctx.attr_count         = v_rsd[3] & 0xffffu;
                    vctx.var_bufs_va        = d->v_var_bufs_va ? d->v_var_bufs_va : d->var_bufs_va;
                    vctx.vars_va            = d->v_vars_va ? d->v_vars_va : d->vars_va;
                    vctx.var_count          = (v_rsd[3] >> 16) & 0xffffu;
                    vctx.tls_va             = fctx.tls_va;

                    if (v_sec_shader_va) {
                        memcpy(sec_rsd, v_rsd, sizeof(sec_rsd));
                        sec_rsd[0]  = v_rsd[14];
                        sec_rsd[1]  = v_rsd[15];
                        sec_rsd[12] = v_rsd[13]; /* Secondary preload */
                    }
                }
            }
        }

        /* Pre-read active fragment varying Attribute descriptors (rsd[3] can be 0
         * when libGLES_mali.so relies on VAR_TEX / LD_VAR_IMM without prefetch hint!) */
        uint32_t frag_var_count = mali_bifrost_shader_var_count(s, as_nr, frag_shader_va, f_rsd);
        MaliAttrDesc var_descs[MALI_MAX_VARYINGS];
        bool var_desc_ok[MALI_MAX_VARYINGS] = { false };
        uint64_t f_vars_va = d->vars_va ? d->vars_va : d->v_vars_va;
        for (uint32_t k = 0; k < frag_var_count; k++) {
            var_desc_ok[k] = read_attr_desc(s, as_nr, f_vars_va, k, &var_descs[k]);
        }

        /* Populate per-draw vertex cache (runs VS at most once per unique vertex per instance) */
        bool four_comp = (d->dcd_flags & 1u) != 0;
        uint64_t pos_base_va = d->pos_va ? d->pos_va : d->v_pos_va;
        uint32_t inst_size = decode_padded((d->dcd_flags >> 16) & 0xffu);

        /* Decode instance count from Bifrost Invocation (groups_z = num_instances;
         * groups_y = num_vertices in Mali vertex/tiler/IDVS jobs) */
        uint32_t inst_count = 1u;
        if (d->invocation_info != 0) {
            uint32_t wgy_sh = (d->invocation_info >> 16) & 0x3fu;
            uint32_t wgz_sh = (d->invocation_info >> 22) & 0x3fu;
            uint32_t gz = extract_bits(d->invocation_count, wgz_sh, 32u) + 1u;
            if (gz > 1u) {
                inst_count = MIN(gz, 2048u);
                if (g_inst_log_count < 10u) {
                    uint32_t gy = extract_bits(d->invocation_count, wgy_sh, wgz_sh) + 1u;
                    g_inst_log_count++;
                    qemu_log_mask(LOG_UNIMP,
                                  "mali-raster: instanced draw inv0=0x%x inv1=0x%x "
                                  "wgy_sh=%u wgz_sh=%u gy=%u gz=%u idx_cnt=%u inst_sz=%u\n",
                                  d->invocation_count, d->invocation_info,
                                  wgy_sh, wgz_sh, gy, gz, idx_count, inst_size);
                }
            }
        }

        /* Depth test config (Multisample, Misc @ f_rsd[8]) */
        uint32_t sample_mask = (f_rsd[8] & 0xffffu) ? (f_rsd[8] & 0xffffu) : 0x1u;
        uint32_t depth_func  = (f_rsd[8] >> 24) & 0x7u;
        bool depth_write     = ((f_rsd[8] >> 27) & 1u) != 0;
        bool use_depth       = fbd->has_zs_crc &&
                               (depth_write || (depth_func != MALI_FUNC_ALWAYS &&
                                                depth_func != MALI_FUNC_NEVER));
        if (use_depth && !depth_buf) {
            depth_buf = mali_acquire_depth_buf(fb_pixels);
            float z_init = (depth_func == MALI_FUNC_GREATER ||
                            depth_func == MALI_FUNC_GEQUAL) ? 0.0f : 1.0f;
            for (uint32_t y = by0; y <= by1; y++) {
                float *drow = depth_buf + (size_t)y * fb_w;
                for (uint32_t x = bx0; x <= bx1; x++) {
                    drow[x] = z_init;
                }
            }
        }

        bool last_provoking = ((d->dcd_flags >> 8) & 1u) != 0;

        for (uint32_t inst = 0; inst < inst_count; inst++) {
            MaliVertexCache vcache;
            vcache_init(&vcache, idx_count);
            MaliCachedVertex **vptrs = g_new(MaliCachedVertex *, idx_count);

            for (uint32_t i = 0; i < idx_count; i++) {
                bool is_new = false;
                MaliCachedVertex *cv = vcache_get_or_alloc(&vcache, indices[i], &is_new);
                if (cv && is_new) {
                    populate_vertex(s, as_nr, d, run_idvs_vs, &vctx,
                                    v_shader_va, v_rsd, v_sec_shader_va, sec_rsd,
                                    pos_base_va, four_comp, frag_var_count,
                                    var_descs, var_desc_ok,
                                    d->offset_start, inst_size, inst, cv);
                }
                vptrs[i] = cv;
            }

            if (is_fullscreen && !pass_v_set && idx_count >= 3u &&
                vptrs[0] && vptrs[1] && vptrs[2]) {
                memcpy(pass_v[0], vptrs[0]->pos, sizeof(float) * 4u);
                memcpy(pass_v[1], vptrs[1]->pos, sizeof(float) * 4u);
                memcpy(pass_v[2], vptrs[2]->pos, sizeof(float) * 4u);
                pass_v_set = true;
            }

            /* Primitive Assembly & Rasterization (Apple Metal fast-path -> CPU fallback) */
            bool ran_metal = false;
            if (mpass && use_depth) {
                g_fb_depth++;
            } else if (mpass) {
                ran_metal = mali_try_metal_draw(mpass, &fctx, f_rsd, frag_shader_va,
                                                d->draw_mode, d->dcd_flags,
                                                last_provoking, frag_var_count,
                                                var_descs, var_desc_ok,
                                                vptrs, idx_count,
                                                clip_x0, clip_y0, clip_x1, clip_y1,
                                                sample_mask, rt_dirty,
                                                rt_dirty_tiles, tiles_x, &pass_tris);
            }
            if (!ran_metal) {
                if (mpass) {
                    mali_metal_pass_flush(mpass);
                }
                switch (d->draw_mode) {
                case MALI_DRAW_TRIANGLES:
                    for (uint32_t i = 0; i + 2u < idx_count; i += 3u) {
                        const MaliCachedVertex *vp = last_provoking ? vptrs[i + 2u] : vptrs[i];
                        pass_tris++;
                        pass_frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                                         vptrs[i], vptrs[i + 1u],
                                                         vptrs[i + 2u], vp,
                                                         i / 3u, d->dcd_flags,
                                                         frag_var_count,
                                                         clip_x0, clip_y0,
                                                         clip_x1, clip_y1,
                                                         sample_mask, use_depth,
                                                         depth_func, depth_write,
                                                         depth_buf, rt_dirty,
                                                         rt_dirty_tiles, tiles_x);
                    }
                    break;

                case MALI_DRAW_TRIANGLE_STRIP:
                    for (uint32_t i = 0; i + 2u < idx_count; i++) {
                        const MaliCachedVertex *a = (i & 1u) ? vptrs[i + 1u] : vptrs[i];
                        const MaliCachedVertex *b = (i & 1u) ? vptrs[i] : vptrs[i + 1u];
                        const MaliCachedVertex *c = vptrs[i + 2u];
                        const MaliCachedVertex *vp = last_provoking ? vptrs[i + 2u] : vptrs[i];
                        pass_tris++;
                        pass_frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                                         a, b, c, vp,
                                                         i, d->dcd_flags,
                                                         frag_var_count,
                                                         clip_x0, clip_y0,
                                                         clip_x1, clip_y1,
                                                         sample_mask, use_depth,
                                                         depth_func, depth_write,
                                                         depth_buf, rt_dirty,
                                                         rt_dirty_tiles, tiles_x);
                    }
                    break;

                case MALI_DRAW_TRIANGLE_FAN:
                case MALI_DRAW_POLYGON:
                    for (uint32_t i = 1u; i + 1u < idx_count; i++) {
                        const MaliCachedVertex *vp = last_provoking ? vptrs[i + 1u] : vptrs[i];
                        pass_tris++;
                        pass_frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                                         vptrs[0], vptrs[i],
                                                         vptrs[i + 1u], vp,
                                                         i - 1u, d->dcd_flags,
                                                         frag_var_count,
                                                         clip_x0, clip_y0,
                                                         clip_x1, clip_y1,
                                                         sample_mask, use_depth,
                                                         depth_func, depth_write,
                                                         depth_buf, rt_dirty,
                                                         rt_dirty_tiles, tiles_x);
                    }
                    break;

                case MALI_DRAW_QUADS:
                    for (uint32_t i = 0; i + 3u < idx_count; i += 4u) {
                        const MaliCachedVertex *vp = last_provoking ? vptrs[i + 3u] : vptrs[i];
                        pass_tris += 2u;
                        pass_frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                                         vptrs[i], vptrs[i + 1u],
                                                         vptrs[i + 2u], vp,
                                                         i / 4u, d->dcd_flags,
                                                         frag_var_count,
                                                         clip_x0, clip_y0,
                                                         clip_x1, clip_y1,
                                                         sample_mask, use_depth,
                                                         depth_func, depth_write,
                                                         depth_buf, rt_dirty,
                                                         rt_dirty_tiles, tiles_x);
                        pass_frags += rasterize_triangle(&fctx, f_rsd, frag_shader_va,
                                                         vptrs[i], vptrs[i + 2u],
                                                         vptrs[i + 3u], vp,
                                                         i / 4u, d->dcd_flags,
                                                         frag_var_count,
                                                         clip_x0, clip_y0,
                                                         clip_x1, clip_y1,
                                                         sample_mask, use_depth,
                                                         depth_func, depth_write,
                                                         depth_buf, rt_dirty,
                                                         rt_dirty_tiles, tiles_x);
                    }
                    break;

                default:
                    break;
                }
                if (mpass) {
                    mali_metal_pass_notify_cpu_write(mpass);
                }
            }

            g_free(vptrs);
            vcache_free(&vcache);
        }
        g_free(indices);
    }

    /* Execute Bifrost v7 Post-Frame shader if present */
    if (fbd->frame_shader_dcds && fbd->post_frame != 0) {
        exec_frame_shader_dcd(s, as_nr, fbd, 2u, fbd->post_frame,
                              bx0, by0, bx1, by1, rt_count,
                              rt_rgba, rt_dirty, rt_dirty_tiles, tiles_x,
                              draw_count, mpass);
    }

    if (mpass) {
        mali_metal_pass_end(mpass);
        static int g_mp_stats_en = -1;
        if (g_mp_stats_en < 0) {
            g_mp_stats_en = (getenv("MALI_METAL_STATS") != NULL) ? 1 : 0;
        }
        if (g_mp_stats_en) {
            static uint32_t g_mp_stat_cnt;
            if ((++g_mp_stat_cnt % 25u) == 0u) {
                uint64_t md = 0, mf = 0, ms = 0;
                mali_metal_get_stats(&md, &mf, &ms);
                fprintf(stderr, "[mali-metal] stats: ok=%llu shaders=%llu | fb: depth=%llu blend=%llu shader=%llu tex=%llu preframe=%llu\n",
                        (unsigned long long)g_fb_metal_ok, (unsigned long long)ms,
                        (unsigned long long)g_fb_depth, (unsigned long long)g_fb_blend,
                        (unsigned long long)g_fb_shader, (unsigned long long)g_fb_tex,
                        (unsigned long long)g_fb_preframe);
            }
        }
    }

    /* Diagnostic pixel verification for fullscreen passes */
    if (is_fullscreen && rt_rgba[0]) {
        uint32_t fs_pass_idx = ++g_fs_pass_count;
        if (draw_count >= 2u) {
            g_fs_pass_d2_count++;
        }
        bool log_this = (fs_pass_idx >= 35u && fs_pass_idx <= 160u);
        if (log_this) {
            uint32_t nonclear = 0;
            uint32_t nonblack = 0;
            uint32_t clr0 = rtds[0].clear_rgba8;
            for (size_t i = 0; i < fb_pixels; i++) {
                uint32_t pix = rt_rgba[0][i];
                if (pix != clr0) {
                    nonclear++;
                }
                if ((pix & 0x00ffffffu) != 0) {
                    nonblack++;
                }
            }
            qemu_log_mask(
                LOG_UNIMP,
                "mali-raster: pass #%u AS%u %ux%u b=[%u,%u..%u,%u] pre=%u ctw=%u blk=%u "
                "draws=%u tris=%u frags=%u nonclear=%u nonblack=%u clr=0x%08x base=0x%" PRIx64 "\n",
                fs_pass_idx, as_nr, fb_w, fb_h,
                bx0, by0, bx1, by1, fbd->pre_frame0, rtds[0].clean_tile_write, rtds[0].wb_block,
                draw_count, pass_tris,
                (uint32_t)MIN(pass_frags, (uint64_t)UINT32_MAX),
                nonclear, nonblack, clr0,
                (rtds[0].wb_block >= MALI_BLOCK_AFBC)
                    ? rtds[0].afbc_header_va : rtds[0].wb_base);
        }
    }

    /* Optional Bifrost v7 Tile Enable Map (EGL_KHR_partial_update damage mask).
     * Each bit in the Bifrost v7 TEM covers a 32x32 pixel super-tile (2x2 of
     * 16x16 tiles), with row stride in bytes (`fbd->tem_stride`, e.g. 64B). */
    uint8_t *tem_bitmap = NULL;
    uint32_t tem_stride = 0;
    uint32_t tem_rows = (fb_h + 31u) >> 5;
    if (fbd->has_tem && fbd->tem_va && tem_rows > 0) {
        uint32_t tem_cols = (fb_w + 31u) >> 5;
        tem_stride = fbd->tem_stride ? fbd->tem_stride : ((tem_cols + 7u) >> 3);
        size_t tem_bytes = (size_t)tem_rows * tem_stride;
        if (tem_bytes > 0 && tem_bytes <= 65536u) {
            tem_bitmap = g_malloc0(tem_bytes);
            if (!mt6768_mali_va_read(s, as_nr, fbd->tem_va, tem_bitmap, tem_bytes)) {
                g_free(tem_bitmap);
                tem_bitmap = NULL;
            }
        }
    }

    /* Writeback modified / cleared render targets and free temporary buffers */
    for (uint32_t rt = 0; rt < rt_count; rt++) {
        if (rt_rgba[rt]) {
            if (rtds[rt].write_enable && (rt_dirty[rt] || fbd->pre_frame0 == 0)) {
                /*
                 * CRITICAL TBDR rule:
                 * When pre_frame0 == 0, the render pass CLEARED the bounding box
                 * to rtds[rt].clear_rgba8 (even on tiles with zero primitives!).
                 * Without Transaction Elimination CRCs, skipping untouched tiles
                 * on a clear pass leaves stale pixels from previous BufferQueue
                 * frames frozen in blank regions (e.g. scrolling Settings!).
                 * Only skip untouched tiles when pre_frame0 != 0 (partial reload).
                 */
                bool skip_clean = (!rtds[rt].clean_tile_write &&
                                   fbd->pre_frame0 != 0 &&
                                   rt_dirty_tiles[rt] != NULL);
                if (!skip_clean && !tem_bitmap) {
                    mali_mem_rt_store(s, as_nr, &rtds[rt], fb_w, fb_h,
                                      bx0, by0, bx1, by1, rt_rgba[rt]);
                } else {
                    bool wide_afbc = (rtds[rt].wb_block >= MALI_BLOCK_AFBC &&
                                      rtds[rt].afbc_wide_block);
                    uint32_t ty0 = by0 >> 4;
                    uint32_t ty1 = by1 >> 4;
                    uint32_t tx0 = bx0 >> 4;
                    uint32_t tx1 = bx1 >> 4;
                    for (uint32_t ty = ty0; ty <= ty1; ty++) {
                        const uint8_t *trow = skip_clean
                                            ? (rt_dirty_tiles[rt] + (size_t)ty * tiles_x)
                                            : NULL;
                        uint32_t sty = ty >> 1;
                        const uint8_t *tem_row = (tem_bitmap && sty < tem_rows)
                                               ? (tem_bitmap + (size_t)sty * tem_stride)
                                               : NULL;
                        uint32_t tx = tx0;
                        while (tx <= tx1) {
                            while (tx <= tx1) {
                                bool en = true;
                                if (tem_row) {
                                    uint32_t stx = tx >> 1;
                                    if ((stx >> 3) < tem_stride) {
                                        en = ((tem_row[stx >> 3] >> (stx & 7u)) & 1u) != 0;
                                    }
                                }
                                if (en && trow) {
                                    en = trow[tx] != 0;
                                }
                                if (en) {
                                    break;
                                }
                                tx++;
                            }
                            if (tx > tx1) {
                                break;
                            }
                            uint32_t run_s = tx;
                            while (tx <= tx1) {
                                bool en = true;
                                if (tem_row) {
                                    uint32_t stx = tx >> 1;
                                    if ((stx >> 3) < tem_stride) {
                                        en = ((tem_row[stx >> 3] >> (stx & 7u)) & 1u) != 0;
                                    }
                                }
                                if (en && trow) {
                                    en = trow[tx] != 0;
                                }
                                if (!en) {
                                    break;
                                }
                                tx++;
                            }
                            uint32_t run_e = tx - 1u;
                            uint32_t sx0 = MAX(bx0, wide_afbc ? ((run_s & ~1u) << 4) : (run_s << 4));
                            uint32_t sx1 = MIN(bx1, wide_afbc ? (((run_e | 1u) << 4) + 15u) : ((run_e << 4) + 15u));
                            uint32_t sy0 = MAX(by0, ty << 4);
                            uint32_t sy1 = MIN(by1, (ty << 4) + 15u);
                            mali_mem_rt_store(s, as_nr, &rtds[rt], fb_w, fb_h,
                                              sx0, sy0, sx1, sy1, rt_rgba[rt]);
                        }
                    }
                }
            }
        }
    }
    g_free(tem_bitmap);
}
