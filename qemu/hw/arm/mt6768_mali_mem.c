/*
 * ARM Mali-G52 MC2 (Bifrost v7) Memory, Texture/Sampler, AFBC & Blend Engine
 *
 * Implements:
 *   - Bifrost v7 22-bit Pixel Format decoder (UNORM, SNORM, FLOAT, INT/UINT,
 *     sRGB, RGB Component Order & 12-bit Component Swizzle)
 *   - 16x16 Mali U-Interleaved (space-filling curve) tile codec
 *   - AFBC v1.2 16x16 (and 32x8 wide) superblock encoder & decoder
 *     (linear & 8x8 tiled headers, solid-color & raw uncompressed subblocks)
 *   - Render Target load & store (Linear, U-Interleaved, AFBC, AFBC-Tiled)
 *   - 2D Texture/Sampler unit (wrap modes, nearest/bilinear, mip levels,
 *     Linear / U-Interleaved / AFBC layouts, per-draw coherent tile cache)
 *   - Bifrost v7 Fixed-Function Blend engine (A + B * C equation, sRGB,
 *     alpha-to-one, color mask)
 */

#ifndef MALI_EMU_DYLIB
#include "qemu/osdep.h"
#include "qemu/log.h"
#endif
#include <math.h>
#include "mt6768_mali_gpu.h"

/* =========================================================================
 * Bifrost v7 GenXML Enum Constants (from mesa-panfrost/genxml/v7.xml)
 * ========================================================================= */

/* v7 Format IDs (bits [19:12] of 22-bit Pixel Format) */
#define V7_FMT_R4A4_UNORM         5
#define V7_FMT_A4R4_UNORM         6
#define V7_FMT_R8A8_UNORM         24
#define V7_FMT_A8R8_UNORM         25
#define V7_FMT_A8_UNORM           26
#define V7_FMT_RGB565             64
#define V7_FMT_RGB5_A1_UNORM      65
#define V7_FMT_A1_BGR5_UNORM      66
#define V7_FMT_RGB10_A2_UNORM     67
#define V7_FMT_A2_BGR10_UNORM     68
#define V7_FMT_RGB10_A2_SNORM     69
#define V7_FMT_A2_BGR10_SNORM     70
#define V7_FMT_RGB10_A2UI         71
#define V7_FMT_A2_BGR10UI         72
#define V7_FMT_RGB10_A2I          73
#define V7_FMT_A2_BGR10I          74
#define V7_FMT_Z16_UNORM          75
#define V7_FMT_Z32                76
#define V7_FMT_Z24X8_UNORM        77
#define V7_FMT_X8Z24              78
#define V7_FMT_R32_FIXED          81
#define V7_FMT_RG32_FIXED         82
#define V7_FMT_RGB32_FIXED        83
#define V7_FMT_RGBA32_FIXED       84
#define V7_FMT_X24S8              85
#define V7_FMT_S8X24              86
#define V7_FMT_R11F_G11F_B10F     89
#define V7_FMT_B10F_G11F_R11F     90
#define V7_FMT_R9F_G9F_B9F_E5F    91
#define V7_FMT_E5F_B9F_G9F_R9F    92
#define V7_FMT_S8                 93
#define V7_FMT_SNAP4              94
#define V7_FMT_CONSTANT           95

#define V7_FMT_R8_SNORM           99
#define V7_FMT_R16_SNORM          100
#define V7_FMT_R32_SNORM          101
#define V7_FMT_RG4_SNORM          106
#define V7_FMT_RG8_SNORM          107
#define V7_FMT_RG16_SNORM         108
#define V7_FMT_RG32_SNORM         109
#define V7_FMT_RGB8_SNORM         115
#define V7_FMT_RGB16_SNORM        116
#define V7_FMT_RGB32_SNORM        117
#define V7_FMT_RGBA2_SNORM        121
#define V7_FMT_RGBA4_SNORM        122
#define V7_FMT_RGBA8_SNORM        123
#define V7_FMT_RGBA16_SNORM       124
#define V7_FMT_RGBA32_SNORM       125

#define V7_FMT_R8UI               131
#define V7_FMT_R16UI              132
#define V7_FMT_R32UI              133
#define V7_FMT_RG4UI              138
#define V7_FMT_RG8UI              139
#define V7_FMT_RG16UI             140
#define V7_FMT_RG32UI             141
#define V7_FMT_RGB8UI             147
#define V7_FMT_RGB16UI            148
#define V7_FMT_RGB32UI            149
#define V7_FMT_RGBA2UI            153
#define V7_FMT_RGBA4UI            154
#define V7_FMT_RGBA8UI            155
#define V7_FMT_RGBA16UI           156
#define V7_FMT_RGBA32UI           157

#define V7_FMT_R8_UNORM           163
#define V7_FMT_R16_UNORM          164
#define V7_FMT_R32_UNORM          165
#define V7_FMT_R32F               167
#define V7_FMT_RG4_UNORM          170
#define V7_FMT_RG8_UNORM          171
#define V7_FMT_RG16_UNORM         172
#define V7_FMT_RG32_UNORM         173
#define V7_FMT_RG32F              175
#define V7_FMT_RGB8_UNORM         179
#define V7_FMT_RGB16_UNORM        180
#define V7_FMT_RGB32_UNORM        181
#define V7_FMT_RGB32F             183
#define V7_FMT_RGBA2_UNORM        185
#define V7_FMT_RGBA4_UNORM        186
#define V7_FMT_RGBA8_UNORM        187
#define V7_FMT_RGBA16_UNORM       188
#define V7_FMT_RGBA32_UNORM       189
#define V7_FMT_RGBA32F            191

#define V7_FMT_R8I                195
#define V7_FMT_R16I               196
#define V7_FMT_R32I               197
#define V7_FMT_R16F               199
#define V7_FMT_RG4I               202
#define V7_FMT_RG8I               203
#define V7_FMT_RG16I              204
#define V7_FMT_RG32I              205
#define V7_FMT_RG16F              207
#define V7_FMT_RGB8I              211
#define V7_FMT_RGB16I             212
#define V7_FMT_RGB32I             213
#define V7_FMT_RGB16F             215
#define V7_FMT_RGBA2I             217
#define V7_FMT_RGBA4I             218
#define V7_FMT_RGBA8I             219
#define V7_FMT_RGBA16I            220
#define V7_FMT_RGBA32I            221
#define V7_FMT_RGBA16F            223

#define V7_FMT_SNAP4_V            230
#define V7_FMT_R32F_RTZ           231
#define V7_FMT_RGBA8_TB           237
#define V7_FMT_RGB10_A2_TB        238
#define V7_FMT_RG32F_RTZ          239
#define V7_FMT_RGB32F_RTZ         247
#define V7_FMT_RGBA32F_RTZ        255

/* Additional Color Writeback Formats (from v7.xml Color Format) */
#define MALI_CFMT_R8G8B8_FROM_A2  22
#define MALI_CFMT_R10G10B10A2     24
#define MALI_CFMT_A2B10G10R10     25
#define MALI_CFMT_R5G5B5A1        28
#define MALI_CFMT_A1B5G5R5        29

/* Additional Internal Formats */
#define MALI_IFMT_RAW8            32
#define MALI_IFMT_RAW16           33
#define MALI_IFMT_RAW32           34

/* Texture Layouts */
#define MALI_TEX_LAYOUT_TILED     1
#define MALI_TEX_LAYOUT_LINEAR    2
#define MALI_TEX_LAYOUT_AFBC      12

/* AFBC Surface Flags (lower 6 bits of Surface With Stride Pointer) */
#define MALI_AFBC_FLAG_YTR                 (1u << 0)
#define MALI_AFBC_FLAG_SPLIT_BLOCK         (1u << 1)
#define MALI_AFBC_FLAG_WIDE_BLOCK          (1u << 2)
#define MALI_AFBC_FLAG_TILED_HEADER        (1u << 3)
#define MALI_AFBC_FLAG_PREFETCH            (1u << 4)
#define MALI_AFBC_FLAG_CHECK_PAYLOAD_RANGE (1u << 5)

/* Sampler Wrap Modes */
#define MALI_WRAP_REPEAT                  8
#define MALI_WRAP_CLAMP_TO_EDGE           9
#define MALI_WRAP_CLAMP_TO_BORDER         11
#define MALI_WRAP_MIRRORED_REPEAT         12
#define MALI_WRAP_MIRRORED_CLAMP_TO_EDGE  13
#define MALI_WRAP_MIRRORED_CLAMP_TO_BORDER 15

/* Sampler Mipmap Modes */
#define MALI_MIPMAP_NEAREST               0
#define MALI_MIPMAP_NONE                  1
#define MALI_MIPMAP_PERF_TRILINEAR        2
#define MALI_MIPMAP_TRILINEAR             3

/* Blend Modes */
#define MALI_BLEND_MODE_SHADER            0
#define MALI_BLEND_MODE_OPAQUE            1
#define MALI_BLEND_MODE_FIXED_FUNCTION    2
#define MALI_BLEND_MODE_OFF               3

/* =========================================================================
 * Low-level Helpers: Unaligned Loads, Float Conversions, sRGB, U-Order
 * ========================================================================= */

static inline uint16_t ld_u16_le(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t ld_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void st_u16_le(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline void st_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static inline uint64_t rd64_w(const uint32_t *w, unsigned idx)
{
    return (uint64_t)w[idx] | ((uint64_t)w[idx + 1] << 32);
}

static inline float bits_to_f32(uint32_t b)
{
    float f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

static inline uint32_t f32_to_bits(float f)
{
    uint32_t b;
    memcpy(&b, &f, sizeof(b));
    return b;
}

static inline uint8_t f32_to_u8(float v)
{
    if (!(v > 0.0f)) {
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    return (uint8_t)(v * 255.0f + 0.5f);
}

static inline int32_t sign_extend(uint32_t v, unsigned bits)
{
    uint32_t shift = 32u - bits;
    return (int32_t)(v << shift) >> shift;
}

static inline float snorm_to_f32(int32_t v, unsigned bits)
{
    float denom = (float)((1u << (bits - 1u)) - 1u);
    float r = (float)v / denom;
    return (r < -1.0f) ? -1.0f : r;
}

static float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t e = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    return bits_to_f32(bits);
}

static float uf11_to_f32(uint32_t v)
{
    uint32_t exp  = (v >> 6) & 0x1fu;
    uint32_t mant = v & 0x3fu;
    if (exp == 0) {
        return (mant == 0) ? 0.0f : ldexpf((float)mant, -20);
    }
    if (exp == 31) {
        return bits_to_f32(0x7f800000u | (mant << 17));
    }
    return bits_to_f32(((exp + 112u) << 23) | (mant << 17));
}

static float uf10_to_f32(uint32_t v)
{
    uint32_t exp  = (v >> 5) & 0x1fu;
    uint32_t mant = v & 0x1fu;
    if (exp == 0) {
        return (mant == 0) ? 0.0f : ldexpf((float)mant, -19);
    }
    if (exp == 31) {
        return bits_to_f32(0x7f800000u | (mant << 18));
    }
    return bits_to_f32(((exp + 112u) << 23) | (mant << 18));
}

/* Read-only sRGB -> linear LUT (lock-free, zero runtime initialization) */
static const float srgb_to_linear_lut[256] = {
                0.0f,  3.03526984e-04f,  6.07053967e-04f,  9.10580951e-04f,
     1.21410793e-03f,  1.51763492e-03f,  1.82116190e-03f,  2.12468888e-03f,
     2.42821587e-03f,  2.73174285e-03f,  3.03526984e-03f,  3.34653576e-03f,
     3.67650732e-03f,  4.02471702e-03f,  4.39144204e-03f,  4.77695348e-03f,
     5.18151670e-03f,  5.60539162e-03f,  6.04883302e-03f,  6.51209079e-03f,
     6.99541019e-03f,  7.49903204e-03f,  8.02319299e-03f,  8.56812562e-03f,
     9.13405870e-03f,  9.72121732e-03f,  1.03298230e-02f,  1.09600940e-02f,
     1.16122452e-02f,  1.22864884e-02f,  1.29830323e-02f,  1.37020830e-02f,
     1.44438436e-02f,  1.52085144e-02f,  1.59962934e-02f,  1.68073758e-02f,
     1.76419545e-02f,  1.85002201e-02f,  1.93823610e-02f,  2.02885631e-02f,
     2.12190104e-02f,  2.21738848e-02f,  2.31533662e-02f,  2.41576324e-02f,
     2.51868596e-02f,  2.62412219e-02f,  2.73208916e-02f,  2.84260395e-02f,
     2.95568344e-02f,  3.07134437e-02f,  3.18960331e-02f,  3.31047666e-02f,
     3.43398068e-02f,  3.56013149e-02f,  3.68894504e-02f,  3.82043716e-02f,
     3.95462353e-02f,  4.09151969e-02f,  4.23114106e-02f,  4.37350293e-02f,
     4.51862044e-02f,  4.66650863e-02f,  4.81718242e-02f,  4.97065660e-02f,
     5.12694584e-02f,  5.28606470e-02f,  5.44802764e-02f,  5.61284900e-02f,
     5.78054302e-02f,  5.95112382e-02f,  6.12460542e-02f,  6.30100177e-02f,
     6.48032667e-02f,  6.66259386e-02f,  6.84781698e-02f,  7.03600957e-02f,
     7.22718507e-02f,  7.42135684e-02f,  7.61853815e-02f,  7.81874218e-02f,
     8.02198203e-02f,  8.22827071e-02f,  8.43762115e-02f,  8.65004620e-02f,
     8.86555863e-02f,  9.08417112e-02f,  9.30589628e-02f,  9.53074666e-02f,
     9.75873471e-02f,  9.98987282e-02f,  1.02241733e-01f,  1.04616484e-01f,
     1.07023103e-01f,  1.09461711e-01f,  1.11932428e-01f,  1.14435374e-01f,
     1.16970668e-01f,  1.19538428e-01f,  1.22138772e-01f,  1.24771818e-01f,
     1.27437680e-01f,  1.30136477e-01f,  1.32868322e-01f,  1.35633330e-01f,
     1.38431615e-01f,  1.41263291e-01f,  1.44128471e-01f,  1.47027266e-01f,
     1.49959790e-01f,  1.52926152e-01f,  1.55926464e-01f,  1.58960835e-01f,
     1.62029376e-01f,  1.65132195e-01f,  1.68269400e-01f,  1.71441101e-01f,
     1.74647404e-01f,  1.77888416e-01f,  1.81164244e-01f,  1.84474995e-01f,
     1.87820772e-01f,  1.91201683e-01f,  1.94617830e-01f,  1.98069320e-01f,
     2.01556254e-01f,  2.05078736e-01f,  2.08636870e-01f,  2.12230757e-01f,
     2.15860500e-01f,  2.19526200e-01f,  2.23227957e-01f,  2.26965874e-01f,
     2.30740049e-01f,  2.34550582e-01f,  2.38397574e-01f,  2.42281122e-01f,
     2.46201327e-01f,  2.50158285e-01f,  2.54152094e-01f,  2.58182853e-01f,
     2.62250658e-01f,  2.66355605e-01f,  2.70497791e-01f,  2.74677312e-01f,
     2.78894263e-01f,  2.83148740e-01f,  2.87440838e-01f,  2.91770650e-01f,
     2.96138271e-01f,  3.00543794e-01f,  3.04987314e-01f,  3.09468923e-01f,
     3.13988713e-01f,  3.18546778e-01f,  3.23143209e-01f,  3.27778098e-01f,
     3.32451536e-01f,  3.37163615e-01f,  3.41914425e-01f,  3.46704056e-01f,
     3.51532600e-01f,  3.56400144e-01f,  3.61306780e-01f,  3.66252596e-01f,
     3.71237680e-01f,  3.76262123e-01f,  3.81326011e-01f,  3.86429434e-01f,
     3.91572478e-01f,  3.96755231e-01f,  4.01977780e-01f,  4.07240212e-01f,
     4.12542613e-01f,  4.17885071e-01f,  4.23267670e-01f,  4.28690497e-01f,
     4.34153636e-01f,  4.39657174e-01f,  4.45201195e-01f,  4.50785783e-01f,
     4.56411023e-01f,  4.62077000e-01f,  4.67783796e-01f,  4.73531496e-01f,
     4.79320183e-01f,  4.85149940e-01f,  4.91020850e-01f,  4.96932995e-01f,
     5.02886458e-01f,  5.08881321e-01f,  5.14917665e-01f,  5.20995573e-01f,
     5.27115126e-01f,  5.33276404e-01f,  5.39479489e-01f,  5.45724461e-01f,
     5.52011402e-01f,  5.58340390e-01f,  5.64711506e-01f,  5.71124829e-01f,
     5.77580440e-01f,  5.84078418e-01f,  5.90618841e-01f,  5.97201788e-01f,
     6.03827339e-01f,  6.10495571e-01f,  6.17206562e-01f,  6.23960392e-01f,
     6.30757136e-01f,  6.37596874e-01f,  6.44479682e-01f,  6.51405637e-01f,
     6.58374817e-01f,  6.65387298e-01f,  6.72443157e-01f,  6.79542470e-01f,
     6.86685312e-01f,  6.93871761e-01f,  7.01101892e-01f,  7.08375780e-01f,
     7.15693501e-01f,  7.23055129e-01f,  7.30460740e-01f,  7.37910409e-01f,
     7.45404210e-01f,  7.52942217e-01f,  7.60524505e-01f,  7.68151147e-01f,
     7.75822218e-01f,  7.83537792e-01f,  7.91297940e-01f,  7.99102738e-01f,
     8.06952258e-01f,  8.14846572e-01f,  8.22785754e-01f,  8.30769877e-01f,
     8.38799012e-01f,  8.46873232e-01f,  8.54992608e-01f,  8.63157213e-01f,
     8.71367119e-01f,  8.79622397e-01f,  8.87923118e-01f,  8.96269353e-01f,
     9.04661174e-01f,  9.13098652e-01f,  9.21581856e-01f,  9.30110858e-01f,
     9.38685728e-01f,  9.47306537e-01f,  9.55973353e-01f,  9.64686248e-01f,
     9.73445290e-01f,  9.82250550e-01f,  9.91102097e-01f,             1.0f,
};

static inline float srgb_to_linear(float c)
{
    if (!(c > 0.0f)) {
        return 0.0f;
    }
    if (c >= 1.0f) {
        return 1.0f;
    }
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return powf((c + 0.055f) / 1.055f, 2.4f);
}

static inline float linear_to_srgb(float c)
{
    if (!(c > 0.0f)) {
        return 0.0f;
    }
    if (c >= 1.0f) {
        return 1.0f;
    }
    if (c <= 0.0031308f) {
        return c * 12.92f;
    }
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Mali 16x16 U-Interleaved (space-filling curve) pixel index */
static inline uint32_t mali_u_order_index(uint32_t x, uint32_t y)
{
    uint32_t t = x ^ y;
    return ((t & 1u) << 0) | ((y & 1u) << 1)
         | ((t & 2u) << 1) | ((y & 2u) << 2)
         | ((t & 4u) << 2) | ((y & 4u) << 3)
         | ((t & 8u) << 3) | ((y & 8u) << 4);
}

/* =========================================================================
 * Coherent Generation Counter (invalidates thread-local caches on RT I/O)
 * ========================================================================= */

static uint64_t g_mem_gen = 1;

static inline uint64_t mali_mem_gen_load(void)
{
    return __atomic_load_n(&g_mem_gen, __ATOMIC_ACQUIRE);
}

static inline void mali_mem_gen_bump(void)
{
    __atomic_add_fetch(&g_mem_gen, 1, __ATOMIC_RELEASE);
}

void mali_mem_invalidate_caches(void)
{
    mali_mem_gen_bump();
}

/* =========================================================================
 * 1. Bifrost v7 22-bit Pixel Format Decoder
 * ========================================================================= */

uint32_t mali_mem_pixel_fmt_bpp(uint32_t pixel_fmt)
{
    uint32_t fmt_id = (pixel_fmt >> 12) & 0xffu;

    switch (fmt_id) {
    case V7_FMT_CONSTANT:
        return 0;

    case V7_FMT_R4A4_UNORM:
    case V7_FMT_A4R4_UNORM:
    case V7_FMT_A8_UNORM:
    case V7_FMT_S8:
    case V7_FMT_R8_SNORM:
    case V7_FMT_RG4_SNORM:
    case V7_FMT_RGBA2_SNORM:
    case V7_FMT_R8UI:
    case V7_FMT_RG4UI:
    case V7_FMT_RGBA2UI:
    case V7_FMT_R8_UNORM:
    case V7_FMT_RG4_UNORM:
    case V7_FMT_RGBA2_UNORM:
    case V7_FMT_R8I:
    case V7_FMT_RG4I:
    case V7_FMT_RGBA2I:
        return 1;

    case V7_FMT_R8A8_UNORM:
    case V7_FMT_A8R8_UNORM:
    case V7_FMT_RGB565:
    case V7_FMT_RGB5_A1_UNORM:
    case V7_FMT_A1_BGR5_UNORM:
    case V7_FMT_Z16_UNORM:
    case V7_FMT_R16_SNORM:
    case V7_FMT_RG8_SNORM:
    case V7_FMT_RGBA4_SNORM:
    case V7_FMT_R16UI:
    case V7_FMT_RG8UI:
    case V7_FMT_RGBA4UI:
    case V7_FMT_R16_UNORM:
    case V7_FMT_RG8_UNORM:
    case V7_FMT_RGBA4_UNORM:
    case V7_FMT_R16I:
    case V7_FMT_R16F:
    case V7_FMT_RG8I:
    case V7_FMT_RGBA4I:
        return 2;

    case V7_FMT_RGB8_SNORM:
    case V7_FMT_RGB8UI:
    case V7_FMT_RGB8_UNORM:
    case V7_FMT_RGB8I:
        return 3;

    case V7_FMT_RGB10_A2_UNORM:
    case V7_FMT_A2_BGR10_UNORM:
    case V7_FMT_RGB10_A2_SNORM:
    case V7_FMT_A2_BGR10_SNORM:
    case V7_FMT_RGB10_A2UI:
    case V7_FMT_A2_BGR10UI:
    case V7_FMT_RGB10_A2I:
    case V7_FMT_A2_BGR10I:
    case V7_FMT_Z32:
    case V7_FMT_Z24X8_UNORM:
    case V7_FMT_X8Z24:
    case V7_FMT_R32_FIXED:
    case V7_FMT_X24S8:
    case V7_FMT_S8X24:
    case V7_FMT_R11F_G11F_B10F:
    case V7_FMT_B10F_G11F_R11F:
    case V7_FMT_R9F_G9F_B9F_E5F:
    case V7_FMT_E5F_B9F_G9F_R9F:
    case V7_FMT_R32_SNORM:
    case V7_FMT_RG16_SNORM:
    case V7_FMT_RGBA8_SNORM:
    case V7_FMT_R32UI:
    case V7_FMT_RG16UI:
    case V7_FMT_RGBA8UI:
    case V7_FMT_R32_UNORM:
    case V7_FMT_R32F:
    case V7_FMT_R32F_RTZ:
    case V7_FMT_RG16_UNORM:
    case V7_FMT_RGBA8_UNORM:
    case V7_FMT_RGBA8_TB:
    case V7_FMT_RGB10_A2_TB:
    case V7_FMT_R32I:
    case V7_FMT_RG16I:
    case V7_FMT_RG16F:
    case V7_FMT_RGBA8I:
        return 4;

    case V7_FMT_RGB16_SNORM:
    case V7_FMT_RGB16UI:
    case V7_FMT_RGB16_UNORM:
    case V7_FMT_RGB16I:
    case V7_FMT_RGB16F:
        return 6;

    case V7_FMT_RG32_FIXED:
    case V7_FMT_RG32_SNORM:
    case V7_FMT_RGBA16_SNORM:
    case V7_FMT_RG32UI:
    case V7_FMT_RGBA16UI:
    case V7_FMT_RG32_UNORM:
    case V7_FMT_RG32F:
    case V7_FMT_RG32F_RTZ:
    case V7_FMT_RGBA16_UNORM:
    case V7_FMT_RG32I:
    case V7_FMT_RGBA16I:
    case V7_FMT_RGBA16F:
        return 8;

    case V7_FMT_RGB32_FIXED:
    case V7_FMT_RGB32_SNORM:
    case V7_FMT_RGB32UI:
    case V7_FMT_RGB32_UNORM:
    case V7_FMT_RGB32F:
    case V7_FMT_RGB32F_RTZ:
    case V7_FMT_RGB32I:
        return 12;

    case V7_FMT_RGBA32_FIXED:
    case V7_FMT_SNAP4:
    case V7_FMT_SNAP4_V:
    case V7_FMT_RGBA32_SNORM:
    case V7_FMT_RGBA32UI:
    case V7_FMT_RGBA32_UNORM:
    case V7_FMT_RGBA32F:
    case V7_FMT_RGBA32F_RTZ:
    case V7_FMT_RGBA32I:
        return 16;

    default:
        return 4;
    }
}

/*
 * Map Bifrost v7 RGB Component Order (bits [11:0] of Pixel Format) to
 * logical output channel selectors {R, G, B, A}, where each selector is:
 *   0=mem[0], 1=mem[1], 2=mem[2], 3=mem[3], 4=0, 5=1
 * Also supports legacy 12-bit Component Swizzle if bits [11:8] != 0.
 */
static void decode_comp_order(uint32_t comp_order, uint8_t sel[4])
{
    if ((comp_order & 0xf00u) != 0) {
        /* 12-bit Component Swizzle */
        sel[0] = (uint8_t)((comp_order >> 0) & 7u);
        sel[1] = (uint8_t)((comp_order >> 3) & 7u);
        sel[2] = (uint8_t)((comp_order >> 6) & 7u);
        sel[3] = (uint8_t)((comp_order >> 9) & 7u);
        return;
    }

    switch (comp_order) {
    case 0:   /* RGBA */ sel[0] = 0; sel[1] = 1; sel[2] = 2; sel[3] = 3; break;
    case 2:   /* GRBA */ sel[0] = 1; sel[1] = 0; sel[2] = 2; sel[3] = 3; break;
    case 4:   /* BGRA */ sel[0] = 2; sel[1] = 1; sel[2] = 0; sel[3] = 3; break;
    case 8:   /* ARGB */ sel[0] = 1; sel[1] = 2; sel[2] = 3; sel[3] = 0; break;
    case 10:  /* AGRB */ sel[0] = 2; sel[1] = 1; sel[2] = 3; sel[3] = 0; break;
    case 12:  /* ABGR */ sel[0] = 3; sel[1] = 2; sel[2] = 1; sel[3] = 0; break;
    case 16:  /* RGB1 */ sel[0] = 0; sel[1] = 1; sel[2] = 2; sel[3] = 5; break;
    case 18:  /* GRB1 */ sel[0] = 1; sel[1] = 0; sel[2] = 2; sel[3] = 5; break;
    case 20:  /* BGR1 */ sel[0] = 2; sel[1] = 1; sel[2] = 0; sel[3] = 5; break;
    case 24:  /* 1RGB */ sel[0] = 1; sel[1] = 2; sel[2] = 3; sel[3] = 5; break;
    case 26:  /* 1GRB */ sel[0] = 2; sel[1] = 1; sel[2] = 3; sel[3] = 5; break;
    case 28:  /* 1BGR */ sel[0] = 3; sel[1] = 2; sel[2] = 1; sel[3] = 5; break;
    case 226: /* RRRR */ sel[0] = 0; sel[1] = 0; sel[2] = 0; sel[3] = 0; break;
    case 227: /* RRR1 */ sel[0] = 0; sel[1] = 0; sel[2] = 0; sel[3] = 5; break;
    case 228: /* RRRA */ sel[0] = 0; sel[1] = 0; sel[2] = 0; sel[3] = 3; break;
    case 229: /* 000A */ sel[0] = 4; sel[1] = 4; sel[2] = 4; sel[3] = 3; break;
    case 230: /* 0001 */ sel[0] = 4; sel[1] = 4; sel[2] = 4; sel[3] = 5; break;
    case 231: /* 0000 */ sel[0] = 4; sel[1] = 4; sel[2] = 4; sel[3] = 4; break;
    case 240: /* R000 */ sel[0] = 0; sel[1] = 4; sel[2] = 4; sel[3] = 4; break;
    case 242: /* RBGA */ sel[0] = 0; sel[1] = 2; sel[2] = 1; sel[3] = 3; break;
    default:             sel[0] = 0; sel[1] = 1; sel[2] = 2; sel[3] = 3; break;
    }
}

void mali_mem_decode_pixel_fmt(uint32_t pixel_fmt, const uint8_t *src,
                               float out_f[4], uint32_t out_u[4])
{
    uint32_t comp_order = pixel_fmt & 0xfffu;
    uint32_t fmt_id     = (pixel_fmt >> 12) & 0xffu;
    bool     is_srgb    = ((pixel_fmt >> 20) & 1u) != 0;

    if (!src) {
        if (out_f) {
            out_f[0] = 0.0f; out_f[1] = 0.0f; out_f[2] = 0.0f; out_f[3] = 1.0f;
        }
        if (out_u) {
            out_u[0] = 0u; out_u[1] = 0u; out_u[2] = 0u; out_u[3] = 1u;
        }
        return;
    }

    /* Fast path for the most common Android texture formats (RGBA8/BGRA8/R8 UNORM) */
    if (!out_u && out_f && !is_srgb && fmt_id == V7_FMT_RGBA8_UNORM) {
        const float inv255 = 1.0f / 255.0f;
        if (comp_order == 0u || comp_order == 0x688u) {
            out_f[0] = (float)src[0] * inv255;
            out_f[1] = (float)src[1] * inv255;
            out_f[2] = (float)src[2] * inv255;
            out_f[3] = (float)src[3] * inv255;
            return;
        }
        if (comp_order == 4u) { /* BGRA */
            out_f[0] = (float)src[2] * inv255;
            out_f[1] = (float)src[1] * inv255;
            out_f[2] = (float)src[0] * inv255;
            out_f[3] = (float)src[3] * inv255;
            return;
        }
    }

    float    rf[6] = { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f };
    uint32_t ru[6] = { 0u,   0u,   0u,   1u,   0u,   1u   };

    switch (fmt_id) {
    /* ---- Special / Packed UNORM ---- */
    case V7_FMT_R4A4_UNORM: {
        uint8_t b = src[0];
        ru[0] = b & 0xfu;
        ru[3] = (b >> 4) & 0xfu;
        rf[0] = (float)ru[0] / 15.0f;
        rf[3] = (float)ru[3] / 15.0f;
        break;
    }
    case V7_FMT_A4R4_UNORM: {
        uint8_t b = src[0];
        ru[3] = b & 0xfu;
        ru[0] = (b >> 4) & 0xfu;
        rf[0] = (float)ru[0] / 15.0f;
        rf[3] = (float)ru[3] / 15.0f;
        break;
    }
    case V7_FMT_R8A8_UNORM:
        ru[0] = src[0];
        ru[3] = src[1];
        rf[0] = (float)ru[0] / 255.0f;
        rf[3] = (float)ru[3] / 255.0f;
        break;
    case V7_FMT_A8R8_UNORM:
        ru[3] = src[0];
        ru[0] = src[1];
        rf[0] = (float)ru[0] / 255.0f;
        rf[3] = (float)ru[3] / 255.0f;
        break;
    case V7_FMT_A8_UNORM:
        ru[3] = src[0];
        rf[3] = (float)ru[3] / 255.0f;
        break;

    case V7_FMT_RGB565: {
        uint16_t v = ld_u16_le(src);
        ru[0] = (v >> 0) & 0x1fu;
        ru[1] = (v >> 5) & 0x3fu;
        ru[2] = (v >> 11) & 0x1fu;
        ru[3] = 1u;
        rf[0] = (float)ru[0] / 31.0f;
        rf[1] = (float)ru[1] / 63.0f;
        rf[2] = (float)ru[2] / 31.0f;
        rf[3] = 1.0f;
        break;
    }
    case V7_FMT_RGB5_A1_UNORM: {
        uint16_t v = ld_u16_le(src);
        ru[0] = (v >> 0) & 0x1fu;
        ru[1] = (v >> 5) & 0x1fu;
        ru[2] = (v >> 10) & 0x1fu;
        ru[3] = (v >> 15) & 1u;
        rf[0] = (float)ru[0] / 31.0f;
        rf[1] = (float)ru[1] / 31.0f;
        rf[2] = (float)ru[2] / 31.0f;
        rf[3] = (float)ru[3];
        break;
    }
    case V7_FMT_A1_BGR5_UNORM: {
        uint16_t v = ld_u16_le(src);
        ru[3] = (v >> 0) & 1u;
        ru[2] = (v >> 1) & 0x1fu;
        ru[1] = (v >> 6) & 0x1fu;
        ru[0] = (v >> 11) & 0x1fu;
        rf[0] = (float)ru[0] / 31.0f;
        rf[1] = (float)ru[1] / 31.0f;
        rf[2] = (float)ru[2] / 31.0f;
        rf[3] = (float)ru[3];
        break;
    }
    case V7_FMT_RGB10_A2_UNORM:
    case V7_FMT_RGB10_A2_TB: {
        uint32_t v = ld_u32_le(src);
        ru[0] = (v >> 0) & 0x3ffu;
        ru[1] = (v >> 10) & 0x3ffu;
        ru[2] = (v >> 20) & 0x3ffu;
        ru[3] = (v >> 30) & 0x3u;
        rf[0] = (float)ru[0] / 1023.0f;
        rf[1] = (float)ru[1] / 1023.0f;
        rf[2] = (float)ru[2] / 1023.0f;
        rf[3] = (float)ru[3] / 3.0f;
        break;
    }
    case V7_FMT_A2_BGR10_UNORM: {
        uint32_t v = ld_u32_le(src);
        ru[3] = (v >> 0) & 0x3u;
        ru[2] = (v >> 2) & 0x3ffu;
        ru[1] = (v >> 12) & 0x3ffu;
        ru[0] = (v >> 22) & 0x3ffu;
        rf[0] = (float)ru[0] / 1023.0f;
        rf[1] = (float)ru[1] / 1023.0f;
        rf[2] = (float)ru[2] / 1023.0f;
        rf[3] = (float)ru[3] / 3.0f;
        break;
    }
    case V7_FMT_RGB10_A2_SNORM: {
        uint32_t v = ld_u32_le(src);
        int32_t r = sign_extend((v >> 0) & 0x3ffu, 10);
        int32_t g = sign_extend((v >> 10) & 0x3ffu, 10);
        int32_t b = sign_extend((v >> 20) & 0x3ffu, 10);
        int32_t a = sign_extend((v >> 30) & 0x3u, 2);
        ru[0] = (uint32_t)r; ru[1] = (uint32_t)g;
        ru[2] = (uint32_t)b; ru[3] = (uint32_t)a;
        rf[0] = snorm_to_f32(r, 10);
        rf[1] = snorm_to_f32(g, 10);
        rf[2] = snorm_to_f32(b, 10);
        rf[3] = snorm_to_f32(a, 2);
        break;
    }
    case V7_FMT_A2_BGR10_SNORM: {
        uint32_t v = ld_u32_le(src);
        int32_t a = sign_extend((v >> 0) & 0x3u, 2);
        int32_t b = sign_extend((v >> 2) & 0x3ffu, 10);
        int32_t g = sign_extend((v >> 12) & 0x3ffu, 10);
        int32_t r = sign_extend((v >> 22) & 0x3ffu, 10);
        ru[0] = (uint32_t)r; ru[1] = (uint32_t)g;
        ru[2] = (uint32_t)b; ru[3] = (uint32_t)a;
        rf[0] = snorm_to_f32(r, 10);
        rf[1] = snorm_to_f32(g, 10);
        rf[2] = snorm_to_f32(b, 10);
        rf[3] = snorm_to_f32(a, 2);
        break;
    }
    case V7_FMT_RGB10_A2UI: {
        uint32_t v = ld_u32_le(src);
        ru[0] = (v >> 0) & 0x3ffu;
        ru[1] = (v >> 10) & 0x3ffu;
        ru[2] = (v >> 20) & 0x3ffu;
        ru[3] = (v >> 30) & 0x3u;
        rf[0] = (float)ru[0]; rf[1] = (float)ru[1];
        rf[2] = (float)ru[2]; rf[3] = (float)ru[3];
        break;
    }
    case V7_FMT_A2_BGR10UI: {
        uint32_t v = ld_u32_le(src);
        ru[3] = (v >> 0) & 0x3u;
        ru[2] = (v >> 2) & 0x3ffu;
        ru[1] = (v >> 12) & 0x3ffu;
        ru[0] = (v >> 22) & 0x3ffu;
        rf[0] = (float)ru[0]; rf[1] = (float)ru[1];
        rf[2] = (float)ru[2]; rf[3] = (float)ru[3];
        break;
    }
    case V7_FMT_RGB10_A2I: {
        uint32_t v = ld_u32_le(src);
        int32_t r = sign_extend((v >> 0) & 0x3ffu, 10);
        int32_t g = sign_extend((v >> 10) & 0x3ffu, 10);
        int32_t b = sign_extend((v >> 20) & 0x3ffu, 10);
        int32_t a = sign_extend((v >> 30) & 0x3u, 2);
        ru[0] = (uint32_t)r; ru[1] = (uint32_t)g;
        ru[2] = (uint32_t)b; ru[3] = (uint32_t)a;
        rf[0] = (float)r; rf[1] = (float)g;
        rf[2] = (float)b; rf[3] = (float)a;
        break;
    }
    case V7_FMT_A2_BGR10I: {
        uint32_t v = ld_u32_le(src);
        int32_t a = sign_extend((v >> 0) & 0x3u, 2);
        int32_t b = sign_extend((v >> 2) & 0x3ffu, 10);
        int32_t g = sign_extend((v >> 12) & 0x3ffu, 10);
        int32_t r = sign_extend((v >> 22) & 0x3ffu, 10);
        ru[0] = (uint32_t)r; ru[1] = (uint32_t)g;
        ru[2] = (uint32_t)b; ru[3] = (uint32_t)a;
        rf[0] = (float)r; rf[1] = (float)g;
        rf[2] = (float)b; rf[3] = (float)a;
        break;
    }

    /* ---- Depth / Stencil / Packed Float / Fixed ---- */
    case V7_FMT_Z16_UNORM:
        ru[0] = ld_u16_le(src);
        rf[0] = (float)ru[0] / 65535.0f;
        break;
    case V7_FMT_Z32:
        ru[0] = ld_u32_le(src);
        rf[0] = bits_to_f32(ru[0]);
        break;
    case V7_FMT_Z24X8_UNORM:
        ru[0] = ld_u32_le(src) & 0xffffffu;
        rf[0] = (float)ru[0] / 16777215.0f;
        break;
    case V7_FMT_X8Z24:
        ru[0] = ld_u32_le(src) >> 8;
        rf[0] = (float)ru[0] / 16777215.0f;
        break;
    case V7_FMT_S8:
        ru[0] = src[0];
        rf[0] = (float)ru[0];
        break;
    case V7_FMT_X24S8:
        ru[0] = ld_u32_le(src) >> 24;
        rf[0] = (float)ru[0];
        break;
    case V7_FMT_S8X24:
        ru[0] = ld_u32_le(src) & 0xffu;
        rf[0] = (float)ru[0];
        break;
    case V7_FMT_R11F_G11F_B10F: {
        uint32_t v = ld_u32_le(src);
        rf[0] = uf11_to_f32((v >> 0) & 0x7ffu);
        rf[1] = uf11_to_f32((v >> 11) & 0x7ffu);
        rf[2] = uf10_to_f32((v >> 22) & 0x3ffu);
        ru[0] = f32_to_bits(rf[0]);
        ru[1] = f32_to_bits(rf[1]);
        ru[2] = f32_to_bits(rf[2]);
        break;
    }
    case V7_FMT_B10F_G11F_R11F: {
        uint32_t v = ld_u32_le(src);
        rf[2] = uf10_to_f32((v >> 0) & 0x3ffu);
        rf[1] = uf11_to_f32((v >> 10) & 0x7ffu);
        rf[0] = uf11_to_f32((v >> 21) & 0x7ffu);
        ru[0] = f32_to_bits(rf[0]);
        ru[1] = f32_to_bits(rf[1]);
        ru[2] = f32_to_bits(rf[2]);
        break;
    }
    case V7_FMT_R9F_G9F_B9F_E5F: {
        uint32_t v = ld_u32_le(src);
        float scale = ldexpf(1.0f, (int)((v >> 27) & 0x1fu) - 24);
        rf[0] = (float)((v >> 0) & 0x1ffu) * scale;
        rf[1] = (float)((v >> 9) & 0x1ffu) * scale;
        rf[2] = (float)((v >> 18) & 0x1ffu) * scale;
        ru[0] = f32_to_bits(rf[0]);
        ru[1] = f32_to_bits(rf[1]);
        ru[2] = f32_to_bits(rf[2]);
        break;
    }
    case V7_FMT_E5F_B9F_G9F_R9F: {
        uint32_t v = ld_u32_le(src);
        float scale = ldexpf(1.0f, (int)(v & 0x1fu) - 24);
        rf[2] = (float)((v >> 5) & 0x1ffu) * scale;
        rf[1] = (float)((v >> 14) & 0x1ffu) * scale;
        rf[0] = (float)((v >> 23) & 0x1ffu) * scale;
        ru[0] = f32_to_bits(rf[0]);
        ru[1] = f32_to_bits(rf[1]);
        ru[2] = f32_to_bits(rf[2]);
        break;
    }
    case V7_FMT_R32_FIXED:
    case V7_FMT_RG32_FIXED:
    case V7_FMT_RGB32_FIXED:
    case V7_FMT_RGBA32_FIXED: {
        unsigned nc = fmt_id - V7_FMT_R32_FIXED + 1u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int32_t)ld_u32_le(src + i * 4u);
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv / 65536.0f;
        }
        break;
    }

    /* ---- UNORM ---- */
    case V7_FMT_R8_UNORM:
        ru[0] = src[0];
        rf[0] = (float)ru[0] / 255.0f;
        break;
    case V7_FMT_RG8_UNORM:
        ru[0] = src[0]; ru[1] = src[1];
        rf[0] = (float)ru[0] / 255.0f;
        rf[1] = (float)ru[1] / 255.0f;
        break;
    case V7_FMT_RGB8_UNORM:
        ru[0] = src[0]; ru[1] = src[1]; ru[2] = src[2];
        rf[0] = (float)ru[0] / 255.0f;
        rf[1] = (float)ru[1] / 255.0f;
        rf[2] = (float)ru[2] / 255.0f;
        break;
    case V7_FMT_RGBA8_UNORM:
    case V7_FMT_RGBA8_TB:
        ru[0] = src[0]; ru[1] = src[1]; ru[2] = src[2]; ru[3] = src[3];
        rf[0] = (float)ru[0] / 255.0f;
        rf[1] = (float)ru[1] / 255.0f;
        rf[2] = (float)ru[2] / 255.0f;
        rf[3] = (float)ru[3] / 255.0f;
        break;
    case V7_FMT_RG4_UNORM:
        ru[0] = src[0] & 0xfu;
        ru[1] = (src[0] >> 4) & 0xfu;
        rf[0] = (float)ru[0] / 15.0f;
        rf[1] = (float)ru[1] / 15.0f;
        break;
    case V7_FMT_RGBA2_UNORM:
        ru[0] = (src[0] >> 0) & 3u;
        ru[1] = (src[0] >> 2) & 3u;
        ru[2] = (src[0] >> 4) & 3u;
        ru[3] = (src[0] >> 6) & 3u;
        rf[0] = (float)ru[0] / 3.0f;
        rf[1] = (float)ru[1] / 3.0f;
        rf[2] = (float)ru[2] / 3.0f;
        rf[3] = (float)ru[3] / 3.0f;
        break;
    case V7_FMT_RGBA4_UNORM: {
        uint16_t v = ld_u16_le(src);
        ru[0] = (v >> 0) & 0xfu;
        ru[1] = (v >> 4) & 0xfu;
        ru[2] = (v >> 8) & 0xfu;
        ru[3] = (v >> 12) & 0xfu;
        rf[0] = (float)ru[0] / 15.0f;
        rf[1] = (float)ru[1] / 15.0f;
        rf[2] = (float)ru[2] / 15.0f;
        rf[3] = (float)ru[3] / 15.0f;
        break;
    }
    case V7_FMT_R16_UNORM:
    case V7_FMT_RG16_UNORM:
    case V7_FMT_RGB16_UNORM:
    case V7_FMT_RGBA16_UNORM: {
        unsigned nc = (fmt_id == V7_FMT_R16_UNORM) ? 1u
                    : (fmt_id == V7_FMT_RG16_UNORM) ? 2u
                    : (fmt_id == V7_FMT_RGB16_UNORM) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            ru[i] = ld_u16_le(src + i * 2u);
            rf[i] = (float)ru[i] / 65535.0f;
        }
        break;
    }
    case V7_FMT_R32_UNORM:
    case V7_FMT_RG32_UNORM:
    case V7_FMT_RGB32_UNORM:
    case V7_FMT_RGBA32_UNORM: {
        unsigned nc = (fmt_id == V7_FMT_R32_UNORM) ? 1u
                    : (fmt_id == V7_FMT_RG32_UNORM) ? 2u
                    : (fmt_id == V7_FMT_RGB32_UNORM) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            ru[i] = ld_u32_le(src + i * 4u);
            rf[i] = (float)((double)ru[i] / 4294967295.0);
        }
        break;
    }

    /* ---- SNORM ---- */
    case V7_FMT_R8_SNORM:
    case V7_FMT_RG8_SNORM:
    case V7_FMT_RGB8_SNORM:
    case V7_FMT_RGBA8_SNORM: {
        unsigned nc = (fmt_id == V7_FMT_R8_SNORM) ? 1u
                    : (fmt_id == V7_FMT_RG8_SNORM) ? 2u
                    : (fmt_id == V7_FMT_RGB8_SNORM) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int8_t)src[i];
            ru[i] = (uint32_t)sv;
            rf[i] = snorm_to_f32(sv, 8);
        }
        break;
    }
    case V7_FMT_RG4_SNORM: {
        int32_t s0 = sign_extend(src[0] & 0xfu, 4);
        int32_t s1 = sign_extend((src[0] >> 4) & 0xfu, 4);
        ru[0] = (uint32_t)s0; ru[1] = (uint32_t)s1;
        rf[0] = snorm_to_f32(s0, 4);
        rf[1] = snorm_to_f32(s1, 4);
        break;
    }
    case V7_FMT_RGBA2_SNORM:
        for (unsigned i = 0; i < 4; i++) {
            int32_t sv = sign_extend((src[0] >> (i * 2u)) & 3u, 2);
            ru[i] = (uint32_t)sv;
            rf[i] = snorm_to_f32(sv, 2);
        }
        break;
    case V7_FMT_RGBA4_SNORM: {
        uint16_t v = ld_u16_le(src);
        for (unsigned i = 0; i < 4; i++) {
            int32_t sv = sign_extend((v >> (i * 4u)) & 0xfu, 4);
            ru[i] = (uint32_t)sv;
            rf[i] = snorm_to_f32(sv, 4);
        }
        break;
    }
    case V7_FMT_R16_SNORM:
    case V7_FMT_RG16_SNORM:
    case V7_FMT_RGB16_SNORM:
    case V7_FMT_RGBA16_SNORM: {
        unsigned nc = (fmt_id == V7_FMT_R16_SNORM) ? 1u
                    : (fmt_id == V7_FMT_RG16_SNORM) ? 2u
                    : (fmt_id == V7_FMT_RGB16_SNORM) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int16_t)ld_u16_le(src + i * 2u);
            ru[i] = (uint32_t)sv;
            rf[i] = snorm_to_f32(sv, 16);
        }
        break;
    }
    case V7_FMT_R32_SNORM:
    case V7_FMT_RG32_SNORM:
    case V7_FMT_RGB32_SNORM:
    case V7_FMT_RGBA32_SNORM: {
        unsigned nc = (fmt_id == V7_FMT_R32_SNORM) ? 1u
                    : (fmt_id == V7_FMT_RG32_SNORM) ? 2u
                    : (fmt_id == V7_FMT_RGB32_SNORM) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int32_t)ld_u32_le(src + i * 4u);
            ru[i] = (uint32_t)sv;
            float r = (float)((double)sv / 2147483647.0);
            rf[i] = (r < -1.0f) ? -1.0f : r;
        }
        break;
    }

    /* ---- FLOAT32 ---- */
    case V7_FMT_R32F:
    case V7_FMT_R32F_RTZ:
    case V7_FMT_RG32F:
    case V7_FMT_RG32F_RTZ:
    case V7_FMT_RGB32F:
    case V7_FMT_RGB32F_RTZ:
    case V7_FMT_RGBA32F:
    case V7_FMT_RGBA32F_RTZ:
    case V7_FMT_SNAP4:
    case V7_FMT_SNAP4_V: {
        unsigned nc = (fmt_id == V7_FMT_R32F || fmt_id == V7_FMT_R32F_RTZ) ? 1u
                    : (fmt_id == V7_FMT_RG32F || fmt_id == V7_FMT_RG32F_RTZ) ? 2u
                    : (fmt_id == V7_FMT_RGB32F || fmt_id == V7_FMT_RGB32F_RTZ) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            uint32_t bits = ld_u32_le(src + i * 4u);
            ru[i] = bits;
            rf[i] = bits_to_f32(bits);
        }
        break;
    }

    /* ---- FLOAT16 ---- */
    case V7_FMT_R16F:
    case V7_FMT_RG16F:
    case V7_FMT_RGB16F:
    case V7_FMT_RGBA16F: {
        unsigned nc = (fmt_id == V7_FMT_R16F) ? 1u
                    : (fmt_id == V7_FMT_RG16F) ? 2u
                    : (fmt_id == V7_FMT_RGB16F) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            rf[i] = fp16_to_f32(ld_u16_le(src + i * 2u));
            ru[i] = f32_to_bits(rf[i]);
        }
        break;
    }

    /* ---- UINT ---- */
    case V7_FMT_R8UI:
    case V7_FMT_RG8UI:
    case V7_FMT_RGB8UI:
    case V7_FMT_RGBA8UI: {
        unsigned nc = (fmt_id == V7_FMT_R8UI) ? 1u
                    : (fmt_id == V7_FMT_RG8UI) ? 2u
                    : (fmt_id == V7_FMT_RGB8UI) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            ru[i] = src[i];
            rf[i] = (float)ru[i];
        }
        break;
    }
    case V7_FMT_RG4UI:
        ru[0] = src[0] & 0xfu;
        ru[1] = (src[0] >> 4) & 0xfu;
        rf[0] = (float)ru[0]; rf[1] = (float)ru[1];
        break;
    case V7_FMT_RGBA2UI:
        for (unsigned i = 0; i < 4; i++) {
            ru[i] = (src[0] >> (i * 2u)) & 3u;
            rf[i] = (float)ru[i];
        }
        break;
    case V7_FMT_RGBA4UI: {
        uint16_t v = ld_u16_le(src);
        for (unsigned i = 0; i < 4; i++) {
            ru[i] = (v >> (i * 4u)) & 0xfu;
            rf[i] = (float)ru[i];
        }
        break;
    }
    case V7_FMT_R16UI:
    case V7_FMT_RG16UI:
    case V7_FMT_RGB16UI:
    case V7_FMT_RGBA16UI: {
        unsigned nc = (fmt_id == V7_FMT_R16UI) ? 1u
                    : (fmt_id == V7_FMT_RG16UI) ? 2u
                    : (fmt_id == V7_FMT_RGB16UI) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            ru[i] = ld_u16_le(src + i * 2u);
            rf[i] = (float)ru[i];
        }
        break;
    }
    case V7_FMT_R32UI:
    case V7_FMT_RG32UI:
    case V7_FMT_RGB32UI:
    case V7_FMT_RGBA32UI: {
        unsigned nc = (fmt_id == V7_FMT_R32UI) ? 1u
                    : (fmt_id == V7_FMT_RG32UI) ? 2u
                    : (fmt_id == V7_FMT_RGB32UI) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            ru[i] = ld_u32_le(src + i * 4u);
            rf[i] = (float)ru[i];
        }
        break;
    }

    /* ---- SINT ---- */
    case V7_FMT_R8I:
    case V7_FMT_RG8I:
    case V7_FMT_RGB8I:
    case V7_FMT_RGBA8I: {
        unsigned nc = (fmt_id == V7_FMT_R8I) ? 1u
                    : (fmt_id == V7_FMT_RG8I) ? 2u
                    : (fmt_id == V7_FMT_RGB8I) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int8_t)src[i];
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv;
        }
        break;
    }
    case V7_FMT_RG4I: {
        int32_t s0 = sign_extend(src[0] & 0xfu, 4);
        int32_t s1 = sign_extend((src[0] >> 4) & 0xfu, 4);
        ru[0] = (uint32_t)s0; ru[1] = (uint32_t)s1;
        rf[0] = (float)s0; rf[1] = (float)s1;
        break;
    }
    case V7_FMT_RGBA2I:
        for (unsigned i = 0; i < 4; i++) {
            int32_t sv = sign_extend((src[0] >> (i * 2u)) & 3u, 2);
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv;
        }
        break;
    case V7_FMT_RGBA4I: {
        uint16_t v = ld_u16_le(src);
        for (unsigned i = 0; i < 4; i++) {
            int32_t sv = sign_extend((v >> (i * 4u)) & 0xfu, 4);
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv;
        }
        break;
    }
    case V7_FMT_R16I:
    case V7_FMT_RG16I:
    case V7_FMT_RGB16I:
    case V7_FMT_RGBA16I: {
        unsigned nc = (fmt_id == V7_FMT_R16I) ? 1u
                    : (fmt_id == V7_FMT_RG16I) ? 2u
                    : (fmt_id == V7_FMT_RGB16I) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int16_t)ld_u16_le(src + i * 2u);
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv;
        }
        break;
    }
    case V7_FMT_R32I:
    case V7_FMT_RG32I:
    case V7_FMT_RGB32I:
    case V7_FMT_RGBA32I: {
        unsigned nc = (fmt_id == V7_FMT_R32I) ? 1u
                    : (fmt_id == V7_FMT_RG32I) ? 2u
                    : (fmt_id == V7_FMT_RGB32I) ? 3u : 4u;
        for (unsigned i = 0; i < nc; i++) {
            int32_t sv = (int32_t)ld_u32_le(src + i * 4u);
            ru[i] = (uint32_t)sv;
            rf[i] = (float)sv;
        }
        break;
    }

    default:
        /* Fallback: treat as RGBA8_UNORM */
        ru[0] = src[0]; ru[1] = src[1]; ru[2] = src[2]; ru[3] = src[3];
        rf[0] = (float)ru[0] / 255.0f;
        rf[1] = (float)ru[1] / 255.0f;
        rf[2] = (float)ru[2] / 255.0f;
        rf[3] = (float)ru[3] / 255.0f;
        break;
    }

    /* Apply RGB Component Order (or 12-bit swizzle) */
    uint8_t sel[4];
    decode_comp_order(comp_order, sel);

    if (out_f) {
        for (int i = 0; i < 4; i++) {
            uint8_t s = sel[i];
            out_f[i] = (s < 6u) ? rf[s] : 0.0f;
        }
        if (is_srgb) {
            out_f[0] = srgb_to_linear(out_f[0]);
            out_f[1] = srgb_to_linear(out_f[1]);
            out_f[2] = srgb_to_linear(out_f[2]);
        }
    }
    if (out_u) {
        for (int i = 0; i < 4; i++) {
            uint8_t s = sel[i];
            out_u[i] = (s < 6u) ? ru[s] : 0u;
        }
    }
}

/* =========================================================================
 * 2. RT Pixel Format Helpers (Pack / Unpack + Swizzle)
 * ========================================================================= */

static uint32_t resolve_rt_fmt(const MaliRtdInfo *rtd)
{
    if (rtd->wb_fmt != MALI_CFMT_NATIVE) {
        return rtd->wb_fmt;
    }
    switch (rtd->internal_fmt) {
    case MALI_IFMT_R5G6B5A0:
        return MALI_CFMT_R5G6B5;
    case MALI_IFMT_R4G4B4A4:
        return MALI_CFMT_R4G4B4A4;
    case MALI_IFMT_R5G5B5A1:
        return MALI_CFMT_R5G5B5A1;
    case MALI_IFMT_R10G10B10A2:
        return MALI_CFMT_R10G10B10A2;
    case MALI_IFMT_RAW8:
        return MALI_CFMT_RAW8;
    case MALI_IFMT_RAW16:
        return MALI_CFMT_RAW16;
    default:
        return MALI_CFMT_R8G8B8A8;
    }
}

static uint32_t rt_fmt_bpp(uint32_t eff_fmt)
{
    switch (eff_fmt) {
    case MALI_CFMT_RAW8:
    case MALI_CFMT_R8:
        return 1;
    case MALI_CFMT_RAW16:
    case MALI_CFMT_R8G8:
    case MALI_CFMT_R4G4B4A4:
    case MALI_CFMT_R5G6B5:
    case MALI_CFMT_R5G5B5A1:
    case MALI_CFMT_A1B5G5R5:
        return 2;
    case MALI_CFMT_RAW24:
    case MALI_CFMT_R8G8B8:
    case MALI_CFMT_R8G8B8_FROM_A2:
        return 3;
    case MALI_CFMT_RAW32:
    case MALI_CFMT_R8G8B8A8:
    case MALI_CFMT_R10G10B10A2:
    case MALI_CFMT_A2B10G10R10:
    case MALI_CFMT_NATIVE:
        return 4;
    default:
        return 0;
    }
}

static inline uint32_t apply_swizzle_rgba8(uint32_t rgba, uint32_t swz)
{
    uint8_t c[6] = {
        (uint8_t)(rgba & 0xffu),
        (uint8_t)((rgba >> 8) & 0xffu),
        (uint8_t)((rgba >> 16) & 0xffu),
        (uint8_t)((rgba >> 24) & 0xffu),
        0x00u,
        0xffu,
    };
    uint32_t s0 = (swz >> 0) & 7u;
    uint32_t s1 = (swz >> 3) & 7u;
    uint32_t s2 = (swz >> 6) & 7u;
    uint32_t s3 = (swz >> 9) & 7u;
    return (uint32_t)(s0 < 6u ? c[s0] : 0u)
         | ((uint32_t)(s1 < 6u ? c[s1] : 0u) << 8)
         | ((uint32_t)(s2 < 6u ? c[s2] : 0u) << 16)
         | ((uint32_t)(s3 < 6u ? c[s3] : 0u) << 24);
}

static inline uint32_t invert_swizzle_rgba8(uint32_t mem_rgba, uint32_t swz)
{
    uint8_t m[4] = {
        (uint8_t)(mem_rgba & 0xffu),
        (uint8_t)((mem_rgba >> 8) & 0xffu),
        (uint8_t)((mem_rgba >> 16) & 0xffu),
        (uint8_t)((mem_rgba >> 24) & 0xffu),
    };
    uint8_t out[4] = { 0u, 0u, 0u, 0xffu };
    for (int i = 3; i >= 0; i--) {
        uint32_t sel = (swz >> (i * 3)) & 7u;
        if (sel < 4u) {
            out[sel] = m[i];
        }
    }
    return (uint32_t)out[0]
         | ((uint32_t)out[1] << 8)
         | ((uint32_t)out[2] << 16)
         | ((uint32_t)out[3] << 24);
}

/* Pack canonical RGBA8888 -> guest pixel bytes (using eff_fmt + rtd->swizzle) */
static inline void pack_rt_pixel(uint8_t *dst, uint32_t rgba,
                                 uint32_t eff_fmt, uint32_t swz)
{
    uint32_t s = apply_swizzle_rgba8(rgba, swz);
    uint8_t c0 = (uint8_t)(s & 0xffu);
    uint8_t c1 = (uint8_t)((s >> 8) & 0xffu);
    uint8_t c2 = (uint8_t)((s >> 16) & 0xffu);
    uint8_t c3 = (uint8_t)((s >> 24) & 0xffu);

    switch (eff_fmt) {
    case MALI_CFMT_RAW8:
    case MALI_CFMT_R8:
        dst[0] = c0;
        break;
    case MALI_CFMT_RAW16:
    case MALI_CFMT_R8G8:
        dst[0] = c0;
        dst[1] = c1;
        break;
    case MALI_CFMT_R4G4B4A4: {
        uint16_t v = (uint16_t)((c0 >> 4)
                   | ((c1 >> 4) << 4)
                   | ((c2 >> 4) << 8)
                   | ((c3 >> 4) << 12));
        st_u16_le(dst, v);
        break;
    }
    case MALI_CFMT_R5G6B5: {
        uint16_t v = (uint16_t)(((c0 >> 3) & 0x1fu)
                   | (((c1 >> 2) & 0x3fu) << 5)
                   | (((c2 >> 3) & 0x1fu) << 11));
        st_u16_le(dst, v);
        break;
    }
    case MALI_CFMT_R5G5B5A1: {
        uint16_t v = (uint16_t)(((c0 >> 3) & 0x1fu)
                   | (((c1 >> 3) & 0x1fu) << 5)
                   | (((c2 >> 3) & 0x1fu) << 10)
                   | ((c3 >= 128u ? 1u : 0u) << 15));
        st_u16_le(dst, v);
        break;
    }
    case MALI_CFMT_A1B5G5R5: {
        uint16_t v = (uint16_t)((c3 >= 128u ? 1u : 0u)
                   | (((c2 >> 3) & 0x1fu) << 1)
                   | (((c1 >> 3) & 0x1fu) << 6)
                   | (((c0 >> 3) & 0x1fu) << 11));
        st_u16_le(dst, v);
        break;
    }
    case MALI_CFMT_RAW24:
    case MALI_CFMT_R8G8B8:
    case MALI_CFMT_R8G8B8_FROM_A2:
        dst[0] = c0;
        dst[1] = c1;
        dst[2] = c2;
        break;
    case MALI_CFMT_R10G10B10A2: {
        uint32_t r10 = ((uint32_t)c0 << 2) | ((uint32_t)c0 >> 6);
        uint32_t g10 = ((uint32_t)c1 << 2) | ((uint32_t)c1 >> 6);
        uint32_t b10 = ((uint32_t)c2 << 2) | ((uint32_t)c2 >> 6);
        uint32_t a2  = ((uint32_t)c3 >> 6) & 3u;
        st_u32_le(dst, r10 | (g10 << 10) | (b10 << 20) | (a2 << 30));
        break;
    }
    case MALI_CFMT_A2B10G10R10: {
        uint32_t r10 = ((uint32_t)c0 << 2) | ((uint32_t)c0 >> 6);
        uint32_t g10 = ((uint32_t)c1 << 2) | ((uint32_t)c1 >> 6);
        uint32_t b10 = ((uint32_t)c2 << 2) | ((uint32_t)c2 >> 6);
        uint32_t a2  = ((uint32_t)c3 >> 6) & 3u;
        st_u32_le(dst, a2 | (b10 << 2) | (g10 << 12) | (r10 << 22));
        break;
    }
    case MALI_CFMT_RAW32:
    case MALI_CFMT_R8G8B8A8:
    default:
        st_u32_le(dst, s);
        break;
    }
}

/* Unpack guest pixel bytes -> canonical RGBA8888 */
static inline uint32_t unpack_rt_pixel(const uint8_t *src,
                                       uint32_t eff_fmt, uint32_t swz)
{
    uint32_t m;

    switch (eff_fmt) {
    case MALI_CFMT_RAW8:
    case MALI_CFMT_R8:
        m = (uint32_t)src[0] | 0xff000000u;
        break;
    case MALI_CFMT_RAW16:
    case MALI_CFMT_R8G8:
        m = (uint32_t)src[0] | ((uint32_t)src[1] << 8) | 0xff000000u;
        break;
    case MALI_CFMT_R4G4B4A4: {
        uint16_t v = ld_u16_le(src);
        uint32_t c0 = ((v >> 0) & 0xfu) * 17u;
        uint32_t c1 = ((v >> 4) & 0xfu) * 17u;
        uint32_t c2 = ((v >> 8) & 0xfu) * 17u;
        uint32_t c3 = ((v >> 12) & 0xfu) * 17u;
        m = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        break;
    }
    case MALI_CFMT_R5G6B5: {
        uint16_t v = ld_u16_le(src);
        uint32_t r5 = (v >> 0) & 0x1fu;
        uint32_t g6 = (v >> 5) & 0x3fu;
        uint32_t b5 = (v >> 11) & 0x1fu;
        uint32_t c0 = (r5 << 3) | (r5 >> 2);
        uint32_t c1 = (g6 << 2) | (g6 >> 4);
        uint32_t c2 = (b5 << 3) | (b5 >> 2);
        m = c0 | (c1 << 8) | (c2 << 16) | 0xff000000u;
        break;
    }
    case MALI_CFMT_R5G5B5A1: {
        uint16_t v = ld_u16_le(src);
        uint32_t r5 = (v >> 0) & 0x1fu;
        uint32_t g5 = (v >> 5) & 0x1fu;
        uint32_t b5 = (v >> 10) & 0x1fu;
        uint32_t a1 = (v >> 15) & 1u;
        uint32_t c0 = (r5 << 3) | (r5 >> 2);
        uint32_t c1 = (g5 << 3) | (g5 >> 2);
        uint32_t c2 = (b5 << 3) | (b5 >> 2);
        m = c0 | (c1 << 8) | (c2 << 16) | (a1 ? 0xff000000u : 0u);
        break;
    }
    case MALI_CFMT_A1B5G5R5: {
        uint16_t v = ld_u16_le(src);
        uint32_t a1 = v & 1u;
        uint32_t b5 = (v >> 1) & 0x1fu;
        uint32_t g5 = (v >> 6) & 0x1fu;
        uint32_t r5 = (v >> 11) & 0x1fu;
        uint32_t c0 = (r5 << 3) | (r5 >> 2);
        uint32_t c1 = (g5 << 3) | (g5 >> 2);
        uint32_t c2 = (b5 << 3) | (b5 >> 2);
        m = c0 | (c1 << 8) | (c2 << 16) | (a1 ? 0xff000000u : 0u);
        break;
    }
    case MALI_CFMT_RAW24:
    case MALI_CFMT_R8G8B8:
    case MALI_CFMT_R8G8B8_FROM_A2:
        m = (uint32_t)src[0]
          | ((uint32_t)src[1] << 8)
          | ((uint32_t)src[2] << 16)
          | 0xff000000u;
        break;
    case MALI_CFMT_R10G10B10A2: {
        uint32_t v = ld_u32_le(src);
        uint32_t c0 = ((v >> 0) & 0x3ffu) >> 2;
        uint32_t c1 = ((v >> 10) & 0x3ffu) >> 2;
        uint32_t c2 = ((v >> 20) & 0x3ffu) >> 2;
        uint32_t c3 = ((v >> 30) & 0x3u) * 85u;
        m = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        break;
    }
    case MALI_CFMT_A2B10G10R10: {
        uint32_t v = ld_u32_le(src);
        uint32_t c3 = (v & 0x3u) * 85u;
        uint32_t c2 = ((v >> 2) & 0x3ffu) >> 2;
        uint32_t c1 = ((v >> 12) & 0x3ffu) >> 2;
        uint32_t c0 = ((v >> 22) & 0x3ffu) >> 2;
        m = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        break;
    }
    case MALI_CFMT_RAW32:
    case MALI_CFMT_R8G8B8A8:
    default:
        m = ld_u32_le(src);
        break;
    }

    return invert_swizzle_rgba8(m, swz);
}

/* =========================================================================
 * 3. AFBC v1.2 Superblock Codec (Decode & Encode)
 * ========================================================================= */

static inline uint32_t afbc_get_subblock_size(const uint32_t h[4], unsigned k)
{
    unsigned bit   = k * 6u;
    unsigned word  = 1u + (bit >> 5);
    unsigned shift = bit & 31u;
    if (shift <= 26u) {
        return (h[word] >> shift) & 0x3fu;
    }
    return ((h[word] >> shift) | (h[word + 1] << (32u - shift))) & 0x3fu;
}

static inline void afbc_set_subblock_size(uint32_t h[4], unsigned k, uint32_t sz)
{
    unsigned bit   = k * 6u;
    unsigned word  = 1u + (bit >> 5);
    unsigned shift = bit & 31u;
    uint32_t v = sz & 0x3fu;
    h[word] |= (v << shift);
    if (shift > 26u) {
        h[word + 1] |= (v >> (32u - shift));
    }
}

static inline void afbc_subblock_xy(unsigned k, bool wide_block,
                                    uint32_t *sx, uint32_t *sy)
{
    if (wide_block) {
        /* 32x8 superblock: 8x2 grid of 4x4 subblocks */
        *sx = (((k & 1u) | ((k & 4u) >> 1) | ((k & 8u) >> 1)) * 4u);
        *sy = ((k & 2u) >> 1) * 4u;
    } else {
        /* 16x16 superblock: 4x4 grid of 4x4 subblocks in Z-order */
        *sx = ((k & 1u) | ((k & 4u) >> 1)) * 4u;
        *sy = (((k & 2u) >> 1) | ((k & 8u) >> 2)) * 4u;
    }
}

/* Compute byte address of AFBC superblock (sbx, sby)'s 16-byte header */
static uint64_t afbc_header_addr(uint64_t hdr_base, uint32_t sb_cols,
                                 uint32_t hdr_row_stride_bytes,
                                 bool tiled_hdr, uint32_t sbx, uint32_t sby)
{
    if (tiled_hdr) {
        uint32_t tiles_x = (sb_cols + 7u) >> 3;
        uint32_t min_tile_row_bytes = tiles_x * 64u * 16u; /* 8x8 headers * 16B */
        uint32_t tile_row_bytes = (hdr_row_stride_bytes >= min_tile_row_bytes)
                                ? hdr_row_stride_bytes
                                : min_tile_row_bytes;
        uint32_t tx = sbx >> 3;
        uint32_t ty = sby >> 3;
        uint32_t lx = sbx & 7u;
        uint32_t ly = sby & 7u;
        return hdr_base
             + (uint64_t)ty * tile_row_bytes
             + (uint64_t)tx * 1024u
             + (uint64_t)(ly * 8u + lx) * 16u;
    } else {
        uint32_t min_row_bytes = sb_cols * 16u;
        uint32_t row_bytes = (hdr_row_stride_bytes >= min_row_bytes)
                           ? hdr_row_stride_bytes
                           : min_row_bytes;
        return hdr_base + (uint64_t)sby * row_bytes + (uint64_t)sbx * 16u;
    }
}

/*
 * Resolve AFBC RTD header row stride in bytes from the 13-bit v7 RTD field
 * (which is stored in 16-byte header units).
 */
static uint32_t afbc_rtd_hdr_stride_bytes(const MaliRtdInfo *rtd,
                                          uint32_t sb_cols, bool tiled_hdr)
{
    if (tiled_hdr) {
        uint32_t tiles_x = (sb_cols + 7u) >> 3;
        uint32_t min_tile_row_hdrs = tiles_x * 64u; /* 8x8 superblocks per tile */
        if (rtd->afbc_row_stride >= min_tile_row_hdrs) {
            return rtd->afbc_row_stride * 16u;
        }
        if (rtd->afbc_row_stride >= tiles_x * 8u) {
            return rtd->afbc_row_stride * 8u * 16u;
        }
        return min_tile_row_hdrs * 16u;
    } else {
        if (rtd->afbc_row_stride >= sb_cols) {
            return rtd->afbc_row_stride * 16u;
        }
        return sb_cols * 16u;
    }
}

/*
 * Decode one AFBC superblock (256 pixels, raw guest pixel format of `bpp` bytes)
 * into `out_raw[256 * bpp]` in row-major order within the superblock:
 *   pixel (lx, ly) is at `(ly * sb_w + lx) * bpp` (sb_w = 16 or 32).
 * Supports solid-color superblocks, uncompressed raw 4x4 subblocks, and safe
 * base-color fallback for compressed subblocks.
 */
static bool afbc_decode_superblock_raw(MtkMaliState *s, unsigned as_nr,
                                       uint64_t hdr_base, uint64_t hdr_va,
                                       uint32_t bpp, bool wide_block,
                                       uint8_t *out_raw)
{
    uint32_t sb_w = wide_block ? 32u : 16u;
    uint32_t total_bytes = 256u * bpp;
    uint32_t h[4] = { 0 };

    if (!bpp || bpp > 16u) {
        return false;
    }
    if (!mt6768_mali_va_read(s, as_nr, hdr_va, h, sizeof(h))) {
        memset(out_raw, 0, total_bytes);
        return false;
    }

    /* Solid-color superblock: h[0] == 0 && h[1] == 0 -> h[2] holds raw pixel */
    if (h[0] == 0 && h[1] == 0) {
        uint8_t solid[16] = { 0 };
        st_u32_le(solid, h[2]);
        if (bpp > 4u) {
            st_u32_le(solid + 4, h[3]);
        }
        for (uint32_t i = 0; i < 256u; i++) {
            memcpy(out_raw + i * bpp, solid, bpp);
        }
        return true;
    }

    /* Compute subblock sizes and total body payload size */
    uint32_t sub_sz[16];
    uint32_t sub_bytes[16];
    bool     sub_is_raw[16];
    uint32_t payload_total = 0;
    uint32_t raw_sub_bytes = 16u * bpp;

    for (unsigned k = 0; k < 16u; k++) {
        uint32_t sz = afbc_get_subblock_size(h, k);
        sub_sz[k] = sz;
        if (sz == 0) {
            sub_bytes[k] = 0;
            sub_is_raw[k] = false;
        } else if (bpp >= 4u && sz == 1u) {
            sub_bytes[k] = raw_sub_bytes;
            sub_is_raw[k] = true;
        } else if (bpp < 4u && sz == raw_sub_bytes) {
            sub_bytes[k] = raw_sub_bytes;
            sub_is_raw[k] = true;
        } else {
            sub_bytes[k] = sz;
            sub_is_raw[k] = false;
        }
        payload_total += sub_bytes[k];
    }

    if (payload_total == 0) {
        memset(out_raw, 0, total_bytes);
        return true;
    }

    /* Cap read size safely (max raw 16x16 * 16Bpp = 4096 bytes) */
    uint8_t stack_buf[4096];
    uint32_t read_len = MIN(payload_total, (uint32_t)sizeof(stack_buf));
    uint64_t body_va = hdr_base + (uint64_t)h[0];
    if (!mt6768_mali_va_read(s, as_nr, body_va, stack_buf, read_len)) {
        memset(out_raw, 0, total_bytes);
        return false;
    }

    uint32_t off = 0;
    for (unsigned k = 0; k < 16u; k++) {
        uint32_t sx, sy;
        afbc_subblock_xy(k, wide_block, &sx, &sy);
        uint32_t nbytes = sub_bytes[k];

        if (nbytes == 0 || off >= read_len) {
            /* Solid zero / empty subblock */
            for (uint32_t py = 0; py < 4u; py++) {
                memset(out_raw + ((sy + py) * sb_w + sx) * bpp, 0, 4u * bpp);
            }
        } else if (sub_is_raw[k] && off + raw_sub_bytes <= read_len) {
            /* Uncompressed raw 4x4 subblock in row-major order */
            const uint8_t *src_sub = stack_buf + off;
            for (uint32_t py = 0; py < 4u; py++) {
                memcpy(out_raw + ((sy + py) * sb_w + sx) * bpp,
                       src_sub + py * 4u * bpp,
                       4u * bpp);
            }
        } else {
            /* Compressed subblock fallback: replicate leading base-color bytes safely */
            static uint32_t g_afbc_comp_log;
            if (__atomic_fetch_add(&g_afbc_comp_log, 1, __ATOMIC_RELAXED) < 10) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-mem: AFBC compressed subblock k=%u sz=%u bpp=%u h=[%08x,%08x,%08x,%08x]\n",
                              k, sub_sz[k], bpp, h[0], h[1], h[2], h[3]);
            }
            uint8_t bc[16] = { 0 };
            uint32_t avail = read_len - off;
            uint32_t copy_n = MIN(bpp, avail);
            memcpy(bc, stack_buf + off, copy_n);
            for (uint32_t py = 0; py < 4u; py++) {
                uint8_t *dst_row = out_raw + ((sy + py) * sb_w + sx) * bpp;
                for (uint32_t px = 0; px < 4u; px++) {
                    memcpy(dst_row + px * bpp, bc, bpp);
                }
            }
        }
        off += nbytes;
    }

    (void)sub_sz;
    return true;
}

/* =========================================================================
 * 4. Render Target Load & Store (Linear, U-Interleaved, AFBC, AFBC-Tiled)
 * ========================================================================= */

static void rt_load_linear(MtkMaliState *s, unsigned as_nr,
                           const MaliRtdInfo *rtd, uint32_t eff_fmt,
                           uint32_t bpp, uint32_t fb_w,
                           uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                           uint32_t *rgba_buf)
{
    uint32_t span = x1 - x0 + 1u;
    uint32_t stride = rtd->row_stride ? rtd->row_stride : (fb_w * bpp);
    uint32_t row_bytes = span * bpp;

    /* Zero-copy fast path for identity RGBA8888 (swizzle 0x688 = R,G,B,A) */
    if (eff_fmt == MALI_CFMT_R8G8B8A8 && rtd->swizzle == 0x688u) {
        for (uint32_t y = y0; y <= y1; y++) {
            uint64_t src_va = rtd->wb_base + (uint64_t)y * stride + (uint64_t)x0 * 4u;
            uint32_t *dst_row = rgba_buf + (size_t)y * fb_w + x0;
            if (!mt6768_mali_va_read(s, as_nr, src_va, dst_row, row_bytes)) {
                memset(dst_row, 0, row_bytes);
            }
        }
        return;
    }

    uint8_t *line = g_malloc(row_bytes);

    for (uint32_t y = y0; y <= y1; y++) {
        uint64_t src_va = rtd->wb_base + (uint64_t)y * stride + (uint64_t)x0 * bpp;
        if (!mt6768_mali_va_read(s, as_nr, src_va, line, row_bytes)) {
            memset(line, 0, row_bytes);
        }
        uint32_t *dst_row = rgba_buf + (size_t)y * fb_w + x0;
        for (uint32_t i = 0; i < span; i++) {
            dst_row[i] = unpack_rt_pixel(line + i * bpp, eff_fmt, rtd->swizzle);
        }
    }
    g_free(line);
}

static void rt_store_linear(MtkMaliState *s, unsigned as_nr,
                            const MaliRtdInfo *rtd, uint32_t eff_fmt,
                            uint32_t bpp, uint32_t fb_w, uint32_t fb_h,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                            const uint32_t *rgba_buf)
{
    uint32_t ds_x = rtd->x_downscale;
    uint32_t ds_y = rtd->y_downscale;

    if (ds_x > 0u || ds_y > 0u) {
        uint32_t dx0 = x0 >> ds_x;
        uint32_t dy0 = y0 >> ds_y;
        uint32_t dx1 = x1 >> ds_x;
        uint32_t dy1 = y1 >> ds_y;
        uint32_t dspan = dx1 - dx0 + 1u;
        uint32_t stride = rtd->row_stride ? rtd->row_stride
                                          : (((fb_w + (1u << ds_x) - 1u) >> ds_x) * bpp);
        if (dx0 * bpp >= stride) {
            return;
        }
        uint32_t max_dspan = (stride - dx0 * bpp) / bpp;
        if (dspan > max_dspan) {
            dspan = max_dspan;
        }
        if (dspan == 0u) {
            return;
        }
        uint32_t row_bytes = dspan * bpp;
        uint8_t *line = g_malloc(row_bytes);
        uint32_t step_x = 1u << ds_x;
        uint32_t step_y = 1u << ds_y;

        for (uint32_t dy = dy0; dy <= dy1; dy++) {
            uint32_t sy0 = dy << ds_y;
            uint32_t sy1 = MIN(fb_h, sy0 + step_y);
            for (uint32_t i = 0; i < dspan; i++) {
                uint32_t sx0 = (dx0 + i) << ds_x;
                uint32_t sx1 = MIN(fb_w, sx0 + step_x);
                uint32_t sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
                for (uint32_t sy = sy0; sy < sy1; sy++) {
                    const uint32_t *srow = rgba_buf + (size_t)sy * fb_w;
                    for (uint32_t sx = sx0; sx < sx1; sx++) {
                        uint32_t p = srow[sx];
                        sr += p & 0xffu;
                        sg += (p >> 8) & 0xffu;
                        sb += (p >> 16) & 0xffu;
                        sa += (p >> 24) & 0xffu;
                        cnt++;
                    }
                }
                uint32_t avg = 0;
                if (cnt > 0u) {
                    avg = (sr / cnt) | ((sg / cnt) << 8) |
                          ((sb / cnt) << 16) | ((sa / cnt) << 24);
                }
                pack_rt_pixel(line + i * bpp, avg, eff_fmt, rtd->swizzle);
            }
            uint64_t dst_va = rtd->wb_base + (uint64_t)dy * stride + (uint64_t)dx0 * bpp;
            mt6768_mali_va_write(s, as_nr, dst_va, line, row_bytes);
        }
        g_free(line);
        return;
    }

    uint32_t span = x1 - x0 + 1u;
    uint32_t stride = rtd->row_stride ? rtd->row_stride : (fb_w * bpp);
    /* Sub-window linear RTs (e.g. bound=[288,0..319,47], stride=128) pre-offset
     * wb_base by -x0*bpp so wb_base + x0*bpp lands at the sub-window buffer start.
     * Clamp span to stride/bpp so a row write never exceeds row_stride. */
    uint32_t max_span = stride / bpp;
    if (span > max_span) {
        span = max_span;
    }
    if (span == 0u) {
        return;
    }
    uint32_t row_bytes = span * bpp;

    /* Zero-copy fast path for identity RGBA8888 (swizzle 0x688 = R,G,B,A) */
    if (eff_fmt == MALI_CFMT_R8G8B8A8 && rtd->swizzle == 0x688u) {
        for (uint32_t y = y0; y <= y1; y++) {
            const uint32_t *src_row = rgba_buf + (size_t)y * fb_w + x0;
            uint64_t dst_va = rtd->wb_base + (uint64_t)y * stride + (uint64_t)x0 * 4u;
            mt6768_mali_va_write(s, as_nr, dst_va, src_row, row_bytes);
        }
        return;
    }

    uint8_t *line = g_malloc(row_bytes);

    for (uint32_t y = y0; y <= y1; y++) {
        const uint32_t *src_row = rgba_buf + (size_t)y * fb_w + x0;
        for (uint32_t i = 0; i < span; i++) {
            pack_rt_pixel(line + i * bpp, src_row[i], eff_fmt, rtd->swizzle);
        }
        uint64_t dst_va = rtd->wb_base + (uint64_t)y * stride + (uint64_t)x0 * bpp;
        mt6768_mali_va_write(s, as_nr, dst_va, line, row_bytes);
    }
    g_free(line);
}

static void rt_load_tiled_u(MtkMaliState *s, unsigned as_nr,
                            const MaliRtdInfo *rtd, uint32_t eff_fmt,
                            uint32_t bpp, uint32_t fb_w,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                            uint32_t *rgba_buf)
{
    uint32_t tile_bytes = 256u * bpp;
    uint32_t tile_row_stride = rtd->row_stride
                             ? rtd->row_stride
                             : (((fb_w + 15u) & ~15u) * 16u * bpp);
    uint8_t tile_buf[256 * 4];

    uint32_t tx0 = x0 >> 4, ty0 = y0 >> 4;
    uint32_t tx1 = x1 >> 4, ty1 = y1 >> 4;

    for (uint32_t ty = ty0; ty <= ty1; ty++) {
        uint64_t row_va = rtd->wb_base + (uint64_t)ty * tile_row_stride;
        uint32_t py_min = (ty * 16u < y0) ? (y0 - ty * 16u) : 0u;
        uint32_t py_max = ((ty * 16u + 15u) > y1) ? (y1 - ty * 16u) : 15u;

        for (uint32_t tx = tx0; tx <= tx1; tx++) {
            uint64_t tile_va = row_va + (uint64_t)tx * tile_bytes;
            if (!mt6768_mali_va_read(s, as_nr, tile_va, tile_buf, tile_bytes)) {
                memset(tile_buf, 0, tile_bytes);
            }
            uint32_t px_min = (tx * 16u < x0) ? (x0 - tx * 16u) : 0u;
            uint32_t px_max = ((tx * 16u + 15u) > x1) ? (x1 - tx * 16u) : 15u;

            for (uint32_t ly = py_min; ly <= py_max; ly++) {
                uint32_t gy = ty * 16u + ly;
                uint32_t *dst_row = rgba_buf + (size_t)gy * fb_w + tx * 16u;
                for (uint32_t lx = px_min; lx <= px_max; lx++) {
                    uint32_t uidx = mali_u_order_index(lx, ly);
                    dst_row[lx] = unpack_rt_pixel(tile_buf + uidx * bpp,
                                                  eff_fmt, rtd->swizzle);
                }
            }
        }
    }
}

static void rt_store_tiled_u(MtkMaliState *s, unsigned as_nr,
                             const MaliRtdInfo *rtd, uint32_t eff_fmt,
                             uint32_t bpp, uint32_t fb_w,
                             uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                             const uint32_t *rgba_buf)
{
    uint32_t tile_bytes = 256u * bpp;
    uint32_t tile_row_stride = rtd->row_stride
                             ? rtd->row_stride
                             : (((fb_w + 15u) & ~15u) * 16u * bpp);
    uint8_t tile_buf[256 * 4];

    uint32_t tx0 = x0 >> 4, ty0 = y0 >> 4;
    uint32_t tx1 = x1 >> 4, ty1 = y1 >> 4;

    for (uint32_t ty = ty0; ty <= ty1; ty++) {
        uint64_t row_va = rtd->wb_base + (uint64_t)ty * tile_row_stride;
        uint32_t py_min = (ty * 16u < y0) ? (y0 - ty * 16u) : 0u;
        uint32_t py_max = ((ty * 16u + 15u) > y1) ? (y1 - ty * 16u) : 15u;

        for (uint32_t tx = tx0; tx <= tx1; tx++) {
            uint64_t tile_va = row_va + (uint64_t)tx * tile_bytes;
            uint32_t px_min = (tx * 16u < x0) ? (x0 - tx * 16u) : 0u;
            uint32_t px_max = ((tx * 16u + 15u) > x1) ? (x1 - tx * 16u) : 15u;

            bool full_tile = (px_min == 0u && px_max == 15u &&
                              py_min == 0u && py_max == 15u);
            if (!full_tile) {
                if (!mt6768_mali_va_read(s, as_nr, tile_va, tile_buf, tile_bytes)) {
                    memset(tile_buf, 0, tile_bytes);
                }
            }

            for (uint32_t ly = py_min; ly <= py_max; ly++) {
                uint32_t gy = ty * 16u + ly;
                const uint32_t *src_row = rgba_buf + (size_t)gy * fb_w + tx * 16u;
                for (uint32_t lx = px_min; lx <= px_max; lx++) {
                    uint32_t uidx = mali_u_order_index(lx, ly);
                    pack_rt_pixel(tile_buf + uidx * bpp, src_row[lx],
                                  eff_fmt, rtd->swizzle);
                }
            }

            mt6768_mali_va_write(s, as_nr, tile_va, tile_buf, tile_bytes);
        }
    }
}

static void rt_load_afbc(MtkMaliState *s, unsigned as_nr,
                         const MaliRtdInfo *rtd, uint32_t eff_fmt,
                         uint32_t bpp, uint32_t fb_w, uint32_t fb_h,
                         uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                         uint32_t *rgba_buf)
{
    uint64_t hdr_base = rtd->afbc_header_va ? rtd->afbc_header_va : rtd->wb_base;
    if (!hdr_base) {
        return;
    }

    bool tiled_hdr  = (rtd->wb_block == MALI_BLOCK_AFBC_TILED);
    bool wide_block = rtd->afbc_wide_block;
    uint32_t sb_w   = wide_block ? 32u : 16u;
    uint32_t sb_h   = wide_block ? 8u  : 16u;
    uint32_t sb_cols = (fb_w + sb_w - 1u) / sb_w;
    uint32_t hdr_stride_bytes = afbc_rtd_hdr_stride_bytes(rtd, sb_cols, tiled_hdr);

    uint32_t sbx0 = x0 / sb_w, sbx1 = x1 / sb_w;
    uint32_t sby0 = y0 / sb_h, sby1 = y1 / sb_h;
    uint8_t raw_sb[256 * 4];

    for (uint32_t sby = sby0; sby <= sby1; sby++) {
        uint32_t by0 = sby * sb_h;
        uint32_t ly_min = (by0 < y0) ? (y0 - by0) : 0u;
        uint32_t ly_max = (by0 + sb_h - 1u > y1) ? (y1 - by0) : (sb_h - 1u);

        for (uint32_t sbx = sbx0; sbx <= sbx1; sbx++) {
            uint64_t hdr_va = afbc_header_addr(hdr_base, sb_cols,
                                               hdr_stride_bytes, tiled_hdr,
                                               sbx, sby);
            afbc_decode_superblock_raw(s, as_nr, hdr_base, hdr_va,
                                       bpp, wide_block, raw_sb);

            uint32_t bx0 = sbx * sb_w;
            uint32_t lx_min = (bx0 < x0) ? (x0 - bx0) : 0u;
            uint32_t lx_max = (bx0 + sb_w - 1u > x1) ? (x1 - bx0) : (sb_w - 1u);

            for (uint32_t ly = ly_min; ly <= ly_max; ly++) {
                uint32_t gy = by0 + ly;
                if (gy >= fb_h) {
                    break;
                }
                uint32_t *dst_row = rgba_buf + (size_t)gy * fb_w + bx0;
                const uint8_t *src_row = raw_sb + (ly * sb_w) * bpp;
                for (uint32_t lx = lx_min; lx <= lx_max; lx++) {
                    if (bx0 + lx >= fb_w) {
                        break;
                    }
                    dst_row[lx] = unpack_rt_pixel(src_row + lx * bpp,
                                                  eff_fmt, rtd->swizzle);
                }
            }
        }
    }
}

static void rt_store_afbc(MtkMaliState *s, unsigned as_nr,
                          const MaliRtdInfo *rtd, uint32_t eff_fmt,
                          uint32_t bpp, uint32_t fb_w, uint32_t fb_h,
                          uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                          const uint32_t *rgba_buf)
{
    uint64_t hdr_base = rtd->afbc_header_va ? rtd->afbc_header_va : rtd->wb_base;
    if (!hdr_base) {
        return;
    }

    bool tiled_hdr  = (rtd->wb_block == MALI_BLOCK_AFBC_TILED);
    bool wide_block = rtd->afbc_wide_block;
    uint32_t sb_w   = wide_block ? 32u : 16u;
    uint32_t sb_h   = wide_block ? 8u  : 16u;
    uint32_t sb_cols = (fb_w + sb_w - 1u) / sb_w;
    uint32_t sb_rows = (fb_h + sb_h - 1u) / sb_h;
    uint32_t hdr_stride_bytes = afbc_rtd_hdr_stride_bytes(rtd, sb_cols, tiled_hdr);

    uint64_t body_va = rtd->afbc_body_va;
    if (body_va < hdr_base) {
        /* Fallback: place body right after aligned headers */
        uint64_t hdr_bytes;
        if (tiled_hdr) {
            uint32_t tiles_y = (sb_rows + 7u) >> 3;
            hdr_bytes = ((uint64_t)tiles_y * hdr_stride_bytes + 4095u) & ~4095ULL;
        } else {
            hdr_bytes = ((uint64_t)sb_rows * hdr_stride_bytes + 63u) & ~63ULL;
        }
        body_va = hdr_base + hdr_bytes;
    }

    uint32_t sb_raw_bytes = 256u * bpp;
    uint32_t raw_sub_code = (bpp >= 4u) ? 1u : (16u * bpp);
    uint32_t sbx0 = x0 / sb_w, sbx1 = x1 / sb_w;
    uint32_t sby0 = y0 / sb_h, sby1 = y1 / sb_h;

    uint8_t sb_linear[256 * 4];
    uint8_t sb_payload[256 * 4];

    for (uint32_t sby = sby0; sby <= sby1; sby++) {
        uint32_t by0 = sby * sb_h;

        for (uint32_t sbx = sbx0; sbx <= sbx1; sbx++) {
            uint32_t bx0 = sbx * sb_w;
            uint64_t hdr_va = afbc_header_addr(hdr_base, sb_cols,
                                               hdr_stride_bytes, tiled_hdr,
                                               sbx, sby);

            /* Pack all 256 pixels of the superblock & detect solid color */
            uint8_t first_pix[4] = { 0 };
            bool is_solid = true;

            for (uint32_t ly = 0; ly < sb_h; ly++) {
                uint32_t gy = MIN(by0 + ly, fb_h - 1u);
                const uint32_t *src_row = rgba_buf + (size_t)gy * fb_w;
                uint8_t *dst_row = sb_linear + (ly * sb_w) * bpp;

                for (uint32_t lx = 0; lx < sb_w; lx++) {
                    uint32_t gx = MIN(bx0 + lx, fb_w - 1u);
                    uint8_t *dst_p = dst_row + lx * bpp;
                    pack_rt_pixel(dst_p, src_row[gx], eff_fmt, rtd->swizzle);

                    if (ly == 0u && lx == 0u) {
                        memcpy(first_pix, dst_p, bpp);
                    } else if (is_solid && memcmp(first_pix, dst_p, bpp) != 0) {
                        is_solid = false;
                    }
                }
            }

            uint32_t h[4] = { 0, 0, 0, 0 };

            if (is_solid) {
                /* AFBC 1.2 solid-color superblock (0 body bytes!) */
                h[0] = 0;
                h[1] = 0;
                h[2] = ld_u32_le(first_pix);
                h[3] = 0;
                mt6768_mali_va_write(s, as_nr, hdr_va, h, sizeof(h));
                continue;
            }

            /* Deterministic body slot for this superblock */
            uint64_t sb_idx = (uint64_t)sby * sb_cols + sbx;
            uint64_t rel_body = sb_idx * sb_raw_bytes;
            if (rtd->afbc_body_size > 0 &&
                rel_body + sb_raw_bytes > rtd->afbc_body_size) {
                /* Body budget exceeded: emit solid average/first color safely */
                static uint32_t g_afbc_ovf_log;
                if (__atomic_fetch_add(&g_afbc_ovf_log, 1, __ATOMIC_RELAXED) < 10) {
                    qemu_log_mask(LOG_UNIMP,
                                  "mali-mem: AFBC body budget exceeded sb=(%u,%u) rel=%" PRIu64 " bsz=%u\n",
                                  sbx, sby, rel_body, rtd->afbc_body_size);
                }
                h[0] = 0;
                h[1] = 0;
                h[2] = ld_u32_le(first_pix);
                h[3] = 0;
                mt6768_mali_va_write(s, as_nr, hdr_va, h, sizeof(h));
                continue;
            }

            uint64_t payload_va = body_va + rel_body;
            uint64_t body_offset = payload_va - hdr_base;

            /* Reorder 16x16 (or 32x8) into 16 Z-ordered 4x4 raw subblocks */
            uint32_t raw_sub_bytes = 16u * bpp;
            for (unsigned k = 0; k < 16u; k++) {
                uint32_t sx, sy;
                afbc_subblock_xy(k, wide_block, &sx, &sy);
                uint8_t *dst_sub = sb_payload + k * raw_sub_bytes;
                for (uint32_t py = 0; py < 4u; py++) {
                    memcpy(dst_sub + py * 4u * bpp,
                           sb_linear + ((sy + py) * sb_w + sx) * bpp,
                           4u * bpp);
                }
                afbc_set_subblock_size(h, k, raw_sub_code);
            }
            h[0] = (uint32_t)body_offset;

            mt6768_mali_va_write(s, as_nr, payload_va, sb_payload, sb_raw_bytes);
            mt6768_mali_va_write(s, as_nr, hdr_va, h, sizeof(h));
        }
    }
}

void mali_mem_rt_load(MtkMaliState *s, unsigned as_nr, const MaliRtdInfo *rtd,
                      uint32_t fb_w, uint32_t fb_h,
                      uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                      uint32_t *rgba_buf)
{
    mali_mem_gen_bump();

    if (!s || !rtd || !rgba_buf || fb_w == 0 || fb_h == 0) {
        return;
    }
    if (x0 >= fb_w || y0 >= fb_h) {
        return;
    }
    x1 = MIN(x1, fb_w - 1u);
    y1 = MIN(y1, fb_h - 1u);
    if (x1 < x0 || y1 < y0) {
        return;
    }

    uint32_t eff_fmt = resolve_rt_fmt(rtd);
    uint32_t bpp = rt_fmt_bpp(eff_fmt);
    if (bpp == 0) {
        return;
    }

    switch (rtd->wb_block) {
    case MALI_BLOCK_LINEAR:
        if (rtd->wb_base) {
            rt_load_linear(s, as_nr, rtd, eff_fmt, bpp, fb_w,
                           x0, y0, x1, y1, rgba_buf);
        }
        break;
    case MALI_BLOCK_TILED_U:
        if (rtd->wb_base) {
            rt_load_tiled_u(s, as_nr, rtd, eff_fmt, bpp, fb_w,
                            x0, y0, x1, y1, rgba_buf);
        }
        break;
    case MALI_BLOCK_AFBC:
    case MALI_BLOCK_AFBC_TILED:
        rt_load_afbc(s, as_nr, rtd, eff_fmt, bpp, fb_w, fb_h,
                     x0, y0, x1, y1, rgba_buf);
        break;
    case MALI_BLOCK_NO_WRITE:
    default:
        break;
    }
}

void mali_mem_rt_store(MtkMaliState *s, unsigned as_nr, const MaliRtdInfo *rtd,
                       uint32_t fb_w, uint32_t fb_h,
                       uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                       const uint32_t *rgba_buf)
{
    if (!s || !rtd || !rgba_buf || fb_w == 0 || fb_h == 0) {
        goto out;
    }
    if (!rtd->write_enable || rtd->wb_block == MALI_BLOCK_NO_WRITE) {
        goto out;
    }
    if (x0 >= fb_w || y0 >= fb_h) {
        goto out;
    }
    x1 = MIN(x1, fb_w - 1u);
    y1 = MIN(y1, fb_h - 1u);
    if (x1 < x0 || y1 < y0) {
        goto out;
    }

    uint32_t eff_fmt = resolve_rt_fmt(rtd);
    uint32_t bpp = rt_fmt_bpp(eff_fmt);
    if (bpp == 0) {
        goto out;
    }

    switch (rtd->wb_block) {
    case MALI_BLOCK_LINEAR:
        if (rtd->wb_base) {
            rt_store_linear(s, as_nr, rtd, eff_fmt, bpp, fb_w, fb_h,
                            x0, y0, x1, y1, rgba_buf);
        }
        break;
    case MALI_BLOCK_TILED_U:
        if (rtd->wb_base) {
            rt_store_tiled_u(s, as_nr, rtd, eff_fmt, bpp, fb_w,
                             x0, y0, x1, y1, rgba_buf);
        }
        break;
    case MALI_BLOCK_AFBC:
    case MALI_BLOCK_AFBC_TILED:
        rt_store_afbc(s, as_nr, rtd, eff_fmt, bpp, fb_w, fb_h,
                      x0, y0, x1, y1, rgba_buf);
        break;
    default:
        break;
    }

out:
    /* Release-bump after all guest writes so worker acquire-loads see them */
    mali_mem_gen_bump();
}

/* =========================================================================
 * 5. 2D Texture & Sampler Unit (with Per-Draw Coherent Descriptor/Tile Cache)
 * ========================================================================= */

typedef struct {
    bool     valid;
    uint64_t gen;
    unsigned as_nr;
    uint64_t tex_va;
    uint64_t draw_key;

    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t bpp;
    uint32_t swizzle;
    uint32_t layout;
    uint32_t levels;
    bool     normalize_coords;
    float    min_lod;
    float    max_lod;
    uint64_t surfaces_va;
} MaliCachedTex;

typedef struct {
    bool     valid;
    uint64_t gen;
    unsigned as_nr;
    uint64_t samp_va;
    uint64_t draw_key;

    uint32_t wrap_s;
    uint32_t wrap_t;
    bool     srgb_override;
    bool     normalized_coords;
    bool     minify_nearest;
    bool     magnify_nearest;
    float    magnify_cutoff;
    uint32_t mipmap_mode;
    float    min_lod;
    float    max_lod;
    float    lod_bias;
    float    border[4];
} MaliCachedSamp;

typedef struct {
    bool     valid;
    uint64_t gen;
    unsigned as_nr;
    uint64_t surf_va;
    uint64_t draw_key;

    uint64_t ptr;
    int32_t  row_stride;
    int32_t  surface_stride;
} MaliCachedSurf;

#define TEX_DESC_CACHE_SIZE  16
#define TEX_TILE_CACHE_SIZE  64  /* power of 2, direct-mapped 16x16/32x8 raw tile cache */

typedef struct {
    bool     valid;
    uint64_t gen;
    unsigned as_nr;
    uint64_t draw_key;
    uint64_t base_va;
    uint32_t tx;
    uint32_t ty;
    uint32_t layout;
    uint32_t bpp;
    uint8_t  data[256 * 16]; /* max 256 pixels * 16 Bpp = 4096 bytes */
} MaliTexTileEntry;

static _Thread_local MaliCachedTex    g_tex_cache[TEX_DESC_CACHE_SIZE];
static _Thread_local MaliCachedSamp   g_samp_cache[TEX_DESC_CACHE_SIZE];
static _Thread_local MaliCachedSurf   g_surf_cache[TEX_DESC_CACHE_SIZE];
static _Thread_local MaliTexTileEntry g_tile_cache[TEX_TILE_CACHE_SIZE];

static inline uint64_t make_draw_key(const MaliDrawCtx *ctx)
{
    return ctx->textures_va ^ (ctx->push_uniforms_va << 7) ^ (ctx->samplers_va << 13);
}

static const MaliCachedTex *get_cached_tex(MaliDrawCtx *ctx, uint32_t tex_idx,
                                           uint64_t mem_gen)
{
    uint64_t tex_va = ctx->textures_va + (uint64_t)tex_idx * 32u;
    uint64_t dkey   = make_draw_key(ctx);
    unsigned slot   = (unsigned)((tex_va >> 5) & (TEX_DESC_CACHE_SIZE - 1u));
    MaliCachedTex *e = &g_tex_cache[slot];

    if (e->valid && e->gen == mem_gen && e->as_nr == ctx->as_nr &&
        e->tex_va == tex_va && e->draw_key == dkey) {
        return e;
    }

    uint32_t w[8] = { 0 };
    if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, tex_va, w, sizeof(w))) {
        return NULL;
    }

    e->valid            = true;
    e->gen              = mem_gen;
    e->as_nr            = ctx->as_nr;
    e->tex_va           = tex_va;
    e->draw_key         = dkey;
    e->normalize_coords = ((w[0] >> 9) & 1u) != 0;
    e->format           = (w[0] >> 10) & 0x3fffffu;
    e->bpp              = mali_mem_pixel_fmt_bpp(e->format);
    e->width            = (w[1] & 0xffffu) + 1u;
    e->height           = ((w[1] >> 16) & 0xffffu) + 1u;
    e->swizzle          = w[2] & 0xfffu;
    e->layout           = (w[2] >> 12) & 0xfu;
    e->levels           = ((w[2] >> 16) & 0x1fu) + 1u;
    e->min_lod          = (float)(w[3] & 0x1fffu) / 256.0f;
    e->max_lod          = (float)((w[3] >> 16) & 0x1fffu) / 256.0f;
    e->surfaces_va      = rd64_w(w, 4);
    if (e->layout != MALI_TEX_LAYOUT_LINEAR && e->layout != MALI_TEX_LAYOUT_TILED &&
        e->layout != MALI_TEX_LAYOUT_AFBC) {
        static uint32_t g_tlay_log;
        if (__atomic_fetch_add(&g_tlay_log, 1, __ATOMIC_RELAXED) < 15) {
            qemu_log_mask(LOG_UNIMP,
                          "mali-mem: UNUSUAL tex layout=%u fmt=0x%x(id=%u) %ux%u swz=0x%x w=[%08x,%08x,%08x,%08x]\n",
                          e->layout, e->format, (e->format >> 12) & 0xffu,
                          e->width, e->height, e->swizzle, w[0], w[1], w[2], w[3]);
        }
    }
    return e;
}

static void get_cached_samp(MaliDrawCtx *ctx, uint32_t samp_idx,
                            uint64_t mem_gen,
                            MaliCachedSamp *out_default,
                            const MaliCachedSamp **res)
{
    if (!ctx->samplers_va) {
        out_default->wrap_s            = MALI_WRAP_CLAMP_TO_EDGE;
        out_default->wrap_t            = MALI_WRAP_CLAMP_TO_EDGE;
        out_default->srgb_override     = false;
        out_default->normalized_coords = true;
        out_default->minify_nearest    = false;
        out_default->magnify_nearest   = false;
        out_default->magnify_cutoff    = 0.0f;
        out_default->mipmap_mode       = MALI_MIPMAP_NONE;
        out_default->min_lod           = 0.0f;
        out_default->max_lod           = 16.0f;
        out_default->lod_bias          = 0.0f;
        out_default->border[0] = 0.0f; out_default->border[1] = 0.0f;
        out_default->border[2] = 0.0f; out_default->border[3] = 0.0f;
        *res = out_default;
        return;
    }

    uint64_t samp_va = ctx->samplers_va + (uint64_t)samp_idx * 32u;
    uint64_t dkey    = make_draw_key(ctx);
    unsigned slot    = (unsigned)((samp_va >> 5) & (TEX_DESC_CACHE_SIZE - 1u));
    MaliCachedSamp *e = &g_samp_cache[slot];

    if (e->valid && e->gen == mem_gen && e->as_nr == ctx->as_nr &&
        e->samp_va == samp_va && e->draw_key == dkey) {
        *res = e;
        return;
    }

    uint32_t w[8] = { 0 };
    if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, samp_va, w, sizeof(w)) ||
        w[0] == 0) {
        out_default->wrap_s            = MALI_WRAP_CLAMP_TO_EDGE;
        out_default->wrap_t            = MALI_WRAP_CLAMP_TO_EDGE;
        out_default->srgb_override     = false;
        out_default->normalized_coords = true;
        out_default->minify_nearest    = false;
        out_default->magnify_nearest   = false;
        out_default->magnify_cutoff    = 0.0f;
        out_default->mipmap_mode       = MALI_MIPMAP_NONE;
        out_default->min_lod           = 0.0f;
        out_default->max_lod           = 16.0f;
        out_default->lod_bias          = 0.0f;
        out_default->border[0] = 0.0f; out_default->border[1] = 0.0f;
        out_default->border[2] = 0.0f; out_default->border[3] = 0.0f;
        *res = out_default;
        return;
    }

    e->valid             = true;
    e->gen               = mem_gen;
    e->as_nr             = ctx->as_nr;
    e->samp_va           = samp_va;
    e->draw_key          = dkey;
    e->wrap_t            = (w[0] >> 12) & 0xfu;
    e->wrap_s            = (w[0] >> 16) & 0xfu;
    e->srgb_override     = ((w[0] >> 22) & 1u) != 0;
    e->normalized_coords = ((w[0] >> 25) & 1u) != 0;
    e->minify_nearest    = ((w[0] >> 27) & 1u) != 0;
    e->magnify_nearest   = ((w[0] >> 28) & 1u) != 0;
    e->magnify_cutoff    = ((w[0] >> 29) & 1u) ? 0.5f : 0.0f;
    e->mipmap_mode       = (w[0] >> 30) & 3u;
    e->min_lod           = (float)(w[1] & 0x1fffu) / 256.0f;
    e->max_lod           = (float)((w[1] >> 16) & 0x1fffu) / 256.0f;
    e->lod_bias          = (float)(int16_t)(w[2] & 0xffffu) / 256.0f;
    e->border[0]         = bits_to_f32(w[4]);
    e->border[1]         = bits_to_f32(w[5]);
    e->border[2]         = bits_to_f32(w[6]);
    e->border[3]         = bits_to_f32(w[7]);
    *res = e;
}

static const MaliCachedSurf *get_cached_surf(MaliDrawCtx *ctx,
                                             uint64_t surfaces_va,
                                             uint32_t mip, uint64_t mem_gen)
{
    uint64_t surf_va = surfaces_va + (uint64_t)mip * 16u;
    uint64_t dkey    = make_draw_key(ctx);
    unsigned slot    = (unsigned)((surf_va >> 4) & (TEX_DESC_CACHE_SIZE - 1u));
    MaliCachedSurf *e = &g_surf_cache[slot];

    if (e->valid && e->gen == mem_gen && e->as_nr == ctx->as_nr &&
        e->surf_va == surf_va && e->draw_key == dkey) {
        return e;
    }

    uint32_t w[4] = { 0 };
    if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, surf_va, w, sizeof(w))) {
        return NULL;
    }

    e->valid          = true;
    e->gen            = mem_gen;
    e->as_nr          = ctx->as_nr;
    e->surf_va        = surf_va;
    e->draw_key       = dkey;
    e->ptr            = rd64_w(w, 0);
    e->row_stride     = (int32_t)w[2];
    e->surface_stride = (int32_t)w[3];
    return e;
}

/* Apply wrap mode to integer texel coordinate; returns false if border color */
static inline bool wrap_texel_coord(int32_t c, int32_t dim, uint32_t wrap_mode,
                                    int32_t *out_c)
{
    if (dim <= 0) {
        *out_c = 0;
        return true;
    }

    switch (wrap_mode) {
    case MALI_WRAP_REPEAT: {
        int32_t r = c % dim;
        *out_c = (r < 0) ? (r + dim) : r;
        return true;
    }
    case MALI_WRAP_MIRRORED_REPEAT: {
        int32_t p = dim * 2;
        int32_t m = c % p;
        if (m < 0) {
            m += p;
        }
        *out_c = (m >= dim) ? (p - 1 - m) : m;
        return true;
    }
    case MALI_WRAP_CLAMP_TO_BORDER:
        if (c < 0 || c >= dim) {
            return false;
        }
        *out_c = c;
        return true;
    case MALI_WRAP_MIRRORED_CLAMP_TO_EDGE:
        if (c < 0) {
            c = -1 - c;
        }
        if (c >= dim) {
            c = dim - 1;
        }
        *out_c = c;
        return true;
    case MALI_WRAP_MIRRORED_CLAMP_TO_BORDER:
        if (c < 0) {
            c = -1 - c;
        }
        if (c >= dim) {
            return false;
        }
        *out_c = c;
        return true;
    case MALI_WRAP_CLAMP_TO_EDGE:
    default:
        if (c < 0) {
            *out_c = 0;
        } else if (c >= dim) {
            *out_c = dim - 1;
        } else {
            *out_c = c;
        }
        return true;
    }
}

static inline unsigned tile_cache_slot(uint64_t base_va, uint32_t tx, uint32_t ty)
{
    uint32_t h = (uint32_t)(base_va >> 12) ^ (tx * 37u) ^ (ty * 101u);
    return h & (TEX_TILE_CACHE_SIZE - 1u);
}

/* Fetch raw pixel bytes for (ix, iy) using thread-local cached 16x16 (or 32x8) tiles */
static const uint8_t *fetch_texel_raw(MaliDrawCtx *ctx,
                                      const MaliCachedTex *tex,
                                      const MaliCachedSurf *surf,
                                      uint32_t mip_w, uint32_t mip_h,
                                      uint32_t ix, uint32_t iy,
                                      uint64_t mem_gen)
{
    uint32_t bpp = tex->bpp;
    if (bpp == 0 || bpp > 16u || !surf->ptr) {
        return NULL;
    }

    uint64_t dkey = make_draw_key(ctx);

    if (tex->layout == MALI_TEX_LAYOUT_AFBC) {
        uint64_t hdr_base = surf->ptr & ~0x3fULL;
        if (!hdr_base) {
            return NULL;
        }
        uint32_t flags    = (uint32_t)(surf->ptr & 0x3fu);
        bool tiled_hdr    = (flags & MALI_AFBC_FLAG_TILED_HEADER) != 0;
        bool wide_block   = (flags & MALI_AFBC_FLAG_WIDE_BLOCK) != 0;
        uint32_t sb_w     = wide_block ? 32u : 16u;
        uint32_t sb_h     = wide_block ? 8u  : 16u;
        uint32_t sbx      = ix / sb_w;
        uint32_t sby      = iy / sb_h;
        uint32_t lx       = ix % sb_w;
        uint32_t ly       = iy % sb_h;

        unsigned slot = tile_cache_slot(hdr_base, sbx, sby);
        MaliTexTileEntry *te = &g_tile_cache[slot];
        if (!(te->valid && te->gen == mem_gen && te->as_nr == ctx->as_nr &&
              te->draw_key == dkey && te->base_va == hdr_base &&
              te->tx == sbx && te->ty == sby && te->layout == MALI_TEX_LAYOUT_AFBC &&
              te->bpp == bpp)) {
            uint32_t sb_cols = (mip_w + sb_w - 1u) / sb_w;
            uint32_t hdr_stride = (surf->row_stride > 0)
                                ? (uint32_t)surf->row_stride
                                : (tiled_hdr ? (((sb_cols + 7u) >> 3) * 64u * 16u)
                                             : (sb_cols * 16u));
            uint64_t hdr_va = afbc_header_addr(hdr_base, sb_cols, hdr_stride,
                                               tiled_hdr, sbx, sby);
            afbc_decode_superblock_raw(ctx->mali, ctx->as_nr, hdr_base, hdr_va,
                                       bpp, wide_block, te->data);
            te->valid    = true;
            te->gen      = mem_gen;
            te->as_nr    = ctx->as_nr;
            te->draw_key = dkey;
            te->base_va  = hdr_base;
            te->tx       = sbx;
            te->ty       = sby;
            te->layout   = MALI_TEX_LAYOUT_AFBC;
            te->bpp      = bpp;
        }
        return te->data + (ly * sb_w + lx) * bpp;
    }

    if (tex->layout == MALI_TEX_LAYOUT_TILED) {
        uint64_t base = surf->ptr;
        uint32_t tx   = ix >> 4;
        uint32_t ty   = iy >> 4;
        uint32_t lx   = ix & 15u;
        uint32_t ly   = iy & 15u;

        unsigned slot = tile_cache_slot(base, tx, ty);
        MaliTexTileEntry *te = &g_tile_cache[slot];
        if (!(te->valid && te->gen == mem_gen && te->as_nr == ctx->as_nr &&
              te->draw_key == dkey && te->base_va == base &&
              te->tx == tx && te->ty == ty && te->layout == MALI_TEX_LAYOUT_TILED &&
              te->bpp == bpp)) {
            uint32_t tile_bytes = 256u * bpp;
            uint32_t tile_row_stride = (surf->row_stride > 0)
                                     ? (uint32_t)surf->row_stride
                                     : (((mip_w + 15u) & ~15u) * 16u * bpp);
            uint64_t tile_va = base + (uint64_t)ty * tile_row_stride
                             + (uint64_t)tx * tile_bytes;
            if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, tile_va,
                                     te->data, tile_bytes)) {
                memset(te->data, 0, tile_bytes);
            }
            te->valid    = true;
            te->gen      = mem_gen;
            te->as_nr    = ctx->as_nr;
            te->draw_key = dkey;
            te->base_va  = base;
            te->tx       = tx;
            te->ty       = ty;
            te->layout   = MALI_TEX_LAYOUT_TILED;
            te->bpp      = bpp;
        }
        uint32_t uidx = mali_u_order_index(lx, ly);
        return te->data + uidx * bpp;
    }

    /* Linear layout: cache 16x16 blocks so bilinear & adjacent pixels hit L1 */
    uint64_t base   = surf->ptr;
    uint32_t tx     = ix >> 4;
    uint32_t ty     = iy >> 4;
    uint32_t lx     = ix & 15u;
    uint32_t ly     = iy & 15u;

    unsigned slot = tile_cache_slot(base, tx, ty);
    MaliTexTileEntry *te = &g_tile_cache[slot];
    if (!(te->valid && te->gen == mem_gen && te->as_nr == ctx->as_nr &&
          te->draw_key == dkey && te->base_va == base &&
          te->tx == tx && te->ty == ty && te->layout == MALI_TEX_LAYOUT_LINEAR &&
          te->bpp == bpp)) {
        uint32_t stride = (surf->row_stride > 0)
                        ? (uint32_t)surf->row_stride
                        : (mip_w * bpp);
        uint32_t bx0 = tx * 16u;
        uint32_t by0 = ty * 16u;
        uint32_t copy_w = MIN(16u, (bx0 < mip_w) ? (mip_w - bx0) : 0u);
        uint32_t copy_h = MIN(16u, (by0 < mip_h) ? (mip_h - by0) : 0u);

        for (uint32_t row = 0; row < copy_h; row++) {
            uint64_t row_va = base + (uint64_t)(by0 + row) * stride
                            + (uint64_t)bx0 * bpp;
            uint8_t *dst = te->data + (row * 16u) * bpp;
            if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, row_va,
                                     dst, copy_w * bpp)) {
                memset(dst, 0, copy_w * bpp);
            }
        }
        te->valid    = true;
        te->gen      = mem_gen;
        te->as_nr    = ctx->as_nr;
        te->draw_key = dkey;
        te->base_va  = base;
        te->tx       = tx;
        te->ty       = ty;
        te->layout   = MALI_TEX_LAYOUT_LINEAR;
        te->bpp      = bpp;
    }
    return te->data + (ly * 16u + lx) * bpp;
}

static void fetch_texel_rgba(MaliDrawCtx *ctx,
                             const MaliCachedTex *tex,
                             const MaliCachedSamp *samp,
                             const MaliCachedSurf *surf,
                             uint32_t mip_w, uint32_t mip_h,
                             int32_t x, int32_t y, uint64_t mem_gen,
                             float out[4])
{
    int32_t wx, wy;
    if (!wrap_texel_coord(x, (int32_t)mip_w, samp->wrap_s, &wx) ||
        !wrap_texel_coord(y, (int32_t)mip_h, samp->wrap_t, &wy)) {
        out[0] = samp->border[0];
        out[1] = samp->border[1];
        out[2] = samp->border[2];
        out[3] = samp->border[3];
        return;
    }

    const uint8_t *raw = fetch_texel_raw(ctx, tex, surf, mip_w, mip_h,
                                         (uint32_t)wx, (uint32_t)wy, mem_gen);
    if (!raw) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
        return;
    }

    uint32_t eff_fmt = samp->srgb_override
                     ? (tex->format & ~(1u << 20))
                     : tex->format;
    mali_mem_decode_pixel_fmt(eff_fmt, raw, out, NULL);
}

static inline void apply_tex_swizzle(const float in[4], uint32_t swz,
                                     float out[4])
{
    float c[6] = { in[0], in[1], in[2], in[3], 0.0f, 1.0f };
    for (int i = 0; i < 4; i++) {
        uint32_t sel = (swz >> (i * 3)) & 7u;
        out[i] = (sel < 6u) ? c[sel] : 0.0f;
    }
}

void mali_mem_sample_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx, uint32_t samp_idx,
                           float u, float v, float lod, float out_rgba[4])
{
    if (!out_rgba) {
        return;
    }
    if (!ctx || !ctx->mali || !ctx->textures_va) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    uint64_t mem_gen = mali_mem_gen_load();

    const MaliCachedTex *tex = get_cached_tex(ctx, tex_idx, mem_gen);
    if (!tex || !tex->surfaces_va || tex->bpp == 0) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    MaliCachedSamp default_samp;
    const MaliCachedSamp *samp = NULL;
    get_cached_samp(ctx, samp_idx, mem_gen, &default_samp, &samp);

    /* Effective LOD & mip level selection */
    float eff_lod = lod + samp->lod_bias;
    if (eff_lod < samp->min_lod) {
        eff_lod = samp->min_lod;
    }
    if (eff_lod > samp->max_lod) {
        eff_lod = samp->max_lod;
    }
    if (eff_lod < tex->min_lod) {
        eff_lod = tex->min_lod;
    }
    if (tex->max_lod > 0.0f && eff_lod > tex->max_lod) {
        eff_lod = tex->max_lod;
    }

    uint32_t mip = 0;
    if (samp->mipmap_mode != MALI_MIPMAP_NONE && tex->levels > 1u && eff_lod > 0.0f) {
        int32_t m = (int32_t)floorf(eff_lod + 0.5f);
        if (m < 0) {
            m = 0;
        }
        if ((uint32_t)m >= tex->levels) {
            m = (int32_t)(tex->levels - 1u);
        }
        mip = (uint32_t)m;
    }

    const MaliCachedSurf *surf = get_cached_surf(ctx, tex->surfaces_va, mip, mem_gen);
    if (!surf || !surf->ptr) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    uint32_t mip_w = MAX(1u, tex->width >> mip);
    uint32_t mip_h = MAX(1u, tex->height >> mip);

    bool normalized = ctx->samplers_va ? samp->normalized_coords
                                       : tex->normalize_coords;
    float fx = normalized ? (u * (float)mip_w) : u;
    float fy = normalized ? (v * (float)mip_h) : v;

    bool is_nearest = (eff_lod <= samp->magnify_cutoff)
                    ? samp->magnify_nearest
                    : samp->minify_nearest;

    float filtered[4];
    if (is_nearest) {
        int32_t ix = (int32_t)floorf(fx);
        int32_t iy = (int32_t)floorf(fy);
        fetch_texel_rgba(ctx, tex, samp, surf, mip_w, mip_h, ix, iy, mem_gen, filtered);
    } else {
        float px = fx - 0.5f;
        float py = fy - 0.5f;
        int32_t x0 = (int32_t)floorf(px);
        int32_t y0 = (int32_t)floorf(py);
        float wx = px - (float)x0;
        float wy = py - (float)y0;
        float w00 = (1.0f - wx) * (1.0f - wy);
        float w10 = wx * (1.0f - wy);
        float w01 = (1.0f - wx) * wy;
        float w11 = wx * wy;

        /* Fast single-tile bilinear path for RGBA8_UNORM (hits ~88% of all bilinear pixels!) */
        uint32_t eff_fmt = samp->srgb_override ? (tex->format & ~(1u << 20)) : tex->format;
        uint32_t fmt_id = (eff_fmt >> 12) & 0xffu;
        uint32_t comp_order = eff_fmt & 0xfffu;
        bool is_srgb = ((eff_fmt >> 20) & 1u) != 0;
        if (!is_srgb && fmt_id == V7_FMT_RGBA8_UNORM &&
            (comp_order == 0u || comp_order == 0x688u || comp_order == 4u) &&
            x0 >= 0 && y0 >= 0 &&
            (uint32_t)(x0 + 1) < mip_w && (uint32_t)(y0 + 1) < mip_h &&
            ((x0 & 15) != 15) && ((y0 & 15) != 15)) {
            const uint8_t *p00 = fetch_texel_raw(ctx, tex, surf, mip_w, mip_h,
                                                 (uint32_t)x0, (uint32_t)y0, mem_gen);
            if (p00) {
                const uint8_t *p10, *p01, *p11;
                if (tex->layout == MALI_TEX_LAYOUT_LINEAR) {
                    p10 = p00 + 4;
                    p01 = p00 + 64;
                    p11 = p00 + 68;
                } else if (tex->layout == MALI_TEX_LAYOUT_AFBC) {
                    uint32_t sb_w = (surf->ptr & MALI_AFBC_FLAG_WIDE_BLOCK) ? 32u : 16u;
                    if (((uint32_t)x0 % sb_w) + 1u < sb_w &&
                        ((uint32_t)y0 % (sb_w == 32u ? 8u : 16u)) + 1u < (sb_w == 32u ? 8u : 16u)) {
                        p10 = p00 + 4;
                        p01 = p00 + sb_w * 4u;
                        p11 = p01 + 4;
                    } else {
                        goto slow_bilinear;
                    }
                } else {
                    /* U-interleaved: same 16x16 tile, p00 is inside te->data */
                    uint32_t lx = (uint32_t)x0 & 15u;
                    uint32_t ly = (uint32_t)y0 & 15u;
                    const uint8_t *tbase = p00 - mali_u_order_index(lx, ly) * 4u;
                    p10 = tbase + mali_u_order_index(lx + 1u, ly) * 4u;
                    p01 = tbase + mali_u_order_index(lx, ly + 1u) * 4u;
                    p11 = tbase + mali_u_order_index(lx + 1u, ly + 1u) * 4u;
                }
                const float inv255 = 1.0f / 255.0f;
                float c0 = ((float)p00[0] * w00 + (float)p10[0] * w10 +
                            (float)p01[0] * w01 + (float)p11[0] * w11) * inv255;
                float c1 = ((float)p00[1] * w00 + (float)p10[1] * w10 +
                            (float)p01[1] * w01 + (float)p11[1] * w11) * inv255;
                float c2 = ((float)p00[2] * w00 + (float)p10[2] * w10 +
                            (float)p01[2] * w01 + (float)p11[2] * w11) * inv255;
                float c3 = ((float)p00[3] * w00 + (float)p10[3] * w10 +
                            (float)p01[3] * w01 + (float)p11[3] * w11) * inv255;
                if (comp_order == 4u) {
                    filtered[0] = c2; filtered[1] = c1; filtered[2] = c0; filtered[3] = c3;
                } else {
                    filtered[0] = c0; filtered[1] = c1; filtered[2] = c2; filtered[3] = c3;
                }
                if (tex->swizzle == 0x688u) {
                    out_rgba[0] = filtered[0]; out_rgba[1] = filtered[1];
                    out_rgba[2] = filtered[2]; out_rgba[3] = filtered[3];
                    return;
                }
                apply_tex_swizzle(filtered, tex->swizzle, out_rgba);
                return;
            }
        }

    slow_bilinear:;
        float c00[4], c10[4], c01[4], c11[4];

        fetch_texel_rgba(ctx, tex, samp, surf, mip_w, mip_h, x0,     y0,     mem_gen, c00);
        fetch_texel_rgba(ctx, tex, samp, surf, mip_w, mip_h, x0 + 1, y0,     mem_gen, c10);
        fetch_texel_rgba(ctx, tex, samp, surf, mip_w, mip_h, x0,     y0 + 1, mem_gen, c01);
        fetch_texel_rgba(ctx, tex, samp, surf, mip_w, mip_h, x0 + 1, y0 + 1, mem_gen, c11);

        for (int i = 0; i < 4; i++) {
            filtered[i] = c00[i] * w00 + c10[i] * w10
                        + c01[i] * w01 + c11[i] * w11;
        }
    }

    apply_tex_swizzle(filtered, tex->swizzle, out_rgba);
}

void mali_mem_fetch_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx,
                          int32_t ix, int32_t iy, uint32_t mip,
                          float out_rgba[4])
{
    if (!out_rgba) {
        return;
    }
    if (!ctx || !ctx->mali || !ctx->textures_va) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    uint64_t mem_gen = mali_mem_gen_load();
    const MaliCachedTex *tex = get_cached_tex(ctx, tex_idx, mem_gen);
    if (!tex || !tex->surfaces_va || tex->bpp == 0) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    if (mip >= tex->levels) {
        mip = 0;
    }
    const MaliCachedSurf *surf = get_cached_surf(ctx, tex->surfaces_va, mip, mem_gen);
    if (!surf || !surf->ptr) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    uint32_t mip_w = MAX(1u, tex->width >> mip);
    uint32_t mip_h = MAX(1u, tex->height >> mip);
    if (ix < 0 || iy < 0 || (uint32_t)ix >= mip_w || (uint32_t)iy >= mip_h) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 0.0f;
        return;
    }

    const uint8_t *raw = fetch_texel_raw(ctx, tex, surf, mip_w, mip_h,
                                         (uint32_t)ix, (uint32_t)iy, mem_gen);
    if (!raw) {
        out_rgba[0] = 0.0f; out_rgba[1] = 0.0f;
        out_rgba[2] = 0.0f; out_rgba[3] = 1.0f;
        return;
    }

    float decoded[4];
    mali_mem_decode_pixel_fmt(tex->format, raw, decoded, NULL);
    apply_tex_swizzle(decoded, tex->swizzle, out_rgba);
}

/* =========================================================================
 * 6. Bifrost v7 Fixed-Function Blend Engine
 * ========================================================================= */

enum {
    BLEND_FAST_GENERIC = 0,
    BLEND_FAST_OPAQUE  = 1,
    BLEND_FAST_PREMUL  = 2, /* src + dst * (1 - src_a) */
    BLEND_FAST_ALPHA   = 3, /* dst + (src - dst) * src_a */
};

typedef struct {
    bool     valid;
    uint64_t gen;
    unsigned as_nr;
    uint64_t desc_va;
    uint64_t draw_key;

    bool     load_dest;
    bool     alpha_to_one;
    bool     enable;
    bool     srgb;
    float    constant;
    uint32_t rgb_func;
    uint32_t alpha_func;
    uint32_t color_mask;
    uint32_t mode;
    bool     alpha_zero_nop;
    bool     alpha_one_store;
    uint8_t  fast_kind;
} MaliCachedBlend;

static _Thread_local MaliCachedBlend g_blend_cache[MALI_MAX_RTS];

static const MaliCachedBlend *get_cached_blend(MaliDrawCtx *ctx, uint32_t rt_idx)
{
    uint64_t mem_gen = mali_mem_gen_load();
    uint64_t desc_va = ctx->blend_descs_va + (uint64_t)rt_idx * 16u;
    uint64_t dkey    = make_draw_key(ctx);
    MaliCachedBlend *e = &g_blend_cache[rt_idx];

    if (e->valid && e->gen == mem_gen && e->as_nr == ctx->as_nr &&
        e->desc_va == desc_va && e->draw_key == dkey) {
        return e;
    }

    uint32_t w[4] = { 0 };
    if (ctx->blend_descs_valid) {
        memcpy(w, ctx->blend_descs[rt_idx], sizeof(w));
    } else if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, desc_va, w, sizeof(w))) {
        return NULL;
    }

    e->valid           = true;
    e->gen             = mem_gen;
    e->as_nr           = ctx->as_nr;
    e->desc_va         = desc_va;
    e->draw_key        = dkey;
    e->load_dest       = (w[0] & 1u) != 0;
    e->alpha_to_one    = ((w[0] >> 8) & 1u) != 0;
    e->enable          = ((w[0] >> 9) & 1u) != 0;
    e->srgb            = ((w[0] >> 10) & 1u) != 0;
    e->constant        = (float)((w[0] >> 16) & 0xffffu) / 65535.0f;
    e->rgb_func        = w[1] & 0xfffu;
    e->alpha_func      = (w[1] >> 12) & 0xfffu;
    e->color_mask      = (w[1] >> 28) & 0xfu;
    e->mode            = w[2] & 0x3u;
    e->alpha_zero_nop  = ((w[2] >> 5) & 1u) != 0;
    e->alpha_one_store = ((w[2] >> 6) & 1u) != 0;
    e->fast_kind       = BLEND_FAST_GENERIC;
    if (!e->srgb && !e->alpha_to_one) {
        if ((!e->enable || e->mode == MALI_BLEND_MODE_OPAQUE) &&
            (e->color_mask == 0xfu || (!e->enable && e->color_mask == 0u &&
                                       e->rgb_func == 0u && e->alpha_func == 0u))) {
            e->fast_kind = BLEND_FAST_OPAQUE;
        } else if (e->enable && e->mode == MALI_BLEND_MODE_FIXED_FUNCTION &&
                   e->color_mask == 0xfu) {
            if (e->rgb_func == 0xd32u && e->alpha_func == 0xd32u) {
                e->fast_kind = BLEND_FAST_PREMUL;
            } else if (e->rgb_func == 0x503u && e->alpha_func == 0xd32u) {
                e->fast_kind = BLEND_FAST_ALPHA;
            }
        }
    }
    return e;
}

/* Evaluate Bifrost 12-bit Blend Function: A + (B * C) */
static inline float eval_blend_func(uint32_t fn, float src, float dst,
                                    float src_a, float dst_a, float cnst)
{
    uint32_t op_a  = (fn >> 0) & 0x3u;
    bool     neg_a = ((fn >> 3) & 1u) != 0;
    uint32_t op_b  = (fn >> 4) & 0x3u;
    bool     neg_b = ((fn >> 7) & 1u) != 0;
    uint32_t op_c  = (fn >> 8) & 0x7u;
    bool     inv_c = ((fn >> 11) & 1u) != 0;

    float a;
    switch (op_a) {
    case 2:  a = src;  break;
    case 3:  a = dst;  break;
    default: a = 0.0f; break;
    }
    if (neg_a) {
        a = -a;
    }

    float b;
    switch (op_b) {
    case 0:  b = src - dst; break;
    case 1:  b = src + dst; break;
    case 2:  b = src;       break;
    default: b = dst;       break;
    }
    if (neg_b) {
        b = -b;
    }

    float c;
    switch (op_c) {
    case 2:  c = src;        break;
    case 3:  c = dst;        break;
    case 4:  c = src * 2.0f; break;
    case 5:  c = src_a;      break;
    case 6:  c = dst_a;      break;
    case 7:  c = cnst;       break;
    default: c = 0.0f;       break;
    }
    if (inv_c) {
        c = 1.0f - c;
    }

    return a + b * c;
}

static inline uint32_t pack_rgba8_masked(const float out[4], uint32_t dst_rgba8,
                                         uint32_t color_mask, bool to_srgb)
{
    uint8_t r = (color_mask & 1u)
              ? f32_to_u8(to_srgb ? linear_to_srgb(out[0]) : out[0])
              : (uint8_t)(dst_rgba8 & 0xffu);
    uint8_t g = (color_mask & 2u)
              ? f32_to_u8(to_srgb ? linear_to_srgb(out[1]) : out[1])
              : (uint8_t)((dst_rgba8 >> 8) & 0xffu);
    uint8_t b = (color_mask & 4u)
              ? f32_to_u8(to_srgb ? linear_to_srgb(out[2]) : out[2])
              : (uint8_t)((dst_rgba8 >> 16) & 0xffu);
    uint8_t a = (color_mask & 8u)
              ? f32_to_u8(out[3])
              : (uint8_t)((dst_rgba8 >> 24) & 0xffu);

    return (uint32_t)r | ((uint32_t)g << 8)
         | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

void mali_mem_blend_rt(MaliDrawCtx *ctx, uint32_t rt_idx,
                       const float src_rgba[4], uint32_t dst_rgba8,
                       uint32_t *out_rgba8)
{
    if (!out_rgba8 || !src_rgba) {
        return;
    }

    float src[4] = { src_rgba[0], src_rgba[1], src_rgba[2], src_rgba[3] };

    if (!ctx || !ctx->mali || !ctx->blend_descs_va || rt_idx >= MALI_MAX_RTS) {
        *out_rgba8 = pack_rgba8_masked(src, dst_rgba8, 0xfu, false);
        return;
    }

    const MaliCachedBlend *bd = get_cached_blend(ctx, rt_idx);
    if (!bd) {
        *out_rgba8 = pack_rgba8_masked(src, dst_rgba8, 0xfu, false);
        return;
    }

    if (bd->fast_kind == BLEND_FAST_OPAQUE) {
        *out_rgba8 = (uint32_t)f32_to_u8(src[0])
                   | ((uint32_t)f32_to_u8(src[1]) << 8)
                   | ((uint32_t)f32_to_u8(src[2]) << 16)
                   | ((uint32_t)f32_to_u8(src[3]) << 24);
        return;
    }
    if (bd->fast_kind == BLEND_FAST_PREMUL) {
        float sa = src[3];
        if (sa >= 1.0f) {
            *out_rgba8 = (uint32_t)f32_to_u8(src[0])
                       | ((uint32_t)f32_to_u8(src[1]) << 8)
                       | ((uint32_t)f32_to_u8(src[2]) << 16)
                       | ((uint32_t)f32_to_u8(sa) << 24);
            return;
        }
        if (sa <= 0.0f && bd->alpha_zero_nop) {
            *out_rgba8 = dst_rgba8;
            return;
        }
        const float inv = (1.0f - sa) * (1.0f / 255.0f);
        float r = src[0] + (float)(dst_rgba8 & 0xffu) * inv;
        float g = src[1] + (float)((dst_rgba8 >> 8) & 0xffu) * inv;
        float b = src[2] + (float)((dst_rgba8 >> 16) & 0xffu) * inv;
        float a = sa     + (float)((dst_rgba8 >> 24) & 0xffu) * inv;
        *out_rgba8 = (uint32_t)f32_to_u8(r)
                   | ((uint32_t)f32_to_u8(g) << 8)
                   | ((uint32_t)f32_to_u8(b) << 16)
                   | ((uint32_t)f32_to_u8(a) << 24);
        return;
    }
    if (bd->fast_kind == BLEND_FAST_ALPHA) {
        float sa = src[3];
        if (sa <= 0.0f) {
            *out_rgba8 = dst_rgba8;
            return;
        }
        if (sa >= 1.0f) {
            *out_rgba8 = (uint32_t)f32_to_u8(src[0])
                       | ((uint32_t)f32_to_u8(src[1]) << 8)
                       | ((uint32_t)f32_to_u8(src[2]) << 16)
                       | 0xff000000u;
            return;
        }
        const float inv = (1.0f - sa) * (1.0f / 255.0f);
        float r = src[0] * sa + (float)(dst_rgba8 & 0xffu) * inv;
        float g = src[1] * sa + (float)((dst_rgba8 >> 8) & 0xffu) * inv;
        float b = src[2] * sa + (float)((dst_rgba8 >> 16) & 0xffu) * inv;
        float a = sa          + (float)((dst_rgba8 >> 24) & 0xffu) * inv;
        *out_rgba8 = (uint32_t)f32_to_u8(r)
                   | ((uint32_t)f32_to_u8(g) << 8)
                   | ((uint32_t)f32_to_u8(b) << 16)
                   | ((uint32_t)f32_to_u8(a) << 24);
        return;
    }

    if (bd->mode == MALI_BLEND_MODE_OFF) {
        *out_rgba8 = dst_rgba8;
        return;
    }

    if (bd->alpha_to_one) {
        src[3] = 1.0f;
    }

    uint32_t mask = bd->color_mask;

    /* Opaque replace or blending disabled */
    if (!bd->enable || bd->mode == MALI_BLEND_MODE_OPAQUE) {
        if (!bd->enable && mask == 0u && bd->rgb_func == 0u && bd->alpha_func == 0u) {
            mask = 0xfu;
        }
        *out_rgba8 = pack_rgba8_masked(src, dst_rgba8, mask, bd->srgb);
        return;
    }

    /* Decode destination color (apply sRGB -> linear if Blend.sRGB) */
    const float inv255 = 1.0f / 255.0f;
    float dst[4];
    if (bd->srgb) {
        dst[0] = srgb_to_linear_lut[(dst_rgba8 >> 0) & 0xffu];
        dst[1] = srgb_to_linear_lut[(dst_rgba8 >> 8) & 0xffu];
        dst[2] = srgb_to_linear_lut[(dst_rgba8 >> 16) & 0xffu];
    } else {
        dst[0] = (float)((dst_rgba8 >> 0) & 0xffu) * inv255;
        dst[1] = (float)((dst_rgba8 >> 8) & 0xffu) * inv255;
        dst[2] = (float)((dst_rgba8 >> 16) & 0xffu) * inv255;
    }
    dst[3] = (float)((dst_rgba8 >> 24) & 0xffu) * inv255;

    float out[4];
    if (bd->mode == MALI_BLEND_MODE_FIXED_FUNCTION ||
        (bd->rgb_func != 0u || bd->alpha_func != 0u)) {
        if (bd->mode == MALI_BLEND_MODE_FIXED_FUNCTION) {
            if (bd->alpha_zero_nop && src[3] == 0.0f) {
                *out_rgba8 = dst_rgba8;
                return;
            }
            if (bd->alpha_one_store && src[3] == 1.0f) {
                *out_rgba8 = pack_rgba8_masked(src, dst_rgba8, mask, bd->srgb);
                return;
            }
        }
        out[0] = eval_blend_func(bd->rgb_func,   src[0], dst[0], src[3], dst[3], bd->constant);
        out[1] = eval_blend_func(bd->rgb_func,   src[1], dst[1], src[3], dst[3], bd->constant);
        out[2] = eval_blend_func(bd->rgb_func,   src[2], dst[2], src[3], dst[3], bd->constant);
        out[3] = eval_blend_func(bd->alpha_func, src[3], dst[3], src[3], dst[3], bd->constant);
    } else {
        /* Blend Shader fallback when no fixed-function equation is present */
        if (mask == 0u) {
            mask = 0xfu;
        }
        if (bd->load_dest) {
            float inv_a = 1.0f - src[3];
            out[0] = src[0] + dst[0] * inv_a;
            out[1] = src[1] + dst[1] * inv_a;
            out[2] = src[2] + dst[2] * inv_a;
            out[3] = src[3] + dst[3] * inv_a;
        } else {
            out[0] = src[0];
            out[1] = src[1];
            out[2] = src[2];
            out[3] = src[3];
        }
    }

    *out_rgba8 = pack_rgba8_masked(out, dst_rgba8, mask, bd->srgb);
}

/* =========================================================================
 * 7. Metal Texture Export Cache (decodes mip 0 -> RGBA8888 for Apple Metal)
 * ========================================================================= */

#define METAL_EXPORT_TEX_CACHE 32

typedef struct {
    bool      valid;
    uint64_t  cache_key;
    uint32_t  width;
    uint32_t  height;
    uint64_t  lru;
    uint32_t *rgba8;
    size_t    cap_pixels;
} MaliExportedTexEntry;

static MaliExportedTexEntry g_export_tex_cache[METAL_EXPORT_TEX_CACHE];
static uint64_t             g_export_tex_lru = 1;

static uint64_t hash_tex_sample(MtkMaliState *s, unsigned as_nr,
                                uint64_t ptr, uint32_t w, uint32_t h,
                                uint32_t bpp, int32_t row_stride,
                                uint32_t layout, uint32_t fmt, uint32_t swz)
{
    uint64_t hval = 14695981039346656037ULL;
    hval = (hval ^ ptr) * 1099511628211ULL;
    hval = (hval ^ (((uint64_t)w << 32) | h)) * 1099511628211ULL;
    hval = (hval ^ (((uint64_t)fmt << 16) | (swz << 4) | layout)) * 1099511628211ULL;

    /* Sample 16 scattered 64-bit words across the texture to catch in-place updates */
    uint64_t total_bytes;
    if (layout == MALI_TEX_LAYOUT_LINEAR) {
        uint64_t stride = (row_stride > 0) ? (uint64_t)row_stride : ((uint64_t)w * bpp);
        total_bytes = stride * h;
    } else if (layout == MALI_TEX_LAYOUT_TILED) {
        uint64_t tx = (w + 15u) >> 4;
        uint64_t ty = (h + 15u) >> 4;
        total_bytes = tx * ty * 256u * bpp;
    } else {
        uint64_t sbx = (w + 15u) >> 4;
        uint64_t sby = (h + 15u) >> 4;
        total_bytes = sbx * sby * 16u; /* AFBC header region */
    }
    uint64_t read_base = (layout == MALI_TEX_LAYOUT_AFBC) ? (ptr & ~0x3fULL) : ptr;
    if (total_bytes >= 8u && read_base != 0) {
        uint64_t span = total_bytes - 8u;
        for (uint32_t i = 0; i < 16u; i++) {
            uint64_t off = (span * i) / 15u;
            uint64_t word = 0;
            mt6768_mali_va_read(s, as_nr, read_base + off, &word, 8u);
            hval = (hval ^ word) * 1099511628211ULL;
        }
    }
    return hval;
}

bool mali_mem_export_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx, uint32_t samp_idx,
                           MaliMetalTexBinding *out)
{
    if (!ctx || !ctx->mali || !ctx->textures_va || !out) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    uint64_t mem_gen = mali_mem_gen_load();
    const MaliCachedTex *tex = get_cached_tex(ctx, tex_idx, mem_gen);
    if (!tex || !tex->surfaces_va || tex->bpp == 0 ||
        tex->width == 0 || tex->height == 0 ||
        tex->width > 2048u || tex->height > 2048u) {
        return false;
    }
    const MaliCachedSurf *surf = get_cached_surf(ctx, tex->surfaces_va, 0, mem_gen);
    if (!surf || !surf->ptr) {
        return false;
    }

    MaliCachedSamp def_samp;
    const MaliCachedSamp *samp = NULL;
    get_cached_samp(ctx, samp_idx, mem_gen, &def_samp, &samp);

    /* Reject border-color clamp with non-zero border (let CPU handle rare border colors) */
    if ((samp->wrap_s == MALI_WRAP_CLAMP_TO_BORDER ||
         samp->wrap_t == MALI_WRAP_CLAMP_TO_BORDER ||
         samp->wrap_s == MALI_WRAP_MIRRORED_CLAMP_TO_BORDER ||
         samp->wrap_t == MALI_WRAP_MIRRORED_CLAMP_TO_BORDER) &&
        (samp->border[0] != 0.0f || samp->border[1] != 0.0f ||
         samp->border[2] != 0.0f || samp->border[3] != 0.0f)) {
        return false;
    }

    uint32_t w = tex->width;
    uint32_t h = tex->height;
    uint32_t eff_fmt = samp->srgb_override
                     ? (tex->format & ~(1u << 20))
                     : tex->format;
    uint32_t fmt_id = (eff_fmt >> 12) & 0xffu;
    uint32_t comp_order = eff_fmt & 0xfffu;
    bool is_srgb = ((eff_fmt >> 20) & 1u) != 0;
    bool identity_rgba8 = (fmt_id == V7_FMT_RGBA8_UNORM) &&
                          (comp_order == 0u || comp_order == 0x688u) &&
                          (tex->swizzle == 0x688u);
    bool fast_r8 = (fmt_id == V7_FMT_R8_UNORM) && !is_srgb &&
                   (comp_order == 0u || comp_order == 16u) &&
                   (tex->swizzle == 0x688u);

    uint64_t ckey = hash_tex_sample(ctx->mali, ctx->as_nr, surf->ptr,
                                    w, h, tex->bpp, surf->row_stride,
                                    tex->layout, eff_fmt, tex->swizzle);
    /* For dynamic glyph atlases / R8 textures, fold mem_gen so newly uploaded
     * sub-rects in a 2048x1024 atlas are never missed between sample points. */
    if (fast_r8 || tex->layout == MALI_TEX_LAYOUT_AFBC) {
        ckey ^= mem_gen * 0x9e3779b97f4a7c15ULL;
    }

    /* Check decoded CPU cache first */
    int victim = 0;
    uint64_t best_lru = UINT64_MAX;
    MaliExportedTexEntry *hit = NULL;
    for (int i = 0; i < METAL_EXPORT_TEX_CACHE; i++) {
        if (g_export_tex_cache[i].valid &&
            g_export_tex_cache[i].cache_key == ckey &&
            g_export_tex_cache[i].width == w &&
            g_export_tex_cache[i].height == h) {
            hit = &g_export_tex_cache[i];
            hit->lru = ++g_export_tex_lru;
            break;
        }
        if (!g_export_tex_cache[i].valid) {
            victim = i;
            best_lru = 0;
        } else if (g_export_tex_cache[i].lru < best_lru) {
            best_lru = g_export_tex_cache[i].lru;
            victim = i;
        }
    }

    if (!hit) {
        hit = &g_export_tex_cache[victim];
        size_t npix = (size_t)w * (size_t)h;
        if (hit->cap_pixels < npix) {
            g_free(hit->rgba8);
            hit->rgba8 = g_new(uint32_t, npix);
            hit->cap_pixels = npix;
        }
        uint32_t *dst = hit->rgba8;

        if (tex->layout == MALI_TEX_LAYOUT_LINEAR && identity_rgba8) {
            uint32_t stride = (surf->row_stride > 0) ? (uint32_t)surf->row_stride : (w * 4u);
            for (uint32_t y = 0; y < h; y++) {
                if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr,
                                         surf->ptr + (uint64_t)y * stride,
                                         dst + (size_t)y * w, (size_t)w * 4u)) {
                    memset(dst + (size_t)y * w, 0, (size_t)w * 4u);
                }
            }
        } else if (tex->layout == MALI_TEX_LAYOUT_LINEAR && fast_r8) {
            uint32_t stride = (surf->row_stride > 0) ? (uint32_t)surf->row_stride : w;
            uint8_t row_tmp[2048];
            for (uint32_t y = 0; y < h; y++) {
                uint32_t *drow = dst + (size_t)y * w;
                if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr,
                                         surf->ptr + (uint64_t)y * stride,
                                         row_tmp, w)) {
                    for (uint32_t x = 0; x < w; x++) {
                        drow[x] = 0xff000000u;
                    }
                } else {
                    for (uint32_t x = 0; x < w; x++) {
                        drow[x] = 0xff000000u | (uint32_t)row_tmp[x];
                    }
                }
            }
        } else if (tex->layout == MALI_TEX_LAYOUT_TILED && identity_rgba8) {
            uint32_t tile_row_stride = (surf->row_stride > 0)
                                     ? (uint32_t)surf->row_stride
                                     : (((w + 15u) & ~15u) * 16u * 4u);
            uint32_t tiles_x = (w + 15u) >> 4;
            uint32_t tiles_y = (h + 15u) >> 4;
            uint32_t tile_buf[256];
            for (uint32_t ty = 0; ty < tiles_y; ty++) {
                uint32_t by = ty << 4;
                uint32_t th = MIN(16u, h - by);
                for (uint32_t tx = 0; tx < tiles_x; tx++) {
                    uint32_t bx = tx << 4;
                    uint32_t tw = MIN(16u, w - bx);
                    uint64_t tva = surf->ptr + (uint64_t)ty * tile_row_stride + (uint64_t)tx * 1024u;
                    if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr, tva, tile_buf, 1024u)) {
                        memset(tile_buf, 0, sizeof(tile_buf));
                    }
                    for (uint32_t ly = 0; ly < th; ly++) {
                        uint32_t *drow = dst + (size_t)(by + ly) * w + bx;
                        for (uint32_t lx = 0; lx < tw; lx++) {
                            drow[lx] = tile_buf[mali_u_order_index(lx, ly)];
                        }
                    }
                }
            }
        } else if (tex->layout == MALI_TEX_LAYOUT_AFBC && (identity_rgba8 || fast_r8)) {
            uint64_t hdr_base = surf->ptr & ~0x3fULL;
            uint32_t flags    = (uint32_t)(surf->ptr & 0x3fu);
            bool tiled_hdr    = (flags & MALI_AFBC_FLAG_TILED_HEADER) != 0;
            bool wide_block   = (flags & MALI_AFBC_FLAG_WIDE_BLOCK) != 0;
            uint32_t sb_w = wide_block ? 32u : 16u;
            uint32_t sb_h = wide_block ? 8u  : 16u;
            uint32_t sb_cols = (w + sb_w - 1u) / sb_w;
            uint32_t sb_rows = (h + sb_h - 1u) / sb_h;
            uint32_t hdr_stride = (surf->row_stride > 0)
                                ? (uint32_t)surf->row_stride
                                : (tiled_hdr ? (((sb_cols + 7u) >> 3) * 64u * 16u)
                                             : (sb_cols * 16u));
            uint8_t sb_raw[1024];
            for (uint32_t sby = 0; sby < sb_rows; sby++) {
                uint32_t by = sby * sb_h;
                uint32_t th = MIN(sb_h, h - by);
                for (uint32_t sbx = 0; sbx < sb_cols; sbx++) {
                    uint32_t bx = sbx * sb_w;
                    uint32_t tw = MIN(sb_w, w - bx);
                    uint64_t hdr_va = afbc_header_addr(hdr_base, sb_cols, hdr_stride,
                                                       tiled_hdr, sbx, sby);
                    afbc_decode_superblock_raw(ctx->mali, ctx->as_nr, hdr_base, hdr_va,
                                               tex->bpp, wide_block, sb_raw);
                    if (identity_rgba8) {
                        for (uint32_t ly = 0; ly < th; ly++) {
                            memcpy(dst + (size_t)(by + ly) * w + bx,
                                   sb_raw + (size_t)ly * sb_w * 4u,
                                   (size_t)tw * 4u);
                        }
                    } else {
                        for (uint32_t ly = 0; ly < th; ly++) {
                            uint32_t *drow = dst + (size_t)(by + ly) * w + bx;
                            const uint8_t *srow = sb_raw + (size_t)ly * sb_w;
                            for (uint32_t lx = 0; lx < tw; lx++) {
                                drow[lx] = 0xff000000u | (uint32_t)srow[lx];
                            }
                        }
                    }
                }
            }
        } else {
            /* General path (AFBC, R8 glyphs, BGRA8, RGB565, custom swizzle, etc.) */
            for (uint32_t y = 0; y < h; y++) {
                uint32_t *drow = dst + (size_t)y * w;
                for (uint32_t x = 0; x < w; x++) {
                    const uint8_t *raw = fetch_texel_raw(ctx, tex, surf, w, h, x, y, mem_gen);
                    float dec[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
                    if (raw) {
                        mali_mem_decode_pixel_fmt(eff_fmt, raw, dec, NULL);
                    }
                    float swz[4];
                    apply_tex_swizzle(dec, tex->swizzle, swz);
                    drow[x] = (uint32_t)f32_to_u8(swz[0])
                            | ((uint32_t)f32_to_u8(swz[1]) << 8)
                            | ((uint32_t)f32_to_u8(swz[2]) << 16)
                            | ((uint32_t)f32_to_u8(swz[3]) << 24);
                }
            }
            /* sRGB was already decoded to linear float in mali_mem_decode_pixel_fmt */
            is_srgb = false;
        }

        hit->valid = true;
        hit->cache_key = ckey;
        hit->width = w;
        hit->height = h;
        hit->lru = ++g_export_tex_lru;
    }

    out->valid = true;
    out->width = w;
    out->height = h;
    out->wrap_s = (uint8_t)samp->wrap_s;
    out->wrap_t = (uint8_t)samp->wrap_t;
    out->min_nearest = samp->minify_nearest;
    out->mag_nearest = samp->magnify_nearest;
    out->normalized_coords = ctx->samplers_va ? samp->normalized_coords : tex->normalize_coords;
    out->srgb = (identity_rgba8 && is_srgb);
    out->cache_key = ckey;
    out->rgba8 = hit->rgba8;
    return true;
}
