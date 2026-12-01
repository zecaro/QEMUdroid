/*
 * ARM Mali-G52 MC2 (Bifrost v7) Clause/Tuple Decoder & Shader VM
 *
 * Implements Bifrost v7 shader execution for vertex, fragment, and blend
 * shaders:
 *   - 64-entry LRU decoded shader cache keyed by (as_nr, shader_va)
 *   - 128-bit clause chunk unpacking (Formats 0..12, embedded constants, PC mods)
 *   - Exact register control / passthroughs (t, t0, t1) & write elision
 *   - RSD Message Preload 1 & 2 (LD_VAR / VAR_TEX) before Clause 0
 *   - FMA (23-bit) & ADD (20-bit) ALU, control-flow, and message instructions
 */

#ifndef MALI_EMU_DYLIB
#include "qemu/osdep.h"
#include "qemu/log.h"
#endif
#include "mt6768_mali_gpu.h"
#include <math.h>
#include <pthread.h>

/* =========================================================================
 * Constants, Register Control Tables & Decoded Shader Cache Structures
 * ========================================================================= */

#define BIFROST_MAX_CLAUSES         128
#define BIFROST_MAX_TUPLES          8
#define BIFROST_MAX_CONSTS          7
#define BIFROST_SHADER_CACHE_SIZE   64
#define BIFROST_TLS_CACHE_SIZE      4
#define BIFROST_RETIRED_RING_SIZE   256
#define BIFROST_MAX_EXEC_CLAUSES    4096
#define BIFROST_MAX_BLEND_DEPTH     4
#define BIFROST_MAX_UNIMP_LOG       128

enum {
    BI_FLOW_END               = 0,
    BI_FLOW_NBTB_PC           = 1,
    BI_FLOW_NBTB_UNCOND       = 2,
    BI_FLOW_NBTB              = 3,
    BI_FLOW_BTB_UNCOND        = 4,
    BI_FLOW_BTB_NONE          = 5,
    BI_FLOW_WE_UNCOND         = 6,
    BI_FLOW_WE                = 7,
};

enum {
    BI_CONSTMOD_NONE     = 0,
    BI_CONSTMOD_PC_LO    = 1,
    BI_CONSTMOD_PC_HI    = 2,
    BI_CONSTMOD_PC_LO_HI = 3,
};

enum {
    BI_OP_IDLE     = 0,
    BI_OP_READ     = 1,
    BI_OP_WRITE    = 2,
    BI_OP_WRITE_LO = 3,
    BI_OP_WRITE_HI = 4,
};

typedef struct {
    uint8_t slot2;
    uint8_t slot3;
    bool    slot3_fma;
} BiRegCtrl23;

static const BiRegCtrl23 bi_reg_ctrl_lut[32] = {
    [1]  = { BI_OP_READ,     BI_OP_WRITE_LO, true  },
    [2]  = { BI_OP_READ,     BI_OP_WRITE_HI, true  },
    [3]  = { BI_OP_READ,     BI_OP_WRITE,    true  },
    [4]  = { BI_OP_READ,     BI_OP_WRITE_LO, false },
    [5]  = { BI_OP_READ,     BI_OP_WRITE_HI, false },
    [6]  = { BI_OP_READ,     BI_OP_WRITE,    false },
    [7]  = { BI_OP_WRITE_LO, BI_OP_WRITE_LO, false },
    [8]  = { BI_OP_WRITE_LO, BI_OP_WRITE_HI, false },
    [9]  = { BI_OP_WRITE_LO, BI_OP_WRITE,    false },
    [10] = { BI_OP_WRITE_HI, BI_OP_WRITE_LO, false },
    [11] = { BI_OP_WRITE_HI, BI_OP_WRITE_HI, false },
    [12] = { BI_OP_WRITE_HI, BI_OP_WRITE,    false },
    [13] = { BI_OP_WRITE,    BI_OP_WRITE_LO, false },
    [14] = { BI_OP_WRITE,    BI_OP_WRITE_HI, false },
    [15] = { BI_OP_WRITE,    BI_OP_WRITE,    false },
    [16] = { BI_OP_IDLE,     BI_OP_IDLE,     true  },
    [17] = { BI_OP_IDLE,     BI_OP_WRITE,    true  },
    [18] = { BI_OP_IDLE,     BI_OP_WRITE_LO, true  },
    [19] = { BI_OP_IDLE,     BI_OP_WRITE_HI, true  },
    [20] = { BI_OP_READ,     BI_OP_IDLE,     false },
    [21] = { BI_OP_IDLE,     BI_OP_WRITE,    false },
    [22] = { BI_OP_IDLE,     BI_OP_WRITE_LO, false },
    [23] = { BI_OP_IDLE,     BI_OP_WRITE_HI, false },
    [24] = { BI_OP_WRITE_LO, BI_OP_WRITE_HI, false },
    [26] = { BI_OP_WRITE_HI, BI_OP_WRITE_LO, false },
    [27] = { BI_OP_IDLE,     BI_OP_IDLE,     true  },
};

enum {
    BI_FAU_ZERO  = 0,
    BI_FAU_CONST = 1,
    BI_FAU_PUSH  = 2,
    BI_FAU_BLEND = 3,
    BI_FAU_SLOW  = 4,
};

enum {
    BI_FMA_GENERIC = 0,
    BI_FMA_NOP,
    BI_FMA_FMA_F32,
    BI_FMA_FMA_V2F16,
    BI_FMA_MOV,
    BI_FMA_F16_TO_F32,
    BI_FMA_MKVEC_V2I16,
    BI_FMA_V2F32_TO_V2F16,
    BI_FMA_CSEL_F32,
    BI_FMA_CSEL_V2F16,
    BI_FMA_MKVEC_V4I8,
    BI_FMA_FADD_F32,
    BI_FMA_FADD_V2F16,
    BI_FMA_FCMP_F32,
    BI_FMA_FCMP_V2F16,
};

enum {
    BI_ADD_GENERIC = 0,
    BI_ADD_NOP,
    BI_ADD_MOV,
    BI_ADD_F16_TO_F32,
    BI_ADD_SWZ_V2I16,
    BI_ADD_ATEST,
    BI_ADD_MKVEC_V2I16,
    BI_ADD_BLEND,
    BI_ADD_VAR_TEX,
    BI_ADD_LD_VAR_FLAT_IMM_1,
    BI_ADD_TEXC,
    BI_ADD_V2F32_TO_V2F16,
    BI_ADD_LD_VAR_IMM_1,
    BI_ADD_MUX_V2I16,
    BI_ADD_TEXS_2D,
    BI_ADD_BRANCH,
    BI_ADD_FMAXMIN_V2F16,
    BI_ADD_FMAXMIN_F32,
    BI_ADD_FADD_F32,
    BI_ADD_FADD_V2F16,
    BI_ADD_FCMP_F32,
    BI_ADD_FCMP_V2F16,
    BI_ADD_LD_VAR_FLAT_IMM_0,
    BI_ADD_LD_VAR_IMM_0,
};

typedef struct {
    uint32_t fma_bits;
    uint32_t add_bits;
    uint32_t fau_const_lo;
    uint32_t fau_const_hi;
    uint8_t  r0;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  fau_idx;
    uint8_t  wb_fma_op;
    uint8_t  wb_fma_reg;
    uint8_t  wb_add_op;
    uint8_t  wb_add_reg;
    uint8_t  fma_kind;
    uint8_t  add_kind;
    uint8_t  fau_fast_kind;
} BiDecodedTuple;

typedef struct {
    uint32_t       byte_off;
    uint8_t        num_tuples;
    uint8_t        flow_control;
    uint8_t        staging_reg;
    uint8_t        msg_type;
    bool           td;
    bool           suppress_inf;
    bool           suppress_nan;
    uint64_t       const_raw[BIFROST_MAX_CONSTS];
    uint8_t        const_mod[BIFROST_MAX_CONSTS];
    BiDecodedTuple tuples[BIFROST_MAX_TUPLES];
} BiDecodedClause;

typedef struct {
    unsigned        as_nr;
    uint64_t        shader_va;
    uint64_t        sig[2];     /* First 16 bytes of shader binary (staleness guard) */
    uint64_t        lru_tick;   /* Protected by g_shader_cache_lock */
    uint32_t        num_clauses;
    int32_t         max_push_u;  /* -1 if no push uniforms referenced */
    int32_t         max_var_idx; /* -1 if no varying loads referenced */
    uint8_t         max_reg;     /* Highest general reg (<55) touched by shader */
    bool            has_dyn_var; /* true if dynamic-index LD_VAR referenced */
    BiDecodedClause clauses[];
} BiShaderCacheEntry;

typedef struct {
    unsigned                  as_nr;
    uint64_t                  shader_va;
    uint64_t                  cache_gen;
    const BiShaderCacheEntry *entry;
} BiTlsShaderSlot;

static pthread_mutex_t g_shader_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static BiShaderCacheEntry *g_shader_cache[BIFROST_SHADER_CACHE_SIZE];
static uint64_t g_shader_lru_clock;
static uint64_t g_shader_cache_gen;
static BiShaderCacheEntry *g_shader_retired[BIFROST_RETIRED_RING_SIZE];
static unsigned g_shader_retired_idx;

static _Thread_local BiTlsShaderSlot tls_shader_cache[BIFROST_TLS_CACHE_SIZE];
static _Thread_local unsigned tls_shader_next;

/* Bounded thread-safe unimplemented opcode logger */
static pthread_mutex_t g_unimp_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_unimp_keys[BIFROST_MAX_UNIMP_LOG];
static unsigned g_unimp_count;

static void bi_log_unimp(bool is_fma, uint32_t op, uint64_t va, uint32_t off)
{
    uint32_t key = (is_fma ? 0x80000000U : 0U) | op;

    /* Lock-free fast path: g_unimp_keys[0..cnt-1] are immutable once published */
    unsigned cnt = __atomic_load_n(&g_unimp_count, __ATOMIC_ACQUIRE);
    for (unsigned i = 0; i < cnt; i++) {
        if (g_unimp_keys[i] == key) {
            return;
        }
    }
    if (cnt >= BIFROST_MAX_UNIMP_LOG) {
        return;
    }

    bool should_log = false;
    pthread_mutex_lock(&g_unimp_lock);
    cnt = g_unimp_count;
    bool found = false;
    for (unsigned i = 0; i < cnt; i++) {
        if (g_unimp_keys[i] == key) {
            found = true;
            break;
        }
    }
    if (!found && cnt < BIFROST_MAX_UNIMP_LOG) {
        g_unimp_keys[cnt] = key;
        __atomic_store_n(&g_unimp_count, cnt + 1U, __ATOMIC_RELEASE);
        should_log = true;
    }
    pthread_mutex_unlock(&g_unimp_lock);

    if (should_log) {
        qemu_log_mask(LOG_UNIMP,
                      "mali-bifrost: unimp %s op=0x%06x at va=0x%" PRIx64 "+0x%x\n",
                      is_fma ? "FMA" : "ADD", op, va, off);
    }
}

/* =========================================================================
 * IEEE-754 Bit/FP16/Rounding/Clamp Helpers
 * ========================================================================= */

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

static inline float f16_to_f32(uint16_t h)
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf;
    memcpy(&hf, &h, sizeof(hf));
    return (float)hf;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fU;
    uint32_t mant = h & 0x03ffU;
    uint32_t out;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            /* Subnormal */
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffU;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        /* Inf or NaN */
        out = sign | 0x7f800000U | (mant << 13);
        if (mant != 0) {
            out |= 0x00400000U; /* quiet NaN */
        }
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return u32_to_f32(out);
#endif
}

static inline uint16_t f32_to_f16(float f)
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf = (__fp16)f;
    uint16_t h;
    memcpy(&h, &hf, sizeof(h));
    return h;
#else
    uint32_t u    = f32_to_u32(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000U);
    int32_t  exp  = (int32_t)((u >> 23) & 0xffU) - 127 + 15;
    uint32_t mant = u & 0x007fffffU;

    if (((u >> 23) & 0xffU) == 0xffU) {
        /* Inf / NaN */
        if (mant == 0) {
            return (uint16_t)(sign | 0x7c00U);
        }
        return (uint16_t)(sign | 0x7e00U | (uint16_t)(mant >> 13));
    }
    if (exp >= 31) {
        /* Overflow -> Inf */
        return (uint16_t)(sign | 0x7c00U);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        /* Subnormal with round-to-nearest-even */
        mant |= 0x00800000U;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half  = 1U << (shift - 1);
        uint32_t rem   = mant & ((1U << shift) - 1);
        uint32_t res   = mant >> shift;
        if (rem > half || (rem == half && (res & 1U))) {
            res++;
        }
        return (uint16_t)(sign | (uint16_t)res);
    }
    /* Normal with round-to-nearest-even */
    uint32_t rem = mant & 0x1fffU;
    uint32_t res = ((uint32_t)exp << 10) | (mant >> 13);
    if (rem > 0x1000U || (rem == 0x1000U && (res & 1U))) {
        res++;
    }
    if (res >= 0x7c00U) {
        return (uint16_t)(sign | 0x7c00U);
    }
    return (uint16_t)(sign | (uint16_t)res);
#endif
}

static inline float bi_apply_clamp(float v, unsigned clamp)
{
    switch (clamp) {
    case 1: /* [0, +inf] */
        if (isnan(v) || v < 0.0f) {
            return 0.0f;
        }
        return v;
    case 2: /* [-1, +1] */
        if (isnan(v)) {
            return 0.0f;
        }
        if (v < -1.0f) {
            return -1.0f;
        }
        if (v > 1.0f) {
            return 1.0f;
        }
        return v;
    case 3: /* [0, 1] */
        if (isnan(v) || v < 0.0f) {
            return 0.0f;
        }
        if (v > 1.0f) {
            return 1.0f;
        }
        return v;
    default:
        return v;
    }
}

static inline float bi_apply_round(float v, unsigned rmode)
{
    switch (rmode) {
    case 0: /* RNE */
        return rintf(v);
    case 1: /* RTP (ceil) */
        return ceilf(v);
    case 2: /* RTN (floor) */
        return floorf(v);
    case 3: /* RTZ (trunc) */
        return truncf(v);
    case 4: /* RTNA */
        return roundf(v);
    default:
        return rintf(v);
    }
}

static inline float bi_mod_f32(float v, bool do_abs, bool do_neg)
{
    if (do_abs) {
        v = fabsf(v);
    }
    if (do_neg) {
        v = -v;
    }
    return v;
}

/* Extract f32 with optional widen (0=none, 1=h0, 2=h1) */
static inline float bi_widen_f32(uint32_t raw, uint8_t widen)
{
    if (widen == 1) {
        return f16_to_f32((uint16_t)(raw & 0xffffU));
    }
    if (widen == 2) {
        return f16_to_f32((uint16_t)(raw >> 16));
    }
    return u32_to_f32(raw);
}

/*
 * Bifrost FREXPE.f32: extract signed integer exponent per mode:
 *   - default (frexp/frcp): x = m * 2^e, |m| in [0.5, 1.0) -> e (or -e if neg_out)
 *   - sqrt:                 floor(e_ieee / 2) + 1          -> e (or -e if neg_out)
 *   - log:                  x = a1 * 2^e, |a1| in [0.75, 1.5) -> e
 * Zero, Inf, and NaN return 0.
 */
static inline uint32_t bi_frexpe_f32(float v, bool is_log, bool is_sqrt,
                                     bool neg_out)
{
    if (!isfinite(v) || v == 0.0f) {
        return 0;
    }
    int exp = 0;
    float m = frexpf(v, &exp);
    int32_t e;
    if (is_log) {
        e = (fabsf(m) < 0.75f) ? (exp - 1) : exp;
    } else if (is_sqrt) {
        int32_t e_ieee = exp - 1;
        int32_t half_floor = (e_ieee >= 0) ? (e_ieee / 2) : -((-e_ieee + 1) / 2);
        e = half_floor + 1;
    } else {
        e = exp;
    }
    return (uint32_t)(neg_out ? -e : e);
}

/*
 * Bifrost FREXPM.f32: extract normalized mantissa per mode:
 *   - default (frexp/frcp): |m| in [0.5, 1.0)
 *   - sqrt:                 |m| in [0.25, 1.0) (scaled by powers of 4)
 *   - log:                  |m| in [0.75, 1.5)
 */
static inline float bi_frexpm_f32(float v, bool is_log, bool is_sqrt)
{
    if (!isfinite(v) || v == 0.0f) {
        return v;
    }
    int exp = 0;
    float m = frexpf(v, &exp);
    if (is_log) {
        return (fabsf(m) < 0.75f) ? (m * 2.0f) : m;
    }
    if (is_sqrt) {
        int32_t e_ieee = exp - 1;
        return ((e_ieee & 1) == 0) ? (m * 0.5f) : m;
    }
    return m;
}

/* Unpack v2f16 with swizzle (0=h00, 1=h10, 2=h01, 3=h11) */
static inline void bi_unpack_v2f16(uint32_t raw, unsigned swz,
                                   bool do_abs, bool do_neg,
                                   float *lo, float *hi)
{
    uint16_t h0 = (uint16_t)(raw & 0xffffU);
    uint16_t h1 = (uint16_t)(raw >> 16);
    uint16_t a, b;

    switch (swz & 3U) {
    case 0: a = h0; b = h0; break; /* h00 */
    case 1: a = h1; b = h0; break; /* h10 */
    case 2: a = h0; b = h1; break; /* h01 */
    default: a = h1; b = h1; break; /* h11 */
    }
    *lo = bi_mod_f32(f16_to_f32(a), do_abs, do_neg);
    *hi = bi_mod_f32(f16_to_f32(b), do_abs, do_neg);
}

static inline uint32_t bi_pack_v2f16(float lo, float hi)
{
    return (uint32_t)f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16);
}

static inline void bi_unpack_v2u16(uint32_t raw, unsigned swz,
                                   uint16_t *lo, uint16_t *hi)
{
    uint16_t h0 = (uint16_t)(raw & 0xffffU);
    uint16_t h1 = (uint16_t)(raw >> 16);

    switch (swz & 3U) {
    case 0: *lo = h0; *hi = h0; break;
    case 1: *lo = h1; *hi = h0; break;
    case 2: *lo = h0; *hi = h1; break;
    default: *lo = h1; *hi = h1; break;
    }
}

/* Widen table for 3-bit FMA widen0/widen1 derived field */
static const uint8_t bi_widen3_lut[8][2] = {
    { 0, 0 }, /* 0: none, none */
    { 0, 1 }, /* 1: none, h0 */
    { 0, 2 }, /* 2: none, h1 */
    { 1, 1 }, /* 3: h0, h0 */
    { 1, 2 }, /* 4: h0, h1 */
    { 2, 2 }, /* 5: h1, h1 */
    { 1, 0 }, /* 6: h0, none */
    { 2, 0 }, /* 7: h1, none */
};

/* Widen table for 2-bit ADD FADD/FCMP widen0/widen1 derived field */
static const uint8_t bi_widen2_lut[4][2] = {
    { 0, 0 }, /* 0: none, none */
    { 0, 1 }, /* 1: none, h0 */
    { 0, 2 }, /* 2: none, h1 */
    { 1, 1 }, /* 3: h0, h0 */
};

static inline bool bi_fcmp_eval(float a, float b, unsigned cmpf)
{
    switch (cmpf & 7U) {
    case 0: return a == b;                                    /* eq */
    case 1: return a > b;                                     /* gt */
    case 2: return a >= b;                                    /* ge */
    case 3: return a != b;                                    /* ne */
    case 4: return a < b;                                     /* lt */
    case 5: return a <= b;                                    /* le */
    case 6: return (a < b) || (a > b);                        /* gtlt */
    case 7: return !isnan(a) && !isnan(b);                    /* total/ord */
    default: return false;
    }
}

static inline uint32_t bi_cmp_result32(bool cond, unsigned rtype)
{
    if (!cond) {
        return 0;
    }
    switch (rtype) {
    case 0: return 1U;          /* i1 */
    case 1: return 0x3f800000U; /* f1 (1.0f) */
    case 2: return 0xffffffffU; /* m1 */
    default: return 1U;
    }
}

static inline uint16_t bi_cmp_result16(bool cond, unsigned rtype)
{
    if (!cond) {
        return 0;
    }
    switch (rtype) {
    case 0: return 1U;      /* i1 */
    case 1: return 0x3c00U; /* f1 (1.0h) */
    case 2: return 0xffffU; /* m1 */
    default: return 1U;
    }
}

static inline float bi_fmax_sem(float a, float b, unsigned sem)
{
    switch (sem & 3U) {
    case 0: /* nan_suppress */
        if (isnan(a)) {
            return b;
        }
        if (isnan(b)) {
            return a;
        }
        return (a > b) ? a : b;
    case 1: /* nan_propagate */
        if (isnan(a)) {
            return a;
        }
        if (isnan(b)) {
            return b;
        }
        return (a > b) ? a : b;
    case 2: /* c */
        return (a > b) ? a : b;
    default: /* inverse_c */
        return (b > a) ? b : a;
    }
}

static inline float bi_fmin_sem(float a, float b, unsigned sem)
{
    switch (sem & 3U) {
    case 0: /* nan_suppress */
        if (isnan(a)) {
            return b;
        }
        if (isnan(b)) {
            return a;
        }
        return (a < b) ? a : b;
    case 1: /* nan_propagate */
        if (isnan(a)) {
            return a;
        }
        if (isnan(b)) {
            return b;
        }
        return (a < b) ? a : b;
    case 2: /* c */
        return (a < b) ? a : b;
    default: /* inverse_c */
        return (b < a) ? b : a;
    }
}

static inline int32_t bi_f32_to_s32(float f, unsigned rmode)
{
    if (isnan(f)) {
        return 0;
    }
    float r = bi_apply_round(f, rmode);
    if (r >= 2147483648.0f) {
        return INT32_MAX;
    }
    if (r <= -2147483648.0f) {
        return INT32_MIN;
    }
    return (int32_t)r;
}

static inline uint32_t bi_f32_to_u32(float f, unsigned rmode)
{
    if (isnan(f) || f <= 0.0f) {
        return 0;
    }
    float r = bi_apply_round(f, rmode);
    if (r >= 4294967296.0f) {
        return UINT32_MAX;
    }
    if (r <= 0.0f) {
        return 0;
    }
    return (uint32_t)r;
}

static inline int16_t bi_f32_to_s16(float f, unsigned rmode)
{
    if (isnan(f)) {
        return 0;
    }
    float r = bi_apply_round(f, rmode);
    if (r >= 32767.0f) {
        return INT16_MAX;
    }
    if (r <= -32768.0f) {
        return INT16_MIN;
    }
    return (int16_t)r;
}

static inline uint16_t bi_f32_to_u16(float f, unsigned rmode)
{
    if (isnan(f) || f <= 0.0f) {
        return 0;
    }
    float r = bi_apply_round(f, rmode);
    if (r >= 65535.0f) {
        return UINT16_MAX;
    }
    if (r <= 0.0f) {
        return 0;
    }
    return (uint16_t)r;
}

/* =========================================================================
 * Clause & Register-Control Unpacking (Exact match to Mesa disassemble.c)
 * ========================================================================= */

static inline uint64_t bi_bits(uint32_t word, unsigned lo, unsigned high)
{
    if (high == 32) {
        return (uint64_t)(word >> lo);
    }
    return (uint64_t)((word & ((1U << high) - 1U)) >> lo);
}

static const uint8_t bi_M1_table[7][2] = {
    { BI_CONSTMOD_NONE,  BI_CONSTMOD_NONE  },
    { BI_CONSTMOD_PC_LO, BI_CONSTMOD_NONE  },
    { BI_CONSTMOD_PC_LO, BI_CONSTMOD_PC_LO },
    { BI_CONSTMOD_NONE,  BI_CONSTMOD_NONE  },
    { BI_CONSTMOD_PC_HI, BI_CONSTMOD_NONE  },
    { BI_CONSTMOD_PC_HI, BI_CONSTMOD_PC_HI },
    { BI_CONSTMOD_PC_LO, BI_CONSTMOD_NONE  },
};

static const uint8_t bi_M2_table[4][2] = {
    { BI_CONSTMOD_PC_LO_HI, BI_CONSTMOD_NONE     },
    { BI_CONSTMOD_PC_LO_HI, BI_CONSTMOD_PC_HI    },
    { BI_CONSTMOD_PC_LO_HI, BI_CONSTMOD_PC_LO_HI },
    { BI_CONSTMOD_PC_LO_HI, BI_CONSTMOD_PC_HI    },
};

static void bi_decode_M(uint8_t *mod, unsigned M1, unsigned M2, bool single)
{
    if (M1 >= 8) {
        mod[0] = BI_CONSTMOD_NONE;
        if (!single) {
            mod[1] = BI_CONSTMOD_NONE;
        }
    } else if (M1 == 7) {
        unsigned idx = M2 & 3U;
        mod[0] = bi_M2_table[idx][0];
        if (!single) {
            mod[1] = bi_M2_table[idx][1];
        }
    } else {
        mod[0] = bi_M1_table[M1][0];
        if (!single) {
            mod[1] = bi_M1_table[M1][1];
        }
    }
}

typedef struct {
    uint8_t fau_idx;
    uint8_t reg3;
    uint8_t reg2;
    uint8_t reg0;
    uint8_t reg1;
    uint8_t ctrl;
} BiRawRegs;

static inline BiRawRegs bi_unpack_regs(uint64_t reg_bits)
{
    BiRawRegs r;
    r.fau_idx = (uint8_t)(reg_bits & 0xffU);
    r.reg3    = (uint8_t)((reg_bits >> 8) & 0x3fU);
    r.reg2    = (uint8_t)((reg_bits >> 14) & 0x3fU);
    r.reg0    = (uint8_t)((reg_bits >> 20) & 0x1fU);
    r.reg1    = (uint8_t)((reg_bits >> 25) & 0x3fU);
    r.ctrl    = (uint8_t)((reg_bits >> 31) & 0x0fU);
    return r;
}

static inline uint8_t bi_get_reg0(BiRawRegs regs)
{
    if (regs.ctrl == 0) {
        return (uint8_t)(regs.reg0 | ((regs.reg1 & 1U) << 5));
    }
    return (regs.reg0 <= regs.reg1) ? regs.reg0 : (uint8_t)(63U - regs.reg0);
}

static inline uint8_t bi_get_reg1(BiRawRegs regs)
{
    return (regs.reg0 <= regs.reg1) ? regs.reg1 : (uint8_t)(63U - regs.reg1);
}

static inline BiRegCtrl23 bi_decode_reg_ctrl(BiRawRegs regs, bool first)
{
    unsigned ctrl = (regs.ctrl == 0) ? (regs.reg1 >> 2) : regs.ctrl;
    if (first) {
        ctrl = (ctrl & 0x7U) | ((ctrl & 0x8U) << 1);
    } else if (regs.reg2 == regs.reg3) {
        ctrl += 16;
    }
    return bi_reg_ctrl_lut[ctrl & 0x1fU];
}

typedef struct {
    uint32_t fma_bits;
    uint32_t add_bits;
    uint64_t reg_bits;
} BiRawTuple;

static uint8_t bi_classify_fma(uint32_t op)
{
    if (op == 0x701963U) { return BI_FMA_NOP; }
    if ((op & 0x600000U) == 0x000000U) { return BI_FMA_FMA_F32; }
    if ((op & 0x600000U) == 0x400000U) { return BI_FMA_FMA_V2F16; }
    if ((op & 0x7ffff8U) == 0x701968U) { return BI_FMA_MOV; }
    if ((op & 0x7ffff0U) == 0x700d10U) { return BI_FMA_F16_TO_F32; }
    if ((op & 0x7fff00U) == 0x70f000U) { return BI_FMA_MKVEC_V2I16; }
    if ((op & 0x7ffe00U) == 0x27fc00U || (op & 0x7ffe00U) == 0x27fe00U) {
        return BI_FMA_GENERIC; /* *IADDC / *ISUBB overlap *FCMP.f32 mask */
    }
    if ((op & 0x7fe000U) == 0x6e8000U) { return BI_FMA_V2F32_TO_V2F16; }
    if ((op & 0x7fc000U) == 0x2e0000U) { return BI_FMA_CSEL_F32; }
    if ((op & 0x7fc000U) == 0x6e0000U) { return BI_FMA_CSEL_V2F16; }
    if ((op & 0x7f0000U) == 0x710000U) { return BI_FMA_MKVEC_V4I8; }
    if ((op & 0x7e0000U) == 0x2c0000U) { return BI_FMA_FADD_F32; }
    if ((op & 0x7e0000U) == 0x6c0000U) { return BI_FMA_FADD_V2F16; }
    if ((op & 0x7c0000U) == 0x240000U) { return BI_FMA_FCMP_F32; }
    if ((op & 0x7c0000U) == 0x640000U) { return BI_FMA_FCMP_V2F16; }
    return BI_FMA_GENERIC;
}

static uint8_t bi_classify_add(uint32_t op)
{
    if (op == 0x03d964U || op == 0x0d7874U) { return BI_ADD_NOP; }
    if ((op & 0x0ffff8U) == 0x03d968U) { return BI_ADD_MOV; }
    if ((op & 0x0ffff0U) == 0x03cd10U) { return BI_ADD_F16_TO_F32; }
    if ((op & 0x0fffc8U) == 0x03d948U) { return BI_ADD_SWZ_V2I16; }
    if ((op & 0x0fff00U) == 0x0c8f00U) { return BI_ADD_ATEST; }
    if ((op & 0x0fff00U) == 0x075300U) { return BI_ADD_MKVEC_V2I16; }
    if ((op & 0x0ffe00U) == 0x0ca800U) { return BI_ADD_BLEND; }
    if ((op & 0x0ffd00U) == 0x0ca000U || (op & 0x0ffd00U) == 0x0ca100U) {
        return BI_ADD_VAR_TEX;
    }
    if ((op & 0x0ffcc0U) == 0x0cf8c0U) { return BI_ADD_GENERIC; }
    if ((op & 0x0ffc00U) == 0x0cf800U) { return BI_ADD_LD_VAR_FLAT_IMM_1; }
    if ((op & 0x0ffc00U) == 0x0d7000U) { return BI_ADD_TEXC; }
    if ((op & 0x0fe000U) == 0x076000U) { return BI_ADD_V2F32_TO_V2F16; }
    if ((op & 0x0fc3e0U) == 0x0cc0a0U || (op & 0x0fc0c0U) == 0x0cc0c0U) {
        return BI_ADD_GENERIC;
    }
    if ((op & 0x0fc000U) == 0x0cc000U) { return BI_ADD_LD_VAR_IMM_1; }
    if ((op & 0x0fc000U) == 0x070000U) { return BI_ADD_MUX_V2I16; }
    if ((op & 0x0fc000U) == 0x058000U || (op & 0x0fc000U) == 0x0d8000U) {
        return BI_ADD_TEXS_2D;
    }
    if ((op & 0x0ff000U) == 0x06f000U) { return BI_ADD_GENERIC; /* JUMP/BRANCHZ */ }
    if ((op & 0x0f8000U) == 0x068000U) { return BI_ADD_BRANCH; }
    if ((op & 0x0f8000U) == 0x080000U || (op & 0x0f8000U) == 0x090000U) {
        return BI_ADD_FMAXMIN_V2F16;
    }
    if ((op & 0x0f0600U) == 0x000000U || (op & 0x0f0600U) == 0x010000U) {
        return BI_ADD_FMAXMIN_F32;
    }
    if ((op & 0x0f0000U) == 0x020000U) { return BI_ADD_FADD_F32; }
    if ((op & 0x0f0000U) == 0x0a0000U) { return BI_ADD_FADD_V2F16; }
    /* Note: 0x03xxxx has many narrow ops (MOV/F16_TO_F32/etc); only classify FCMP.f32 if none overlap */
    if ((op & 0x0f0000U) == 0x030000U && (op & 0x0fc000U) != 0x03c000U) {
        return BI_ADD_FCMP_F32;
    }
    if ((op & 0x0f0000U) == 0x0b0000U && (op & 0x0fc000U) != 0x0bc000U) {
        return BI_ADD_FCMP_V2F16;
    }
    if ((op & 0x07f8c0U) == 0x0538c0U) { return BI_ADD_GENERIC; }
    if ((op & 0x07f800U) == 0x053800U) { return BI_ADD_LD_VAR_FLAT_IMM_0; }
    if ((op & 0x07c3e0U) == 0x0500a0U || (op & 0x07c0c0U) == 0x0500c0U) {
        return BI_ADD_GENERIC;
    }
    if ((op & 0x07c000U) == 0x050000U && (op & 0x080000U) == 0U) {
        return BI_ADD_LD_VAR_IMM_0;
    }
    return BI_ADD_GENERIC;
}

/* Decode a single Bifrost clause at va. Returns number of 128-bit chunks read (0 on error). */
static unsigned bi_decode_clause(MtkMaliState *mali, unsigned as_nr,
                                 uint64_t va, uint32_t byte_off,
                                 BiDecodedClause *out,
                                 int32_t *max_push_u,
                                 int32_t *max_var_idx,
                                 uint8_t *max_reg,
                                 bool *has_dyn_var,
                                 int64_t *max_branch_byte_off)
{
    BiRawTuple instrs[BIFROST_MAX_TUPLES];
    memset(instrs, 0, sizeof(instrs));
    memset(out, 0, sizeof(*out));
    out->byte_off = byte_off;

    unsigned num_instrs = 0;
    unsigned num_consts = 0;
    uint64_t header_bits = 0;

    static const struct {
        uint8_t const_idx;
        uint8_t nr_tuples;
    } pos_table[16] = {
        { 0, 1 }, { 0, 2 }, { 0, 4 }, { 1, 3 },
        { 1, 5 }, { 2, 4 }, { 0, 7 }, { 1, 6 },
        { 3, 5 }, { 1, 8 }, { 2, 7 }, { 3, 6 },
        { 3, 8 }, { 4, 7 }, { 5, 6 }, { 0xff, 0xff },
    };

    unsigned chunk;
    for (chunk = 0; chunk < 16; chunk++) {
        uint32_t words[4] = { 0 };
        if (!mt6768_mali_va_read(mali, as_nr, va + (uint64_t)chunk * 16ULL,
                                 words, sizeof(words))) {
            return 0;
        }
        if (chunk == 0 && words[0] == 0) {
            return 0;
        }

        unsigned tag = (unsigned)bi_bits(words[0], 0, 8);

        /* First chunk of a clause must be Format 0 (tag[7]==0, tag[5:3]==1 or 5) */
        if (chunk == 0) {
            if ((tag & 0x80U) != 0) {
                return 0;
            }
            unsigned t2 = (tag >> 3) & 0x7U;
            if (t2 != 1 && t2 != 5) {
                return 0;
            }
        }

        BiRawTuple main_instr;
        main_instr.add_bits = (uint32_t)bi_bits(words[2], 2, 19);
        main_instr.fma_bits = (uint32_t)(bi_bits(words[1], 11, 32) |
                                         (bi_bits(words[2], 0, 2) << 21));
        main_instr.reg_bits = (bi_bits(words[1], 0, 11) << 24) |
                              bi_bits(words[0], 8, 32);

        uint64_t const0 = (bi_bits(words[0], 8, 32) << 4) |
                          ((uint64_t)words[1] << 28) |
                          (bi_bits(words[2], 0, 4) << 60);
        uint64_t const1 = (bi_bits(words[2], 4, 32) << 4) |
                          ((uint64_t)words[3] << 32);

        bool stop = (tag & 0x40U) != 0;

        if (tag & 0x80U) {
            /* Format 5 or 10 */
            unsigned idx = stop ? 5 : 2;
            main_instr.add_bits |= ((tag >> 3) & 0x7U) << 17;
            instrs[idx + 1] = main_instr;
            instrs[idx].add_bits = (uint32_t)(bi_bits(words[3], 0, 17) |
                                              ((uint64_t)(tag & 0x7U) << 17));
            instrs[idx].fma_bits |= (uint32_t)(bi_bits(words[2], 19, 32) << 10);
            out->const_raw[0] = bi_bits(words[3], 17, 32) << 4;
        } else {
            bool done = false;
            switch ((tag >> 3) & 0x7U) {
            case 0x0:
                switch (tag & 0x7U) {
                case 0x3:
                    /* Format 1 */
                    main_instr.add_bits |= (uint32_t)(bi_bits(words[3], 29, 32) << 17);
                    instrs[1] = main_instr;
                    num_instrs = 2;
                    done = stop;
                    break;
                case 0x4:
                    /* Format 3 */
                    instrs[2].add_bits = (uint32_t)(bi_bits(words[3], 0, 17) |
                                                    (bi_bits(words[3], 29, 32) << 17));
                    instrs[2].fma_bits |= (uint32_t)(bi_bits(words[2], 19, 32) << 10);
                    out->const_raw[0] = const0;
                    bi_decode_M(&out->const_mod[0],
                                (unsigned)bi_bits(words[2], 4, 8),
                                (unsigned)bi_bits(words[2], 8, 12), true);
                    num_instrs = 3;
                    num_consts = 1;
                    done = stop;
                    break;
                case 0x1:
                case 0x5:
                    /* Format 4 */
                    instrs[2].add_bits = (uint32_t)(bi_bits(words[3], 0, 17) |
                                                    (bi_bits(words[3], 29, 32) << 17));
                    instrs[2].fma_bits |= (uint32_t)(bi_bits(words[2], 19, 32) << 10);
                    main_instr.add_bits |= (uint32_t)(bi_bits(words[3], 26, 29) << 17);
                    instrs[3] = main_instr;
                    if ((tag & 0x7U) == 0x5) {
                        num_instrs = 4;
                        done = stop;
                    }
                    break;
                case 0x6:
                    /* Format 8 */
                    instrs[5].add_bits = (uint32_t)(bi_bits(words[3], 0, 17) |
                                                    (bi_bits(words[3], 29, 32) << 17));
                    instrs[5].fma_bits |= (uint32_t)(bi_bits(words[2], 19, 32) << 10);
                    out->const_raw[0] = const0;
                    bi_decode_M(&out->const_mod[0],
                                (unsigned)bi_bits(words[2], 4, 8),
                                (unsigned)bi_bits(words[2], 8, 12), true);
                    num_instrs = 6;
                    num_consts = 1;
                    done = stop;
                    break;
                case 0x7:
                    /* Format 9 */
                    instrs[5].add_bits = (uint32_t)(bi_bits(words[3], 0, 17) |
                                                    (bi_bits(words[3], 29, 32) << 17));
                    instrs[5].fma_bits |= (uint32_t)(bi_bits(words[2], 19, 32) << 10);
                    main_instr.add_bits |= (uint32_t)(bi_bits(words[3], 26, 29) << 17);
                    instrs[6] = main_instr;
                    num_instrs = 7;
                    done = stop;
                    break;
                default:
                    return 0;
                }
                break;

            case 0x2:
            case 0x3: {
                /* Format 6 or 11 */
                unsigned idx = (((tag >> 3) & 0x7U) == 2) ? 4 : 7;
                main_instr.add_bits |= (tag & 0x7U) << 17;
                instrs[idx] = main_instr;
                out->const_raw[0] |= (bi_bits(words[2], 19, 32) |
                                      ((uint64_t)words[3] << 13)) << 19;
                num_consts = 1;
                num_instrs = idx + 1;
                done = stop;
                break;
            }

            case 0x4: {
                /* Format 2 or 7 */
                unsigned idx = stop ? 4 : 1;
                main_instr.add_bits |= (tag & 0x7U) << 17;
                instrs[idx] = main_instr;
                instrs[idx + 1].fma_bits |= (uint32_t)bi_bits(words[3], 22, 32);
                instrs[idx + 1].reg_bits = bi_bits(words[2], 19, 32) |
                                           (bi_bits(words[3], 0, 22) << 13);
                break;
            }

            case 0x1:
                /* Format 0 - followed by constants / end */
                num_instrs = 1;
                done = stop;
                /* fall through */
            case 0x5:
                /* Format 0 - followed by instructions */
                header_bits = bi_bits(words[2], 19, 32) |
                              ((uint64_t)words[3] << 13);
                main_instr.add_bits |= (tag & 0x7U) << 17;
                instrs[0] = main_instr;
                break;

            case 0x6:
            case 0x7: {
                /* Format 12 - embedded constants */
                unsigned pos = tag & 0xfU;
                if (pos >= 15 || pos_table[pos].nr_tuples != num_instrs) {
                    return 0;
                }
                unsigned cidx = pos_table[pos].const_idx;
                if (cidx + 1 >= BIFROST_MAX_CONSTS) {
                    return 0;
                }
                if (num_consts < cidx + 2) {
                    num_consts = cidx + 2;
                }
                out->const_raw[cidx]     = const0;
                out->const_raw[cidx + 1] = const1;

                unsigned A1 = (unsigned)bi_bits(words[2], 0, 4);
                unsigned B1 = (unsigned)bi_bits(words[3], 28, 32);
                unsigned A2 = (unsigned)bi_bits(words[1], 0, 4);
                unsigned B2 = (unsigned)bi_bits(words[2], 28, 32);
                unsigned M1 = (16U + A1 - B1) & 0xfU;
                unsigned M2 = (16U + A2 - B2) & 0xfU;
                bi_decode_M(&out->const_mod[cidx], M1, M2, false);
                done = stop;
                break;
            }

            default:
                return 0;
            }

            if (done) {
                break;
            }
        }
    }

    if (num_instrs == 0 || num_instrs > BIFROST_MAX_TUPLES || chunk >= 16) {
        return 0;
    }

    /* Unpack 45-bit clause header */
    out->num_tuples   = (uint8_t)num_instrs;
    out->suppress_inf = ((header_bits >> 7) & 1U) != 0;
    out->suppress_nan = ((header_bits >> 8) & 1U) != 0;
    out->flow_control = (uint8_t)((header_bits >> 11) & 0x7U);
    out->td           = ((header_bits >> 15) & 1U) != 0;
    out->staging_reg  = (uint8_t)((header_bits >> 18) & 0x3fU);
    out->msg_type     = (uint8_t)((header_bits >> 35) & 0x1fU);

    bool write_elision = (out->flow_control == BI_FLOW_WE_UNCOND ||
                          out->flow_control == BI_FLOW_WE);

    /* Track forward PC-relative branch targets so early-END clauses don't truncate decode */
    for (unsigned c = 0; c < num_consts && c < BIFROST_MAX_CONSTS; c++) {
        uint8_t mod = out->const_mod[c];
        if (mod == BI_CONSTMOD_NONE) {
            continue;
        }
        uint64_t imm = out->const_raw[c];
        if (mod == BI_CONSTMOD_PC_LO) {
            int64_t offs = ((int64_t)(imm << 4)) >> 4;
            int64_t target = (int64_t)byte_off + offs;
            if (target > *max_branch_byte_off && target < 65536) {
                *max_branch_byte_off = target;
            }
        } else if (mod == BI_CONSTMOD_PC_HI) {
            int32_t offs = ((int32_t)((uint32_t)(imm >> 32) << 4)) >> 4;
            int64_t target = (int64_t)byte_off + offs;
            if (target > *max_branch_byte_off && target < 65536) {
                *max_branch_byte_off = target;
            }
        } else if (mod == BI_CONSTMOD_PC_LO_HI) {
            int32_t offs0 = ((int32_t)((uint32_t)imm << 4)) >> 4;
            int32_t offs1 = ((int32_t)((uint32_t)(imm >> 32) << 4)) >> 4;
            int64_t t0 = (int64_t)byte_off + offs0;
            int64_t t1 = (int64_t)byte_off + offs1;
            if (t0 > *max_branch_byte_off && t0 < 65536) {
                *max_branch_byte_off = t0;
            }
            if (t1 > *max_branch_byte_off && t1 < 65536) {
                *max_branch_byte_off = t1;
            }
        }
    }

    /* Pre-decode register slots and writeback destinations for every tuple */
    for (unsigned t = 0; t < num_instrs; t++) {
        BiRawRegs cur  = bi_unpack_regs(instrs[t].reg_bits);
        bool      last = (t + 1 == num_instrs);
        BiRawRegs nxt  = bi_unpack_regs(instrs[last ? 0 : (t + 1)].reg_bits);
        BiRegCtrl23 wb = bi_decode_reg_ctrl(nxt, last);

        BiDecodedTuple *dt = &out->tuples[t];
        dt->fma_bits = instrs[t].fma_bits;
        dt->add_bits = instrs[t].add_bits;
        dt->r0       = bi_get_reg0(cur);
        dt->r1       = bi_get_reg1(cur);
        dt->r2       = cur.reg2;
        dt->fau_idx  = cur.fau_idx;
        dt->fma_kind = bi_classify_fma(dt->fma_bits);
        dt->add_kind = bi_classify_add(dt->add_bits);

        /* Pre-decode FAU constant/source kind once at decode time */
        if (cur.fau_idx & 0x80U) {
            dt->fau_fast_kind = BI_FAU_PUSH;
            int32_t uidx = (int32_t)(cur.fau_idx & 0x7fU);
            if (uidx > *max_push_u) {
                *max_push_u = uidx;
            }
        } else if (cur.fau_idx >= 0x20U) {
            static const uint8_t fmap[8] = { 0, 0, 4, 5, 0, 1, 2, 3 };
            unsigned cidx = fmap[(cur.fau_idx >> 4) & 7U];
            if (out->const_mod[cidx] == BI_CONSTMOD_NONE) {
                uint64_t imm = out->const_raw[cidx] | (uint64_t)(cur.fau_idx & 0xfU);
                dt->fau_const_lo = (uint32_t)imm;
                dt->fau_const_hi = (uint32_t)(imm >> 32);
                dt->fau_fast_kind = BI_FAU_CONST;
            } else {
                dt->fau_fast_kind = BI_FAU_SLOW;
            }
        } else if (cur.fau_idx <= 3U || cur.fau_idx == 6U) {
            dt->fau_fast_kind = BI_FAU_ZERO;
        } else if (cur.fau_idx >= 8U && cur.fau_idx <= 15U) {
            dt->fau_fast_kind = BI_FAU_BLEND;
        } else {
            dt->fau_fast_kind = BI_FAU_SLOW;
        }

        /* Track highest general-purpose register touched (for fast partial zeroing) */
        if (dt->r0 < 55U && dt->r0 > *max_reg) { *max_reg = dt->r0; }
        if (dt->r1 < 55U && dt->r1 > *max_reg) { *max_reg = dt->r1; }
        if (dt->r2 < 55U && dt->r2 > *max_reg) { *max_reg = dt->r2; }
        if (out->staging_reg < 55U) {
            uint8_t sr_hi = (out->staging_reg + 3U < 55U) ? (out->staging_reg + 3U) : 54U;
            if (sr_hi > *max_reg) { *max_reg = sr_hi; }
        }

        /* Track varying indices used by LD_VAR / VAR_TEX (needed when rsd[3] == 0) */
        uint32_t aop = dt->add_bits & 0xfffffU;
        if ((aop & 0x0ffd00U) == 0x0ca000U || (aop & 0x0ffd00U) == 0x0ca100U) {
            int32_t vi = (int32_t)(aop & 7U);
            if (vi > *max_var_idx) { *max_var_idx = vi; }
        } else if ((aop & 0x0ffcc0U) == 0x0cf8c0U || (aop & 0x07f8c0U) == 0x0538c0U) {
            *has_dyn_var = true;
        } else if ((aop & 0x0ffc00U) == 0x0cf800U || (aop & 0x07f800U) == 0x053800U) {
            int32_t vi = (int32_t)((aop >> 3) & 0x1fU);
            if (vi > *max_var_idx) { *max_var_idx = vi; }
        } else if ((aop & 0x0fc3e0U) == 0x0cc0a0U || (aop & 0x07c3e0U) == 0x0500a0U) {
            /* LD_VAR_SPECIAL: does not index varying buffer table */
        } else if ((aop & 0x0fc0c0U) == 0x0cc0c0U || (aop & 0x07c0c0U) == 0x0500c0U) {
            *has_dyn_var = true;
        } else if ((aop & 0x0fc000U) == 0x0cc000U || (aop & 0x07c000U) == 0x050000U) {
            int32_t vi = (int32_t)((aop >> 3) & 0x1fU);
            if (vi > *max_var_idx) { *max_var_idx = vi; }
        }

        bool elide_slot3 = last && write_elision;

        /* FMA destination */
        if (wb.slot2 >= BI_OP_WRITE) {
            dt->wb_fma_op  = wb.slot2;
            dt->wb_fma_reg = nxt.reg2;
            if (nxt.reg2 < 55U && nxt.reg2 > *max_reg) { *max_reg = nxt.reg2; }
        } else if (!elide_slot3 && wb.slot3 >= BI_OP_WRITE && wb.slot3_fma) {
            dt->wb_fma_op  = wb.slot3;
            dt->wb_fma_reg = nxt.reg3;
            if (nxt.reg3 < 55U && nxt.reg3 > *max_reg) { *max_reg = nxt.reg3; }
        } else {
            dt->wb_fma_op  = BI_OP_IDLE;
            dt->wb_fma_reg = 0;
        }

        /* ADD destination */
        if (!elide_slot3 && wb.slot3 >= BI_OP_WRITE && !wb.slot3_fma) {
            dt->wb_add_op  = wb.slot3;
            dt->wb_add_reg = nxt.reg3;
            if (nxt.reg3 < 55U && nxt.reg3 > *max_reg) { *max_reg = nxt.reg3; }
        } else {
            dt->wb_add_op  = BI_OP_IDLE;
            dt->wb_add_reg = 0;
        }
    }

    return chunk + 1;
}

static inline void bi_tls_cache_insert(unsigned as_nr, uint64_t aligned_va,
                                       uint64_t gen,
                                       const BiShaderCacheEntry *entry)
{
    for (unsigned i = 0; i < BIFROST_TLS_CACHE_SIZE; i++) {
        if (tls_shader_cache[i].entry == NULL ||
            tls_shader_cache[i].cache_gen != gen ||
            (tls_shader_cache[i].as_nr == as_nr &&
             tls_shader_cache[i].shader_va == aligned_va)) {
            tls_shader_cache[i].as_nr     = as_nr;
            tls_shader_cache[i].shader_va = aligned_va;
            tls_shader_cache[i].cache_gen = gen;
            tls_shader_cache[i].entry     = entry;
            return;
        }
    }
    unsigned idx = tls_shader_next++ & (BIFROST_TLS_CACHE_SIZE - 1U);
    tls_shader_cache[idx].as_nr     = as_nr;
    tls_shader_cache[idx].shader_va = aligned_va;
    tls_shader_cache[idx].cache_gen = gen;
    tls_shader_cache[idx].entry     = entry;
}

void mali_bifrost_invalidate_shaders(void)
{
    __atomic_add_fetch(&g_shader_cache_gen, 1ULL, __ATOMIC_RELEASE);
}

static const BiShaderCacheEntry *bi_get_shader(MtkMaliState *mali,
                                               unsigned as_nr,
                                               uint64_t shader_va)
{
    uint64_t aligned_va = shader_va & ~0xfULL;
    if (!aligned_va) {
        return NULL;
    }

    /*
     * Fast path: 4-entry _Thread_local pointer cache.
     * Never touches g_shader_cache_lock or writes any shared cache line
     * during pixel rasterization.
     */
    uint64_t gen = __atomic_load_n(&g_shader_cache_gen, __ATOMIC_ACQUIRE);
    for (unsigned i = 0; i < BIFROST_TLS_CACHE_SIZE; i++) {
        const BiTlsShaderSlot *s = &tls_shader_cache[i];
        if (s->entry && s->cache_gen == gen &&
            s->as_nr == as_nr && s->shader_va == aligned_va) {
            return s->entry;
        }
    }

    /* Read first 16 bytes to detect AS switches or shader buffer reuse */
    uint64_t cur_sig[2] = { 0, 0 };
    if (!mt6768_mali_va_read(mali, as_nr, aligned_va, cur_sig, sizeof(cur_sig))) {
        return NULL;
    }

    pthread_mutex_lock(&g_shader_cache_lock);

    int free_slot = -1;
    int lru_slot  = 0;
    uint64_t oldest_tick = UINT64_MAX;

    for (int i = 0; i < BIFROST_SHADER_CACHE_SIZE; i++) {
        BiShaderCacheEntry *e = g_shader_cache[i];
        if (e) {
            if (e->as_nr == as_nr && e->shader_va == aligned_va) {
                if (e->sig[0] == cur_sig[0] && e->sig[1] == cur_sig[1]) {
                    e->lru_tick = ++g_shader_lru_clock;
                    gen = __atomic_load_n(&g_shader_cache_gen, __ATOMIC_ACQUIRE);
                    pthread_mutex_unlock(&g_shader_cache_lock);
                    bi_tls_cache_insert(as_nr, aligned_va, gen, e);
                    return e;
                }
                /* Stale entry at same VA (AS switch / realloc): overwrite this slot */
                free_slot = i;
                break;
            }
            if (e->lru_tick < oldest_tick) {
                oldest_tick = e->lru_tick;
                lru_slot = i;
            }
        } else if (free_slot < 0) {
            free_slot = i;
        }
    }

    /* Cache miss: decode shader clauses from guest memory once */
    BiDecodedClause *tmp_clauses = g_new0(BiDecodedClause, BIFROST_MAX_CLAUSES);
    uint32_t num_clauses = 0;
    int32_t  max_push_u  = -1;
    int32_t  max_var_idx = -1;
    uint8_t  max_reg     = 7U; /* cover preload r0..r7 */
    bool     has_dyn_var = false;
    uint32_t byte_off    = 0;
    int64_t  max_branch_off = -1;

    while (num_clauses < BIFROST_MAX_CLAUSES) {
        BiDecodedClause *cl = &tmp_clauses[num_clauses];
        unsigned chunks = bi_decode_clause(mali, as_nr,
                                           aligned_va + byte_off, byte_off,
                                           cl, &max_push_u, &max_var_idx,
                                           &max_reg, &has_dyn_var, &max_branch_off);
        if (chunks == 0) {
            break;
        }
        num_clauses++;
        byte_off += chunks * 16U;

        if (cl->flow_control == BI_FLOW_END &&
            (int64_t)byte_off > max_branch_off) {
            break;
        }
    }

    if (num_clauses == 0) {
        g_free(tmp_clauses);
        pthread_mutex_unlock(&g_shader_cache_lock);
        return NULL;
    }

    /* Publish an immutable, exact-sized entry so readers never race with decode */
    BiShaderCacheEntry *e = g_malloc0(sizeof(BiShaderCacheEntry) +
                                      (size_t)num_clauses * sizeof(BiDecodedClause));
    e->as_nr       = as_nr;
    e->shader_va   = aligned_va;
    e->sig[0]      = cur_sig[0];
    e->sig[1]      = cur_sig[1];
    e->lru_tick    = ++g_shader_lru_clock;
    e->num_clauses = num_clauses;
    e->max_push_u  = max_push_u;
    e->max_var_idx = max_var_idx;
    e->max_reg     = max_reg;
    e->has_dyn_var = has_dyn_var;
    memcpy(e->clauses, tmp_clauses,
           (size_t)num_clauses * sizeof(BiDecodedClause));
    g_free(tmp_clauses);

    int slot = (free_slot >= 0) ? free_slot : lru_slot;
    BiShaderCacheEntry *evicted = g_shader_cache[slot];
    g_shader_cache[slot] = e;

    if (evicted) {
        /* Delay freeing evicted entry via retirement ring and bump gen */
        g_free(g_shader_retired[g_shader_retired_idx]);
        g_shader_retired[g_shader_retired_idx] = evicted;
        g_shader_retired_idx = (g_shader_retired_idx + 1U) &
                               (BIFROST_RETIRED_RING_SIZE - 1U);
        __atomic_store_n(&g_shader_cache_gen, g_shader_cache_gen + 1ULL,
                         __ATOMIC_RELEASE);
    }
    gen = g_shader_cache_gen;
    pthread_mutex_unlock(&g_shader_cache_lock);

    bi_tls_cache_insert(as_nr, aligned_va, gen, e);
    return e;
}

/* =========================================================================
 * FAU & Source Port Decoding
 * ========================================================================= */

static inline uint32_t bi_read_fau(const MaliDrawCtx *ctx,
                                   const BiDecodedClause *cl,
                                   uint64_t shader_va,
                                   uint8_t fau_idx,
                                   const uint64_t push_u[128],
                                   bool high32)
{
    if (fau_idx & 0x80U) {
        uint64_t v = push_u[fau_idx & 0x7fU];
        return high32 ? (uint32_t)(v >> 32) : (uint32_t)v;
    }

    if (fau_idx >= 0x20U) {
        static const uint8_t map[8] = { 0, 0, 4, 5, 0, 1, 2, 3 };
        unsigned cidx = map[(fau_idx >> 4) & 7U];
        uint64_t imm  = cl->const_raw[cidx] | (uint64_t)(fau_idx & 0xfU);
        uint8_t  mod  = cl->const_mod[cidx];

        if (mod == BI_CONSTMOD_NONE) {
            return high32 ? (uint32_t)(imm >> 32) : (uint32_t)imm;
        }

        uint64_t clause_va = shader_va + cl->byte_off;
        if (mod == BI_CONSTMOD_PC_HI) {
            if (!high32) {
                return (uint32_t)imm;
            }
            int32_t offs = ((int32_t)((uint32_t)(imm >> 32) << 4)) >> 4;
            return (uint32_t)(clause_va + (int64_t)offs);
        } else if (mod == BI_CONSTMOD_PC_LO) {
            int64_t offs = ((int64_t)(imm << 4)) >> 4;
            uint64_t target = (uint64_t)((int64_t)clause_va + offs);
            return high32 ? (uint32_t)(target >> 32) : (uint32_t)target;
        } else {
            /* BI_CONSTMOD_PC_LO_HI */
            uint32_t w = high32 ? (uint32_t)(imm >> 32) : (uint32_t)imm;
            int32_t offs = ((int32_t)(w << 4)) >> 4;
            return (uint32_t)(clause_va + (int64_t)offs);
        }
    }

    switch (fau_idx) {
    case 0: /* #0 */
    case 1: /* lane_id */
    case 2: /* warp_id */
    case 3: /* core_id */
    case 6: /* sample */
        return 0;
    case 4: /* framebuffer_size */
        if (high32) {
            return 0;
        }
        return ((ctx->fb_width ? (ctx->fb_width - 1U) : 0U) & 0xffffU) |
               (((ctx->fb_height ? (ctx->fb_height - 1U) : 0U) & 0xffffU) << 16);
    case 5: /* atest_datum */
        return high32 ? 0 : ctx->atest_datum;
    case 8: case 9: case 10: case 11:
    case 12: case 13: case 14: case 15: {
        uint64_t bd = ctx->blend_descs_raw[fau_idx - 8];
        return high32 ? (uint32_t)(bd >> 32) : (uint32_t)bd;
    }
    default:
        return 0;
    }
}

static inline uint32_t bi_read_src(
                                   const MaliDrawCtx *ctx,
                                   const BiDecodedClause *cl,
                                   const BiDecodedTuple *tup,
                                   uint64_t shader_va,
                                   const uint32_t r[64],
                                   const uint64_t push_u[128],
                                   uint32_t t0, uint32_t t1,
                                   uint32_t fma_cur,
                                   unsigned src, bool is_fma)
{
    switch (src & 7U) {
    case 0: return r[tup->r0];
    case 1: return r[tup->r1];
    case 2: return r[tup->r2];
    case 3: return is_fma ? 0U : fma_cur;
    case 4:
        switch (tup->fau_fast_kind) {
        case BI_FAU_CONST: return tup->fau_const_lo;
        case BI_FAU_PUSH:  return (uint32_t)push_u[tup->fau_idx & 0x7fU];
        case BI_FAU_ZERO:  return 0U;
        case BI_FAU_BLEND: return (uint32_t)ctx->blend_descs_raw[tup->fau_idx - 8U];
        default:           return bi_read_fau(ctx, cl, shader_va, tup->fau_idx, push_u, false);
        }
    case 5:
        switch (tup->fau_fast_kind) {
        case BI_FAU_CONST: return tup->fau_const_hi;
        case BI_FAU_PUSH:  return (uint32_t)(push_u[tup->fau_idx & 0x7fU] >> 32);
        case BI_FAU_ZERO:  return 0U;
        case BI_FAU_BLEND: return (uint32_t)(ctx->blend_descs_raw[tup->fau_idx - 8U] >> 32);
        default:           return bi_read_fau(ctx, cl, shader_va, tup->fau_idx, push_u, true);
        }
    case 6: return t0;
    case 7: return t1;
    default: return 0;
    }
}

static inline void bi_write_reg(uint32_t r[64], uint8_t op, uint8_t reg,
                                uint32_t val)
{
    reg &= 63U;
    switch (op) {
    case BI_OP_WRITE:
        r[reg] = val;
        break;
    case BI_OP_WRITE_LO:
        r[reg] = (r[reg] & 0xffff0000U) | (val & 0xffffU);
        break;
    case BI_OP_WRITE_HI:
        r[reg] = (r[reg] & 0x0000ffffU) | (val & 0xffff0000U);
        break;
    default:
        break;
    }
}

/* =========================================================================
 * +BRANCH Lookup Table (Generated directly from Mesa ISA.xml)
 * ========================================================================= */

enum {
    BR_T_NONE = 0,
    BR_T_F32  = 1,
    BR_T_I32  = 2,
    BR_T_S32  = 3,
    BR_T_U32  = 4,
    BR_T_F16  = 5,
    BR_T_I16  = 6,
    BR_T_S16  = 7,
    BR_T_U16  = 8,
};

enum {
    BR_C_EQ = 0,
    BR_C_GT = 1,
    BR_C_GE = 2,
    BR_C_NE = 3,
    BR_C_LT = 4,
    BR_C_LE = 5,
};

typedef struct {
    uint8_t dtype;
    uint8_t cmpf;
    uint8_t w0; /* 0=none, 1=h0, 2=h1 */
    uint8_t w1;
} BiBranchEntry;

static const BiBranchEntry bi_branch_lut[2][64] = {
    /* [0]: s0_idx <= s1_idx */
    {
        [0]  = { BR_T_S32, BR_C_LT, 0, 0 },
        [1]  = { BR_T_S16, BR_C_LT, 1, 1 },
        [2]  = { BR_T_S16, BR_C_LT, 2, 2 },
        [3]  = { BR_T_U16, BR_C_LT, 2, 1 },
        [4]  = { BR_T_S16, BR_C_LT, 2, 1 },
        [8]  = { BR_T_S32, BR_C_LE, 0, 0 },
        [9]  = { BR_T_S16, BR_C_LE, 1, 1 },
        [10] = { BR_T_S16, BR_C_LE, 2, 2 },
        [11] = { BR_T_U16, BR_C_LE, 2, 1 },
        [12] = { BR_T_S16, BR_C_LE, 2, 1 },
        [13] = { BR_T_F32, BR_C_NE, 0, 1 },
        [14] = { BR_T_F32, BR_C_NE, 0, 2 },
        [16] = { BR_T_S32, BR_C_GE, 0, 0 },
        [17] = { BR_T_S16, BR_C_GE, 1, 1 },
        [18] = { BR_T_S16, BR_C_GE, 2, 2 },
        [19] = { BR_T_U16, BR_C_GE, 2, 1 },
        [20] = { BR_T_S16, BR_C_GE, 2, 1 },
        [21] = { BR_T_F32, BR_C_GE, 0, 1 },
        [22] = { BR_T_F32, BR_C_GE, 0, 2 },
        [24] = { BR_T_S32, BR_C_GT, 0, 0 },
        [25] = { BR_T_S16, BR_C_GT, 1, 1 },
        [26] = { BR_T_S16, BR_C_GT, 2, 2 },
        [27] = { BR_T_U16, BR_C_GT, 2, 1 },
        [28] = { BR_T_S16, BR_C_GT, 2, 1 },
        [29] = { BR_T_F32, BR_C_LE, 0, 1 },
        [30] = { BR_T_F32, BR_C_LE, 0, 2 },
        [32] = { BR_T_I32, BR_C_EQ, 0, 0 },
        [33] = { BR_T_I16, BR_C_EQ, 1, 1 },
        [34] = { BR_T_I16, BR_C_EQ, 2, 2 },
        [35] = { BR_T_I16, BR_C_NE, 2, 1 },
        [36] = { BR_T_I16, BR_C_EQ, 2, 1 },
        [40] = { BR_T_F32, BR_C_EQ, 0, 0 },
        [41] = { BR_T_F16, BR_C_EQ, 1, 1 },
        [42] = { BR_T_F16, BR_C_EQ, 2, 2 },
        [43] = { BR_T_F16, BR_C_NE, 2, 1 },
        [44] = { BR_T_F16, BR_C_EQ, 2, 1 },
        [45] = { BR_T_F32, BR_C_EQ, 0, 1 },
        [46] = { BR_T_F32, BR_C_EQ, 0, 2 },
        [48] = { BR_T_F32, BR_C_GT, 0, 0 },
        [49] = { BR_T_F16, BR_C_GT, 1, 1 },
        [50] = { BR_T_F16, BR_C_GT, 2, 2 },
        [51] = { BR_T_F16, BR_C_GE, 2, 1 },
        [52] = { BR_T_F16, BR_C_GT, 2, 1 },
        [53] = { BR_T_F32, BR_C_GT, 0, 1 },
        [54] = { BR_T_F32, BR_C_GT, 0, 2 },
        [56] = { BR_T_F32, BR_C_LT, 0, 0 },
        [57] = { BR_T_F16, BR_C_LT, 1, 1 },
        [58] = { BR_T_F16, BR_C_LT, 2, 2 },
        [59] = { BR_T_F16, BR_C_LE, 2, 1 },
        [60] = { BR_T_F16, BR_C_LT, 2, 1 },
        [61] = { BR_T_F32, BR_C_LT, 0, 1 },
        [62] = { BR_T_F32, BR_C_LT, 0, 2 },
    },
    /* [1]: s0_idx > s1_idx */
    {
        [0]  = { BR_T_U32, BR_C_LT, 0, 0 },
        [1]  = { BR_T_U16, BR_C_LT, 1, 1 },
        [2]  = { BR_T_U16, BR_C_LT, 2, 2 },
        [3]  = { BR_T_U16, BR_C_LT, 2, 1 },
        [4]  = { BR_T_S16, BR_C_LT, 2, 1 },
        [8]  = { BR_T_U32, BR_C_LE, 0, 0 },
        [9]  = { BR_T_U16, BR_C_LE, 1, 1 },
        [10] = { BR_T_U16, BR_C_LE, 2, 2 },
        [11] = { BR_T_U16, BR_C_LE, 2, 1 },
        [12] = { BR_T_S16, BR_C_LE, 2, 1 },
        [13] = { BR_T_F32, BR_C_NE, 0, 1 },
        [14] = { BR_T_F32, BR_C_NE, 0, 2 },
        [16] = { BR_T_U32, BR_C_GE, 0, 0 },
        [17] = { BR_T_U16, BR_C_GE, 1, 1 },
        [18] = { BR_T_U16, BR_C_GE, 2, 2 },
        [19] = { BR_T_U16, BR_C_GE, 2, 1 },
        [20] = { BR_T_S16, BR_C_GE, 2, 1 },
        [21] = { BR_T_F32, BR_C_GE, 0, 1 },
        [22] = { BR_T_F32, BR_C_GE, 0, 2 },
        [24] = { BR_T_U32, BR_C_GT, 0, 0 },
        [25] = { BR_T_U16, BR_C_GT, 1, 1 },
        [26] = { BR_T_U16, BR_C_GT, 2, 2 },
        [27] = { BR_T_U16, BR_C_GT, 2, 1 },
        [28] = { BR_T_S16, BR_C_GT, 2, 1 },
        [29] = { BR_T_F32, BR_C_LE, 0, 1 },
        [30] = { BR_T_F32, BR_C_LE, 0, 2 },
        [32] = { BR_T_I32, BR_C_NE, 0, 0 },
        [33] = { BR_T_I16, BR_C_NE, 1, 1 },
        [34] = { BR_T_I16, BR_C_NE, 2, 2 },
        [35] = { BR_T_I16, BR_C_NE, 2, 1 },
        [36] = { BR_T_I16, BR_C_EQ, 2, 1 },
        [40] = { BR_T_F32, BR_C_NE, 0, 0 },
        [41] = { BR_T_F16, BR_C_NE, 1, 1 },
        [42] = { BR_T_F16, BR_C_NE, 2, 2 },
        [43] = { BR_T_F16, BR_C_NE, 2, 1 },
        [44] = { BR_T_F16, BR_C_EQ, 2, 1 },
        [45] = { BR_T_F32, BR_C_EQ, 0, 1 },
        [46] = { BR_T_F32, BR_C_EQ, 0, 2 },
        [48] = { BR_T_F32, BR_C_GE, 0, 0 },
        [49] = { BR_T_F16, BR_C_GE, 1, 1 },
        [50] = { BR_T_F16, BR_C_GE, 2, 2 },
        [51] = { BR_T_F16, BR_C_GE, 2, 1 },
        [52] = { BR_T_F16, BR_C_GT, 2, 1 },
        [53] = { BR_T_F32, BR_C_GT, 0, 1 },
        [54] = { BR_T_F32, BR_C_GT, 0, 2 },
        [56] = { BR_T_F32, BR_C_LE, 0, 0 },
        [57] = { BR_T_F16, BR_C_LE, 1, 1 },
        [58] = { BR_T_F16, BR_C_LE, 2, 2 },
        [59] = { BR_T_F16, BR_C_LE, 2, 1 },
        [60] = { BR_T_F16, BR_C_LT, 2, 1 },
        [61] = { BR_T_F32, BR_C_LT, 0, 1 },
        [62] = { BR_T_F32, BR_C_LT, 0, 2 },
    },
};

static inline bool bi_eval_icmp_s32(int32_t a, int32_t b, unsigned cmpf)
{
    switch (cmpf) {
    case BR_C_EQ: return a == b;
    case BR_C_NE: return a != b;
    case BR_C_GT: return a > b;
    case BR_C_GE: return a >= b;
    case BR_C_LT: return a < b;
    case BR_C_LE: return a <= b;
    default:      return false;
    }
}

static inline bool bi_eval_icmp_u32(uint32_t a, uint32_t b, unsigned cmpf)
{
    switch (cmpf) {
    case BR_C_EQ: return a == b;
    case BR_C_NE: return a != b;
    case BR_C_GT: return a > b;
    case BR_C_GE: return a >= b;
    case BR_C_LT: return a < b;
    case BR_C_LE: return a <= b;
    default:      return false;
    }
}

static inline uint16_t bi_half_val(uint32_t v, uint8_t w)
{
    return (w == 2) ? (uint16_t)(v >> 16) : (uint16_t)(v & 0xffffU);
}

/* =========================================================================
 * FMA Unit (23-bit) Execution
 * ========================================================================= */

static uint32_t bi_exec_fma(const MaliDrawCtx *ctx,
                            const BiDecodedClause *cl,
                            const BiDecodedTuple *tup,
                            uint64_t shader_va,
                            const uint32_t r[64],
                            const uint64_t push_u[128],
                            uint32_t t0, uint32_t t1)
{
    uint32_t op = tup->fma_bits;
    unsigned s0_idx = op & 7U;
    unsigned s1_idx = (op >> 3) & 7U;
    unsigned s2_idx = (op >> 6) & 7U;
    unsigned s3_idx = (op >> 9) & 7U;

#define FMA_SRC(idx) bi_read_src(ctx, cl, tup, shader_va, r, push_u, t0, t1, 0, (idx), true)

    /* O(1) pre-decoded jump table dispatch (skips 50+ bitmask tests per tuple!) */
    switch (tup->fma_kind) {
    case BI_FMA_NOP:            return 0;
    case BI_FMA_MOV:            return FMA_SRC(s0_idx);
    case BI_FMA_FMA_F32:        goto op_fma_f32;
    case BI_FMA_FMA_V2F16:      goto op_fma_v2f16;
    case BI_FMA_F16_TO_F32:     goto op_fma_f16_to_f32;
    case BI_FMA_MKVEC_V2I16:    goto op_fma_mkvec_v2i16;
    case BI_FMA_V2F32_TO_V2F16: goto op_fma_v2f32_to_v2f16;
    case BI_FMA_CSEL_F32:       goto op_fma_csel_f32;
    case BI_FMA_CSEL_V2F16:     goto op_fma_csel_v2f16;
    case BI_FMA_MKVEC_V4I8:     goto op_fma_mkvec_v4i8;
    case BI_FMA_FADD_F32:       goto op_fma_fadd_f32;
    case BI_FMA_FADD_V2F16:     goto op_fma_fadd_v2f16;
    case BI_FMA_FCMP_F32:       goto op_fma_fcmp_f32;
    case BI_FMA_FCMP_V2F16:     goto op_fma_fcmp_v2f16;
    default:                    break;
    }

    /* Fast path for most common ops & exact specificity order */

    /* *NOP (mask=0x7fffff, exact=0x701963) */
    if (op == 0x701963U) {
        return 0;
    }

    /* *FMA.f32 (mask=0x600000, exact=0x000000) — check high bits first for speed!
     * Note: no other FMA op has bits[22:21] == 00! */
    if ((op & 0x600000U) == 0x000000U) {
    op_fma_f32:;
        unsigned widx = (op >> 9) & 7U;
        float a = bi_mod_f32(bi_widen_f32(FMA_SRC(s0_idx), bi_widen3_lut[widx][0]),
                             (op >> 12) & 1U, false);
        float b = bi_mod_f32(bi_widen_f32(FMA_SRC(s1_idx), bi_widen3_lut[widx][1]),
                             (op >> 19) & 1U, (op >> 17) & 1U);
        float c = bi_mod_f32(u32_to_f32(FMA_SRC(s2_idx)),
                             (op >> 20) & 1U, (op >> 18) & 1U);
        float res = bi_apply_clamp(fmaf(a, b, c), (op >> 15) & 3U);
        if (cl->suppress_nan && isnan(res)) {
            res = 0.0f;
        }
        return f32_to_u32(res);
    }

    /* *FMA.v2f16 (mask=0x600000, exact=0x400000) — bits[22:21] == 10 */
    if ((op & 0x600000U) == 0x400000U) {
    op_fma_v2f16:;
        float a0, a1, b0, b1, c0, c1;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 9) & 3U, false, false, &a0, &a1);
        bi_unpack_v2f16(FMA_SRC(s1_idx), (op >> 11) & 3U, false, (op >> 17) & 1U, &b0, &b1);
        bi_unpack_v2f16(FMA_SRC(s2_idx), (op >> 19) & 3U, false, (op >> 18) & 1U, &c0, &c1);
        unsigned clamp = (op >> 15) & 3U;
        float r0 = bi_apply_clamp(fmaf(a0, b0, c0), clamp);
        float r1 = bi_apply_clamp(fmaf(a1, b1, c1), clamp);
        return bi_pack_v2f16(r0, r1);
    }

    /* *MOV.i32 (mask=0x7ffff8, exact=0x701968) */
    if ((op & 0x7ffff8U) == 0x701968U) {
        return FMA_SRC(s0_idx);
    }

    /* *BITREV.i32 (mask=0x7ffff8, exact=0x701fc0) */
    if ((op & 0x7ffff8U) == 0x701fc0U) {
        uint32_t v = FMA_SRC(s0_idx);
        v = ((v >> 1) & 0x55555555U) | ((v & 0x55555555U) << 1);
        v = ((v >> 2) & 0x33333333U) | ((v & 0x33333333U) << 2);
        v = ((v >> 4) & 0x0f0f0f0fU) | ((v & 0x0f0f0f0fU) << 4);
        v = ((v >> 8) & 0x00ff00ffU) | ((v & 0x00ff00ffU) << 8);
        return (v >> 16) | (v << 16);
    }

    /* *POPCOUNT.i32 (mask=0x7ffff8, exact=0x73c6d8) */
    if ((op & 0x7ffff8U) == 0x73c6d8U) {
        return (uint32_t)__builtin_popcount(FMA_SRC(s0_idx));
    }

    /* *QUIET.f32 (mask=0x7ffff8, exact=0x701970) */
    if ((op & 0x7ffff8U) == 0x701970U) {
        float v = u32_to_f32(FMA_SRC(s0_idx));
        return isnan(v) ? 0x7fc00000U : f32_to_u32(v);
    }

    /* *CLZ.u32 (mask=0x7ffff0, exact=0x701fd0) */
    if ((op & 0x7ffff0U) == 0x701fd0U) {
        uint32_t v = FMA_SRC(s0_idx);
        return v ? (uint32_t)__builtin_clz(v) : 32U;
    }

    /* *F16_TO_F32 (mask=0x7ffff0, exact=0x700d10) */
    if ((op & 0x7ffff0U) == 0x700d10U) {
    op_fma_f16_to_f32:;
        uint32_t v = FMA_SRC(s0_idx);
        uint16_t h = ((op >> 3) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return f32_to_u32(f16_to_f32(h));
    }

    /* *S16_TO_S32 (mask=0x7fffe8, exact=0x700cc0) */
    if ((op & 0x7fffe8U) == 0x700cc0U) {
        uint32_t v = FMA_SRC(s0_idx);
        int16_t h = ((op >> 4) & 1U) ? (int16_t)(v >> 16) : (int16_t)v;
        return (uint32_t)(int32_t)h;
    }

    /* *U16_TO_U32 (mask=0x7fffe8, exact=0x700cc8) */
    if ((op & 0x7fffe8U) == 0x700cc8U) {
        uint32_t v = FMA_SRC(s0_idx);
        uint16_t h = ((op >> 4) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return (uint32_t)h;
    }

    /* *FREXPE.f32.log (mask=0x7fffe0, exact=0x701e20) */
    if ((op & 0x7fffe0U) == 0x701e20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        return bi_frexpe_f32(v, true, false, false);
    }

    /* *FREXPM.f32 (mask=0x7fff20, exact=0x701b20 [.sqrt] / 0x701a20 [.log]) */
    if ((op & 0x7fff20U) == 0x701b20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 6) & 1U, false);
        return f32_to_u32(bi_frexpm_f32(v, false, ((op >> 7) & 1U) != 0));
    }
    if ((op & 0x7fff20U) == 0x701a20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 6) & 1U, (op >> 7) & 1U);
        return f32_to_u32(bi_frexpm_f32(v, true, false));
    }

    /* *FREXPE.f32 (mask=0x7ffea0, exact=0x701c20 — default & .sqrt, neg0) */
    if ((op & 0x7ffea0U) == 0x701c20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        return bi_frexpe_f32(v, false, ((op >> 8) & 1U) != 0,
                             ((op >> 6) & 1U) != 0);
    }

    /* *QUIET.v2f16 (mask=0x7fffc8, exact=0x701900) */
    if ((op & 0x7fffc8U) == 0x701900U) {
        float lo, hi;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 4) & 3U, false, false, &lo, &hi);
        return bi_pack_v2f16(lo, hi);
    }

    /* *S8_TO_S32 (mask=0x7fffc8, exact=0x700b40) */
    if ((op & 0x7fffc8U) == 0x700b40U) {
        uint32_t v = FMA_SRC(s0_idx);
        unsigned lane = (op >> 4) & 3U;
        return (uint32_t)(int32_t)(int8_t)((v >> (lane * 8)) & 0xffU);
    }

    /* *U8_TO_U32 (mask=0x7fffc8, exact=0x700b48) */
    if ((op & 0x7fffc8U) == 0x700b48U) {
        uint32_t v = FMA_SRC(s0_idx);
        unsigned lane = (op >> 4) & 3U;
        return (v >> (lane * 8)) & 0xffU;
    }

    /* *IMUL.i32.0 (mask=0x7fffc0, exact=0x73c0c0) */
    if ((op & 0x7fffc0U) == 0x73c0c0U) {
        return FMA_SRC(s0_idx) * FMA_SRC(s1_idx);
    }

    /* *MKVEC.v2i16 (mask=0x7fff00, exact=0x70f000) */
    if ((op & 0x7fff00U) == 0x70f000U) {
    op_fma_mkvec_v2i16:;
        uint32_t v0 = FMA_SRC(s0_idx);
        uint32_t v1 = FMA_SRC(s1_idx);
        uint16_t h0 = ((op >> 6) & 1U) ? (uint16_t)(v0 >> 16) : (uint16_t)v0;
        uint16_t h1 = ((op >> 7) & 1U) ? (uint16_t)(v1 >> 16) : (uint16_t)v1;
        return (uint32_t)h0 | ((uint32_t)h1 << 16);
    }

    /* *FROUND.f32.1 (mask=0x7ffe60, exact=0x707620) — RTNA */
    if ((op & 0x7ffe60U) == 0x707620U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 7) & 1U, (op >> 8) & 1U);
        return f32_to_u32(roundf(v));
    }

    /* *FROUND.v2f16.1 (mask=0x7ffe60, exact=0x707600) — RTNA */
    if ((op & 0x7ffe60U) == 0x707600U) {
        float lo, hi;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 3) & 3U,
                        (op >> 7) & 1U, (op >> 8) & 1U, &lo, &hi);
        return bi_pack_v2f16(roundf(lo), roundf(hi));
    }

    /* *IADDC.i32 (mask=0x7ffe00, exact=0x27fc00) */
    if ((op & 0x7ffe00U) == 0x27fc00U) {
        return FMA_SRC(s0_idx) + FMA_SRC(s1_idx) + FMA_SRC(s2_idx);
    }

    /* *ISUBB.i32 (mask=0x7ffe00, exact=0x27fe00) */
    if ((op & 0x7ffe00U) == 0x27fe00U) {
        return FMA_SRC(s0_idx) - FMA_SRC(s1_idx) - FMA_SRC(s2_idx);
    }

    /* *SHADDXL.i64 (mask=0x7ffe00, exact=0x70e600) */
    if ((op & 0x7ffe00U) == 0x70e600U) {
        unsigned sh = (op >> 6) & 7U;
        return FMA_SRC(s0_idx) + (FMA_SRC(s1_idx) << sh);
    }

    /* *FADD_LSCALE.f32 (mask=0x7ffc00, exact=0x70f400) — s0 + frexpm_log(s1) */
    if ((op & 0x7ffc00U) == 0x70f400U) {
        float a = bi_mod_f32(u32_to_f32(FMA_SRC(s0_idx)),
                             (op >> 6) & 1U, (op >> 7) & 1U);
        float b = bi_mod_f32(u32_to_f32(FMA_SRC(s1_idx)),
                             (op >> 8) & 1U, (op >> 9) & 1U);
        float res = a + bi_frexpm_f32(b, true, false);
        if (cl->suppress_nan && isnan(res)) {
            res = 0.0f;
        }
        return f32_to_u32(res);
    }

    /* *VN_ASST1.f16 (mask=0x7ff000, exact=0x6eb000) — fp16 vector-norm assist */
    if ((op & 0x7ff000U) == 0x6eb000U) {
        float a0, a1, b0, b1;
        bi_unpack_v2f16(FMA_SRC(s0_idx), 2, false, false, &a0, &a1);
        bi_unpack_v2f16(FMA_SRC(s1_idx), 2, false, false, &b0, &b1);
        uint32_t s2_raw = FMA_SRC(s2_idx);
        bool mod_h = ((op >> 9) & 1U) != 0;
        bool mod_l = ((op >> 10) & 1U) != 0;
        bool neg2  = ((op >> 11) & 1U) != 0;
        float c = bi_mod_f32(f16_to_f32((uint16_t)(s2_raw & 0xffffU)),
                             false, neg2);
        float acc;
        if (mod_h && !mod_l) {
            acc = a1 * a1 + b1 * b1 + c;
        } else if (mod_l && !mod_h) {
            acc = a0 * a0 + b0 * b0 + c;
        } else {
            acc = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1 + c;
        }
        uint16_t res = f32_to_f16(acc);
        return (uint32_t)res | ((uint32_t)res << 16);
    }

    /* *IMUL.i32.1 (mask=0x7ff9c0, exact=0x73c8c0) — widen1 h0/h1 */
    if ((op & 0x7ff9c0U) == 0x73c8c0U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b_raw = FMA_SRC(s1_idx);
        uint16_t bh = ((op >> 9) & 1U) ? (uint16_t)(b_raw >> 16) : (uint16_t)b_raw;
        uint32_t b = ((op >> 10) & 1U) ? (uint32_t)(int32_t)(int16_t)bh : (uint32_t)bh;
        return a * b;
    }

    /* *IMUL.i32.2 (mask=0x7ff1c0, exact=0x73b0c0) — widen1 b0..b3 */
    if ((op & 0x7ff1c0U) == 0x73b0c0U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b_raw = FMA_SRC(s1_idx);
        uint8_t bb = (uint8_t)((b_raw >> (((op >> 9) & 3U) * 8)) & 0xffU);
        uint32_t b = ((op >> 11) & 1U) ? (uint32_t)(int32_t)(int8_t)bb : (uint32_t)bb;
        return a * b;
    }

    /* *FROUND.f32.0 (mask=0x7ff860, exact=0x70c020) */
    if ((op & 0x7ff860U) == 0x70c020U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(FMA_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 7) & 1U, (op >> 8) & 1U);
        return f32_to_u32(bi_apply_round(v, (op >> 9) & 3U));
    }

    /* *FROUND.v2f16.0 (mask=0x7ff860, exact=0x70c000) */
    if ((op & 0x7ff860U) == 0x70c000U) {
        float lo, hi;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 3) & 3U,
                        (op >> 7) & 1U, (op >> 8) & 1U, &lo, &hi);
        unsigned rmode = (op >> 9) & 3U;
        return bi_pack_v2f16(bi_apply_round(lo, rmode), bi_apply_round(hi, rmode));
    }

    /* *ARSHIFT.i32 (mask=0x7ff838, exact=0x335018) */
    if ((op & 0x7ff838U) == 0x335018U) {
        int32_t  v = (int32_t)FMA_SRC(s0_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        if (sh >= 32U) {
            return (v < 0) ? 0xffffffffU : 0U;
        }
        return (uint32_t)(v >> sh);
    }

    /* *SHADDXL.s32 (mask=0x7ff800, exact=0x70e800) */
    if ((op & 0x7ff800U) == 0x70e800U) {
        unsigned sh = (op >> 6) & 7U;
        return FMA_SRC(s0_idx) + (uint32_t)((int32_t)FMA_SRC(s1_idx) << sh);
    }

    /* *SHADDXL.u32 (mask=0x7ff800, exact=0x70e000) */
    if ((op & 0x7ff800U) == 0x70e000U) {
        unsigned sh = (op >> 6) & 7U;
        return FMA_SRC(s0_idx) + (FMA_SRC(s1_idx) << sh);
    }

    /* *IMUL.v2i16 (mask=0x7fe1c0, exact=0x7240c0) */
    if ((op & 0x7fe1c0U) == 0x7240c0U) {
        uint16_t a0, a1, b0, b1;
        bi_unpack_v2u16(FMA_SRC(s0_idx), (op >> 9) & 3U, &a0, &a1);
        bi_unpack_v2u16(FMA_SRC(s1_idx), (op >> 11) & 3U, &b0, &b1);
        uint16_t r0 = (uint16_t)(a0 * b0);
        uint16_t r1 = (uint16_t)(a1 * b1);
        return (uint32_t)r0 | ((uint32_t)r1 << 16);
    }

    /* *CSEL.s32 (mask=0x7fe000, exact=0x2e4000) */
    if ((op & 0x7fe000U) == 0x2e4000U) {
        int32_t a = (int32_t)FMA_SRC(s0_idx);
        int32_t b = (int32_t)FMA_SRC(s1_idx);
        bool cond = ((op >> 12) & 1U) ? (a >= b) : (a > b);
        return cond ? FMA_SRC(s2_idx) : FMA_SRC(s3_idx);
    }

    /* *CSEL.u32 (mask=0x7fe000, exact=0x2e6000) */
    if ((op & 0x7fe000U) == 0x2e6000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        bool cond = ((op >> 12) & 1U) ? (a >= b) : (a > b);
        return cond ? FMA_SRC(s2_idx) : FMA_SRC(s3_idx);
    }

    /* *CSEL.v2s16 (mask=0x7fe000, exact=0x6e4000) */
    if ((op & 0x7fe000U) == 0x6e4000U) {
        uint32_t va = FMA_SRC(s0_idx), vb = FMA_SRC(s1_idx);
        uint32_t vc = FMA_SRC(s2_idx), vd = FMA_SRC(s3_idx);
        bool ge = ((op >> 12) & 1U) != 0;
        bool c0 = ge ? ((int16_t)va >= (int16_t)vb) : ((int16_t)va > (int16_t)vb);
        bool c1 = ge ? ((int16_t)(va >> 16) >= (int16_t)(vb >> 16))
                     : ((int16_t)(va >> 16) > (int16_t)(vb >> 16));
        return (c0 ? (vc & 0xffffU) : (vd & 0xffffU)) |
               (c1 ? (vc & 0xffff0000U) : (vd & 0xffff0000U));
    }

    /* *CSEL.v2u16 (mask=0x7fe000, exact=0x6e6000) */
    if ((op & 0x7fe000U) == 0x6e6000U) {
        uint32_t va = FMA_SRC(s0_idx), vb = FMA_SRC(s1_idx);
        uint32_t vc = FMA_SRC(s2_idx), vd = FMA_SRC(s3_idx);
        bool ge = ((op >> 12) & 1U) != 0;
        bool c0 = ge ? ((uint16_t)va >= (uint16_t)vb) : ((uint16_t)va > (uint16_t)vb);
        bool c1 = ge ? ((uint16_t)(va >> 16) >= (uint16_t)(vb >> 16))
                     : ((uint16_t)(va >> 16) > (uint16_t)(vb >> 16));
        return (c0 ? (vc & 0xffffU) : (vd & 0xffffU)) |
               (c1 ? (vc & 0xffff0000U) : (vd & 0xffff0000U));
    }

    /* *V2F32_TO_V2F16 (mask=0x7fe000, exact=0x6e8000) */
    if ((op & 0x7fe000U) == 0x6e8000U) {
    op_fma_v2f32_to_v2f16:;
        bool do_abs = ((op >> 6) & 1U) != 0;
        bool do_neg = ((op >> 7) & 1U) != 0;
        unsigned clamp = (op >> 8) & 3U;
        float a = bi_apply_clamp(bi_mod_f32(u32_to_f32(FMA_SRC(s0_idx)), do_abs, do_neg), clamp);
        float b = bi_apply_clamp(bi_mod_f32(u32_to_f32(FMA_SRC(s1_idx)), do_abs, do_neg), clamp);
        return bi_pack_v2f16(a, b);
    }

    /* *LSHIFT_XOR.i32 (mask=0x7fd800, exact=0x325000) */
    if ((op & 0x7fd800U) == 0x325000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        uint32_t shifted = (sh >= 32U) ? 0U : (a << sh);
        uint32_t res = shifted ^ b;
        return ((op >> 13) & 1U) ? ~res : res;
    }

    /* *RSHIFT_XOR.i32 (mask=0x7fd800, exact=0x321000) */
    if ((op & 0x7fd800U) == 0x321000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        uint32_t shifted = (sh >= 32U) ? 0U : (a >> sh);
        uint32_t res = shifted ^ b;
        return ((op >> 13) & 1U) ? ~res : res;
    }

    /* *CSEL.f32 / *CSEL.i32 (mask=0x7fc000, exact=0x2e0000) */
    if ((op & 0x7fc000U) == 0x2e0000U) {
    op_fma_csel_f32:;
        unsigned cm = (op >> 12) & 3U;
        bool cond;
        if (cm == 3) {
            /* *CSEL.i32.eq */
            cond = (FMA_SRC(s0_idx) == FMA_SRC(s1_idx));
        } else {
            float a = u32_to_f32(FMA_SRC(s0_idx));
            float b = u32_to_f32(FMA_SRC(s1_idx));
            cond = bi_fcmp_eval(a, b, cm);
        }
        return cond ? FMA_SRC(s2_idx) : FMA_SRC(s3_idx);
    }

    /* *CSEL.v2f16 / *CSEL.v2i16 (mask=0x7fc000, exact=0x6e0000) */
    if ((op & 0x7fc000U) == 0x6e0000U) {
    op_fma_csel_v2f16:;
        unsigned cm = (op >> 12) & 3U;
        uint32_t va = FMA_SRC(s0_idx), vb = FMA_SRC(s1_idx);
        uint32_t vc = FMA_SRC(s2_idx), vd = FMA_SRC(s3_idx);
        bool c0, c1;
        if (cm == 3) {
            c0 = ((uint16_t)va == (uint16_t)vb);
            c1 = ((uint16_t)(va >> 16) == (uint16_t)(vb >> 16));
        } else {
            c0 = bi_fcmp_eval(f16_to_f32((uint16_t)va), f16_to_f32((uint16_t)vb), cm);
            c1 = bi_fcmp_eval(f16_to_f32((uint16_t)(va >> 16)),
                              f16_to_f32((uint16_t)(vb >> 16)), cm);
        }
        return (c0 ? (vc & 0xffffU) : (vd & 0xffffU)) |
               (c1 ? (vc & 0xffff0000U) : (vd & 0xffff0000U));
    }

    /* *LSHIFT_AND.i32 (mask=0x7f3800, exact=0x311000)
     * Note ISA.xml: not1 @14 [none, not], not_result @15 [not, none]! */
    if ((op & 0x7f3800U) == 0x311000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        if ((op >> 14) & 1U) {
            b = ~b;
        }
        uint32_t res = ((sh >= 32U) ? 0U : (a << sh)) & b;
        return ((op >> 15) & 1U) ? res : ~res;
    }

    /* *LSHIFT_OR.i32 (mask=0x7f3800, exact=0x313000)
     * Note ISA.xml: not1 @14 [not, none], not_result @15 [none, not]! */
    if ((op & 0x7f3800U) == 0x313000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        if (!((op >> 14) & 1U)) {
            b = ~b;
        }
        uint32_t res = ((sh >= 32U) ? 0U : (a << sh)) | b;
        return ((op >> 15) & 1U) ? ~res : res;
    }

    /* *RSHIFT_AND.i32 (mask=0x7f3800, exact=0x301000)
     * Note ISA.xml: not1 @14 [none, not], not_result @15 [not, none]! */
    if ((op & 0x7f3800U) == 0x301000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        if ((op >> 14) & 1U) {
            b = ~b;
        }
        uint32_t res = ((sh >= 32U) ? 0U : (a >> sh)) & b;
        return ((op >> 15) & 1U) ? res : ~res;
    }

    /* *RSHIFT_OR.i32 (mask=0x7f3800, exact=0x303000)
     * Note ISA.xml: not1 @14 [not, none], not_result @15 [none, not]! */
    if ((op & 0x7f3800U) == 0x303000U) {
        uint32_t a = FMA_SRC(s0_idx);
        uint32_t b = FMA_SRC(s1_idx);
        uint32_t sh = (FMA_SRC(s2_idx) >> (((op >> 9) & 3U) * 8)) & 0xffU;
        if (!((op >> 14) & 1U)) {
            b = ~b;
        }
        uint32_t res = ((sh >= 32U) ? 0U : (a >> sh)) | b;
        return ((op >> 15) & 1U) ? ~res : res;
    }

    /* *MKVEC.v4i8 (mask=0x7f0000, exact=0x710000) */
    if ((op & 0x7f0000U) == 0x710000U) {
    op_fma_mkvec_v4i8:;
        uint8_t b0 = (uint8_t)(FMA_SRC(s0_idx) >> (((op >> 12) & 1U) ? 16 : 0));
        uint8_t b1 = (uint8_t)(FMA_SRC(s1_idx) >> (((op >> 13) & 1U) ? 16 : 0));
        uint8_t b2 = (uint8_t)(FMA_SRC(s2_idx) >> (((op >> 14) & 1U) ? 16 : 0));
        uint8_t b3 = (uint8_t)(FMA_SRC(s3_idx) >> (((op >> 15) & 1U) ? 16 : 0));
        return (uint32_t)b0 | ((uint32_t)b1 << 8) |
               ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }

    /* *FADD.f32 (mask=0x7e0000, exact=0x2c0000) */
    if ((op & 0x7e0000U) == 0x2c0000U) {
    op_fma_fadd_f32:;
        unsigned widx = (op >> 9) & 7U;
        float a = bi_mod_f32(bi_widen_f32(FMA_SRC(s0_idx), bi_widen3_lut[widx][0]),
                             (op >> 12) & 1U, (op >> 7) & 1U);
        float b = bi_mod_f32(bi_widen_f32(FMA_SRC(s1_idx), bi_widen3_lut[widx][1]),
                             (op >> 6) & 1U, (op >> 8) & 1U);
        float res = bi_apply_clamp(a + b, (op >> 15) & 3U);
        if (cl->suppress_nan && isnan(res)) {
            res = 0.0f;
        }
        return f32_to_u32(res);
    }

    /* *FADD.v2f16 (mask=0x7e0000, exact=0x6c0000) */
    if ((op & 0x7e0000U) == 0x6c0000U) {
    op_fma_fadd_v2f16:;
        bool gt   = (s0_idx > s1_idx);
        bool bit6 = ((op >> 6) & 1U) != 0;
        bool abs0 = gt ? true : bit6;
        bool abs1 = gt ? bit6 : false;
        float a0, a1, b0, b1;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 9) & 3U, abs0, (op >> 7) & 1U, &a0, &a1);
        bi_unpack_v2f16(FMA_SRC(s1_idx), (op >> 11) & 3U, abs1, (op >> 8) & 1U, &b0, &b1);
        unsigned clamp = (op >> 15) & 3U;
        return bi_pack_v2f16(bi_apply_clamp(a0 + b0, clamp),
                             bi_apply_clamp(a1 + b1, clamp));
    }

    /* *FCMP.f32 (mask=0x7c0000, exact=0x240000) */
    if ((op & 0x7c0000U) == 0x240000U) {
    op_fma_fcmp_f32:;
        unsigned widx = (op >> 9) & 7U;
        float a = bi_mod_f32(bi_widen_f32(FMA_SRC(s0_idx), bi_widen3_lut[widx][0]),
                             (op >> 12) & 1U, (op >> 7) & 1U);
        float b = bi_mod_f32(bi_widen_f32(FMA_SRC(s1_idx), bi_widen3_lut[widx][1]),
                             (op >> 6) & 1U, (op >> 8) & 1U);
        bool cond = bi_fcmp_eval(a, b, (op >> 13) & 7U);
        return bi_cmp_result32(cond, (op >> 16) & 3U);
    }

    /* *FCMP.v2f16 (mask=0x7c0000, exact=0x640000) */
    if ((op & 0x7c0000U) == 0x640000U) {
    op_fma_fcmp_v2f16:;
        bool gt   = (s0_idx > s1_idx);
        bool bit6 = ((op >> 6) & 1U) != 0;
        bool abs0 = gt ? true : bit6;
        bool abs1 = gt ? bit6 : false;
        float a0, a1, b0, b1;
        bi_unpack_v2f16(FMA_SRC(s0_idx), (op >> 9) & 3U, abs0, (op >> 7) & 1U, &a0, &a1);
        bi_unpack_v2f16(FMA_SRC(s1_idx), (op >> 11) & 3U, abs1, (op >> 8) & 1U, &b0, &b1);
        unsigned cmpf  = (op >> 13) & 7U;
        unsigned rtype = (op >> 16) & 3U;
        uint16_t lo = bi_cmp_result16(bi_fcmp_eval(a0, b0, cmpf), rtype);
        uint16_t hi = bi_cmp_result16(bi_fcmp_eval(a1, b1, cmpf), rtype);
        return (uint32_t)lo | ((uint32_t)hi << 16);
    }

    /* *FMA_RSCALE.f32 (mask=0x7c0000, exact=0x280000) */
    if ((op & 0x7c0000U) == 0x280000U) {
        float a = bi_mod_f32(u32_to_f32(FMA_SRC(s0_idx)), (op >> 15) & 1U, false);
        float b = bi_mod_f32(u32_to_f32(FMA_SRC(s1_idx)), false, (op >> 16) & 1U);
        float c = bi_mod_f32(u32_to_f32(FMA_SRC(s2_idx)), false, (op >> 17) & 1U);
        int32_t scale = (int32_t)FMA_SRC(s3_idx);
        unsigned d = (op >> 12) & 7U;
        if (d == 6) { /* special=scale16 */
            scale = (int16_t)(scale & 0xffff);
        }
        float val;
        if ((d == 4 || d == 5) && (a == 0.0f || b == 0.0f)) {
            /* special=n: 0 * Inf/NaN -> 0 + c */
            val = c;
        } else if (d == 7 && (a == 0.0f || b == 0.0f)) {
            /* special=left: if A==0 or B==0, A*B treated as A (used by sqrt(0)=0*+Inf=0!) */
            val = a + c;
        } else {
            val = fmaf(a, b, c);
        }
        if (d < 4) {
            val = bi_apply_clamp(ldexpf(val, scale), d);
        } else {
            val = ldexpf(val, scale);
        }
        return f32_to_u32(val);
    }

    /* *FMA_RSCALE.v2f16 (mask=0x7c0000, exact=0x680000) */
    if ((op & 0x7c0000U) == 0x680000U) {
        float a0, a1, b0, b1, c0, c1;
        bi_unpack_v2f16(FMA_SRC(s0_idx), 2, (op >> 15) & 1U, false, &a0, &a1);
        bi_unpack_v2f16(FMA_SRC(s1_idx), 2, false, (op >> 16) & 1U, &b0, &b1);
        bi_unpack_v2f16(FMA_SRC(s2_idx), 2, false, (op >> 17) & 1U, &c0, &c1);
        uint32_t s3 = FMA_SRC(s3_idx);
        int32_t sc0 = (int16_t)(s3 & 0xffffU);
        int32_t sc1 = (int16_t)(s3 >> 16);
        unsigned d = (op >> 12) & 7U;
        float v0 = ((d == 4 || d == 5) && (a0 == 0.0f || b0 == 0.0f)) ? c0
                 : (d == 7 && (a0 == 0.0f || b0 == 0.0f)) ? (a0 + c0)
                 : fmaf(a0, b0, c0);
        float v1 = ((d == 4 || d == 5) && (a1 == 0.0f || b1 == 0.0f)) ? c1
                 : (d == 7 && (a1 == 0.0f || b1 == 0.0f)) ? (a1 + c1)
                 : fmaf(a1, b1, c1);
        float r0 = ldexpf(v0, sc0);
        float r1 = ldexpf(v1, sc1);
        if (d < 4) {
            r0 = bi_apply_clamp(r0, d);
            r1 = bi_apply_clamp(r1, d);
        }
        return bi_pack_v2f16(r0, r1);
    }

    bi_log_unimp(true, op, shader_va, cl->byte_off);
    return 0;

#undef FMA_SRC
}

/* =========================================================================
 * Helper: Texture, Memory (UBO / Global / TLS) & Blend Execution
 * ========================================================================= */

static void bi_pack_tex_result(uint32_t r[64], unsigned sr,
                               const float rgba[4], bool is_f16,
                               unsigned clamp_mode, unsigned mask)
{
    float c[4];
    for (int i = 0; i < 4; i++) {
        c[i] = bi_apply_clamp(rgba[i], clamp_mode);
    }

    if (is_f16) {
        uint16_t h[4];
        unsigned cnt = 0;
        for (int i = 0; i < 4; i++) {
            if (mask & (1U << i)) {
                h[cnt++] = f32_to_f16(c[i]);
            }
        }
        if (cnt > 0 && sr < 64) {
            uint16_t h1 = (cnt > 1) ? h[1] : 0;
            r[sr] = (uint32_t)h[0] | ((uint32_t)h1 << 16);
        }
        if (cnt > 2 && sr + 1 < 64) {
            uint16_t h3 = (cnt > 3) ? h[3] : 0;
            r[sr + 1] = (uint32_t)h[2] | ((uint32_t)h3 << 16);
        }
    } else {
        unsigned reg = sr;
        for (int i = 0; i < 4; i++) {
            if ((mask & (1U << i)) && reg < 64) {
                r[reg++] = f32_to_u32(c[i]);
            }
        }
    }
}

static bool bi_resolve_mem_addr(const MaliDrawCtx *ctx, unsigned seg,
                                uint32_t s0, uint32_t s1, uint64_t *out_va)
{
    switch (seg) {
    case 1: /* Global (none) */
        *out_va = ((uint64_t)s1 << 32) | (uint64_t)s0;
        return *out_va != 0;
    case 4: { /* UBO: s0 = byte offset, s1 = UBO index */
        if (!ctx->ubos_va) {
            return false;
        }
        uint64_t desc = 0;
        if (!mt6768_mali_va_read(ctx->mali, ctx->as_nr,
                                 ctx->ubos_va + (uint64_t)s1 * 8ULL,
                                 &desc, sizeof(desc))) {
            return false;
        }
        /* v7 Uniform Buffer: Entries[11:0] (minus 1, x16B), Pointer[63:12] (shr 4) */
        uint64_t base = (desc >> 12) << 4;
        if (!base) {
            return false;
        }
        *out_va = base + (uint64_t)s0;
        return true;
    }
    case 7: /* Thread-local storage */
        if (!ctx->tls_va) {
            return false;
        }
        *out_va = ctx->tls_va + (uint64_t)s0;
        return true;
    default:
        return false;
    }
}

static inline uint32_t bi_pack_rgba8_f32(const float rgba[4])
{
    uint32_t out = 0;
    for (int i = 0; i < 4; i++) {
        float v = rgba[i];
        if (isnan(v) || v < 0.0f) {
            v = 0.0f;
        } else if (v > 1.0f) {
            v = 1.0f;
        }
        uint32_t b = (uint32_t)(v * 255.0f + 0.5f);
        if (b > 255U) {
            b = 255U;
        }
        out |= (b << (i * 8));
    }
    return out;
}

static void bi_unpack_src_rgba(const uint32_t r[64], unsigned sr,
                               unsigned reg_fmt, float out_rgba[4])
{
    if (reg_fmt == 0) {
        /* F16 packed into r[sr] (R,G) and r[sr+1] (B,A) */
        uint32_t w0 = (sr < 64) ? r[sr] : 0;
        uint32_t w1 = (sr + 1 < 64) ? r[sr + 1] : 0;
        out_rgba[0] = f16_to_f32((uint16_t)(w0 & 0xffffU));
        out_rgba[1] = f16_to_f32((uint16_t)(w0 >> 16));
        out_rgba[2] = f16_to_f32((uint16_t)(w1 & 0xffffU));
        out_rgba[3] = f16_to_f32((uint16_t)(w1 >> 16));
    } else {
        /* F32 in r[sr..sr+3] */
        for (int i = 0; i < 4; i++) {
            out_rgba[i] = (sr + i < 64) ? u32_to_f32(r[sr + i]) : 0.0f;
        }
    }
}

static inline uint32_t bi_iadd_sat_s32(int32_t a, int32_t b, bool sat)
{
    int64_t sum = (int64_t)a + (int64_t)b;
    if (sat) {
        if (sum > INT32_MAX) {
            return (uint32_t)INT32_MAX;
        }
        if (sum < INT32_MIN) {
            return (uint32_t)INT32_MIN;
        }
    }
    return (uint32_t)sum;
}

static inline uint32_t bi_iadd_sat_u32(uint32_t a, uint32_t b, bool sat)
{
    uint64_t sum = (uint64_t)a + (uint64_t)b;
    if (sat && sum > UINT32_MAX) {
        return UINT32_MAX;
    }
    return (uint32_t)sum;
}

static inline uint32_t bi_isub_sat_s32(int32_t a, int32_t b, bool sat)
{
    int64_t diff = (int64_t)a - (int64_t)b;
    if (sat) {
        if (diff > INT32_MAX) {
            return (uint32_t)INT32_MAX;
        }
        if (diff < INT32_MIN) {
            return (uint32_t)INT32_MIN;
        }
    }
    return (uint32_t)diff;
}

static inline uint32_t bi_isub_sat_u32(uint32_t a, uint32_t b, bool sat)
{
    if (sat && a < b) {
        return 0;
    }
    return a - b;
}

static void bi_load_var_regs(MaliDrawCtx *ctx, uint32_t r[64], unsigned sr,
                             uint32_t var_idx, bool flat,
                             uint32_t vecsize, uint32_t reg_fmt)
{
    uint32_t tmp[4];
    for (unsigned k = 0; k < 4; k++) {
        tmp[k] = (sr + k < 64) ? r[sr + k] : 0;
    }
    mali_raster_load_var(ctx, var_idx, flat, vecsize, reg_fmt, tmp);
    unsigned nregs = 4;
    if (reg_fmt == MALI_REGFMT_F16) {
        nregs = (vecsize >= 2) ? 2U : 1U;
    } else if (reg_fmt != MALI_REGFMT_AUTO) {
        nregs = vecsize + 1U;
    }
    for (unsigned k = 0; k < nregs && sr + k < 64; k++) {
        r[sr + k] = tmp[k];
    }
}

static void bi_load_attr_regs(MaliDrawCtx *ctx, uint32_t r[64], unsigned sr,
                              uint32_t attr_idx, uint32_t vtx_id,
                              uint32_t inst_id, uint32_t vecsize, uint32_t fmt)
{
    uint32_t tmp[4];
    for (unsigned k = 0; k < 4; k++) {
        tmp[k] = (sr + k < 64) ? r[sr + k] : 0;
    }
    mali_raster_load_attr(ctx, attr_idx, vtx_id, inst_id, vecsize, fmt, tmp);
    unsigned nregs = 4;
    if (fmt == MALI_REGFMT_F16 || fmt == 4 || fmt == 5) {
        nregs = (vecsize >= 2) ? 2U : 1U;
    } else if (fmt != MALI_REGFMT_AUTO && fmt < 6) {
        nregs = vecsize + 1U;
    }
    for (unsigned k = 0; k < nregs && sr + k < 64; k++) {
        r[sr + k] = tmp[k];
    }
}

/* Forward declaration for optional blend shader execution */
static bool bi_exec_shader_internal(MaliDrawCtx *ctx, uint64_t shader_va,
                                    bool is_fragment, const uint32_t rsd[16],
                                    uint32_t *init_regs, unsigned depth);

/* =========================================================================
 * ADD Unit (20-bit) Execution
 * ========================================================================= */

typedef struct {
    bool     branched;
    bool     returned;
    uint32_t branch_target_lo;
} BiControlFlow;

static uint32_t bi_exec_add(MaliDrawCtx *ctx,
                            const BiDecodedClause *cl,
                            const BiDecodedTuple *tup,
                            uint64_t shader_va,
                            const uint32_t rsd[16],
                            uint32_t r[64],
                            const uint64_t push_u[128],
                            uint32_t t0, uint32_t t1,
                            uint32_t fma_cur,
                            unsigned depth,
                            BiControlFlow *cf)
{
    uint32_t op = tup->add_bits;
    unsigned s0_idx = op & 7U;
    unsigned s1_idx = (op >> 3) & 7U;
    unsigned s2_idx = (op >> 6) & 7U;
    unsigned sr     = cl->staging_reg;

#define ADD_SRC(idx) bi_read_src(ctx, cl, tup, shader_va, r, push_u, t0, t1, fma_cur, (idx), false)

    /* O(1) pre-decoded jump table dispatch (skips 140+ bitmask tests per tuple!) */
    switch (tup->add_kind) {
    case BI_ADD_NOP:              return 0;
    case BI_ADD_MOV:              return ADD_SRC(s0_idx);
    case BI_ADD_F16_TO_F32:       goto op_add_f16_to_f32;
    case BI_ADD_SWZ_V2I16:        goto op_add_swz_v2i16;
    case BI_ADD_ATEST:            goto op_add_atest;
    case BI_ADD_MKVEC_V2I16:      goto op_add_mkvec_v2i16;
    case BI_ADD_BLEND:            goto op_add_blend;
    case BI_ADD_VAR_TEX:          goto op_add_var_tex;
    case BI_ADD_LD_VAR_FLAT_IMM_1: goto op_add_ld_var_flat_imm1;
    case BI_ADD_TEXC:             goto op_add_texc;
    case BI_ADD_V2F32_TO_V2F16:   goto op_add_v2f32_to_v2f16;
    case BI_ADD_LD_VAR_IMM_1:     goto op_add_ld_var_imm1;
    case BI_ADD_MUX_V2I16:        goto op_add_mux_v2i16;
    case BI_ADD_TEXS_2D:          goto op_add_texs_2d;
    case BI_ADD_BRANCH:           goto op_add_branch;
    case BI_ADD_FMAXMIN_V2F16:    goto op_add_fmaxmin_v2f16;
    case BI_ADD_FMAXMIN_F32:      goto op_add_fmaxmin_f32;
    case BI_ADD_FADD_F32:         goto op_add_fadd_f32;
    case BI_ADD_FADD_V2F16:       goto op_add_fadd_v2f16;
    case BI_ADD_FCMP_F32:         goto op_add_fcmp_f32;
    case BI_ADD_FCMP_V2F16:       goto op_add_fcmp_v2f16;
    case BI_ADD_LD_VAR_FLAT_IMM_0: goto op_add_ld_var_flat_imm0;
    case BI_ADD_LD_VAR_IMM_0:     goto op_add_ld_var_imm0;
    default:                      break;
    }

    /* +NOP (mask=0x0fffff, exact=0x03d964) / +BARRIER (0x0d7874) */
    if (op == 0x03d964U || op == 0x0d7874U) {
        return 0;
    }

    /* +MOV.i32 (mask=0x0ffff8, exact=0x03d968) */
    if ((op & 0x0ffff8U) == 0x03d968U) {
        return ADD_SRC(s0_idx);
    }

    /* +QUIET.f32 (mask=0x0ffff8, exact=0x03d970) */
    if ((op & 0x0ffff8U) == 0x03d970U) {
        float v = u32_to_f32(ADD_SRC(s0_idx));
        return isnan(v) ? 0x7fc00000U : f32_to_u32(v);
    }

    /* +IABS.s32 (mask=0x0ffff8, exact=0x03dea0) */
    if ((op & 0x0ffff8U) == 0x03dea0U) {
        int32_t v = (int32_t)ADD_SRC(s0_idx);
        return (v < 0) ? (uint32_t)(-(int64_t)v) : (uint32_t)v;
    }

    /* +F32_TO_S32.1 (mask=0x0ffff8, exact=0x03cca0) — RTNA */
    if ((op & 0x0ffff8U) == 0x03cca0U) {
        return (uint32_t)bi_f32_to_s32(u32_to_f32(ADD_SRC(s0_idx)), 4);
    }

    /* +F32_TO_U32.1 (mask=0x0ffff8, exact=0x03cca8) — RTNA */
    if ((op & 0x0ffff8U) == 0x03cca8U) {
        return bi_f32_to_u32(u32_to_f32(ADD_SRC(s0_idx)), 4);
    }

    /* +S32_TO_F32.1 (mask=0x0ffff8, exact=0x03cd00) */
    if ((op & 0x0ffff8U) == 0x03cd00U) {
        return f32_to_u32((float)(int32_t)ADD_SRC(s0_idx));
    }

    /* +U32_TO_F32.1 (mask=0x0ffff8, exact=0x03cd08) */
    if ((op & 0x0ffff8U) == 0x03cd08U) {
        return f32_to_u32((float)ADD_SRC(s0_idx));
    }

    /* +FLOGD.f32 (mask=0x0ffff8, exact=0x066340) — log2(a1)/(a1-1) table seed */
    if ((op & 0x0ffff8U) == 0x066340U) {
        float v = u32_to_f32(ADD_SRC(s0_idx));
        if (isnan(v) || v < 0.0f) {
            return f32_to_u32(NAN);
        }
        if (v == 0.0f || isinf(v)) {
            return f32_to_u32(INFINITY);
        }
        float a1 = bi_frexpm_f32(v, true, false);
        double d = (double)a1 - 1.0;
        float res = (fabs(d) < 1e-9)
                    ? 1.4426950408889634f
                    : (float)(log1p(d) / (0.69314718055994530942 * d));
        return f32_to_u32(res);
    }

    /* +FSIN_TABLE.u6 (0x067a80) / +FCOS_TABLE.u6 (0x067a88) (mask=0x0fffe0) */
    if ((op & 0x0fffe0U) == 0x067a80U) {
        uint32_t raw = ADD_SRC(s0_idx);
        bool is_cos = ((op >> 3) & 1U) != 0;
        bool offset = ((op >> 4) & 1U) != 0;
        double angle = ((double)(raw & 63U) + (offset ? 0.5 : 0.0)) *
                       (3.14159265358979323846 / 32.0);
        return f32_to_u32(is_cos ? (float)cos(angle) : (float)sin(angle));
    }

    /* +FREXPE.f32.log (mask=0x0fffe0, exact=0x03de20) */
    if ((op & 0x0fffe0U) == 0x03de20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(ADD_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        return bi_frexpe_f32(v, true, false, false);
    }

    /* +FREXPM.f32 (mask=0x0fff20, exact=0x03db20 [.sqrt] / 0x03da20 [.log]) */
    if ((op & 0x0fff20U) == 0x03db20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(ADD_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 6) & 1U, false);
        return f32_to_u32(bi_frexpm_f32(v, false, ((op >> 7) & 1U) != 0));
    }
    if ((op & 0x0fff20U) == 0x03da20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(ADD_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 6) & 1U, (op >> 7) & 1U);
        return f32_to_u32(bi_frexpm_f32(v, true, false));
    }

    /* +FREXPE.f32 (mask=0x0ffea0, exact=0x03dc20 — default & .sqrt, neg0) */
    if ((op & 0x0ffea0U) == 0x03dc20U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(ADD_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        return bi_frexpe_f32(v, false, ((op >> 8) & 1U) != 0,
                             ((op >> 6) & 1U) != 0);
    }

    /* +F16_TO_F32 (mask=0x0ffff0, exact=0x03cd10) */
    if ((op & 0x0ffff0U) == 0x03cd10U) {
    op_add_f16_to_f32:;
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 3) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return f32_to_u32(f16_to_f32(h));
    }

    /* +S16_TO_F32 (mask=0x0fffe8, exact=0x03cce0) */
    if ((op & 0x0fffe8U) == 0x03cce0U) {
        uint32_t v = ADD_SRC(s0_idx);
        int16_t h = ((op >> 4) & 1U) ? (int16_t)(v >> 16) : (int16_t)v;
        return f32_to_u32((float)h);
    }

    /* +U16_TO_F32 (mask=0x0fffe8, exact=0x03cce8) */
    if ((op & 0x0fffe8U) == 0x03cce8U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 4) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return f32_to_u32((float)h);
    }

    /* +S16_TO_S32 (mask=0x0fffe8, exact=0x03ccc0) */
    if ((op & 0x0fffe8U) == 0x03ccc0U) {
        uint32_t v = ADD_SRC(s0_idx);
        int16_t h = ((op >> 4) & 1U) ? (int16_t)(v >> 16) : (int16_t)v;
        return (uint32_t)(int32_t)h;
    }

    /* +U16_TO_U32 (mask=0x0fffe8, exact=0x03ccc8) */
    if ((op & 0x0fffe8U) == 0x03ccc8U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 4) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return (uint32_t)h;
    }

    /* +F16_TO_S32.1 (mask=0x0fffd8, exact=0x03cc40) — RTNA */
    if ((op & 0x0fffd8U) == 0x03cc40U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 5) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return (uint32_t)bi_f32_to_s32(f16_to_f32(h), 4);
    }

    /* +F16_TO_U32.1 (mask=0x0fffd8, exact=0x03cc48) — RTNA */
    if ((op & 0x0fffd8U) == 0x03cc48U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 5) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return bi_f32_to_u32(f16_to_f32(h), 4);
    }

    /* +F32_TO_S32.0 (mask=0x0fffc8, exact=0x03c980) */
    if ((op & 0x0fffc8U) == 0x03c980U) {
        return (uint32_t)bi_f32_to_s32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 3U);
    }

    /* +F32_TO_U32.0 (mask=0x0fffc8, exact=0x03c988) */
    if ((op & 0x0fffc8U) == 0x03c988U) {
        return bi_f32_to_u32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 3U);
    }

    /* +S32_TO_F32.0 (mask=0x0fffc8, exact=0x03cbc0) */
    if ((op & 0x0fffc8U) == 0x03cbc0U) {
        return f32_to_u32((float)(int32_t)ADD_SRC(s0_idx));
    }

    /* +U32_TO_F32.0 (mask=0x0fffc8, exact=0x03cbc8) */
    if ((op & 0x0fffc8U) == 0x03cbc8U) {
        return f32_to_u32((float)ADD_SRC(s0_idx));
    }

    /* +S8_TO_F32 (mask=0x0fffc8, exact=0x03cb80) */
    if ((op & 0x0fffc8U) == 0x03cb80U) {
        uint32_t v = ADD_SRC(s0_idx);
        int8_t b = (int8_t)((v >> (((op >> 4) & 3U) * 8)) & 0xffU);
        return f32_to_u32((float)b);
    }

    /* +U8_TO_F32 (mask=0x0fffc8, exact=0x03cb88) */
    if ((op & 0x0fffc8U) == 0x03cb88U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint8_t b = (uint8_t)((v >> (((op >> 4) & 3U) * 8)) & 0xffU);
        return f32_to_u32((float)b);
    }

    /* +S8_TO_S32 (mask=0x0fffc8, exact=0x03cb40) */
    if ((op & 0x0fffc8U) == 0x03cb40U) {
        uint32_t v = ADD_SRC(s0_idx);
        return (uint32_t)(int32_t)(int8_t)((v >> (((op >> 4) & 3U) * 8)) & 0xffU);
    }

    /* +U8_TO_U32 (mask=0x0fffc8, exact=0x03cb48) */
    if ((op & 0x0fffc8U) == 0x03cb48U) {
        uint32_t v = ADD_SRC(s0_idx);
        return (v >> (((op >> 4) & 3U) * 8)) & 0xffU;
    }

    /* +SWZ.v2i16 (mask=0x0fffc8, exact=0x03d948) */
    if ((op & 0x0fffc8U) == 0x03d948U) {
    op_add_swz_v2i16:;
        uint16_t lo, hi;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 4) & 3U, &lo, &hi);
        return (uint32_t)lo | ((uint32_t)hi << 16);
    }

    /* +QUIET.v2f16 (mask=0x0fffc8, exact=0x03d900) */
    if ((op & 0x0fffc8U) == 0x03d900U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 4) & 3U, false, false, &lo, &hi);
        return bi_pack_v2f16(lo, hi);
    }

    /* +IABS.v2s16 (mask=0x0fffc8, exact=0x03de88) */
    if ((op & 0x0fffc8U) == 0x03de88U) {
        uint16_t a, b;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 4) & 3U, &a, &b);
        int16_t sa = (int16_t)a, sb = (int16_t)b;
        uint16_t ra = (sa < 0) ? (uint16_t)(-sa) : (uint16_t)sa;
        uint16_t rb = (sb < 0) ? (uint16_t)(-sb) : (uint16_t)sb;
        return (uint32_t)ra | ((uint32_t)rb << 16);
    }

    /* +V2F16_TO_V2S16.1 (mask=0x0fffc8, exact=0x03ca80) */
    if ((op & 0x0fffc8U) == 0x03ca80U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 4) & 3U, false, false, &lo, &hi);
        return (uint32_t)(uint16_t)bi_f32_to_s16(lo, 4) |
               ((uint32_t)(uint16_t)bi_f32_to_s16(hi, 4) << 16);
    }

    /* +V2F16_TO_V2U16.1 (mask=0x0fffc8, exact=0x03ca88) */
    if ((op & 0x0fffc8U) == 0x03ca88U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 4) & 3U, false, false, &lo, &hi);
        return (uint32_t)bi_f32_to_u16(lo, 4) |
               ((uint32_t)bi_f32_to_u16(hi, 4) << 16);
    }

    /* +V2S16_TO_V2F16.1 (mask=0x0fffc8, exact=0x03cb00) */
    if ((op & 0x0fffc8U) == 0x03cb00U) {
        uint16_t lo, hi;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 4) & 3U, &lo, &hi);
        return bi_pack_v2f16((float)(int16_t)lo, (float)(int16_t)hi);
    }

    /* +V2U16_TO_V2F16.1 (mask=0x0fffc8, exact=0x03cb08) */
    if ((op & 0x0fffc8U) == 0x03cb08U) {
        uint16_t lo, hi;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 4) & 3U, &lo, &hi);
        return bi_pack_v2f16((float)lo, (float)hi);
    }

    /* +FADD.f32.1 (mask=0x0fffc0, exact=0x075200) */
    if ((op & 0x0fffc0U) == 0x075200U) {
        return f32_to_u32(u32_to_f32(ADD_SRC(s0_idx)) + u32_to_f32(ADD_SRC(s1_idx)));
    }

    /* +FEXP.f32 (mask=0x0fffc0, exact=0x066ac0) */
    if ((op & 0x0fffc0U) == 0x066ac0U) {
        int32_t fixed = (int32_t)ADD_SRC(s0_idx);
        float scale_chk = u32_to_f32(ADD_SRC(s1_idx));
        if (isnan(scale_chk)) {
            return f32_to_u32(scale_chk);
        }
        return f32_to_u32(exp2f((float)fixed * (1.0f / 16777216.0f)));
    }

    /* +FRCP_APPROX.f32.0 (mask=0x0fffc0, exact=0x067000) */
    if ((op & 0x0fffc0U) == 0x067000U) {
        float v = bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / v);
    }

    /* +FRSQ_APPROX.f32.0 (mask=0x0fffc0, exact=0x067100) */
    if ((op & 0x0fffc0U) == 0x067100U) {
        float v = bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / sqrtf(v));
    }

    /* +SWZ.v4i8 (mask=0x0fffc0, exact=0x03df40) */
    if ((op & 0x0fffc0U) == 0x03df40U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint8_t b[4] = {
            (uint8_t)(v & 0xffU), (uint8_t)((v >> 8) & 0xffU),
            (uint8_t)((v >> 16) & 0xffU), (uint8_t)((v >> 24) & 0xffU)
        };
        static const uint8_t swz4[8][4] = {
            {0,0,0,0}, {1,1,1,1}, {2,2,2,2}, {3,3,3,3},
            {0,0,1,1}, {2,2,3,3}, {1,0,3,2}, {3,2,1,0},
        };
        const uint8_t *p = swz4[(op >> 3) & 7U];
        return (uint32_t)b[p[0]] | ((uint32_t)b[p[1]] << 8) |
               ((uint32_t)b[p[2]] << 16) | ((uint32_t)b[p[3]] << 24);
    }

    /* +FRCP.f32 (mask=0x0fffa0, exact=0x066000) */
    if ((op & 0x0fffa0U) == 0x066000U) {
        float v = bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / v);
    }

    /* +FRSQ.f32 (mask=0x0fffa0, exact=0x066100) */
    if ((op & 0x0fffa0U) == 0x066100U) {
        float v = bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / sqrtf(v));
    }

    /* +F16_TO_S32.0 (mask=0x0fff48, exact=0x03c500) */
    if ((op & 0x0fff48U) == 0x03c500U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 7) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return (uint32_t)bi_f32_to_s32(f16_to_f32(h), (op >> 4) & 3U);
    }

    /* +F16_TO_U32.0 (mask=0x0fff48, exact=0x03c508) */
    if ((op & 0x0fff48U) == 0x03c508U) {
        uint32_t v = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 7) & 1U) ? (uint16_t)(v >> 16) : (uint16_t)v;
        return bi_f32_to_u32(f16_to_f32(h), (op >> 4) & 3U);
    }

    /* +FRCP_APPROX.f32.1 (mask=0x0fff40, exact=0x067040) */
    if ((op & 0x0fff40U) == 0x067040U) {
        uint32_t raw = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 7) & 1U) ? (uint16_t)(raw >> 16) : (uint16_t)raw;
        float v = bi_mod_f32(f16_to_f32(h), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / v);
    }

    /* +FRSQ_APPROX.f32.1 (mask=0x0fff40, exact=0x067140) */
    if ((op & 0x0fff40U) == 0x067140U) {
        uint32_t raw = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 7) & 1U) ? (uint16_t)(raw >> 16) : (uint16_t)raw;
        float v = bi_mod_f32(f16_to_f32(h), (op >> 4) & 1U, (op >> 3) & 1U);
        return f32_to_u32(1.0f / sqrtf(v));
    }

    /* +V2F16_TO_V2S16.0 (mask=0x0fff08, exact=0x03c200) */
    if ((op & 0x0fff08U) == 0x03c200U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 6) & 3U, false, false, &lo, &hi);
        unsigned rm = (op >> 4) & 3U;
        return (uint32_t)(uint16_t)bi_f32_to_s16(lo, rm) |
               ((uint32_t)(uint16_t)bi_f32_to_s16(hi, rm) << 16);
    }

    /* +V2F16_TO_V2U16.0 (mask=0x0fff08, exact=0x03c208) */
    if ((op & 0x0fff08U) == 0x03c208U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 6) & 3U, false, false, &lo, &hi);
        unsigned rm = (op >> 4) & 3U;
        return (uint32_t)bi_f32_to_u16(lo, rm) |
               ((uint32_t)bi_f32_to_u16(hi, rm) << 16);
    }

    /* +V2S16_TO_V2F16.0 (mask=0x0fff08, exact=0x03c600) */
    if ((op & 0x0fff08U) == 0x03c600U) {
        uint16_t lo, hi;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 6) & 3U, &lo, &hi);
        return bi_pack_v2f16((float)(int16_t)lo, (float)(int16_t)hi);
    }

    /* +V2U16_TO_V2F16.0 (mask=0x0fff08, exact=0x03c608) */
    if ((op & 0x0fff08U) == 0x03c608U) {
        uint16_t lo, hi;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 6) & 3U, &lo, &hi);
        return bi_pack_v2f16((float)lo, (float)hi);
    }

    /* +V2S8_TO_V2F16 (mask=0x0fff08, exact=0x03c800) */
    if ((op & 0x0fff08U) == 0x03c800U) {
        uint32_t v = ADD_SRC(s0_idx);
        unsigned sw = (op >> 4) & 0xfU;
        int8_t b0 = (int8_t)((v >> ((sw & 3U) * 8)) & 0xffU);
        int8_t b1 = (int8_t)((v >> (((sw >> 2) & 3U) * 8)) & 0xffU);
        return bi_pack_v2f16((float)b0, (float)b1);
    }

    /* +V2U8_TO_V2F16 (mask=0x0fff08, exact=0x03c808) */
    if ((op & 0x0fff08U) == 0x03c808U) {
        uint32_t v = ADD_SRC(s0_idx);
        unsigned sw = (op >> 4) & 0xfU;
        uint8_t b0 = (uint8_t)((v >> ((sw & 3U) * 8)) & 0xffU);
        uint8_t b1 = (uint8_t)((v >> (((sw >> 2) & 3U) * 8)) & 0xffU);
        return bi_pack_v2f16((float)b0, (float)b1);
    }

    /* +V2S8_TO_V2S16 (mask=0x0fff08, exact=0x03c700) */
    if ((op & 0x0fff08U) == 0x03c700U) {
        uint32_t v = ADD_SRC(s0_idx);
        unsigned sw = (op >> 4) & 0xfU;
        int16_t b0 = (int8_t)((v >> ((sw & 3U) * 8)) & 0xffU);
        int16_t b1 = (int8_t)((v >> (((sw >> 2) & 3U) * 8)) & 0xffU);
        return (uint32_t)(uint16_t)b0 | ((uint32_t)(uint16_t)b1 << 16);
    }

    /* +V2U8_TO_V2U16 (mask=0x0fff08, exact=0x03c708) */
    if ((op & 0x0fff08U) == 0x03c708U) {
        uint32_t v = ADD_SRC(s0_idx);
        unsigned sw = (op >> 4) & 0xfU;
        uint16_t b0 = (uint8_t)((v >> ((sw & 3U) * 8)) & 0xffU);
        uint16_t b1 = (uint8_t)((v >> (((sw >> 2) & 3U) * 8)) & 0xffU);
        return (uint32_t)b0 | ((uint32_t)b1 << 16);
    }

    /* +ATEST (mask=0x0fff00, exact=0x0c8f00) */
    if ((op & 0x0fff00U) == 0x0c8f00U) {
    op_add_atest:;
        uint32_t cov = ADD_SRC(s0_idx);
        unsigned w1  = (op >> 6) & 3U;
        float alpha  = bi_widen_f32(ADD_SRC(s1_idx), (w1 >= 2) ? (uint8_t)(w1 - 1) : 0);

        if (rsd) {
            /* Stencil Mask, Misc is Renderer State word 9 (v7.xml:836-848, 886) */
            bool a2c = ((rsd[9] >> 17) & 1U) != 0;
            bool a2c_inv = ((rsd[9] >> 18) & 1U) != 0;
            if (a2c) {
                bool zero = (alpha <= 0.0f);
                if (a2c_inv ? !zero : zero) {
                    cov = 0;
                }
            }
            unsigned afunc = (rsd[9] >> 21) & 7U;
            /* In GLES 2/3, Alpha test compare is unused (0 or 7=Always); only test 1..6 */
            if (afunc >= 1 && afunc <= 6) {
                float ref = u32_to_f32(ctx->atest_datum);
                bool pass = true;
                switch (afunc) {
                case 1: pass = (alpha < ref); break;  /* Less */
                case 2: pass = (alpha == ref); break; /* Equal */
                case 3: pass = (alpha <= ref); break; /* Lequal */
                case 4: pass = (alpha > ref); break;  /* Greater */
                case 5: pass = (alpha != ref); break; /* NotEqual */
                case 6: pass = (alpha >= ref); break; /* Gequal */
                default: pass = true; break;
                }
                if (!pass) {
                    cov = 0;
                }
            }
        }

        if (sr < 64) {
            r[sr] = cov;
        }
        if (cl->td && cov == 0) {
            ctx->discarded = true;
            cf->returned = true;
        }
        return cov;
    }

    /* +MKVEC.v2i16 (mask=0x0fff00, exact=0x075300) */
    if ((op & 0x0fff00U) == 0x075300U) {
    op_add_mkvec_v2i16:;
        uint32_t v0 = ADD_SRC(s0_idx);
        uint32_t v1 = ADD_SRC(s1_idx);
        uint16_t h0 = ((op >> 6) & 1U) ? (uint16_t)(v0 >> 16) : (uint16_t)v0;
        uint16_t h1 = ((op >> 7) & 1U) ? (uint16_t)(v1 >> 16) : (uint16_t)v1;
        return (uint32_t)h0 | ((uint32_t)h1 << 16);
    }

    /* +FRCP.f16 (mask=0x0ffec0, exact=0x067080) */
    if ((op & 0x0ffec0U) == 0x067080U) {
        uint32_t raw = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 8) & 1U) ? (uint16_t)(raw >> 16) : (uint16_t)raw;
        float v = bi_mod_f32(f16_to_f32(h), (op >> 4) & 1U, (op >> 3) & 1U);
        uint16_t res = f32_to_f16(1.0f / v);
        return (uint32_t)res | ((uint32_t)res << 16);
    }

    /* +FRSQ.f16 (mask=0x0ffec0, exact=0x067280) */
    if ((op & 0x0ffec0U) == 0x067280U) {
        uint32_t raw = ADD_SRC(s0_idx);
        uint16_t h = ((op >> 8) & 1U) ? (uint16_t)(raw >> 16) : (uint16_t)raw;
        float v = bi_mod_f32(f16_to_f32(h), (op >> 4) & 1U, (op >> 3) & 1U);
        uint16_t res = f32_to_f16(1.0f / sqrtf(v));
        return (uint32_t)res | ((uint32_t)res << 16);
    }

    /* +IADD.s32.0 / +IADD.u32.0 (mask=0x0ffe40, exact=0x0bc600) */
    if ((op & 0x0ffe40U) == 0x0bc600U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx);
        return is_u ? bi_iadd_sat_u32(a, b, sat)
                    : bi_iadd_sat_s32((int32_t)a, (int32_t)b, sat);
    }

    /* +ISUB.s32.0 / +ISUB.u32.0 (mask=0x0ffe40, exact=0x0bd600) */
    if ((op & 0x0ffe40U) == 0x0bd600U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx);
        return is_u ? bi_isub_sat_u32(a, b, sat)
                    : bi_isub_sat_s32((int32_t)a, (int32_t)b, sat);
    }

    /* +JUMP (0x06fe34), +BRANCH_NO_DIVERG (0x06fa34), +BRANCH_DIVERG (0x06f83c) */
    if ((op & 0x0ffe3fU) == 0x06fe34U ||
        (op & 0x0ffe3fU) == 0x06fa34U ||
        (op & 0x0ffe3fU) == 0x06f83cU) {
        uint32_t target_lo = ADD_SRC(s2_idx);
        if (target_lo == 0) {
            cf->returned = true;
        } else {
            cf->branched = true;
            cf->branch_target_lo = target_lo;
        }
        return 0;
    }

    /* +BLEND (mask=0x0ffe00, exact=0x0ca800) */
    if ((op & 0x0ffe00U) == 0x0ca800U) {
    op_add_blend:;
        uint32_t cov    = ADD_SRC(s0_idx);
        uint32_t desc_w2 = ADD_SRC(s1_idx);
        uint32_t desc_w3 = ADD_SRC(s2_idx);

        /* Determine RT index from FAU blend_descriptor_0..7 or descriptor */
        unsigned rt_idx = 0;
        if (tup->fau_idx >= 8 && tup->fau_idx <= 15) {
            rt_idx = tup->fau_idx - 8U;
        } else if (((desc_w2 >> 16) & 0xfU) < MALI_MAX_RTS) {
            rt_idx = (desc_w2 >> 16) & 0xfU;
        }
        if (rt_idx >= MALI_MAX_RTS) {
            rt_idx = 0;
        }

        if (cov == 0) {
            return 0;
        }

        /* Read full 16-byte Blend descriptor (preloaded per draw when available).
         * Inside a blend shader (depth > 0), honor the (desc_w2, desc_w3) operands
         * passed directly to +BLEND instead of re-reading the draw's mode=0 desc! */
        uint32_t bdesc[4] = { 0, 0, desc_w2, desc_w3 };
        if (depth == 0) {
            if (ctx->blend_descs_valid) {
                memcpy(bdesc, ctx->blend_descs[rt_idx], sizeof(bdesc));
            } else if (ctx->blend_descs_va) {
                mt6768_mali_va_read(ctx->mali, ctx->as_nr,
                                    ctx->blend_descs_va + (uint64_t)rt_idx * 16ULL,
                                    bdesc, sizeof(bdesc));
            }
        } else {
            if (ctx->blend_descs_valid) {
                bdesc[0] = ctx->blend_descs[rt_idx][0];
                bdesc[1] = ctx->blend_descs[rt_idx][1];
            }
        }
        uint32_t mode = bdesc[2] & 3U;

        if (mode == 3) {
            /* Off */
            return 0;
        }

        /* Mode 0: Blend Shader (never recurse into same shader PC) */
        if (mode == 0 && depth < BIFROST_MAX_BLEND_DEPTH) {
            uint32_t pc_lo = bdesc[3] & ~0xfU;
            static uint32_t g_bsh_log;
            if (__atomic_fetch_add(&g_bsh_log, 1, __ATOMIC_RELAXED) < 20) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-bifrost: BLEND_SHADER d=%u rt=%u sh=0x%" PRIx64
                              " dw=[%08x,%08x] bd=[%08x,%08x,%08x,%08x] sr=%u r=[%08x,%08x,%08x,%08x]\n",
                              depth, rt_idx, shader_va, desc_w2, desc_w3,
                              bdesc[0], bdesc[1], bdesc[2], bdesc[3],
                              sr, r[sr], r[(sr+1)&63], r[(sr+2)&63], r[(sr+3)&63]);
            }
            if (pc_lo != 0 && (depth == 0 || pc_lo != (uint32_t)(shader_va & ~0xfULL))) {
                uint64_t blend_pc = (shader_va & ~0xffffffffULL) | (uint64_t)pc_lo;
                uint32_t bregs[64];
                memset(bregs, 0, sizeof(bregs));
                for (unsigned k = 0; k < 4 && sr + k < 64; k++) {
                    bregs[k] = r[sr + k];
                }
                bregs[48] = 0; /* return address = 0 terminates blend shader */
                bregs[60] = cov;
                bregs[61] = cov;
                if (bi_exec_shader_internal(ctx, blend_pc, true, NULL,
                                            bregs, depth + 1) &&
                    ctx->out_rt_written[rt_idx]) {
                    return 0;
                }
            }
        }

        /* Mode 1/2 (Opaque / Fixed-Function) or terminal store from Blend Shader */
        unsigned reg_fmt = (mode == 0) ? 1U : ((bdesc[3] >> 24) & 7U);
        float src_rgba[4];
        bi_unpack_src_rgba(r, sr, reg_fmt, src_rgba);

        if (depth > 0 && mode == 1) {
            ctx->out_rt_rgba8[rt_idx] = bi_pack_rgba8_f32(src_rgba);
            ctx->out_rt_written[rt_idx] = true;
            return 0;
        }

        uint32_t dst_rgba8 = 0;
        if (ctx->rt_rgba[rt_idx] &&
            ctx->px < ctx->fb_width && ctx->py < ctx->fb_height) {
            dst_rgba8 = ctx->rt_rgba[rt_idx][ctx->py * ctx->fb_width + ctx->px];
        }

        mali_mem_blend_rt(ctx, rt_idx, src_rgba, dst_rgba8,
                          &ctx->out_rt_rgba8[rt_idx]);
        ctx->out_rt_written[rt_idx] = true;
        return 0;
    }

    /* +LDEXP.f32 (mask=0x0ffe00, exact=0x074c00) */
    if ((op & 0x0ffe00U) == 0x074c00U) {
        return f32_to_u32(ldexpf(u32_to_f32(ADD_SRC(s0_idx)), (int32_t)ADD_SRC(s1_idx)));
    }

    /* +LDEXP.v2f16 (mask=0x0ffe00, exact=0x074e00) */
    if ((op & 0x0ffe00U) == 0x074e00U) {
        float a0, a1;
        bi_unpack_v2f16(ADD_SRC(s0_idx), 2, false, false, &a0, &a1);
        uint32_t e = ADD_SRC(s1_idx);
        return bi_pack_v2f16(ldexpf(a0, (int16_t)(e & 0xffffU)),
                             ldexpf(a1, (int16_t)(e >> 16)));
    }

    /* +LEA_ATTR.1 (mask=0x0ffe00, exact=0x0c8400, register_format=auto) */
    if ((op & 0x0ffe00U) == 0x0c8400U) {
        uint32_t tmp[3] = { 0 };
        mali_raster_lea_attr(ctx, ADD_SRC(s2_idx), ADD_SRC(s0_idx), ADD_SRC(s1_idx),
                             MALI_REGFMT_AUTO, tmp);
        for (unsigned k = 0; k < 3 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +LOAD.{i32.0,i64,i96,i128} (mask=0x0ffe00) */
    if ((op & 0x0ffe00U) == 0x060c00U ||
        (op & 0x0ffe00U) == 0x060e00U ||
        (op & 0x0ffe00U) == 0x065400U ||
        (op & 0x0ffe00U) == 0x061000U) {
        unsigned seg = (op >> 6) & 7U;
        unsigned nwords = 1;
        switch (op & 0x0ffe00U) {
        case 0x060c00U: nwords = 1; break;
        case 0x060e00U: nwords = 2; break;
        case 0x065400U: nwords = 3; break;
        case 0x061000U: nwords = 4; break;
        }
        uint64_t va = 0;
        uint32_t tmp[4] = { 0 };
        if (bi_resolve_mem_addr(ctx, seg, ADD_SRC(s0_idx), ADD_SRC(s1_idx), &va)) {
            mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, tmp, nwords * 4U);
        }
        for (unsigned k = 0; k < nwords && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +STORE.{i8,i16,i32,i64,i96,i128} (mask=0x0ffe00) */
    if ((op & 0x0ffe00U) == 0x062000U ||
        (op & 0x0ffe00U) == 0x062800U ||
        (op & 0x0ffe00U) == 0x062c00U ||
        (op & 0x0ffe00U) == 0x062e00U ||
        (op & 0x0ffe00U) == 0x065c00U ||
        (op & 0x0ffe00U) == 0x061200U) {
        unsigned seg = (op >> 6) & 7U;
        unsigned nbytes = 4;
        switch (op & 0x0ffe00U) {
        case 0x062000U: nbytes = 1; break;
        case 0x062800U: nbytes = 2; break;
        case 0x062c00U: nbytes = 4; break;
        case 0x062e00U: nbytes = 8; break;
        case 0x065c00U: nbytes = 12; break;
        case 0x061200U: nbytes = 16; break;
        }
        uint64_t va = 0;
        if (bi_resolve_mem_addr(ctx, seg, ADD_SRC(s0_idx), ADD_SRC(s1_idx), &va)) {
            uint32_t tmp[4] = { 0 };
            for (unsigned k = 0; k < 4 && sr + k < 64; k++) {
                tmp[k] = r[sr + k];
            }
            mt6768_mali_va_write(ctx->mali, ctx->as_nr, va, tmp, nbytes);
        }
        return 0;
    }

    /* +VAR_TEX.f32 (0x0ca000) / +VAR_TEX.f16 (0x0ca100) (mask=0x0ffd00) */
    if ((op & 0x0ffd00U) == 0x0ca000U || (op & 0x0ffd00U) == 0x0ca100U) {
    op_add_var_tex:;
        bool is_f16 = ((op >> 8) & 1U) != 0;
        unsigned var_idx = op & 7U;
        unsigned tex_idx = (op >> 3) & 3U;
        float u = 0.0f, v = 0.0f;
        if (var_idx < MALI_MAX_VARYINGS) {
            u = ctx->var_interp[var_idx][0];
            v = ctx->var_interp[var_idx][1];
        }
        float rgba[4] = { 0 };
        mali_mem_sample_tex2d(ctx, tex_idx, tex_idx, u, v, 0.0f, rgba);
        bi_pack_tex_result(r, sr, rgba, is_f16, 0, 0xfU);
        return 0;
    }

    /* +LD_VAR_FLAT.1 (mask=0x0ffcc0, exact=0x0cf8c0) */
    if ((op & 0x0ffcc0U) == 0x0cf8c0U) {
        unsigned var_idx = ADD_SRC(s1_idx);
        unsigned vecsize = (op >> 8) & 3U;
        uint32_t tmp[4];
        for (unsigned k = 0; k < 4; k++) {
            tmp[k] = (sr + k < 64) ? r[sr + k] : 0;
        }
        mali_raster_load_var(ctx, var_idx, true, vecsize, MALI_REGFMT_AUTO, tmp);
        for (unsigned k = 0; k < 4 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +IADD.s32.1 / +IADD.u32.1 (mask=0x0ffc40, exact=0x0bec00) — widen1 h0/h1 */
    if ((op & 0x0ffc40U) == 0x0bec00U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx);
        uint32_t b_raw = ADD_SRC(s1_idx);
        uint16_t bh = ((op >> 9) & 1U) ? (uint16_t)(b_raw >> 16) : (uint16_t)b_raw;
        return is_u ? bi_iadd_sat_u32(a, (uint32_t)bh, sat)
                    : bi_iadd_sat_s32((int32_t)a, (int32_t)(int16_t)bh, sat);
    }

    /* +ISUB.s32.1 / +ISUB.u32.1 (mask=0x0ffc40, exact=0x0bfc00) — widen1 h0/h1 */
    if ((op & 0x0ffc40U) == 0x0bfc00U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx);
        uint32_t b_raw = ADD_SRC(s1_idx);
        uint16_t bh = ((op >> 9) & 1U) ? (uint16_t)(b_raw >> 16) : (uint16_t)b_raw;
        return is_u ? bi_isub_sat_u32(a, (uint32_t)bh, sat)
                    : bi_isub_sat_s32((int32_t)a, (int32_t)(int16_t)bh, sat);
    }

    /* +LD_VAR_FLAT_IMM.1 (mask=0x0ffc00, exact=0x0cf800) */
    if ((op & 0x0ffc00U) == 0x0cf800U) {
    op_add_ld_var_flat_imm1:;
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        uint32_t tmp[4];
        for (unsigned k = 0; k < 4; k++) {
            tmp[k] = (sr + k < 64) ? r[sr + k] : 0;
        }
        mali_raster_load_var(ctx, var_idx, true, vecsize, MALI_REGFMT_AUTO, tmp);
        for (unsigned k = 0; k < 4 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +LEA_ATTR_IMM.1 (mask=0x0ffc00, exact=0x0c8000, register_format=auto) */
    if ((op & 0x0ffc00U) == 0x0c8000U) {
        unsigned attr_idx = (op >> 6) & 0xfU;
        uint32_t tmp[3] = { 0 };
        mali_raster_lea_attr(ctx, attr_idx, ADD_SRC(s0_idx), ADD_SRC(s1_idx),
                             MALI_REGFMT_AUTO, tmp);
        for (unsigned k = 0; k < 3 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +LOAD.i16.0/.1/.2 & +LOAD.i32.1 & +LOAD.i8.2/.3 (mask=0x0ffc00) */
    if ((op & 0x0ffc00U) == 0x060800U || (op & 0x0ffc00U) == 0x063000U ||
        (op & 0x0ffc00U) == 0x061800U || (op & 0x0ffc00U) == 0x061c00U ||
        (op & 0x0ffc00U) == 0x063400U || (op & 0x0ffc00U) == 0x061400U) {
        unsigned seg = (op >> 6) & 7U;
        uint64_t va = 0;
        uint32_t masked = op & 0x0ffc00U;
        if (bi_resolve_mem_addr(ctx, seg, ADD_SRC(s0_idx), ADD_SRC(s1_idx), &va)) {
            if (masked == 0x061c00U) {
                uint32_t v = 0;
                mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, &v, 4);
                if (sr < 64) {
                    r[sr] = v;
                }
                if (sr + 1 < 64) {
                    r[sr + 1] = ((op >> 9) & 1U) ? 0U : (((int32_t)v < 0) ? 0xffffffffU : 0U);
                }
            } else if (masked == 0x060800U || masked == 0x063000U || masked == 0x061800U) {
                uint16_t v = 0;
                mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, &v, 2);
                if (masked == 0x060800U && sr < 64) {
                    if ((op >> 9) & 1U) {
                        r[sr] = (r[sr] & 0x0000ffffU) | ((uint32_t)v << 16);
                    } else {
                        r[sr] = (r[sr] & 0xffff0000U) | (uint32_t)v;
                    }
                } else if (sr < 64) {
                    bool zext = ((op >> 9) & 1U) != 0;
                    r[sr] = zext ? (uint32_t)v : (uint32_t)(int32_t)(int16_t)v;
                    if (masked == 0x061800U && sr + 1 < 64) {
                        r[sr + 1] = (!zext && (int16_t)v < 0) ? 0xffffffffU : 0U;
                    }
                }
            } else {
                uint8_t v = 0;
                mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, &v, 1);
                if (sr < 64) {
                    bool zext = ((op >> 9) & 1U) != 0;
                    r[sr] = zext ? (uint32_t)v : (uint32_t)(int32_t)(int8_t)v;
                    if (masked == 0x061400U && sr + 1 < 64) {
                        r[sr + 1] = (!zext && (int8_t)v < 0) ? 0xffffffffU : 0U;
                    }
                }
            }
        }
        return 0;
    }

    /* +MUX.v4i8 (mask=0x0ffc00, exact=0x074800) */
    if ((op & 0x0ffc00U) == 0x074800U) {
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx), c = ADD_SRC(s2_idx);
        bool zmode = ((op >> 9) & 1U) != 0;
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) {
            uint8_t ck = (uint8_t)(c >> (k * 8));
            bool sel = zmode ? (ck == 0) : ((int8_t)ck < 0);
            uint8_t v = (uint8_t)((sel ? a : b) >> (k * 8));
            out |= (uint32_t)v << (k * 8);
        }
        return out;
    }

    /* +TEXC (mask=0x0ffc00, exact=0x0d7000) */
    if ((op & 0x0ffc00U) == 0x0d7000U) {
    op_add_texc:;
        uint32_t raw_s0 = ADD_SRC(s0_idx);
        uint32_t raw_s1 = ADD_SRC(s1_idx);
        uint32_t desc   = ADD_SRC(s2_idx);
        bool imm_idx = ((desc >> 11) & 1U) != 0;

        if (!imm_idx && ((desc >> 2) & 3U) == 1U) {
            /* Dual texturing */
            float u = u32_to_f32(raw_s0);
            float v = u32_to_f32(raw_s1);
            unsigned samp0 = desc & 3U;
            unsigned tex0  = (desc >> 4) & 3U;
            unsigned samp1 = (desc >> 6) & 3U;
            unsigned tex1  = (desc >> 8) & 3U;
            unsigned sr1   = (desc >> 12) & 0x3fU;
            unsigned fmt1  = (desc >> 18) & 7U;
            unsigned mask1 = (desc >> 21) & 0xfU;
            unsigned fmt0  = (desc >> 25) & 7U;
            unsigned mask0 = (desc >> 28) & 0xfU;
            float rgba0[4] = { 0 }, rgba1[4] = { 0 };
            mali_mem_sample_tex2d(ctx, tex0, samp0, u, v, 0.0f, rgba0);
            mali_mem_sample_tex2d(ctx, tex1, samp1, u, v, 0.0f, rgba1);
            bi_pack_tex_result(r, sr, rgba0, fmt0 < 4, fmt0 & 3U, mask0);
            bi_pack_tex_result(r, sr1, rgba1, fmt1 < 4, fmt1 & 3U, mask1);
        } else {
            /* Single texturing (Mesa bifrost.h: struct bifrost_texture_operation) */
            unsigned tex_op   = (desc >> 12) & 7U; /* 6=FETCH, 7=TEX */
            bool has_offset   = ((desc >> 15) & 1U) != 0;
            bool has_shadow   = ((desc >> 16) & 1U) != 0;
            bool has_array    = ((desc >> 17) & 1U) != 0;
            unsigned dim      = (desc >> 18) & 3U;
            unsigned lod_mode = (desc >> 20) & 7U;
            unsigned fmt      = (desc >> 24) & 0xfU;
            unsigned mask     = (desc >> 28) & 0xfU;
            unsigned tex_idx  = imm_idx ? ((desc >> 4) & 0x7fU) : 0U;
            unsigned samp_idx = imm_idx ? (desc & 0xfU) : 0U;

            /* Walk optional staging registers in Bifrost DREG order */
            unsigned sr_cur = sr;
            if (dim == 3 && !has_array) {
                sr_cur++; /* Z_COORD */
            }
            uint32_t lod_raw = 0;
            bool has_lod_reg = (tex_op == 6 && lod_mode <= 3) ||
                               (tex_op == 7 && (lod_mode == 3 || lod_mode == 4 || lod_mode == 5));
            if (has_lod_reg && sr_cur < 64) {
                lod_raw = r[sr_cur++];
                if (tex_op == 7 && lod_mode == 3) {
                    sr_cur++; /* GRDESC_HI */
                }
            }
            if (has_shadow) {
                sr_cur++; /* SHADOW */
            }
            if (has_array) {
                sr_cur++; /* ARRAY */
            }
            int32_t off_x = 0, off_y = 0;
            if (has_offset && sr_cur < 64) {
                uint32_t off_reg = r[sr_cur++];
                off_x = (int8_t)(off_reg & 0xffU);
                off_y = (int8_t)((off_reg >> 8) & 0xffU);
            }
            if (!imm_idx) {
                unsigned idx_mode = desc & 3U;
                if (idx_mode == 1) {
                    samp_idx = (desc >> 4) & 0xfU;
                    tex_idx  = (sr_cur < 64) ? r[sr_cur++] : 0U;
                } else if (idx_mode == 2) {
                    tex_idx  = (desc >> 4) & 0x7fU;
                    samp_idx = (sr_cur < 64) ? r[sr_cur++] : 0U;
                } else if (idx_mode == 3) {
                    tex_idx  = (sr_cur < 64) ? r[sr_cur++] : 0U;
                    samp_idx = (sr_cur < 64) ? r[sr_cur++] : 0U;
                }
            }

            float rgba[4] = { 0 };
            if (tex_op == 6 && lod_mode <= 3) {
                /* BIFROST_TEX_OP_FETCH (texelFetch): integer (x, y) coords! */
                int32_t ix = (int32_t)raw_s0 + off_x;
                int32_t iy = (int32_t)raw_s1 + off_y;
                uint32_t mip = lod_raw & 0xffffU;
                mali_mem_fetch_tex2d(ctx, tex_idx, ix, iy, mip, rgba);
            } else {
                float u = u32_to_f32(raw_s0);
                float v = u32_to_f32(raw_s1);
                float lod = 0.0f;
                if (tex_op == 7 && lod_mode == 4) {
                    int16_t fp88 = (int16_t)(lod_raw & 0xffffU);
                    lod = (float)fp88 * (1.0f / 256.0f);
                }
                mali_mem_sample_tex2d(ctx, tex_idx, samp_idx, u, v, lod, rgba);
            }
            bool is_f16 = (fmt < 4) || (fmt == 12) || (fmt == 13);
            unsigned clamp_m = (fmt < 8) ? (fmt & 3U) : 0U;
            bi_pack_tex_result(r, sr, rgba, is_f16, clamp_m, mask);
        }
        return 0;
    }

    /* +ICMP.i32 (0x07b300) / +ICMP.s32 (0x07b200) / +ICMP.u32 (0x07b280) (mask=0x0ffb80) */
    if ((op & 0x0ffb80U) == 0x07b300U) {
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx);
        bool cond = ((op >> 6) & 1U) ? (a != b) : (a == b);
        return bi_cmp_result32(cond, ((op >> 10) & 1U) ? 2 : 0);
    }
    if ((op & 0x0ffb80U) == 0x07b200U) {
        int32_t a = (int32_t)ADD_SRC(s0_idx), b = (int32_t)ADD_SRC(s1_idx);
        bool cond = ((op >> 6) & 1U) ? (a >= b) : (a > b);
        return bi_cmp_result32(cond, ((op >> 10) & 1U) ? 2 : 0);
    }
    if ((op & 0x0ffb80U) == 0x07b280U) {
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx);
        bool cond = ((op >> 6) & 1U) ? (a >= b) : (a > b);
        return bi_cmp_result32(cond, ((op >> 10) & 1U) ? 2 : 0);
    }

    /* +FROUND.f32 (mask=0x0ff860, exact=0x03e820) */
    if ((op & 0x0ff860U) == 0x03e820U) {
        unsigned w0 = (op >> 3) & 3U;
        float v = bi_widen_f32(ADD_SRC(s0_idx), (w0 >= 2) ? (uint8_t)(w0 - 1) : 0);
        v = bi_mod_f32(v, (op >> 7) & 1U, (op >> 8) & 1U);
        return f32_to_u32(bi_apply_round(v, (op >> 9) & 3U));
    }

    /* +FROUND.v2f16 (mask=0x0ff860, exact=0x03e800) */
    if ((op & 0x0ff860U) == 0x03e800U) {
        float lo, hi;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 3) & 3U,
                        (op >> 7) & 1U, (op >> 8) & 1U, &lo, &hi);
        unsigned rm = (op >> 9) & 3U;
        return bi_pack_v2f16(bi_apply_round(lo, rm), bi_apply_round(hi, rm));
    }

    /* +IADD.s32.2 / +IADD.u32.2 (mask=0x0ff840, exact=0x0be000) — widen1 b0..b3 */
    if ((op & 0x0ff840U) == 0x0be000U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx);
        uint32_t b_raw = ADD_SRC(s1_idx);
        uint8_t bb = (uint8_t)((b_raw >> (((op >> 9) & 3U) * 8)) & 0xffU);
        return is_u ? bi_iadd_sat_u32(a, (uint32_t)bb, sat)
                    : bi_iadd_sat_s32((int32_t)a, (int32_t)(int8_t)bb, sat);
    }

    /* +ISUB.s32.2 / +ISUB.u32.2 (mask=0x0ff840, exact=0x0bf000) — widen1 b0..b3 */
    if ((op & 0x0ff840U) == 0x0bf000U) {
        bool is_u = ((op >> 7) & 1U) != 0;
        bool sat  = ((op >> 8) & 1U) != 0;
        uint32_t a = ADD_SRC(s0_idx);
        uint32_t b_raw = ADD_SRC(s1_idx);
        uint8_t bb = (uint8_t)((b_raw >> (((op >> 9) & 3U) * 8)) & 0xffU);
        return is_u ? bi_isub_sat_u32(a, (uint32_t)bb, sat)
                    : bi_isub_sat_s32((int32_t)a, (int32_t)(int8_t)bb, sat);
    }

    /* +IADD.v2s16.0/.v2u16.0 (mask=0x0ff840, exact=0x0bc800) */
    if ((op & 0x0ff840U) == 0x0bc800U) {
        uint16_t a0, a1, b0, b1;
        bi_unpack_v2u16(ADD_SRC(s0_idx), ((op >> 10) & 1U) ? 1 : 2, &a0, &a1);
        bi_unpack_v2u16(ADD_SRC(s1_idx), ((op >> 9) & 1U) ? 1 : 2, &b0, &b1);
        return (uint32_t)(uint16_t)(a0 + b0) | ((uint32_t)(uint16_t)(a1 + b1) << 16);
    }

    /* +ISUB.v2s16.0/.v2u16.0 (mask=0x0ff840, exact=0x0bd800) */
    if ((op & 0x0ff840U) == 0x0bd800U) {
        uint16_t a0, a1, b0, b1;
        bi_unpack_v2u16(ADD_SRC(s0_idx), ((op >> 10) & 1U) ? 1 : 2, &a0, &a1);
        bi_unpack_v2u16(ADD_SRC(s1_idx), ((op >> 9) & 1U) ? 1 : 2, &b0, &b1);
        return (uint32_t)(uint16_t)(a0 - b0) | ((uint32_t)(uint16_t)(a1 - b1) << 16);
    }

    /* +DISCARD.f32 (mask=0x0ff800, exact=0x0c8800) */
    if ((op & 0x0ff800U) == 0x0c8800U) {
        unsigned cm = (op >> 6) & 3U; /* 0=eq, 1=ne, 2=lt, 3=le */
        unsigned wm = (op >> 8) & 7U;
        static const uint8_t d_widen[5][2] = {
            { 1, 1 }, { 2, 1 }, { 1, 2 }, { 2, 2 }, { 0, 0 },
        };
        uint8_t w0 = (wm < 5) ? d_widen[wm][0] : 0;
        uint8_t w1 = (wm < 5) ? d_widen[wm][1] : 0;
        float a = bi_widen_f32(ADD_SRC(s0_idx), w0);
        float b = bi_widen_f32(ADD_SRC(s1_idx), w1);
        static const uint8_t cm_map[4] = { 0, 3, 4, 5 }; /* eq, ne, lt, le */
        if (bi_fcmp_eval(a, b, cm_map[cm])) {
            ctx->discarded = true;
            cf->returned = true;
        }
        return 0;
    }

    /* +LD_TILE (mask=0x0ff800, exact=0x0cb000) */
    if ((op & 0x0ff800U) == 0x0cb000U) {
        uint32_t pi   = ADD_SRC(s0_idx);
        uint32_t conv = ADD_SRC(s2_idx);
        unsigned rt   = (pi >> 8) & 0xffU;
        unsigned rfmt = (conv >> 24) & 7U;
        uint32_t pix  = 0;
        if (rt < MALI_MAX_RTS && ctx->rt_rgba[rt] &&
            ctx->px < ctx->fb_width && ctx->py < ctx->fb_height) {
            pix = ctx->rt_rgba[rt][ctx->py * ctx->fb_width + ctx->px];
        }
        float rgba[4] = {
            (float)(pix & 0xffU) * (1.0f / 255.0f),
            (float)((pix >> 8) & 0xffU) * (1.0f / 255.0f),
            (float)((pix >> 16) & 0xffU) * (1.0f / 255.0f),
            (float)((pix >> 24) & 0xffU) * (1.0f / 255.0f),
        };
        bi_pack_tex_result(r, sr, rgba, (rfmt == 0), 0, 0xfU);
        return 0;
    }

    /* +ST_TILE (mask=0x0ff800, exact=0x0cb800) */
    if ((op & 0x0ff800U) == 0x0cb800U) {
        uint32_t pi   = ADD_SRC(s0_idx);
        uint32_t cov  = ADD_SRC(s1_idx);
        uint32_t conv = ADD_SRC(s2_idx);
        unsigned rt   = (pi >> 8) & 0xffU;
        unsigned rfmt = (conv >> 24) & 7U;
        if (cov != 0 && rt < MALI_MAX_RTS) {
            float src_rgba[4];
            bi_unpack_src_rgba(r, sr, rfmt, src_rgba);
            ctx->out_rt_rgba8[rt]   = bi_pack_rgba8_f32(src_rgba);
            ctx->out_rt_written[rt] = true;
        }
        return 0;
    }

    /* +ST_CVT (mask=0x0ff800, exact=0x0c9800) */
    if ((op & 0x0ff800U) == 0x0c9800U) {
        uint64_t addr = ((uint64_t)ADD_SRC(s1_idx) << 32) | (uint64_t)ADD_SRC(s0_idx);
        uint32_t fmt  = ADD_SRC(s2_idx);
        unsigned vecsize = (op >> 9) & 3U;
        uint32_t tmp[4] = { 0 };
        for (unsigned k = 0; k < 4 && sr + k < 64; k++) {
            tmp[k] = r[sr + k];
        }
        mali_raster_st_cvt(ctx, addr, fmt, vecsize, tmp);
        return 0;
    }

    /* +ZS_EMIT (mask=0x0ff800, exact=0x0d7800) */
    if ((op & 0x0ff800U) == 0x0d7800U) {
        if ((op >> 10) & 1U) {
            ctx->frag_z = u32_to_f32(ADD_SRC(s0_idx));
        }
        return ADD_SRC(s2_idx);
    }

    /* +LOAD.i8.0/.1 (mask=0x0ff800, exact=0x060000 / 0x063800) */
    if ((op & 0x0ff800U) == 0x060000U || (op & 0x0ff800U) == 0x063800U) {
        unsigned seg = (op >> 6) & 7U;
        uint64_t va = 0;
        if (bi_resolve_mem_addr(ctx, seg, ADD_SRC(s0_idx), ADD_SRC(s1_idx), &va)) {
            uint8_t b = 0;
            mt6768_mali_va_read(ctx->mali, ctx->as_nr, va, &b, 1);
            if (sr < 64) {
                if ((op & 0x0ff800U) == 0x060000U) {
                    unsigned lane = (op >> 9) & 3U;
                    r[sr] = (r[sr] & ~(0xffU << (lane * 8))) |
                            ((uint32_t)b << (lane * 8));
                } else {
                    bool zext = ((op >> 9) & 1U) != 0;
                    uint16_t h = zext ? (uint16_t)b : (uint16_t)(int16_t)(int8_t)b;
                    if ((op >> 10) & 1U) {
                        r[sr] = (r[sr] & 0x0000ffffU) | ((uint32_t)h << 16);
                    } else {
                        r[sr] = (r[sr] & 0xffff0000U) | (uint32_t)h;
                    }
                }
            }
        }
        return 0;
    }

    /* +MUX.i32 (mask=0x0ff800, exact=0x074000) */
    if ((op & 0x0ff800U) == 0x074000U) {
        uint32_t a = ADD_SRC(s0_idx), b = ADD_SRC(s1_idx), c = ADD_SRC(s2_idx);
        switch ((op >> 9) & 3U) {
        case 0: /* neg */      return ((int32_t)c < 0) ? a : b;
        case 1: /* int_zero */ return (c == 0) ? a : b;
        case 2: /* fp_zero */  return ((c & 0x7fffffffU) == 0) ? a : b;
        default: /* bit */     return (c & a) | (~c & b);
        }
    }

    /* +BRANCHZ.{f32,i32,s32,u32,f16,i16,s16,u16} (mask=0x0ff000, exact=0x06f000) */
    if ((op & 0x0ff000U) == 0x06f000U && ((op >> 4) & 3U) < 3U) {
        unsigned wmode  = (op >> 4) & 3U; /* 0=32b, 1=h1, 2=h0 */
        unsigned bit3   = (op >> 3) & 1U;
        unsigned cmp_hi = (op >> 9) & 7U;
        uint32_t val    = ADD_SRC(s0_idx);
        uint32_t target = ADD_SRC(s2_idx);
        bool take = false;

        if (cmp_hi == 4) {
            /* i32 / i16 eq or ne with 0 */
            uint32_t v = (wmode == 0) ? val :
                         ((wmode == 1) ? (val >> 16) : (val & 0xffffU));
            take = bit3 ? (v == 0) : (v != 0);
        } else if (cmp_hi < 4) {
            static const uint8_t bz_cmp[4] = { BR_C_LT, BR_C_LE, BR_C_GE, BR_C_GT };
            unsigned c = bz_cmp[cmp_hi];
            if (bit3) {
                /* signed */
                int32_t v = (wmode == 0) ? (int32_t)val :
                            (int32_t)(int16_t)((wmode == 1) ? (val >> 16) : (val & 0xffffU));
                take = bi_eval_icmp_s32(v, 0, c);
            } else {
                /* unsigned */
                uint32_t v = (wmode == 0) ? val :
                             ((wmode == 1) ? (val >> 16) : (val & 0xffffU));
                take = bi_eval_icmp_u32(v, 0, c);
            }
        } else {
            /* f32 / f16 compare with 0.0f: cmp_hi in {5,6,7} */
            float f = (wmode == 0) ? u32_to_f32(val) :
                      f16_to_f32((wmode == 1) ? (uint16_t)(val >> 16) : (uint16_t)val);
            static const uint8_t fz_cmp[6] = {
                3, 0, 2, 1, 5, 4 /* 10=ne, 11=eq, 12=ge, 13=gt, 14=le, 15=lt */
            };
            unsigned key = ((cmp_hi << 1) | bit3) - 10U;
            if (key < 6) {
                take = bi_fcmp_eval(f, 0.0f, fz_cmp[key]);
            }
        }

        if (take) {
            if (target == 0) {
                cf->returned = true;
            } else {
                cf->branched = true;
                cf->branch_target_lo = target;
            }
        }
        return 0;
    }

    /* +ICMP.v2i16 (mask=0x0ff000, exact=0x07a000) */
    if ((op & 0x0ff000U) == 0x07a000U) {
        uint16_t a0, a1, b0, b1;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 6) & 3U, &a0, &a1);
        bi_unpack_v2u16(ADD_SRC(s1_idx), (op >> 8) & 3U, &b0, &b1);
        bool ne = ((op >> 11) & 1U) != 0;
        unsigned rt = ((op >> 10) & 1U) ? 2 : 0;
        return (uint32_t)bi_cmp_result16(ne ? (a0 != b0) : (a0 == b0), rt) |
               ((uint32_t)bi_cmp_result16(ne ? (a1 != b1) : (a1 == b1), rt) << 16);
    }

    /* +ICMP.v2s16 (0x078000) / +ICMP.v2u16 (0x078800) (mask=0x0fe800) */
    if ((op & 0x0fe800U) == 0x078000U || (op & 0x0fe800U) == 0x078800U) {
        uint16_t a0, a1, b0, b1;
        bi_unpack_v2u16(ADD_SRC(s0_idx), (op >> 6) & 3U, &a0, &a1);
        bi_unpack_v2u16(ADD_SRC(s1_idx), (op >> 8) & 3U, &b0, &b1);
        bool is_u = ((op >> 11) & 1U) != 0;
        bool ge   = ((op >> 12) & 1U) != 0;
        unsigned rt = ((op >> 10) & 1U) ? 2 : 0;
        bool c0 = is_u ? (ge ? (a0 >= b0) : (a0 > b0))
                       : (ge ? ((int16_t)a0 >= (int16_t)b0) : ((int16_t)a0 > (int16_t)b0));
        bool c1 = is_u ? (ge ? (a1 >= b1) : (a1 > b1))
                       : (ge ? ((int16_t)a1 >= (int16_t)b1) : ((int16_t)a1 > (int16_t)b1));
        return (uint32_t)bi_cmp_result16(c0, rt) |
               ((uint32_t)bi_cmp_result16(c1, rt) << 16);
    }

    /* +LD_ATTR.1 (mask=0x0fe600, exact=0x0c4400) */
    if ((op & 0x0fe600U) == 0x0c4400U) {
        unsigned vecsize = (op >> 11) & 3U;
        bi_load_attr_regs(ctx, r, sr, ADD_SRC(s2_idx), ADD_SRC(s0_idx),
                          ADD_SRC(s1_idx), vecsize, MALI_REGFMT_AUTO);
        return 0;
    }

    /* +LD_ATTR_IMM.1 (mask=0x0fe400, exact=0x0c4000) */
    if ((op & 0x0fe400U) == 0x0c4000U) {
        unsigned attr_idx = (op >> 6) & 0xfU;
        unsigned vecsize  = (op >> 11) & 3U;
        bi_load_attr_regs(ctx, r, sr, attr_idx, ADD_SRC(s0_idx),
                          ADD_SRC(s1_idx), vecsize, MALI_REGFMT_AUTO);
        return 0;
    }

    /* +V2F32_TO_V2F16 (mask=0x0fe000, exact=0x076000) */
    if ((op & 0x0fe000U) == 0x076000U) {
    op_add_v2f32_to_v2f16:;
        bool do_abs = ((op >> 6) & 1U) != 0;
        bool do_neg = ((op >> 7) & 1U) != 0;
        unsigned clamp = (op >> 8) & 3U;
        float a = bi_apply_clamp(bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), do_abs, do_neg), clamp);
        float b = bi_apply_clamp(bi_mod_f32(u32_to_f32(ADD_SRC(s1_idx)), do_abs, do_neg), clamp);
        return bi_pack_v2f16(a, b);
    }

    /* +LEA_ATTR.0 (mask=0x0fc600, exact=0x0c0400, bits[13:11]=register_format) */
    if ((op & 0x0fc600U) == 0x0c0400U) {
        unsigned reg_fmt = (op >> 11) & 7U;
        uint32_t tmp[3] = { 0 };
        mali_raster_lea_attr(ctx, ADD_SRC(s2_idx), ADD_SRC(s0_idx), ADD_SRC(s1_idx),
                             reg_fmt, tmp);
        for (unsigned k = 0; k < 3 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +LEA_ATTR_IMM.0 (mask=0x0fc400, exact=0x0c0000, bits[13:11]=register_format) */
    if ((op & 0x0fc400U) == 0x0c0000U) {
        unsigned attr_idx = (op >> 6) & 0xfU;
        unsigned reg_fmt = (op >> 11) & 7U;
        uint32_t tmp[3] = { 0 };
        mali_raster_lea_attr(ctx, attr_idx, ADD_SRC(s0_idx), ADD_SRC(s1_idx),
                             reg_fmt, tmp);
        for (unsigned k = 0; k < 3 && sr + k < 64; k++) {
            r[sr + k] = tmp[k];
        }
        return 0;
    }

    /* +LD_VAR_SPECIAL.1 (mask=0x0fc3e0, exact=0x0cc0a0) */
    if ((op & 0x0fc3e0U) == 0x0cc0a0U) {
        unsigned vname = (op >> 3) & 3U;
        if (vname == 0) {
            if (sr < 64) {
                r[sr] = f32_to_u32(0.5f);
            }
            if (sr + 1 < 64) {
                r[sr + 1] = f32_to_u32(0.5f);
            }
        } else if (vname == 2 && sr < 64) {
            r[sr] = f32_to_u32(ctx->frag_w);
        } else if (vname == 3 && sr < 64) {
            r[sr] = f32_to_u32(ctx->frag_z);
        }
        return 0;
    }

    /* +LD_VAR.1 (mask=0x0fc0c0, exact=0x0cc0c0) */
    if ((op & 0x0fc0c0U) == 0x0cc0c0U) {
        unsigned var_idx = ADD_SRC(s1_idx);
        unsigned vecsize = (op >> 8) & 3U;
        bi_load_var_regs(ctx, r, sr, var_idx, false, vecsize, MALI_REGFMT_AUTO);
        return 0;
    }

    /* +LD_VAR_IMM.1 (mask=0x0fc000, exact=0x0cc000) */
    if ((op & 0x0fc000U) == 0x0cc000U) {
    op_add_ld_var_imm1:;
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        bi_load_var_regs(ctx, r, sr, var_idx, false, vecsize, MALI_REGFMT_AUTO);
        return 0;
    }

    /* +MUX.v2i16 (mask=0x0fc000, exact=0x070000) */
    if ((op & 0x0fc000U) == 0x070000U) {
    op_add_mux_v2i16:;
        uint16_t a0, a1, b0, b1, c0, c1;
        bi_unpack_v2u16(ADD_SRC(s0_idx), ((op >> 13) & 1U) ? 1 : 2, &a0, &a1);
        bi_unpack_v2u16(ADD_SRC(s1_idx), ((op >> 12) & 1U) ? 1 : 2, &b0, &b1);
        bi_unpack_v2u16(ADD_SRC(s2_idx), ((op >> 11) & 1U) ? 1 : 2, &c0, &c1);
        uint16_t r0, r1;
        switch ((op >> 9) & 3U) {
        case 0:
            r0 = ((int16_t)c0 < 0) ? a0 : b0;
            r1 = ((int16_t)c1 < 0) ? a1 : b1;
            break;
        case 1:
            r0 = (c0 == 0) ? a0 : b0;
            r1 = (c1 == 0) ? a1 : b1;
            break;
        case 2:
            r0 = ((c0 & 0x7fffU) == 0) ? a0 : b0;
            r1 = ((c1 & 0x7fffU) == 0) ? a1 : b1;
            break;
        default:
            r0 = (uint16_t)((c0 & a0) | (~c0 & b0));
            r1 = (uint16_t)((c1 & a1) | (~c1 & b1));
            break;
        }
        return (uint32_t)r0 | ((uint32_t)r1 << 16);
    }

    /* +CLPER.i32 (mask=0x0fc000, exact=0x07c000) — single-pixel dFdx/dFdy -> s0 */
    if ((op & 0x0fc000U) == 0x07c000U) {
        return ADD_SRC(s0_idx);
    }

    /* +TEXS_2D.f32 (0x058000) / +TEXS_2D.f16 (0x0d8000) (mask=0x0fc000) */
    if ((op & 0x0fc000U) == 0x058000U || (op & 0x0fc000U) == 0x0d8000U) {
    op_add_texs_2d:;
        bool is_f16 = ((op >> 19) & 1U) != 0;
        float u = u32_to_f32(ADD_SRC(s0_idx));
        float v = u32_to_f32(ADD_SRC(s1_idx));
        unsigned tex_idx  = (op >> 6) & 7U;
        unsigned samp_idx = (op >> 10) & 7U;
        float rgba[4] = { 0 };
        mali_mem_sample_tex2d(ctx, tex_idx, samp_idx, u, v, 0.0f, rgba);
        bi_pack_tex_result(r, sr, rgba, is_f16, 0, 0xfU);
        return 0;
    }

    /* +BRANCH.{f32,i32,s32,u32,f16,i16,s16,u16} (mask=0x0f8000, exact=0x068000) */
    if ((op & 0x0f8000U) == 0x068000U) {
    op_add_branch:;
        unsigned gt  = (s0_idx > s1_idx) ? 1U : 0U;
        unsigned idx = ((op >> 12) & 7U) | (((op >> 9) & 7U) << 3);
        const BiBranchEntry *be = &bi_branch_lut[gt][idx];
        uint32_t va = ADD_SRC(s0_idx);
        uint32_t vb = ADD_SRC(s1_idx);
        uint32_t target = ADD_SRC(s2_idx);
        bool take = false;

        switch (be->dtype) {
        case BR_T_F32:
            take = bi_fcmp_eval(bi_widen_f32(va, be->w0),
                                bi_widen_f32(vb, be->w1), be->cmpf);
            break;
        case BR_T_F16:
            take = bi_fcmp_eval(f16_to_f32(bi_half_val(va, be->w0)),
                                f16_to_f32(bi_half_val(vb, be->w1)), be->cmpf);
            break;
        case BR_T_I32:
            take = (be->cmpf == BR_C_EQ) ? (va == vb) : (va != vb);
            break;
        case BR_T_I16: {
            uint16_t ha = bi_half_val(va, be->w0);
            uint16_t hb = bi_half_val(vb, be->w1);
            take = (be->cmpf == BR_C_EQ) ? (ha == hb) : (ha != hb);
            break;
        }
        case BR_T_S32:
            take = bi_eval_icmp_s32((int32_t)va, (int32_t)vb, be->cmpf);
            break;
        case BR_T_U32:
            take = bi_eval_icmp_u32(va, vb, be->cmpf);
            break;
        case BR_T_S16:
            take = bi_eval_icmp_s32((int16_t)bi_half_val(va, be->w0),
                                    (int16_t)bi_half_val(vb, be->w1), be->cmpf);
            break;
        case BR_T_U16:
            take = bi_eval_icmp_u32(bi_half_val(va, be->w0),
                                    bi_half_val(vb, be->w1), be->cmpf);
            break;
        default:
            break;
        }

        if (take) {
            if (target == 0) {
                cf->returned = true;
            } else {
                cf->branched = true;
                cf->branch_target_lo = target;
            }
        }
        return 0;
    }

    /* +FMAX.v2f16 (0x080000) / +FMIN.v2f16 (0x090000) (mask=0x0f8000) */
    if ((op & 0x0f8000U) == 0x080000U || (op & 0x0f8000U) == 0x090000U) {
    op_add_fmaxmin_v2f16:;
        bool is_min = ((op >> 16) & 1U) != 0;
        bool gt     = (s0_idx > s1_idx);
        bool bit6   = ((op >> 6) & 1U) != 0;
        bool abs0   = gt ? true : bit6;
        bool abs1   = gt ? bit6 : false;
        float a0, a1, b0, b1;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 9) & 3U, abs0, (op >> 7) & 1U, &a0, &a1);
        bi_unpack_v2f16(ADD_SRC(s1_idx), (op >> 11) & 3U, abs1, (op >> 8) & 1U, &b0, &b1);
        unsigned sem = (op >> 13) & 3U;
        return bi_pack_v2f16(is_min ? bi_fmin_sem(a0, b0, sem) : bi_fmax_sem(a0, b0, sem),
                             is_min ? bi_fmin_sem(a1, b1, sem) : bi_fmax_sem(a1, b1, sem));
    }

    /* +FMAX.f32 (0x000000) / +FMIN.f32 (0x010000) (mask=0x0f0600) */
    if ((op & 0x0f0600U) == 0x000000U || (op & 0x0f0600U) == 0x010000U) {
    op_add_fmaxmin_f32:;
        bool is_min = ((op >> 16) & 1U) != 0;
        float a = bi_mod_f32(u32_to_f32(ADD_SRC(s0_idx)), (op >> 15) & 1U, (op >> 7) & 1U);
        float b = bi_mod_f32(u32_to_f32(ADD_SRC(s1_idx)), (op >> 6) & 1U, (op >> 8) & 1U);
        unsigned sem   = (op >> 13) & 3U;
        unsigned clamp = (op >> 11) & 3U;
        float res = is_min ? bi_fmin_sem(a, b, sem) : bi_fmax_sem(a, b, sem);
        return f32_to_u32(bi_apply_clamp(res, clamp));
    }

    /* +LD_ATTR.0 (mask=0x0f0600, exact=0x040400) */
    if ((op & 0x0f0600U) == 0x040400U) {
        unsigned vecsize = (op >> 11) & 3U;
        unsigned fmt     = (op >> 13) & 7U;
        bi_load_attr_regs(ctx, r, sr, ADD_SRC(s2_idx), ADD_SRC(s0_idx),
                          ADD_SRC(s1_idx), vecsize, fmt);
        return 0;
    }

    /* +LD_ATTR_IMM.0 (mask=0x0f0400, exact=0x040000) */
    if ((op & 0x0f0400U) == 0x040000U) {
        unsigned attr_idx = (op >> 6) & 0xfU;
        unsigned vecsize  = (op >> 11) & 3U;
        unsigned fmt      = (op >> 13) & 7U;
        bi_load_attr_regs(ctx, r, sr, attr_idx, ADD_SRC(s0_idx),
                          ADD_SRC(s1_idx), vecsize, fmt);
        return 0;
    }

    /* +FADD.f32.0 (mask=0x0f0000, exact=0x020000) */
    if ((op & 0x0f0000U) == 0x020000U) {
    op_add_fadd_f32:;
        unsigned widx = (op >> 9) & 3U;
        float a = bi_mod_f32(bi_widen_f32(ADD_SRC(s0_idx), bi_widen2_lut[widx][0]),
                             (op >> 15) & 1U, (op >> 7) & 1U);
        float b = bi_mod_f32(bi_widen_f32(ADD_SRC(s1_idx), bi_widen2_lut[widx][1]),
                             (op >> 6) & 1U, (op >> 8) & 1U);
        float res = bi_apply_clamp(a + b, (op >> 11) & 3U);
        if (cl->suppress_nan && isnan(res)) {
            res = 0.0f;
        }
        return f32_to_u32(res);
    }

    /* +FADD.v2f16 (mask=0x0f0000, exact=0x0a0000) */
    if ((op & 0x0f0000U) == 0x0a0000U) {
    op_add_fadd_v2f16:;
        float a0, a1, b0, b1;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 9) & 3U,
                        (op >> 15) & 1U, (op >> 7) & 1U, &a0, &a1);
        bi_unpack_v2f16(ADD_SRC(s1_idx), (op >> 11) & 3U,
                        (op >> 6) & 1U, (op >> 8) & 1U, &b0, &b1);
        return bi_pack_v2f16(a0 + b0, a1 + b1);
    }

    /* +FCMP.f32 (mask=0x0f0000, exact=0x030000) */
    if ((op & 0x0f0000U) == 0x030000U) {
    op_add_fcmp_f32:;
        unsigned widx = (op >> 9) & 3U;
        float a = bi_mod_f32(bi_widen_f32(ADD_SRC(s0_idx), bi_widen2_lut[widx][0]),
                             (op >> 11) & 1U, (op >> 13) & 1U);
        float b = bi_mod_f32(bi_widen_f32(ADD_SRC(s1_idx), bi_widen2_lut[widx][1]),
                             (op >> 12) & 1U, false);
        bool cond = bi_fcmp_eval(a, b, (op >> 6) & 7U);
        return bi_cmp_result32(cond, (op >> 14) & 3U);
    }

    /* +FCMP.v2f16 (mask=0x0f0000, exact=0x0b0000) */
    if ((op & 0x0f0000U) == 0x0b0000U) {
    op_add_fcmp_v2f16:;
        float a0, a1, b0, b1;
        bi_unpack_v2f16(ADD_SRC(s0_idx), (op >> 9) & 3U, false, (op >> 13) & 1U, &a0, &a1);
        bi_unpack_v2f16(ADD_SRC(s1_idx), (op >> 11) & 3U, false, false, &b0, &b1);
        unsigned cmpf  = (op >> 6) & 7U;
        unsigned rtype = (op >> 14) & 3U;
        uint16_t lo = bi_cmp_result16(bi_fcmp_eval(a0, b0, cmpf), rtype);
        uint16_t hi = bi_cmp_result16(bi_fcmp_eval(a1, b1, cmpf), rtype);
        return (uint32_t)lo | ((uint32_t)hi << 16);
    }

    /* +LD_VAR_FLAT.0 (mask=0x07f8c0, exact=0x0538c0) */
    if ((op & 0x07f8c0U) == 0x0538c0U) {
        static const uint8_t flat_fmt[4] = {
            MALI_REGFMT_F32, MALI_REGFMT_U32, MALI_REGFMT_F16, MALI_REGFMT_S32
        };
        unsigned var_idx = ADD_SRC(s1_idx);
        unsigned vecsize = (op >> 8) & 3U;
        unsigned fk = ((op >> 10) & 1U) | (((op >> 19) & 1U) << 1);
        bi_load_var_regs(ctx, r, sr, var_idx, true, vecsize, flat_fmt[fk]);
        return 0;
    }

    /* +LD_VAR_FLAT_IMM.0 (mask=0x07f800, exact=0x053800) */
    if ((op & 0x07f800U) == 0x053800U) {
    op_add_ld_var_flat_imm0:;
        static const uint8_t flat_fmt[4] = {
            MALI_REGFMT_F32, MALI_REGFMT_U32, MALI_REGFMT_F16, MALI_REGFMT_S32
        };
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        unsigned fk = ((op >> 10) & 1U) | (((op >> 19) & 1U) << 1);
        bi_load_var_regs(ctx, r, sr, var_idx, true, vecsize, flat_fmt[fk]);
        return 0;
    }

    /* +LD_VAR_SPECIAL.0 (mask=0x07c3e0, exact=0x0500a0) */
    if ((op & 0x07c3e0U) == 0x0500a0U) {
        bool is_f16 = ((op >> 19) & 1U) != 0;
        unsigned vname = (op >> 3) & 3U;
        if (vname == 0) {
            if (is_f16) {
                if (sr < 64) {
                    r[sr] = bi_pack_v2f16(0.5f, 0.5f);
                }
            } else {
                if (sr < 64) {
                    r[sr] = f32_to_u32(0.5f);
                }
                if (sr + 1 < 64) {
                    r[sr + 1] = f32_to_u32(0.5f);
                }
            }
        } else if (vname == 2 && sr < 64) {
            r[sr] = is_f16 ? (uint32_t)f32_to_f16(ctx->frag_w)
                           : f32_to_u32(ctx->frag_w);
        } else if (vname == 3 && sr < 64) {
            r[sr] = is_f16 ? (uint32_t)f32_to_f16(ctx->frag_z)
                           : f32_to_u32(ctx->frag_z);
        }
        return 0;
    }

    /* +LD_VAR.0 (mask=0x07c0c0, exact=0x0500c0) */
    if ((op & 0x07c0c0U) == 0x0500c0U) {
        unsigned var_idx = ADD_SRC(s1_idx);
        unsigned vecsize = (op >> 8) & 3U;
        unsigned reg_fmt = ((op >> 19) & 1U) ? MALI_REGFMT_F16 : MALI_REGFMT_F32;
        bi_load_var_regs(ctx, r, sr, var_idx, false, vecsize, reg_fmt);
        return 0;
    }

    /* +LD_VAR_IMM.0 (mask=0x07c000, exact=0x050000) */
    if ((op & 0x07c000U) == 0x050000U) {
    op_add_ld_var_imm0:;
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        unsigned reg_fmt = ((op >> 19) & 1U) ? MALI_REGFMT_F16 : MALI_REGFMT_F32;
        bi_load_var_regs(ctx, r, sr, var_idx, false, vecsize, reg_fmt);
        return 0;
    }

    bi_log_unimp(false, op, shader_va, cl->byte_off);
    return 0;

#undef ADD_SRC
}

/* =========================================================================
 * RSD Message Preload 1 & 2 (Fragment Shaders)
 * ========================================================================= */

static void bi_exec_msg_preload(MaliDrawCtx *ctx, uint16_t mp,
                                uint32_t r[64], unsigned base_reg)
{
    unsigned type = mp & 0xfU;
    if (type == 1) {
        /* LD_VAR */
        unsigned var_idx = (mp >> 4) & 0x1fU;
        unsigned rfmt    = (mp >> 9) & 0x3U; /* 0=F32, 1=F16 */
        unsigned vecsize = (mp >> 11) & 0x3U;
        bi_load_var_regs(ctx, r, base_reg, var_idx, false, vecsize,
                         (rfmt == 1) ? MALI_REGFMT_F16 : MALI_REGFMT_F32);
    } else if (type == 2) {
        /* VAR_TEX */
        unsigned var_idx = (mp >> 4) & 0x7U;
        unsigned tex_idx = (mp >> 7) & 0x3U;
        unsigned rfmt    = (mp >> 9) & 0x3U; /* 0=F32, 1=F16 */
        float u = 0.0f, v = 0.0f;
        if (var_idx < MALI_MAX_VARYINGS) {
            u = ctx->var_interp[var_idx][0];
            v = ctx->var_interp[var_idx][1];
        }
        float rgba[4] = { 0 };
        mali_mem_sample_tex2d(ctx, tex_idx, tex_idx, u, v, 0.0f, rgba);
        bi_pack_tex_result(r, base_reg, rgba, (rfmt == 1), 0, 0xfU);
    }
}

/* =========================================================================
 * Main Shader VM Entry Point
 * ========================================================================= */

static bool bi_exec_shader_entry(MaliDrawCtx *ctx, const BiShaderCacheEntry *sh,
                                 bool is_fragment, const uint32_t rsd[16],
                                 uint32_t *init_regs, unsigned depth)
{
    if (!sh) {
        return false;
    }

    uint64_t aligned_va = sh->shader_va;
    uint32_t r[64];

    if (init_regs) {
        memcpy(r, init_regs, sizeof(r));
    } else {
        /* Only zero general registers actually touched by this shader (+ special regs) */
        size_t zero_n = (size_t)sh->max_reg + 1u;
        if (zero_n > 55u) {
            zero_n = 55u;
        }
        for (size_t zi = 0; zi < zero_n; zi++) {
            r[zi] = 0;
        }
        r[55] = 0; r[56] = 0; r[57] = 0; r[58] = 0;
        r[59] = 0; r[60] = 0; r[61] = 0; r[62] = 0; r[63] = 0;
        if (is_fragment) {
            uint32_t cov = ctx->coverage ? ctx->coverage : 0xffffU;
            r[57] = ctx->prim_id;
            r[58] = 0;
            r[59] = (ctx->px & 0xffffU) | ((ctx->py & 0xffffU) << 16);
            r[60] = cov;
            r[61] = cov;
            if (rsd && rsd[15] != 0) {
                bi_exec_msg_preload(ctx, (uint16_t)(rsd[15] & 0xffffU), r, 0);
                bi_exec_msg_preload(ctx, (uint16_t)(rsd[15] >> 16), r, 4);
            }
        } else if (ctx->is_compute) {
            r[55] = (ctx->local_id[0] & 0xffffU) | ((ctx->local_id[1] & 0xffffU) << 16);
            r[56] = ctx->local_id[2] & 0xffffU;
            r[57] = ctx->wg_id[0];
            r[58] = ctx->wg_id[1];
            r[59] = ctx->wg_id[2];
            r[60] = ctx->global_id[0];
            r[61] = ctx->global_id[1];
            r[62] = ctx->global_id[2];
        } else {
            r[58] = (uint32_t)ctx->pos_write_va;
            r[59] = (uint32_t)(ctx->pos_write_va >> 32);
            r[61] = ctx->vertex_id;
            r[62] = ctx->instance_id;
        }
    }

    /* Use preloaded per-draw push uniforms when available (avoids per-pixel page walks) */
    uint64_t push_u_local[128];
    const uint64_t *push_u = push_u_local;
    if (sh->max_push_u >= 0) {
        uint32_t need = (uint32_t)sh->max_push_u + 1U;
        if (need > 128U) {
            need = 128U;
        }
        if (ctx->push_u_ptr && ctx->push_u_len >= need) {
            push_u = ctx->push_u_ptr;
        } else {
            memset(push_u_local, 0, need * sizeof(uint64_t));
            if (ctx->push_uniforms_va) {
                uint32_t decl = rsd ? (((rsd[12] >> 15) & 0x7fU) * 2U)
                                    : (ctx->push_uniform_count * 2U);
                if (decl > 128U) {
                    decl = 128U;
                }
                uint32_t n_u64 = (decl > 0U && decl < need) ? decl : need;
                mt6768_mali_va_read(ctx->mali, ctx->as_nr, ctx->push_uniforms_va,
                                    push_u_local, n_u64 * sizeof(uint64_t));
            }
        }
    }

    uint32_t t0 = 0, t1 = 0;
    uint32_t ci = 0;
    unsigned exec_steps = 0;

    while (ci < sh->num_clauses && exec_steps < BIFROST_MAX_EXEC_CLAUSES) {
        const BiDecodedClause *cl = &sh->clauses[ci];
        BiControlFlow cf = { false, false, 0 };
        exec_steps++;

        for (unsigned ti = 0; ti < cl->num_tuples; ti++) {
            const BiDecodedTuple *tup = &cl->tuples[ti];

            uint32_t fma_out = (tup->fma_kind == BI_FMA_NOP) ? 0U
                             : bi_exec_fma(ctx, cl, tup, aligned_va,
                                           r, push_u, t0, t1);
            uint32_t add_out = (tup->add_kind == BI_ADD_NOP) ? 0U
                             : bi_exec_add(ctx, cl, tup, aligned_va, rsd,
                                           r, push_u, t0, t1, fma_out,
                                           depth, &cf);

            /* Write back FMA & ADD results to register file */
            if (tup->wb_fma_op != BI_OP_IDLE) {
                bi_write_reg(r, tup->wb_fma_op, tup->wb_fma_reg, fma_out);
            }
            if (tup->wb_add_op != BI_OP_IDLE) {
                bi_write_reg(r, tup->wb_add_op, tup->wb_add_reg, add_out);
            }

            t0 = fma_out;
            t1 = add_out;

            if (cf.returned) {
                return true;
            }
        }

        if (cf.branched) {
            uint32_t target_lo = cf.branch_target_lo;
            uint32_t next_ci = sh->num_clauses;
            for (uint32_t k = 0; k < sh->num_clauses; k++) {
                if ((uint32_t)(aligned_va + sh->clauses[k].byte_off) == target_lo) {
                    next_ci = k;
                    break;
                }
            }
            ci = next_ci;
        } else if (cl->flow_control == BI_FLOW_END) {
            break;
        } else {
            ci++;
        }
    }

    return true;
}

static bool bi_exec_shader_internal(MaliDrawCtx *ctx, uint64_t shader_va,
                                    bool is_fragment, const uint32_t rsd[16],
                                    uint32_t *init_regs, unsigned depth)
{
    const BiShaderCacheEntry *sh = bi_get_shader(ctx->mali, ctx->as_nr, shader_va);
    return bi_exec_shader_entry(ctx, sh, is_fragment, rsd, init_regs, depth);
}

uint32_t mali_bifrost_shader_var_count(MtkMaliState *s, unsigned as_nr,
                                       uint64_t shader_va,
                                       const uint32_t rsd[16])
{
    uint32_t need = rsd ? ((rsd[3] >> 16) & 0xffffU) : 0U;

    /* Account for RSD Message Preload 1 & 2 (LD_VAR / VAR_TEX) */
    if (rsd && rsd[15] != 0) {
        uint16_t mps[2] = {
            (uint16_t)(rsd[15] & 0xffffU),
            (uint16_t)(rsd[15] >> 16),
        };
        for (int i = 0; i < 2; i++) {
            unsigned type = mps[i] & 0xfU;
            if (type == 1) {
                uint32_t idx = (mps[i] >> 4) & 0x1fU;
                if (idx + 1U > need) {
                    need = idx + 1U;
                }
            } else if (type == 2) {
                uint32_t idx = (mps[i] >> 4) & 0x7U;
                if (idx + 1U > need) {
                    need = idx + 1U;
                }
            }
        }
    }

    /* Account for decoded shader LD_VAR / VAR_TEX instructions (rsd[3] can be 0!) */
    if (s && shader_va) {
        const BiShaderCacheEntry *sh = bi_get_shader(s, as_nr, shader_va);
        if (sh) {
            if (sh->has_dyn_var) {
                return MALI_MAX_VARYINGS;
            }
            if (sh->max_var_idx >= 0 && (uint32_t)sh->max_var_idx + 1U > need) {
                need = (uint32_t)sh->max_var_idx + 1U;
            }
        }
    }

    return MIN(need, (uint32_t)MALI_MAX_VARYINGS);
}

const void *mali_bifrost_get_shader_handle(MtkMaliState *s, unsigned as_nr,
                                           uint64_t shader_va)
{
    if (!s || !shader_va) {
        return NULL;
    }
    return bi_get_shader(s, as_nr, shader_va);
}

bool mali_bifrost_run_shader_handle(MaliDrawCtx *ctx, const void *sh_handle,
                                    bool is_fragment, const uint32_t rsd[16])
{
    if (!ctx || !sh_handle) {
        return false;
    }
    return bi_exec_shader_entry(ctx, (const BiShaderCacheEntry *)sh_handle,
                                is_fragment, rsd, NULL, 0);
}

bool mali_bifrost_run_shader(MaliDrawCtx *ctx, uint64_t shader_va,
                             bool is_fragment, const uint32_t rsd[16])
{
    if (!ctx || !shader_va) {
        return false;
    }
    return bi_exec_shader_internal(ctx, shader_va, is_fragment, rsd, NULL, 0);
}

/* =========================================================================
 * Bifrost v7 IR -> Apple Metal Shading Language (MSL) Compiler
 * ========================================================================= */

#ifdef __APPLE__

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    bool   oom;
} MslBuf;

static void msl_init(MslBuf *m)
{
    m->cap = 16384;
    m->buf = g_malloc(m->cap);
    m->len = 0;
    m->oom = (m->buf == NULL);
    if (m->buf) {
        m->buf[0] = '\0';
    }
}

static void msl_free(MslBuf *m)
{
    g_free(m->buf);
    m->buf = NULL;
    m->len = 0;
    m->cap = 0;
}

static void msl_printf(MslBuf *m, const char *fmt, ...)
{
    if (m->oom) {
        return;
    }
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(m->buf + m->len, m->cap - m->len, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        m->oom = true;
        return;
    }
    if (m->len + (size_t)n + 1 >= m->cap) {
        size_t ncap = m->cap * 2;
        while (ncap < m->len + (size_t)n + 1) {
            ncap *= 2;
        }
        char *nb = g_realloc(m->buf, ncap);
        if (!nb) {
            va_end(ap2);
            m->oom = true;
            return;
        }
        m->buf = nb;
        m->cap = ncap;
        vsnprintf(m->buf + m->len, m->cap - m->len, fmt, ap2);
    }
    va_end(ap2);
    m->len += (size_t)n;
}

static bool msl_eval_const_fau(const BiShaderCacheEntry *sh,
                               const BiDecodedClause *cl,
                               const BiDecodedTuple *tup,
                               bool high32, uint32_t *out_val)
{
    uint8_t fau_idx = tup->fau_idx;
    if (tup->fau_fast_kind == BI_FAU_CONST) {
        *out_val = high32 ? tup->fau_const_hi : tup->fau_const_lo;
        return true;
    }
    if (tup->fau_fast_kind == BI_FAU_ZERO) {
        *out_val = 0u;
        return true;
    }
    if (fau_idx >= 0x20U && !(fau_idx & 0x80U)) {
        static const uint8_t map[8] = { 0, 0, 4, 5, 0, 1, 2, 3 };
        unsigned cidx = map[(fau_idx >> 4) & 7U];
        uint64_t imm  = cl->const_raw[cidx] | (uint64_t)(fau_idx & 0xfU);
        uint8_t  mod  = cl->const_mod[cidx];
        uint64_t clause_va = sh->shader_va + cl->byte_off;
        if (mod == BI_CONSTMOD_NONE) {
            *out_val = high32 ? (uint32_t)(imm >> 32) : (uint32_t)imm;
            return true;
        }
        if (mod == BI_CONSTMOD_PC_HI) {
            if (!high32) {
                *out_val = (uint32_t)imm;
                return true;
            }
            int32_t offs = ((int32_t)((uint32_t)(imm >> 32) << 4)) >> 4;
            *out_val = (uint32_t)(clause_va + (int64_t)offs);
            return true;
        }
        if (mod == BI_CONSTMOD_PC_LO) {
            int64_t offs = ((int64_t)(imm << 4)) >> 4;
            uint64_t target = (uint64_t)((int64_t)clause_va + offs);
            *out_val = high32 ? (uint32_t)(target >> 32) : (uint32_t)target;
            return true;
        }
        /* BI_CONSTMOD_PC_LO_HI */
        uint32_t w = high32 ? (uint32_t)(imm >> 32) : (uint32_t)imm;
        int32_t offs = ((int32_t)(w << 4)) >> 4;
        *out_val = (uint32_t)(clause_va + (int64_t)offs);
        return true;
    }
    return false;
}

static bool msl_fmt_src(const BiShaderCacheEntry *sh,
                        const BiDecodedClause *cl, const BiDecodedTuple *tup,
                        unsigned src, bool is_fma, char out[64])
{
    switch (src & 7U) {
    case 0:
        snprintf(out, 64, "r[%u]", tup->r0);
        return true;
    case 1:
        snprintf(out, 64, "r[%u]", tup->r1);
        return true;
    case 2:
        snprintf(out, 64, "r[%u]", tup->r2);
        return true;
    case 3:
        snprintf(out, 64, "%s", is_fma ? "0u" : "fo");
        return true;
    case 4:
    case 5: {
        bool hi = ((src & 7U) == 5);
        uint32_t cval = 0;
        if (msl_eval_const_fau(sh, cl, tup, hi, &cval)) {
            snprintf(out, 64, "0x%08xu", cval);
            return true;
        }
        switch (tup->fau_fast_kind) {
        case BI_FAU_PUSH:
            snprintf(out, 64, "u.push_u[%u].%c", tup->fau_idx & 0x7fU, hi ? 'y' : 'x');
            return true;
        case BI_FAU_BLEND:
            snprintf(out, 64, "0u");
            return true;
        default:
            if (tup->fau_idx == 1 || tup->fau_idx == 2 || tup->fau_idx == 3) {
                snprintf(out, 64, "0u");
                return true;
            }
            if (tup->fau_idx == 4) {
                snprintf(out, 64, "%s", hi ? "0u" : "((u.fb_w & 0xffffu) | ((u.fb_h & 0xffffu) << 16))");
                return true;
            }
            return false;
        }
    }
    case 6:
        snprintf(out, 64, "t0");
        return true;
    case 7:
        snprintf(out, 64, "t1");
        return true;
    default:
        return false;
    }
}

static bool msl_register_tex(uint32_t *tex_mask, uint8_t tex_samp[MALI_METAL_MAX_TEX],
                             uint8_t tex_samp_set[MALI_METAL_MAX_TEX],
                             unsigned tex_idx, unsigned samp_idx)
{
    if (tex_idx >= MALI_METAL_MAX_TEX || samp_idx >= 16u) {
        return false;
    }
    if (tex_samp_set[tex_idx] && tex_samp[tex_idx] != (uint8_t)samp_idx) {
        return false;
    }
    tex_samp_set[tex_idx] = 1u;
    tex_samp[tex_idx] = (uint8_t)samp_idx;
    *tex_mask |= (1u << tex_idx);
    return true;
}

static bool msl_emit_pack_tex(MslBuf *m, unsigned sr, bool is_f16,
                              unsigned clamp_mode, unsigned mask,
                              const char *vec_expr)
{
    msl_printf(m, "  { float4 _tx = %s;\n", vec_expr);
    if (clamp_mode != 0) {
        msl_printf(m, "    _tx = float4(bi_cl(_tx.x,%uu),bi_cl(_tx.y,%uu),bi_cl(_tx.z,%uu),bi_cl(_tx.w,%uu));\n",
                   clamp_mode, clamp_mode, clamp_mode, clamp_mode);
    }
    if (is_f16) {
        int idxs[4];
        int cnt = 0;
        for (int i = 0; i < 4; i++) {
            if (mask & (1u << i)) {
                idxs[cnt++] = i;
            }
        }
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        if (cnt > 0 && sr < 64) {
            if (cnt > 1) {
                msl_printf(m, "    r[%u] = pk_h2(_tx.%c, _tx.%c);\n", sr, comp[idxs[0]], comp[idxs[1]]);
            } else {
                msl_printf(m, "    r[%u] = pk_h2(_tx.%c, 0.0f);\n", sr, comp[idxs[0]]);
            }
        }
        if (cnt > 2 && sr + 1 < 64) {
            if (cnt > 3) {
                msl_printf(m, "    r[%u] = pk_h2(_tx.%c, _tx.%c);\n", sr + 1, comp[idxs[2]], comp[idxs[3]]);
            } else {
                msl_printf(m, "    r[%u] = pk_h2(_tx.%c, 0.0f);\n", sr + 1, comp[idxs[2]]);
            }
        }
    } else {
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        unsigned reg = sr;
        for (int i = 0; i < 4; i++) {
            if ((mask & (1u << i)) && reg < 64) {
                msl_printf(m, "    r[%u] = as_u(_tx.%c);\n", reg++, comp[i]);
            }
        }
    }
    msl_printf(m, "  }\n");
    return true;
}

static bool msl_emit_load_var(MslBuf *m, unsigned sr, unsigned var_idx,
                              bool flat, unsigned vecsize, unsigned reg_fmt,
                              uint32_t var_fmts_packed)
{
    if (var_idx >= MALI_METAL_MAX_VARS) {
        return false;
    }
    unsigned eff = reg_fmt;
    if (eff == MALI_REGFMT_AUTO) {
        eff = (var_fmts_packed >> (var_idx * 2u)) & 3u;
    }
    if (eff == MALI_REGFMT_F16) {
        if (flat) {
            msl_printf(m, "  { float4 _v = in.f%u;\n", var_idx);
        } else {
            msl_printf(m, "  { float4 _v = in.v%u;\n", var_idx);
        }
        if (sr < 64) {
            msl_printf(m, "    r[%u] = pk_h2(_v.x, _v.y);\n", sr);
        }
        if (vecsize >= 2 && sr + 1 < 64) {
            msl_printf(m, "    r[%u] = pk_h2(_v.z, _v.w);\n", sr + 1);
        }
        msl_printf(m, "  }\n");
    } else if (eff == MALI_REGFMT_S32 || eff == MALI_REGFMT_U32) {
        unsigned nregs = vecsize + 1u;
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        for (unsigned k = 0; k < nregs && k < 4 && sr + k < 64; k++) {
            msl_printf(m, "  r[%u] = in.u%u.%c;\n", sr + k, var_idx, comp[k]);
        }
    } else {
        unsigned nregs = vecsize + 1u;
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        if (flat) {
            for (unsigned k = 0; k < nregs && k < 4 && sr + k < 64; k++) {
                msl_printf(m, "  r[%u] = as_u(in.f%u.%c);\n", sr + k, var_idx, comp[k]);
            }
        } else {
            for (unsigned k = 0; k < nregs && k < 4 && sr + k < 64; k++) {
                msl_printf(m, "  r[%u] = as_u(in.v%u.%c);\n", sr + k, var_idx, comp[k]);
            }
        }
    }
    return true;
}

static bool msl_emit_fma(MslBuf *m, const BiShaderCacheEntry *sh,
                         const BiDecodedClause *cl, const BiDecodedTuple *tup)
{
    uint32_t op = tup->fma_bits;
    unsigned s0_idx = op & 7U;
    unsigned s1_idx = (op >> 3) & 7U;
    unsigned s2_idx = (op >> 6) & 7U;
    unsigned s3_idx = (op >> 9) & 7U;
    char s0[64], s1[64], s2[64], s3[64];
#define MF_SRC(i, dst) msl_fmt_src(sh, cl, tup, (i), true, (dst))

    if (op == 0x701963U) {
        msl_printf(m, "  fo = 0u;\n");
        return true;
    }
    /* *FMA.f32 */
    if ((op & 0x600000U) == 0x000000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        unsigned widx = (op >> 9) & 7U;
        unsigned w0 = bi_widen3_lut[widx][0], w1 = bi_widen3_lut[widx][1];
        unsigned a0 = (op >> 12) & 1U, a1 = (op >> 19) & 1U, n1 = (op >> 17) & 1U;
        unsigned a2 = (op >> 20) & 1U, n2 = (op >> 18) & 1U, cm = (op >> 15) & 3U;
        msl_printf(m, "  { float _r = bi_cl(fma(bi_m(bi_w(%s,%uu),%u,0), bi_m(bi_w(%s,%uu),%u,%u), bi_m(as_f(%s),%u,%u)), %uu); %s fo = as_u(_r); }\n",
                   s0, w0, a0, s1, w1, a1, n1, s2, a2, n2, cm,
                   cl->suppress_nan ? "if(isnan(_r)) _r=0.0f;" : "");
        return true;
    }
    /* *FMA.v2f16 */
    if ((op & 0x600000U) == 0x400000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        unsigned sw0 = (op >> 9) & 3U, sw1 = (op >> 11) & 3U, sw2 = (op >> 19) & 3U;
        unsigned n1 = (op >> 17) & 1U, n2 = (op >> 18) & 1U, cm = (op >> 15) & 3U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,%uu,0,0), _b=bi_uh2(%s,%uu,0,%u), _c=bi_uh2(%s,%uu,0,%u); float2 _r=fma(_a,_b,_c); fo=pk_h2(bi_cl(_r.x,%uu),bi_cl(_r.y,%uu)); }\n",
                   s0, sw0, s1, sw1, n1, s2, sw2, n2, cm, cm);
        return true;
    }
    /* *MOV.i32 */
    if ((op & 0x7ffff8U) == 0x701968U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        msl_printf(m, "  fo = %s;\n", s0);
        return true;
    }
    /* *QUIET.f32 */
    if ((op & 0x7ffff8U) == 0x701970U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        msl_printf(m, "  { float _v=as_f(%s); fo=isnan(_v)?0x7fc00000u:as_u(_v); }\n", s0);
        return true;
    }
    /* *F16_TO_F32 */
    if ((op & 0x7ffff0U) == 0x700d10U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        msl_printf(m, "  fo = as_u(%s(%s));\n", ((op >> 3) & 1U) ? "h1_f" : "h0_f", s0);
        return true;
    }
    /* *S16_TO_S32 / *U16_TO_U32 */
    if ((op & 0x7fffe8U) == 0x700cc0U || (op & 0x7fffe8U) == 0x700cc8U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        bool is_u = ((op & 8U) != 0);
        bool hi = ((op >> 4) & 1U) != 0;
        if (is_u) {
            msl_printf(m, "  fo = ((%s) >> %u) & 0xffffu;\n", s0, hi ? 16 : 0);
        } else {
            msl_printf(m, "  fo = uint(int(short(((%s) >> %u) & 0xffffu)));\n", s0, hi ? 16 : 0);
        }
        return true;
    }
    /* *FREXPE.f32.log */
    if ((op & 0x7fffe0U) == 0x701e20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  fo = bi_frexpe(bi_w(%s,%uu), true, false, false);\n", s0, wm);
        return true;
    }
    /* *FREXPM.f32 (.sqrt / .log) */
    if ((op & 0x7fff20U) == 0x701b20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  fo = as_u(bi_frexpm(bi_m(bi_w(%s,%uu),%u,0), false, %s));\n",
                   s0, wm, (op>>6)&1U, ((op>>7)&1U) ? "true" : "false");
        return true;
    }
    if ((op & 0x7fff20U) == 0x701a20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  fo = as_u(bi_frexpm(bi_m(bi_w(%s,%uu),%u,%u), true, false));\n",
                   s0, wm, (op>>6)&1U, (op>>7)&1U);
        return true;
    }
    /* *FREXPE.f32 (default & .sqrt, neg0) */
    if ((op & 0x7ffea0U) == 0x701c20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  fo = bi_frexpe(bi_w(%s,%uu), false, %s, %s);\n",
                   s0, wm, ((op>>8)&1U) ? "true" : "false", ((op>>6)&1U) ? "true" : "false");
        return true;
    }
    /* *FADD_LSCALE.f32 */
    if ((op & 0x7ffc00U) == 0x70f400U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        msl_printf(m, "  { float _r = bi_m(as_f(%s),%u,%u) + bi_frexpm(bi_m(as_f(%s),%u,%u),true,false); %s fo = as_u(_r); }\n",
                   s0, (op>>6)&1U, (op>>7)&1U, s1, (op>>8)&1U, (op>>9)&1U,
                   cl->suppress_nan ? "if(isnan(_r)) _r=0.0f;" : "");
        return true;
    }
    /* *QUIET.v2f16 */
    if ((op & 0x7fffc8U) == 0x701900U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        msl_printf(m, "  { float2 _v=bi_uh2(%s,%uu,0,0); fo=pk_h2(_v.x,_v.y); }\n", s0, (op >> 4) & 3U);
        return true;
    }
    /* *S8_TO_S32 / *U8_TO_U32 */
    if ((op & 0x7fffc8U) == 0x700b40U || (op & 0x7fffc8U) == 0x700b48U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned sh = ((op >> 4) & 3U) * 8U;
        if (op & 8U) {
            msl_printf(m, "  fo = ((%s) >> %u) & 0xffu;\n", s0, sh);
        } else {
            msl_printf(m, "  fo = uint(int(char(((%s) >> %u) & 0xffu)));\n", s0, sh);
        }
        return true;
    }
    /* *IMUL.i32.0 */
    if ((op & 0x7fffc0U) == 0x73c0c0U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        msl_printf(m, "  fo = (%s) * (%s);\n", s0, s1);
        return true;
    }
    /* *MKVEC.v2i16 */
    if ((op & 0x7fff00U) == 0x70f000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        msl_printf(m, "  fo = (((%s) >> %u) & 0xffffu) | ((((%s) >> %u) & 0xffffu) << 16);\n",
                   s0, ((op >> 6) & 1U) ? 16 : 0, s1, ((op >> 7) & 1U) ? 16 : 0);
        return true;
    }
    /* *FROUND.f32.1 / *FROUND.f32.0 */
    if ((op & 0x7ffe60U) == 0x707620U || (op & 0x7ff860U) == 0x70c020U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        unsigned rm = ((op & 0x7ffe60U) == 0x707620U) ? 4U : ((op >> 9) & 3U);
        msl_printf(m, "  fo = as_u(bi_rnd(bi_m(bi_w(%s,%uu),%u,%u), %uu));\n",
                   s0, wm, (op >> 7) & 1U, (op >> 8) & 1U, rm);
        return true;
    }
    /* *FROUND.v2f16.1 / *FROUND.v2f16.0 */
    if ((op & 0x7ffe60U) == 0x707600U || (op & 0x7ff860U) == 0x70c000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0)) return false;
        unsigned rm = ((op & 0x7ffe60U) == 0x707600U) ? 4U : ((op >> 9) & 3U);
        msl_printf(m, "  { float2 _v=bi_uh2(%s,%uu,%u,%u); fo=pk_h2(bi_rnd(_v.x,%uu),bi_rnd(_v.y,%uu)); }\n",
                   s0, (op >> 3) & 3U, (op >> 7) & 1U, (op >> 8) & 1U, rm, rm);
        return true;
    }
    /* *IADDC / *ISUBB */
    if ((op & 0x7ffe00U) == 0x27fc00U || (op & 0x7ffe00U) == 0x27fe00U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        char sign = ((op & 0x7ffe00U) == 0x27fc00U) ? '+' : '-';
        msl_printf(m, "  fo = (%s) %c (%s) %c (%s);\n", s0, sign, s1, sign, s2);
        return true;
    }
    /* *SHADDXL.{i64,s32,u32} */
    if ((op & 0x7ffe00U) == 0x70e600U || (op & 0x7ff800U) == 0x70e800U ||
        (op & 0x7ff800U) == 0x70e000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        msl_printf(m, "  fo = (%s) + ((%s) << %u);\n", s0, s1, (op >> 6) & 7U);
        return true;
    }
    /* *VN_ASST1.f16 */
    if ((op & 0x7ff000U) == 0x6eb000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        bool mod_h = ((op >> 9) & 1U) != 0;
        bool mod_l = ((op >> 10) & 1U) != 0;
        unsigned neg2 = (op >> 11) & 1U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,2u,0,0), _b=bi_uh2(%s,2u,0,0); float _c=bi_m(h0_f(%s),0,%u); float _acc=",
                   s0, s1, s2, neg2);
        if (mod_h && !mod_l) {
            msl_printf(m, "_a.y*_a.y+_b.y*_b.y+_c;");
        } else if (mod_l && !mod_h) {
            msl_printf(m, "_a.x*_a.x+_b.x*_b.x+_c;");
        } else {
            msl_printf(m, "_a.x*_a.x+_a.y*_a.y+_b.x*_b.x+_b.y*_b.y+_c;");
        }
        msl_printf(m, " fo=pk_h2(_acc,_acc); }\n");
        return true;
    }
    /* *ARSHIFT.i32 */
    if ((op & 0x7ff838U) == 0x335018U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        msl_printf(m, "  { int _v=int(%s); uint _sh=((%s)>>%u)&0xffu; fo=(_sh>=32u)?((_v<0)?0xffffffffu:0u):uint(_v>>_sh); }\n",
                   s0, s2, ((op >> 9) & 3U) * 8U);
        return true;
    }
    /* *V2F32_TO_V2F16 */
    if ((op & 0x7fe000U) == 0x6e8000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        unsigned ab = (op >> 6) & 1U, ng = (op >> 7) & 1U, cm = (op >> 8) & 3U;
        msl_printf(m, "  fo = pk_h2(bi_cl(bi_m(as_f(%s),%u,%u),%uu), bi_cl(bi_m(as_f(%s),%u,%u),%uu));\n",
                   s0, ab, ng, cm, s1, ab, ng, cm);
        return true;
    }
    /* *CSEL.{s32,u32,f32,i32} */
    if ((op & 0x7fe000U) == 0x2e4000U || (op & 0x7fe000U) == 0x2e6000U ||
        (op & 0x7fc000U) == 0x2e0000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2) ||
            !msl_fmt_src(sh, cl, tup, s3_idx, true, s3)) return false;
        if ((op & 0x7fe000U) == 0x2e4000U) {
            msl_printf(m, "  fo = (int(%s) %s int(%s)) ? (%s) : (%s);\n",
                       s0, ((op >> 12) & 1U) ? ">=" : ">", s1, s2, s3);
        } else if ((op & 0x7fe000U) == 0x2e6000U) {
            msl_printf(m, "  fo = ((%s) %s (%s)) ? (%s) : (%s);\n",
                       s0, ((op >> 12) & 1U) ? ">=" : ">", s1, s2, s3);
        } else {
            unsigned cm = (op >> 12) & 3U;
            if (cm == 3) {
                msl_printf(m, "  fo = ((%s) == (%s)) ? (%s) : (%s);\n", s0, s1, s2, s3);
            } else {
                msl_printf(m, "  fo = bi_fc(as_f(%s), as_f(%s), %uu) ? (%s) : (%s);\n",
                           s0, s1, cm, s2, s3);
            }
        }
        return true;
    }
    /* *CSEL.{v2s16,v2u16,v2f16,v2i16} */
    if ((op & 0x7fe000U) == 0x6e4000U || (op & 0x7fe000U) == 0x6e6000U ||
        (op & 0x7fc000U) == 0x6e0000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2) ||
            !msl_fmt_src(sh, cl, tup, s3_idx, true, s3)) return false;
        msl_printf(m, "  { uint _a=%s, _b=%s, _c=%s, _d=%s; bool _c0, _c1; ", s0, s1, s2, s3);
        if ((op & 0x7fe000U) == 0x6e4000U) {
            const char *cmp = ((op >> 12) & 1U) ? ">=" : ">";
            msl_printf(m, "_c0=(short(_a&0xffffu)%sshort(_b&0xffffu)); _c1=(short(_a>>16)%sshort(_b>>16)); ", cmp, cmp);
        } else if ((op & 0x7fe000U) == 0x6e6000U) {
            const char *cmp = ((op >> 12) & 1U) ? ">=" : ">";
            msl_printf(m, "_c0=((_a&0xffffu)%s(_b&0xffffu)); _c1=((_a>>16)%s(_b>>16)); ", cmp, cmp);
        } else {
            unsigned cm = (op >> 12) & 3U;
            if (cm == 3) {
                msl_printf(m, "_c0=((_a&0xffffu)==(_b&0xffffu)); _c1=((_a>>16)==(_b>>16)); ");
            } else {
                msl_printf(m, "_c0=bi_fc(h0_f(_a),h0_f(_b),%uu); _c1=bi_fc(h1_f(_a),h1_f(_b),%uu); ", cm, cm);
            }
        }
        msl_printf(m, "fo=(_c0?(_c&0xffffu):(_d&0xffffu))|(_c1?(_c&0xffff0000u):(_d&0xffff0000u)); }\n");
        return true;
    }
    /* *LSHIFT/RSHIFT_{AND,OR,XOR}.i32 */
    if ((op & 0x7fd800U) == 0x325000U || (op & 0x7fd800U) == 0x321000U ||
        (op & 0x7f3800U) == 0x311000U || (op & 0x7f3800U) == 0x313000U ||
        (op & 0x7f3800U) == 0x301000U || (op & 0x7f3800U) == 0x303000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        bool is_l = ((op & 0x010000U) != 0) || ((op & 0x7fd800U) == 0x325000U);
        unsigned sh_b = ((op >> 9) & 3U) * 8U;
        if ((op & 0x7fd800U) == 0x325000U || (op & 0x7fd800U) == 0x321000U) {
            bool inv = ((op >> 13) & 1U) != 0;
            msl_printf(m, "  { uint _sh=((%s)>>%u)&0xffu; uint _r=((_sh>=32u)?0u:((%s)%s_sh))^(%s); fo=%s_r; }\n",
                       s2, sh_b, s0, is_l ? "<<" : ">>", s1, inv ? "~" : "");
        } else if ((op & 0x7f3800U) == 0x311000U || (op & 0x7f3800U) == 0x301000U) {
            bool not1 = ((op >> 14) & 1U) != 0;
            bool notr = !(((op >> 15) & 1U) != 0);
            msl_printf(m, "  { uint _sh=((%s)>>%u)&0xffu; uint _r=((_sh>=32u)?0u:((%s)%s_sh))&(%s(%s)); fo=%s_r; }\n",
                       s2, sh_b, s0, is_l ? "<<" : ">>", not1 ? "~" : "", s1, notr ? "~" : "");
        } else {
            bool not1 = !(((op >> 14) & 1U) != 0);
            bool notr = ((op >> 15) & 1U) != 0;
            msl_printf(m, "  { uint _sh=((%s)>>%u)&0xffu; uint _r=((_sh>=32u)?0u:((%s)%s_sh))|(%s(%s)); fo=%s_r; }\n",
                       s2, sh_b, s0, is_l ? "<<" : ">>", not1 ? "~" : "", s1, notr ? "~" : "");
        }
        return true;
    }
    /* *MKVEC.v4i8 */
    if ((op & 0x7f0000U) == 0x710000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2) ||
            !msl_fmt_src(sh, cl, tup, s3_idx, true, s3)) return false;
        msl_printf(m, "  fo = (((%s)>>%u)&0xffu)|((((%s)>>%u)&0xffu)<<8)|((((%s)>>%u)&0xffu)<<16)|((((%s)>>%u)&0xffu)<<24);\n",
                   s0, ((op>>12)&1U)?16:0, s1, ((op>>13)&1U)?16:0,
                   s2, ((op>>14)&1U)?16:0, s3, ((op>>15)&1U)?16:0);
        return true;
    }
    /* *FADD.f32 */
    if ((op & 0x7e0000U) == 0x2c0000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        unsigned widx = (op >> 9) & 7U;
        unsigned w0 = bi_widen3_lut[widx][0], w1 = bi_widen3_lut[widx][1];
        msl_printf(m, "  { float _r=bi_cl(bi_m(bi_w(%s,%uu),%u,%u)+bi_m(bi_w(%s,%uu),%u,%u),%uu); %s fo=as_u(_r); }\n",
                   s0, w0, (op>>12)&1U, (op>>7)&1U, s1, w1, (op>>6)&1U, (op>>8)&1U,
                   (op>>15)&3U, cl->suppress_nan ? "if(isnan(_r)) _r=0.0f;" : "");
        return true;
    }
    /* *FADD.v2f16 */
    if ((op & 0x7e0000U) == 0x6c0000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        bool gt = (s0_idx > s1_idx), b6 = ((op >> 6) & 1U) != 0;
        unsigned a0 = gt ? 1 : (b6 ? 1 : 0), a1 = gt ? (b6 ? 1 : 0) : 0;
        unsigned cm = (op >> 15) & 3U;
        msl_printf(m, "  { float2 _r=bi_uh2(%s,%uu,%u,%u)+bi_uh2(%s,%uu,%u,%u); fo=pk_h2(bi_cl(_r.x,%uu),bi_cl(_r.y,%uu)); }\n",
                   s0, (op>>9)&3U, a0, (op>>7)&1U, s1, (op>>11)&3U, a1, (op>>8)&1U, cm, cm);
        return true;
    }
    /* *FCMP.f32 */
    if ((op & 0x7c0000U) == 0x240000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        unsigned widx = (op >> 9) & 7U;
        unsigned w0 = bi_widen3_lut[widx][0], w1 = bi_widen3_lut[widx][1];
        msl_printf(m, "  fo = bi_cr32(bi_fc(bi_m(bi_w(%s,%uu),%u,%u), bi_m(bi_w(%s,%uu),%u,%u), %uu), %uu);\n",
                   s0, w0, (op>>12)&1U, (op>>7)&1U, s1, w1, (op>>6)&1U, (op>>8)&1U,
                   (op>>13)&7U, (op>>16)&3U);
        return true;
    }
    /* *FCMP.v2f16 */
    if ((op & 0x7c0000U) == 0x640000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1)) return false;
        bool gt = (s0_idx > s1_idx), b6 = ((op >> 6) & 1U) != 0;
        unsigned a0 = gt ? 1 : (b6 ? 1 : 0), a1 = gt ? (b6 ? 1 : 0) : 0;
        unsigned cf = (op >> 13) & 7U, rt = (op >> 16) & 3U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,%uu,%u,%u), _b=bi_uh2(%s,%uu,%u,%u); fo=bi_cr16(bi_fc(_a.x,_b.x,%uu),%uu)|(bi_cr16(bi_fc(_a.y,_b.y,%uu),%uu)<<16); }\n",
                   s0, (op>>9)&3U, a0, (op>>7)&1U, s1, (op>>11)&3U, a1, (op>>8)&1U,
                   cf, rt, cf, rt);
        return true;
    }
    /* *FMA_RSCALE.f32 */
    if ((op & 0x7c0000U) == 0x280000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2) ||
            !msl_fmt_src(sh, cl, tup, s3_idx, true, s3)) return false;
        unsigned d = (op >> 12) & 7U;
        msl_printf(m, "  { float _a=bi_m(as_f(%s),%u,0), _b=bi_m(as_f(%s),0,%u), _c=bi_m(as_f(%s),0,%u); ",
                   s0, (op>>15)&1U, s1, (op>>16)&1U, s2, (op>>17)&1U);
        if (d == 6) {
            msl_printf(m, "int _sc=int(short((%s)&0xffffu)); ", s3);
        } else {
            msl_printf(m, "int _sc=int(%s); ", s3);
        }
        if (d == 4 || d == 5) {
            msl_printf(m, "float _v=((_a==0.0f||_b==0.0f)?_c:fma(_a,_b,_c)); _v=ldexp(_v,_sc); fo=as_u(_v); }\n");
        } else if (d == 7) {
            msl_printf(m, "float _v=((_a==0.0f||_b==0.0f)?(_a+_c):fma(_a,_b,_c)); _v=ldexp(_v,_sc); fo=as_u(_v); }\n");
        } else if (d < 4) {
            msl_printf(m, "float _v=bi_cl(ldexp(fma(_a,_b,_c),_sc),%uu); fo=as_u(_v); }\n", d);
        } else {
            msl_printf(m, "float _v=ldexp(fma(_a,_b,_c),_sc); fo=as_u(_v); }\n");
        }
        return true;
    }

    /* *FMA_RSCALE.v2f16 (mask=0x7c0000, exact=0x680000) */
    if ((op & 0x7c0000U) == 0x680000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2) ||
            !msl_fmt_src(sh, cl, tup, s3_idx, true, s3)) return false;
        unsigned d = (op >> 12) & 7U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,2u,%u,0), _b=bi_uh2(%s,2u,0,%u), _c=bi_uh2(%s,2u,0,%u); "
                      "uint _s3=%s; int _sc0=int(short(_s3&0xffffu)), _sc1=int(short(_s3>>16)); ",
                   s0, (op>>15)&1U, s1, (op>>16)&1U, s2, (op>>17)&1U, s3);
        if (d == 4 || d == 5) {
            msl_printf(m, "float _v0=((_a.x==0.0f||_b.x==0.0f)?_c.x:fma(_a.x,_b.x,_c.x)); "
                          "float _v1=((_a.y==0.0f||_b.y==0.0f)?_c.y:fma(_a.y,_b.y,_c.y)); "
                          "fo=pk_h2(ldexp(_v0,_sc0),ldexp(_v1,_sc1)); }\n");
        } else if (d == 7) {
            msl_printf(m, "float _v0=((_a.x==0.0f||_b.x==0.0f)?(_a.x+_c.x):fma(_a.x,_b.x,_c.x)); "
                          "float _v1=((_a.y==0.0f||_b.y==0.0f)?(_a.y+_c.y):fma(_a.y,_b.y,_c.y)); "
                          "fo=pk_h2(ldexp(_v0,_sc0),ldexp(_v1,_sc1)); }\n");
        } else if (d < 4) {
            msl_printf(m, "fo=pk_h2(bi_cl(ldexp(fma(_a.x,_b.x,_c.x),_sc0),%uu),bi_cl(ldexp(fma(_a.y,_b.y,_c.y),_sc1),%uu)); }\n",
                       d, d);
        } else {
            msl_printf(m, "fo=pk_h2(ldexp(fma(_a.x,_b.x,_c.x),_sc0),ldexp(fma(_a.y,_b.y,_c.y),_sc1)); }\n");
        }
        return true;
    }
    /* *VN_ASST1.f16 (mask=0x7ff000, exact=0x6eb000) */
    if ((op & 0x7ff000U) == 0x6eb000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, true, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, true, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, true, s2)) return false;
        bool mod_h = ((op >> 9) & 1U) != 0;
        bool mod_l = ((op >> 10) & 1U) != 0;
        unsigned neg2 = (op >> 11) & 1U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,2u,0,0), _b=bi_uh2(%s,2u,0,0); float _c=bi_m(h0_f(%s),0,%u); ",
                   s0, s1, s2, neg2);
        if (mod_h && !mod_l) {
            msl_printf(m, "float _r=_a.y*_a.y+_b.y*_b.y+_c; fo=pk_h2(_r,_r); }\n");
        } else if (mod_l && !mod_h) {
            msl_printf(m, "float _r=_a.x*_a.x+_b.x*_b.x+_c; fo=pk_h2(_r,_r); }\n");
        } else {
            msl_printf(m, "float _r=_a.x*_a.x+_a.y*_a.y+_b.x*_b.x+_b.y*_b.y+_c; fo=pk_h2(_r,_r); }\n");
        }
        return true;
    }

    return false;
#undef MF_SRC
}

static bool msl_emit_branch_target(MslBuf *m, const BiShaderCacheEntry *sh,
                                   const BiDecodedClause *cl, const BiDecodedTuple *tup,
                                   unsigned s2_idx, const char *cond_expr)
{
    uint32_t target_lo = 0;
    if ((s2_idx & 7U) == 4 || (s2_idx & 7U) == 5) {
        if (!msl_eval_const_fau(sh, cl, tup, ((s2_idx & 7U) == 5), &target_lo)) {
            return false;
        }
    } else {
        return false;
    }
    if (target_lo == 0) {
        msl_printf(m, "  if (%s) { _done = true; break; }\n", cond_expr);
        return true;
    }
    uint32_t dst_ci = sh->num_clauses;
    for (uint32_t k = 0; k < sh->num_clauses; k++) {
        if ((uint32_t)(sh->shader_va + sh->clauses[k].byte_off) == target_lo) {
            dst_ci = k;
            break;
        }
    }
    if (dst_ci >= sh->num_clauses) {
        return false;
    }
    msl_printf(m, "  if (%s) { _br = true; _next_ci = %uu; }\n", cond_expr, dst_ci);
    return true;
}

static bool msl_emit_add(MslBuf *m, const BiShaderCacheEntry *sh,
                         const BiDecodedClause *cl, const BiDecodedTuple *tup,
                         const uint32_t rsd[16], uint32_t rt0_reg_fmt,
                         uint32_t var_fmts_packed,
                         uint32_t *tex_mask,
                         uint8_t tex_samp[MALI_METAL_MAX_TEX],
                         uint8_t tex_samp_set[MALI_METAL_MAX_TEX],
                         bool *saw_blend)
{
    uint32_t op = tup->add_bits;
    unsigned s0_idx = op & 7U;
    unsigned s1_idx = (op >> 3) & 7U;
    unsigned s2_idx = (op >> 6) & 7U;
    unsigned sr     = cl->staging_reg;
    char s0[64], s1[64], s2[64];

    /* +NOP / +BARRIER */
    if (op == 0x03d964U || op == 0x0d7874U) {
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +MOV.i32 */
    if ((op & 0x0ffff8U) == 0x03d968U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = %s;\n", s0);
        return true;
    }
    /* +QUIET.f32 */
    if ((op & 0x0ffff8U) == 0x03d970U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  { float _v=as_f(%s); ao=isnan(_v)?0x7fc00000u:as_u(_v); }\n", s0);
        return true;
    }
    /* +IABS.s32 */
    if ((op & 0x0ffff8U) == 0x03dea0U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = uint(abs(int(%s)));\n", s0);
        return true;
    }
    /* +F32_TO_S32/U32.1 & .0, +S32/U32_TO_F32.1 & .0 */
    if ((op & 0x0ffff8U) == 0x03cca0U || (op & 0x0fffc8U) == 0x03c980U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned rm = ((op & 0x0ffff8U) == 0x03cca0U) ? 4U : ((op >> 4) & 3U);
        msl_printf(m, "  ao = uint(bi_f2s(as_f(%s), %uu));\n", s0, rm);
        return true;
    }
    if ((op & 0x0ffff8U) == 0x03cca8U || (op & 0x0fffc8U) == 0x03c988U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned rm = ((op & 0x0ffff8U) == 0x03cca8U) ? 4U : ((op >> 4) & 3U);
        msl_printf(m, "  ao = bi_f2u(as_f(%s), %uu);\n", s0, rm);
        return true;
    }
    if ((op & 0x0ffff8U) == 0x03cd00U || (op & 0x0fffc8U) == 0x03cbc0U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(float(int(%s)));\n", s0);
        return true;
    }
    if ((op & 0x0ffff8U) == 0x03cd08U || (op & 0x0fffc8U) == 0x03cbc8U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(float(%s));\n", s0);
        return true;
    }
    /* +FREXPE.f32.log */
    if ((op & 0x0fffe0U) == 0x03de20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  ao = bi_frexpe(bi_w(%s,%uu), true, false, false);\n", s0, wm);
        return true;
    }
    /* +FREXPM.f32 (.sqrt / .log) */
    if ((op & 0x0fff20U) == 0x03db20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  ao = as_u(bi_frexpm(bi_m(bi_w(%s,%uu),%u,0), false, %s));\n",
                   s0, wm, (op>>6)&1U, ((op>>7)&1U) ? "true" : "false");
        return true;
    }
    if ((op & 0x0fff20U) == 0x03da20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  ao = as_u(bi_frexpm(bi_m(bi_w(%s,%uu),%u,%u), true, false));\n",
                   s0, wm, (op>>6)&1U, (op>>7)&1U);
        return true;
    }
    /* +FREXPE.f32 */
    if ((op & 0x0ffea0U) == 0x03dc20U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  ao = bi_frexpe(bi_w(%s,%uu), false, %s, %s);\n",
                   s0, wm, ((op>>8)&1U) ? "true" : "false", ((op>>6)&1U) ? "true" : "false");
        return true;
    }
    /* +FLOGD.f32 */
    if ((op & 0x0ffff8U) == 0x066340U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(bi_flogd(as_f(%s)));\n", s0);
        return true;
    }
    /* +F16_TO_F32 */
    if ((op & 0x0ffff0U) == 0x03cd10U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(%s(%s));\n", ((op >> 3) & 1U) ? "h1_f" : "h0_f", s0);
        return true;
    }
    /* +S16/U16_TO_F32, +S16/U16_TO_32 */
    if ((op & 0x0fffe8U) == 0x03cce0U || (op & 0x0fffe8U) == 0x03cce8U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned sh = ((op >> 4) & 1U) ? 16 : 0;
        if (op & 8U) {
            msl_printf(m, "  ao = as_u(float(((%s)>>%u)&0xffffu));\n", s0, sh);
        } else {
            msl_printf(m, "  ao = as_u(float(int(short(((%s)>>%u)&0xffffu))));\n", s0, sh);
        }
        return true;
    }
    if ((op & 0x0fffe8U) == 0x03ccc0U || (op & 0x0fffe8U) == 0x03ccc8U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned sh = ((op >> 4) & 1U) ? 16 : 0;
        if (op & 8U) {
            msl_printf(m, "  ao = ((%s)>>%u)&0xffffu;\n", s0, sh);
        } else {
            msl_printf(m, "  ao = uint(int(short(((%s)>>%u)&0xffffu)));\n", s0, sh);
        }
        return true;
    }
    /* +SWZ.v2i16 */
    if ((op & 0x0fffc8U) == 0x03d948U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  { uint2 _v=bi_uu16(%s,%uu); ao=_v.x|(_v.y<<16); }\n", s0, (op >> 4) & 3U);
        return true;
    }
    /* +QUIET.v2f16 */
    if ((op & 0x0fffc8U) == 0x03d900U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  { float2 _v=bi_uh2(%s,%uu,0,0); ao=pk_h2(_v.x,_v.y); }\n", s0, (op >> 4) & 3U);
        return true;
    }
    /* +FRCP_APPROX / +FRCP.f32 */
    if ((op & 0x0fffc0U) == 0x067000U || (op & 0x0fffa0U) == 0x066000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(1.0f / bi_m(as_f(%s),%u,%u));\n", s0, (op>>4)&1U, (op>>3)&1U);
        return true;
    }
    /* +FRSQ_APPROX / +FRSQ.f32 */
    if ((op & 0x0fffc0U) == 0x067100U || (op & 0x0fffa0U) == 0x066100U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = as_u(rsqrt(bi_m(as_f(%s),%u,%u)));\n", s0, (op>>4)&1U, (op>>3)&1U);
        return true;
    }
    /* +FRCP.f16 / +FRSQ.f16 */
    if ((op & 0x0ffec0U) == 0x067080U || (op & 0x0ffec0U) == 0x067280U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        bool is_rsq = ((op & 0x0ffec0U) == 0x067280U);
        msl_printf(m, "  { float _v=bi_m(%s(%s),%u,%u); float _r=%s(_v); ao=pk_h2(_r,_r); }\n",
                   ((op>>8)&1U) ? "h1_f" : "h0_f", s0, (op>>4)&1U, (op>>3)&1U,
                   is_rsq ? "rsqrt" : "1.0f/");
        return true;
    }
    /* +ATEST */
    if ((op & 0x0fff00U) == 0x0c8f00U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned afunc = rsd ? ((rsd[9] >> 21) & 7U) : 0U;
        if (afunc >= 1 && afunc <= 6) {
            return false; /* rare legacy alpha-test -> CPU fallback */
        }
        bool a2c = rsd && (((rsd[9] >> 17) & 1U) != 0);
        bool a2c_inv = rsd && (((rsd[9] >> 18) & 1U) != 0);
        unsigned w1 = (op >> 6) & 3U;
        unsigned wm = (w1 >= 2) ? (w1 - 1) : 0;
        msl_printf(m, "  { uint _cov = %s;\n", s0);
        if (a2c) {
            msl_printf(m, "    float _al = bi_w(%s,%uu); bool _z=(_al<=0.0f); if (%s_z) _cov=0u;\n",
                       s1, wm, a2c_inv ? "!" : "");
        }
        if (sr < 64) {
            msl_printf(m, "    r[%u] = _cov;\n", sr);
        }
        if (cl->td) {
            msl_printf(m, "    if (_cov == 0u) discard_fragment();\n");
        }
        msl_printf(m, "    ao = _cov; }\n");
        return true;
    }
    /* +MKVEC.v2i16 */
    if ((op & 0x0fff00U) == 0x075300U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        msl_printf(m, "  ao = (((%s)>>%u)&0xffffu)|((((%s)>>%u)&0xffffu)<<16);\n",
                   s0, ((op>>6)&1U)?16:0, s1, ((op>>7)&1U)?16:0);
        return true;
    }
    /* +IADD.0 / +ISUB.0 */
    if ((op & 0x0ffe40U) == 0x0bc600U || (op & 0x0ffe40U) == 0x0bd600U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        bool is_sub = ((op & 0x0ffe40U) == 0x0bd600U);
        bool sat = ((op >> 8) & 1U) != 0;
        if (sat) {
            return false;
        }
        msl_printf(m, "  ao = (%s) %c (%s);\n", s0, is_sub ? '-' : '+', s1);
        return true;
    }
    /* +JUMP / +BRANCH_NO_DIVERG / +BRANCH_DIVERG */
    if ((op & 0x0ffe3fU) == 0x06fe34U || (op & 0x0ffe3fU) == 0x06fa34U ||
        (op & 0x0ffe3fU) == 0x06f83cU) {
        msl_printf(m, "  ao = 0u;\n");
        return msl_emit_branch_target(m, sh, cl, tup, s2_idx, "true");
    }
    /* +BLEND */
    if ((op & 0x0ffe00U) == 0x0ca800U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        if (tup->fau_idx >= 9 && tup->fau_idx <= 15) {
            return false; /* MRT RT1..RT7 -> CPU fallback */
        }
        *saw_blend = true;
        msl_printf(m, "  if ((%s) != 0u) {\n", s0);
        if (rt0_reg_fmt == 0) {
            msl_printf(m, "    _out = float4(h0_f(r[%u]), h1_f(r[%u]), h0_f(r[%u]), h1_f(r[%u]));\n",
                       sr, sr, (sr + 1) & 63, (sr + 1) & 63);
        } else {
            msl_printf(m, "    _out = float4(as_f(r[%u]), as_f(r[%u]), as_f(r[%u]), as_f(r[%u]));\n",
                       sr, (sr + 1) & 63, (sr + 2) & 63, (sr + 3) & 63);
        }
        msl_printf(m, "    _out = select(_out, float4(0.0f), isnan(_out));\n");
        msl_printf(m, "    _wrote = true;\n  }\n  ao = 0u;\n");
        return true;
    }
    /* +VAR_TEX */
    if ((op & 0x0ffd00U) == 0x0ca000U || (op & 0x0ffd00U) == 0x0ca100U) {
        bool is_f16 = ((op >> 8) & 1U) != 0;
        unsigned var_idx = op & 7U;
        unsigned tex_idx = (op >> 3) & 3U;
        if (var_idx >= MALI_METAL_MAX_VARS) return false;
        if (!msl_register_tex(tex_mask, tex_samp, tex_samp_set, tex_idx, tex_idx)) return false;
        char expr[96];
        snprintf(expr, sizeof(expr), "tex%u.sample(samp%u, in.v%u.xy)", tex_idx, tex_idx, var_idx);
        msl_emit_pack_tex(m, sr, is_f16, 0, 0xfU, expr);
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +LD_VAR_FLAT_IMM.1 */
    if ((op & 0x0ffc00U) == 0x0cf800U) {
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        if (!msl_emit_load_var(m, sr, var_idx, true, vecsize, MALI_REGFMT_AUTO, var_fmts_packed)) {
            return false;
        }
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +TEXC (immediate-index 2D sample or texelFetch) */
    if ((op & 0x0ffc00U) == 0x0d7000U) {
        uint32_t desc = 0;
        if ((s2_idx & 7U) == 4 && tup->fau_fast_kind == BI_FAU_CONST) {
            desc = tup->fau_const_lo;
        } else if ((s2_idx & 7U) == 5 && tup->fau_fast_kind == BI_FAU_CONST) {
            desc = tup->fau_const_hi;
        } else {
            return false;
        }
        bool imm_idx = ((desc >> 11) & 1U) != 0;
        if (!imm_idx && ((desc >> 2) & 3U) == 1U) {
            /* Dual texturing */
            if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
                !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
            unsigned samp0 = desc & 3U, tex0 = (desc >> 4) & 3U;
            unsigned samp1 = (desc >> 6) & 3U, tex1 = (desc >> 8) & 3U;
            unsigned sr1 = (desc >> 12) & 0x3fU;
            unsigned fmt1 = (desc >> 18) & 7U, mask1 = (desc >> 21) & 0xfU;
            unsigned fmt0 = (desc >> 25) & 7U, mask0 = (desc >> 28) & 0xfU;
            if (!msl_register_tex(tex_mask, tex_samp, tex_samp_set, tex0, samp0)) return false;
            if (!msl_register_tex(tex_mask, tex_samp, tex_samp_set, tex1, samp1)) return false;
            char e0[128], e1[128];
            snprintf(e0, sizeof(e0), "tex%u.sample(samp%u, float2(as_f(%s), as_f(%s)))", tex0, tex0, s0, s1);
            snprintf(e1, sizeof(e1), "tex%u.sample(samp%u, float2(as_f(%s), as_f(%s)))", tex1, tex1, s0, s1);
            msl_emit_pack_tex(m, sr, fmt0 < 4, fmt0 & 3U, mask0, e0);
            msl_emit_pack_tex(m, sr1, fmt1 < 4, fmt1 & 3U, mask1, e1);
            msl_printf(m, "  ao = 0u;\n");
            return true;
        }
        if (!imm_idx) {
            return false;
        }
        unsigned tex_op   = (desc >> 12) & 7U;
        bool has_offset   = ((desc >> 15) & 1U) != 0;
        bool has_shadow   = ((desc >> 16) & 1U) != 0;
        bool has_array    = ((desc >> 17) & 1U) != 0;
        unsigned dim      = (desc >> 18) & 3U;
        unsigned lod_mode = (desc >> 20) & 7U;
        unsigned fmt      = (desc >> 24) & 0xfU;
        unsigned mask     = (desc >> 28) & 0xfU;
        unsigned tex_idx  = (desc >> 4) & 0x7fU;
        unsigned samp_idx = desc & 0xfU;
        if (has_offset || has_shadow || has_array || dim == 3) {
            return false;
        }
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        if (!msl_register_tex(tex_mask, tex_samp, tex_samp_set, tex_idx, samp_idx)) return false;
        char expr[192];
        if (tex_op == 6 && lod_mode <= 3) {
            snprintf(expr, sizeof(expr),
                     "tex%u.read(uint2(clamp(int(%s),0,int(u.tex_dims[%u].x)-1), clamp(int(%s),0,int(u.tex_dims[%u].y)-1)))",
                     tex_idx, s0, tex_idx, s1, tex_idx);
        } else {
            snprintf(expr, sizeof(expr),
                     "tex%u.sample(samp%u, float2(as_f(%s), as_f(%s)))",
                     tex_idx, tex_idx, s0, s1);
        }
        bool is_f16 = (fmt < 4) || (fmt == 12) || (fmt == 13);
        unsigned clamp_m = (fmt < 8) ? (fmt & 3U) : 0U;
        msl_emit_pack_tex(m, sr, is_f16, clamp_m, mask, expr);
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +ICMP.{i32,s32,u32} */
    if ((op & 0x0ffb80U) == 0x07b300U || (op & 0x0ffb80U) == 0x07b200U ||
        (op & 0x0ffb80U) == 0x07b280U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned rt = ((op >> 10) & 1U) ? 2U : 0U;
        if ((op & 0x0ffb80U) == 0x07b300U) {
            msl_printf(m, "  ao = bi_cr32((%s) %s (%s), %uu);\n", s0, ((op>>6)&1U)?"!=":"==", s1, rt);
        } else if ((op & 0x0ffb80U) == 0x07b200U) {
            msl_printf(m, "  ao = bi_cr32(int(%s) %s int(%s), %uu);\n", s0, ((op>>6)&1U)?">=":">", s1, rt);
        } else {
            msl_printf(m, "  ao = bi_cr32((%s) %s (%s), %uu);\n", s0, ((op>>6)&1U)?">=":">", s1, rt);
        }
        return true;
    }
    /* +FROUND.f32 / +FROUND.v2f16 */
    if ((op & 0x0ff860U) == 0x03e820U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned w0 = (op >> 3) & 3U;
        unsigned wm = (w0 >= 2) ? (w0 - 1) : 0;
        msl_printf(m, "  ao = as_u(bi_rnd(bi_m(bi_w(%s,%uu),%u,%u),%uu));\n",
                   s0, wm, (op>>7)&1U, (op>>8)&1U, (op>>9)&3U);
        return true;
    }
    if ((op & 0x0ff860U) == 0x03e800U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned rm = (op >> 9) & 3U;
        msl_printf(m, "  { float2 _v=bi_uh2(%s,%uu,%u,%u); ao=pk_h2(bi_rnd(_v.x,%uu),bi_rnd(_v.y,%uu)); }\n",
                   s0, (op>>3)&3U, (op>>7)&1U, (op>>8)&1U, rm, rm);
        return true;
    }
    /* +DISCARD.f32 */
    if ((op & 0x0ff800U) == 0x0c8800U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        static const uint8_t d_widen[5][2] = { {1,1}, {2,1}, {1,2}, {2,2}, {0,0} };
        static const uint8_t cm_map[4] = { 0, 3, 4, 5 };
        unsigned cm = (op >> 6) & 3U, wm = (op >> 8) & 7U;
        unsigned w0 = (wm < 5) ? d_widen[wm][0] : 0;
        unsigned w1 = (wm < 5) ? d_widen[wm][1] : 0;
        msl_printf(m, "  if (bi_fc(bi_w(%s,%uu), bi_w(%s,%uu), %uu)) discard_fragment();\n  ao = 0u;\n",
                   s0, w0, s1, w1, cm_map[cm]);
        return true;
    }
    /* +MUX.i32 */
    if ((op & 0x0ff800U) == 0x074000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, false, s2)) return false;
        switch ((op >> 9) & 3U) {
        case 0: msl_printf(m, "  ao = (int(%s) < 0) ? (%s) : (%s);\n", s2, s0, s1); break;
        case 1: msl_printf(m, "  ao = ((%s) == 0u) ? (%s) : (%s);\n", s2, s0, s1); break;
        case 2: msl_printf(m, "  ao = (((%s) & 0x7fffffffu) == 0u) ? (%s) : (%s);\n", s2, s0, s1); break;
        default: msl_printf(m, "  { uint _c=%s; ao = (_c & (%s)) | (~_c & (%s)); }\n", s2, s0, s1); break;
        }
        return true;
    }
    /* +BRANCHZ */
    if ((op & 0x0ff000U) == 0x06f000U && ((op >> 4) & 3U) < 3U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        unsigned wmode = (op >> 4) & 3U, bit3 = (op >> 3) & 1U, cmp_hi = (op >> 9) & 7U;
        char cexpr[160];
        if (cmp_hi == 4) {
            if (wmode == 0) snprintf(cexpr, sizeof(cexpr), "((%s)%s0u)", s0, bit3?"==":"!=");
            else if (wmode == 1) snprintf(cexpr, sizeof(cexpr), "(((%s)>>16)%s0u)", s0, bit3?"==":"!=");
            else snprintf(cexpr, sizeof(cexpr), "(((%s)&0xffffu)%s0u)", s0, bit3?"==":"!=");
        } else if (cmp_hi < 4) {
            static const char *const cs[4] = { "<", "<=", ">=", ">" };
            if (bit3) {
                if (wmode == 0) snprintf(cexpr, sizeof(cexpr), "(int(%s)%s0)", s0, cs[cmp_hi]);
                else if (wmode == 1) snprintf(cexpr, sizeof(cexpr), "(int(short((%s)>>16))%s0)", s0, cs[cmp_hi]);
                else snprintf(cexpr, sizeof(cexpr), "(int(short((%s)&0xffffu))%s0)", s0, cs[cmp_hi]);
            } else {
                if (wmode == 0) snprintf(cexpr, sizeof(cexpr), "((%s)%s0u)", s0, cs[cmp_hi]);
                else if (wmode == 1) snprintf(cexpr, sizeof(cexpr), "(((%s)>>16)%s0u)", s0, cs[cmp_hi]);
                else snprintf(cexpr, sizeof(cexpr), "(((%s)&0xffffu)%s0u)", s0, cs[cmp_hi]);
            }
        } else {
            static const uint8_t fz_cmp[6] = { 3, 0, 2, 1, 5, 4 };
            unsigned key = ((cmp_hi << 1) | bit3) - 10U;
            if (key >= 6) return false;
            const char *fexpr = (wmode == 0) ? "as_f" : (wmode == 1 ? "h1_f" : "h0_f");
            snprintf(cexpr, sizeof(cexpr), "bi_fc(%s(%s), 0.0f, %uu)", fexpr, s0, fz_cmp[key]);
        }
        msl_printf(m, "  ao = 0u;\n");
        return msl_emit_branch_target(m, sh, cl, tup, s2_idx, cexpr);
    }
    /* +V2F32_TO_V2F16 */
    if ((op & 0x0fe000U) == 0x076000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned ab = (op >> 6) & 1U, ng = (op >> 7) & 1U, cm = (op >> 8) & 3U;
        msl_printf(m, "  ao = pk_h2(bi_cl(bi_m(as_f(%s),%u,%u),%uu), bi_cl(bi_m(as_f(%s),%u,%u),%uu));\n",
                   s0, ab, ng, cm, s1, ab, ng, cm);
        return true;
    }
    /* +LD_VAR_SPECIAL.1 / .0 */
    if ((op & 0x0fc3e0U) == 0x0cc0a0U || (op & 0x07c3e0U) == 0x0500a0U) {
        bool is_f16 = ((op & 0x07c3e0U) == 0x0500a0U) && (((op >> 19) & 1U) != 0);
        unsigned vname = (op >> 3) & 3U;
        if (vname == 0) {
            if (is_f16) msl_printf(m, "  r[%u] = pk_h2(0.5f, 0.5f);\n", sr);
            else msl_printf(m, "  r[%u] = as_u(0.5f); r[%u] = as_u(0.5f);\n", sr, (sr+1)&63);
        } else if (vname == 2) {
            msl_printf(m, "  r[%u] = %s(in.pos.w);\n", sr, is_f16 ? "pk_h2(in.pos.w,0.0f)+0u*" : "as_u");
            if (is_f16) {
                return false;
            }
        } else if (vname == 3) {
            if (is_f16) return false;
            msl_printf(m, "  r[%u] = as_u(in.pos.z);\n", sr);
        }
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +LD_VAR_IMM.1 */
    if ((op & 0x0fc000U) == 0x0cc000U) {
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        if (!msl_emit_load_var(m, sr, var_idx, false, vecsize, MALI_REGFMT_AUTO, var_fmts_packed)) {
            return false;
        }
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +MUX.v2i16 */
    if ((op & 0x0fc000U) == 0x070000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1) ||
            !msl_fmt_src(sh, cl, tup, s2_idx, false, s2)) return false;
        unsigned swa = ((op >> 13) & 1U) ? 1 : 2;
        unsigned swb = ((op >> 12) & 1U) ? 1 : 2;
        unsigned swc = ((op >> 11) & 1U) ? 1 : 2;
        unsigned md  = (op >> 9) & 3U;
        msl_printf(m, "  { uint2 _a=bi_uu16(%s,%uu), _b=bi_uu16(%s,%uu), _c=bi_uu16(%s,%uu); uint _r0,_r1; ",
                   s0, swa, s1, swb, s2, swc);
        if (md == 0) msl_printf(m, "_r0=(short(_c.x)<0)?_a.x:_b.x; _r1=(short(_c.y)<0)?_a.y:_b.y; ");
        else if (md == 1) msl_printf(m, "_r0=(_c.x==0u)?_a.x:_b.x; _r1=(_c.y==0u)?_a.y:_b.y; ");
        else if (md == 2) msl_printf(m, "_r0=((_c.x&0x7fffu)==0u)?_a.x:_b.x; _r1=((_c.y&0x7fffu)==0u)?_a.y:_b.y; ");
        else msl_printf(m, "_r0=(_c.x&_a.x)|((~_c.x&_b.x)&0xffffu); _r1=(_c.y&_a.y)|((~_c.y&_b.y)&0xffffu); ");
        msl_printf(m, "ao=(_r0&0xffffu)|((_r1&0xffffu)<<16); }\n");
        return true;
    }
    /* +CLPER.i32 */
    if ((op & 0x0fc000U) == 0x07c000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0)) return false;
        msl_printf(m, "  ao = %s;\n", s0);
        return true;
    }
    /* +TEXS_2D.{f32,f16} */
    if ((op & 0x0fc000U) == 0x058000U || (op & 0x0fc000U) == 0x0d8000U) {
        bool is_f16 = ((op >> 19) & 1U) != 0;
        unsigned tex_idx  = (op >> 6) & 7U;
        unsigned samp_idx = (op >> 10) & 7U;
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        if (!msl_register_tex(tex_mask, tex_samp, tex_samp_set, tex_idx, samp_idx)) return false;
        char expr[160];
        snprintf(expr, sizeof(expr), "tex%u.sample(samp%u, float2(as_f(%s), as_f(%s)))",
                 tex_idx, tex_idx, s0, s1);
        msl_emit_pack_tex(m, sr, is_f16, 0, 0xfU, expr);
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +BRANCH */
    if ((op & 0x0f8000U) == 0x068000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned gt = (s0_idx > s1_idx) ? 1U : 0U;
        unsigned idx = ((op >> 12) & 7U) | (((op >> 9) & 7U) << 3);
        const BiBranchEntry *be = &bi_branch_lut[gt][idx];
        char cexpr[192];
        static const char *const ics[6] = { "==", "!=", "<", "<=", ">", ">=" };
        switch (be->dtype) {
        case BR_T_F32:
            snprintf(cexpr, sizeof(cexpr), "bi_fc(bi_w(%s,%uu), bi_w(%s,%uu), %uu)",
                     s0, be->w0, s1, be->w1, be->cmpf);
            break;
        case BR_T_F16:
            snprintf(cexpr, sizeof(cexpr), "bi_fc(%s(%s), %s(%s), %uu)",
                     (be->w0 == 2) ? "h1_f" : "h0_f", s0,
                     (be->w1 == 2) ? "h1_f" : "h0_f", s1, be->cmpf);
            break;
        case BR_T_I32:
            snprintf(cexpr, sizeof(cexpr), "((%s)%s(%s))", s0, (be->cmpf == BR_C_EQ) ? "==" : "!=", s1);
            break;
        case BR_T_S32:
            if (be->cmpf >= 6) return false;
            snprintf(cexpr, sizeof(cexpr), "(int(%s)%sint(%s))", s0, ics[be->cmpf], s1);
            break;
        case BR_T_U32:
            if (be->cmpf >= 6) return false;
            snprintf(cexpr, sizeof(cexpr), "((%s)%s(%s))", s0, ics[be->cmpf], s1);
            break;
        default:
            return false;
        }
        msl_printf(m, "  ao = 0u;\n");
        return msl_emit_branch_target(m, sh, cl, tup, s2_idx, cexpr);
    }
    /* +FMAX/+FMIN.v2f16 */
    if ((op & 0x0f8000U) == 0x080000U || (op & 0x0f8000U) == 0x090000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        bool is_min = ((op >> 16) & 1U) != 0;
        bool gt = (s0_idx > s1_idx), b6 = ((op >> 6) & 1U) != 0;
        unsigned a0 = gt ? 1 : (b6 ? 1 : 0), a1 = gt ? (b6 ? 1 : 0) : 0;
        unsigned sem = (op >> 13) & 3U;
        const char *fn = is_min ? "bi_fmin" : "bi_fmax";
        msl_printf(m, "  { float2 _a=bi_uh2(%s,%uu,%u,%u), _b=bi_uh2(%s,%uu,%u,%u); ao=pk_h2(%s(_a.x,_b.x,%uu),%s(_a.y,_b.y,%uu)); }\n",
                   s0, (op>>9)&3U, a0, (op>>7)&1U, s1, (op>>11)&3U, a1, (op>>8)&1U, fn, sem, fn, sem);
        return true;
    }
    /* +FMAX/+FMIN.f32 */
    if ((op & 0x0f0600U) == 0x000000U || (op & 0x0f0600U) == 0x010000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        bool is_min = ((op >> 16) & 1U) != 0;
        msl_printf(m, "  ao = as_u(bi_cl(%s(bi_m(as_f(%s),%u,%u), bi_m(as_f(%s),%u,%u), %uu), %uu));\n",
                   is_min ? "bi_fmin" : "bi_fmax",
                   s0, (op>>15)&1U, (op>>7)&1U, s1, (op>>6)&1U, (op>>8)&1U,
                   (op>>13)&3U, (op>>11)&3U);
        return true;
    }
    /* +FADD.f32.0 */
    if ((op & 0x0f0000U) == 0x020000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned widx = (op >> 9) & 3U;
        unsigned w0 = bi_widen2_lut[widx][0], w1 = bi_widen2_lut[widx][1];
        msl_printf(m, "  { float _r=bi_cl(bi_m(bi_w(%s,%uu),%u,%u)+bi_m(bi_w(%s,%uu),%u,%u),%uu); %s ao=as_u(_r); }\n",
                   s0, w0, (op>>15)&1U, (op>>7)&1U, s1, w1, (op>>6)&1U, (op>>8)&1U,
                   (op>>11)&3U, cl->suppress_nan ? "if(isnan(_r)) _r=0.0f;" : "");
        return true;
    }
    /* +FADD.v2f16 */
    if ((op & 0x0f0000U) == 0x0a0000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        msl_printf(m, "  { float2 _r=bi_uh2(%s,%uu,%u,%u)+bi_uh2(%s,%uu,%u,%u); ao=pk_h2(_r.x,_r.y); }\n",
                   s0, (op>>9)&3U, (op>>15)&1U, (op>>7)&1U, s1, (op>>11)&3U, (op>>6)&1U, (op>>8)&1U);
        return true;
    }
    /* +FCMP.f32 */
    if ((op & 0x0f0000U) == 0x030000U && (op & 0x0fc000U) != 0x03c000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned widx = (op >> 9) & 3U;
        unsigned w0 = bi_widen2_lut[widx][0], w1 = bi_widen2_lut[widx][1];
        msl_printf(m, "  ao = bi_cr32(bi_fc(bi_m(bi_w(%s,%uu),%u,%u), bi_m(bi_w(%s,%uu),%u,0), %uu), %uu);\n",
                   s0, w0, (op>>11)&1U, (op>>13)&1U, s1, w1, (op>>12)&1U,
                   (op>>6)&7U, (op>>14)&3U);
        return true;
    }
    /* +FCMP.v2f16 */
    if ((op & 0x0f0000U) == 0x0b0000U && (op & 0x0fc000U) != 0x0bc000U) {
        if (!msl_fmt_src(sh, cl, tup, s0_idx, false, s0) ||
            !msl_fmt_src(sh, cl, tup, s1_idx, false, s1)) return false;
        unsigned cf = (op >> 6) & 7U, rt = (op >> 14) & 3U;
        msl_printf(m, "  { float2 _a=bi_uh2(%s,%uu,0,%u), _b=bi_uh2(%s,%uu,0,0); ao=bi_cr16(bi_fc(_a.x,_b.x,%uu),%uu)|(bi_cr16(bi_fc(_a.y,_b.y,%uu),%uu)<<16); }\n",
                   s0, (op>>9)&3U, (op>>13)&1U, s1, (op>>11)&3U, cf, rt, cf, rt);
        return true;
    }
    /* +LD_VAR_FLAT_IMM.0 */
    if ((op & 0x07f800U) == 0x053800U) {
        static const uint8_t flat_fmt[4] = {
            MALI_REGFMT_F32, MALI_REGFMT_U32, MALI_REGFMT_F16, MALI_REGFMT_S32
        };
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        unsigned fk = ((op >> 10) & 1U) | (((op >> 19) & 1U) << 1);
        if (!msl_emit_load_var(m, sr, var_idx, true, vecsize, flat_fmt[fk], var_fmts_packed)) {
            return false;
        }
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }
    /* +LD_VAR_IMM.0 */
    if ((op & 0x07c000U) == 0x050000U) {
        unsigned var_idx = (op >> 3) & 0x1fU;
        unsigned vecsize = (op >> 8) & 3U;
        unsigned rfmt = ((op >> 19) & 1U) ? MALI_REGFMT_F16 : MALI_REGFMT_F32;
        if (!msl_emit_load_var(m, sr, var_idx, false, vecsize, rfmt, var_fmts_packed)) {
            return false;
        }
        msl_printf(m, "  ao = 0u;\n");
        return true;
    }

    return false;
}

static bool msl_emit_wb(MslBuf *m, uint8_t op, uint8_t reg, const char *val)
{
    reg &= 63U;
    switch (op) {
    case BI_OP_WRITE:
        msl_printf(m, "  r[%u] = %s;\n", reg, val);
        break;
    case BI_OP_WRITE_LO:
        msl_printf(m, "  r[%u] = (r[%u] & 0xffff0000u) | ((%s) & 0xffffu);\n", reg, reg, val);
        break;
    case BI_OP_WRITE_HI:
        msl_printf(m, "  r[%u] = (r[%u] & 0x0000ffffu) | ((%s) & 0xffff0000u);\n", reg, reg, val);
        break;
    default:
        break;
    }
    return true;
}

#define BI_MSL_CACHE_SIZE 128

typedef struct {
    bool     valid;
    bool     supported;
    uint64_t shader_key;
    uint32_t tex_mask;
    uint8_t  tex_samp[MALI_METAL_MAX_TEX];
    uint64_t lru;
} BiMslCacheEntry;

static BiMslCacheEntry g_msl_cache[BI_MSL_CACHE_SIZE];
static uint64_t        g_msl_lru = 1;

static uint64_t bi_compute_msl_key(const BiShaderCacheEntry *sh,
                                   uint32_t rsd15, uint32_t rsd9_atest,
                                   uint32_t rt0_reg_fmt,
                                   uint32_t var_fmts_packed)
{
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ sh->num_clauses) * 1099511628211ULL;
    h = (h ^ ((uint64_t)rsd15 << 32 | rsd9_atest)) * 1099511628211ULL;
    h = (h ^ ((uint64_t)var_fmts_packed << 8 | rt0_reg_fmt)) * 1099511628211ULL;
    for (uint32_t ci = 0; ci < sh->num_clauses; ci++) {
        const BiDecodedClause *cl = &sh->clauses[ci];
        h = (h ^ (((uint64_t)cl->num_tuples << 24) | ((uint64_t)cl->staging_reg << 8) |
                  ((uint64_t)cl->flow_control << 2) | (cl->td ? 1u : 0u))) * 1099511628211ULL;
        for (unsigned ti = 0; ti < cl->num_tuples; ti++) {
            const BiDecodedTuple *t = &cl->tuples[ti];
            uint64_t w0 = ((uint64_t)t->fma_bits << 24) | t->add_bits;
            uint64_t w1 = ((uint64_t)t->fau_const_hi << 32) | t->fau_const_lo;
            uint64_t w2 = ((uint64_t)t->r0) | ((uint64_t)t->r1 << 8) |
                          ((uint64_t)t->r2 << 16) | ((uint64_t)t->fau_idx << 24) |
                          ((uint64_t)t->wb_fma_op << 32) | ((uint64_t)t->wb_fma_reg << 40) |
                          ((uint64_t)t->wb_add_op << 48) | ((uint64_t)t->wb_add_reg << 56);
            h = (h ^ w0) * 1099511628211ULL;
            h = (h ^ w1) * 1099511628211ULL;
            h = (h ^ w2) * 1099511628211ULL;
        }
    }
    return h;
}

static const char *const kMslPrologue =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct MaliUniforms {\n"
"  uint2 push_u[128]; float4 tex_dims[4];\n"
"  uint fb_w; uint fb_h; uint prim_id; uint coverage;\n"
"};\n"
"struct MaliFragIn {\n"
"  float4 pos [[position]];\n"
"  float4 v0; float4 v1; float4 v2; float4 v3;\n"
"  float4 v4; float4 v5; float4 v6; float4 v7;\n"
"  float4 f0 [[flat]]; float4 f1 [[flat]]; float4 f2 [[flat]]; float4 f3 [[flat]];\n"
"  float4 f4 [[flat]]; float4 f5 [[flat]]; float4 f6 [[flat]]; float4 f7 [[flat]];\n"
"  uint4  u0 [[flat]]; uint4  u1 [[flat]]; uint4  u2 [[flat]]; uint4  u3 [[flat]];\n"
"  uint4  u4 [[flat]]; uint4  u5 [[flat]]; uint4  u6 [[flat]]; uint4  u7 [[flat]];\n"
"};\n"
"inline float as_f(uint u) { return as_type<float>(u); }\n"
"inline uint as_u(float f) { return as_type<uint>(f); }\n"
"inline float h0_f(uint u) { return float(as_type<half>(ushort(u & 0xffffu))); }\n"
"inline float h1_f(uint u) { return float(as_type<half>(ushort(u >> 16))); }\n"
"inline uint pk_h2(float a, float b) { return as_type<uint>(half2(half(a), half(b))); }\n"
"inline float bi_w(uint u, uint w) { return (w==1u)?h0_f(u):((w==2u)?h1_f(u):as_f(u)); }\n"
"inline float bi_m(float v, bool ab, bool ng) { if(ab) v=fabs(v); if(ng) v=-v; return v; }\n"
"inline float bi_cl(float v, uint c) {\n"
"  if (c==0u) return v; if (isnan(v)) return 0.0f;\n"
"  if (c==1u) return max(v, 0.0f); if (c==2u) return clamp(v, -1.0f, 1.0f); return saturate(v);\n"
"}\n"
"inline float2 bi_uh2(uint u, uint sw, bool ab, bool ng) {\n"
"  float l=h0_f(u), h=h1_f(u);\n"
"  float2 r = (sw==0u)?float2(l,l):((sw==1u)?float2(h,l):((sw==2u)?float2(l,h):float2(h,h)));\n"
"  if (ab) r = fabs(r); if (ng) r = -r; return r;\n"
"}\n"
"inline uint2 bi_uu16(uint u, uint sw) {\n"
"  uint l=u&0xffffu, h=u>>16;\n"
"  return (sw==0u)?uint2(l,l):((sw==1u)?uint2(h,l):((sw==2u)?uint2(l,h):uint2(h,h)));\n"
"}\n"
"inline bool bi_fc(float a, float b, uint cf) {\n"
"  switch(cf) {\n"
"  case 0u: return a==b; case 1u: return a>b; case 2u: return a>=b; case 3u: return a!=b;\n"
"  case 4u: return a<b; case 5u: return a<=b; default: return true; }\n"
"}\n"
"inline uint bi_cr32(bool c, uint rt) { if(!c) return 0u; return (rt==0u)?1u:((rt==1u)?0x3f800000u:0xffffffffu); }\n"
"inline uint bi_cr16(bool c, uint rt) { if(!c) return 0u; return (rt==0u)?1u:((rt==1u)?0x3c00u:0xffffu); }\n"
"inline float bi_fmin(float a, float b, uint s) { if(isnan(a)) return b; if(isnan(b)) return a; return min(a,b); }\n"
"inline float bi_fmax(float a, float b, uint s) { if(isnan(a)) return b; if(isnan(b)) return a; return max(a,b); }\n"
"inline float bi_rnd(float v, uint rm) {\n"
"  switch(rm) { case 0u: return rint(v); case 1u: return ceil(v); case 2u: return floor(v); case 3u: return trunc(v); default: return round(v); }\n"
"}\n"
"inline int bi_f2s(float v, uint rm) { if(isnan(v)) return 0; float r=bi_rnd(v,rm); if(r>=2147483648.0f) return 2147483647; if(r<=-2147483648.0f) return -2147483647-1; return int(r); }\n"
"inline uint bi_f2u(float v, uint rm) { if(isnan(v)||v<=0.0f) return 0u; float r=bi_rnd(v,rm); if(r>=4294967296.0f) return 0xffffffffu; return uint(r); }\n"
"inline uint bi_frexpe(float v, bool is_log, bool is_sqrt, bool neg_out) {\n"
"  if (!isfinite(v) || v == 0.0f) return 0u;\n"
"  int exp = 0; float m = frexp(v, exp); int e;\n"
"  if (is_log) { e = (fabs(m) < 0.75f) ? (exp - 1) : exp; }\n"
"  else if (is_sqrt) { int ei = exp - 1; int hf = (ei >= 0) ? (ei / 2) : -((-ei + 1) / 2); e = hf + 1; }\n"
"  else { e = exp; }\n"
"  return uint(neg_out ? -e : e);\n"
"}\n"
"inline float bi_frexpm(float v, bool is_log, bool is_sqrt) {\n"
"  if (!isfinite(v) || v == 0.0f) return v;\n"
"  int exp = 0; float m = frexp(v, exp);\n"
"  if (is_log) return (fabs(m) < 0.75f) ? (m * 2.0f) : m;\n"
"  if (is_sqrt) { int ei = exp - 1; return ((ei & 1) == 0) ? (m * 0.5f) : m; }\n"
"  return m;\n"
"}\n"
"inline float bi_flogd(float v) {\n"
"  if (isnan(v) || v < 0.0f) return NAN; if (v == 0.0f || isinf(v)) return INFINITY;\n"
"  float a1 = bi_frexpm(v, true, false); float d = a1 - 1.0f;\n"
"  return (fabs(d) < 1e-6f) ? 1.44269504f : (log2(a1) / d);\n"
"}\n\n";

bool mali_bifrost_get_metal_shader(MtkMaliState *s, unsigned as_nr,
                                   uint64_t shader_va, const uint32_t rsd[16],
                                   uint32_t rt0_reg_fmt,
                                   uint32_t var_fmts_packed,
                                   uint64_t *out_shader_key,
                                   uint32_t *out_tex_mask,
                                   uint8_t out_tex_samp[MALI_METAL_MAX_TEX])
{
    if (!s || !shader_va || !rsd || !mali_metal_is_available()) {
        return false;
    }
    const BiShaderCacheEntry *sh = bi_get_shader(s, as_nr, shader_va);
    if (!sh || sh->num_clauses == 0) {
        return false;
    }

    uint32_t rsd15 = rsd[15];
    uint32_t rsd9_atest = (rsd[9] >> 17) & 0x7fu;
    uint64_t key = bi_compute_msl_key(sh, rsd15, rsd9_atest, rt0_reg_fmt, var_fmts_packed);

    /* Fast lookup in translation cache */
    int victim = 0;
    uint64_t best_lru = UINT64_MAX;
    for (int i = 0; i < BI_MSL_CACHE_SIZE; i++) {
        if (g_msl_cache[i].valid && g_msl_cache[i].shader_key == key) {
            g_msl_cache[i].lru = ++g_msl_lru;
            if (!g_msl_cache[i].supported) {
                return false;
            }
            if (out_shader_key) *out_shader_key = key;
            if (out_tex_mask)   *out_tex_mask   = g_msl_cache[i].tex_mask;
            if (out_tex_samp)   memcpy(out_tex_samp, g_msl_cache[i].tex_samp, MALI_METAL_MAX_TEX);
            return true;
        }
        if (!g_msl_cache[i].valid) {
            victim = i;
            best_lru = 0;
        } else if (g_msl_cache[i].lru < best_lru) {
            best_lru = g_msl_cache[i].lru;
            victim = i;
        }
    }

    /* Check if shader uses any branch instructions */
    bool has_branch = false;
    for (uint32_t ci = 0; ci < sh->num_clauses; ci++) {
        const BiDecodedClause *cl = &sh->clauses[ci];
        for (unsigned ti = 0; ti < cl->num_tuples; ti++) {
            uint32_t aop = cl->tuples[ti].add_bits;
            if ((aop & 0x0f8000U) == 0x068000U ||
                (aop & 0x0ff000U) == 0x06f000U ||
                (aop & 0x0ffe3fU) == 0x06fe34U ||
                (aop & 0x0ffe3fU) == 0x06fa34U ||
                (aop & 0x0ffe3fU) == 0x06f83cU) {
                has_branch = true;
                break;
            }
        }
    }

    /* Emit body into temporary buffer first so we know exact tex_mask for function signature */
    MslBuf body;
    msl_init(&body);
    uint32_t tex_mask = 0;
    uint8_t tex_samp[MALI_METAL_MAX_TEX] = { 0 };
    uint8_t tex_samp_set[MALI_METAL_MAX_TEX] = { 0 };
    bool saw_blend = false;
    bool ok = true;

    /* RSD Message Preload 1 & 2 */
    if (rsd15 != 0) {
        uint16_t mps[2] = { (uint16_t)(rsd15 & 0xffffU), (uint16_t)(rsd15 >> 16) };
        unsigned bases[2] = { 0, 4 };
        for (int i = 0; i < 2 && ok; i++) {
            unsigned type = mps[i] & 0xfU;
            if (type == 1) {
                unsigned vidx = (mps[i] >> 4) & 0x1fU;
                unsigned rfmt = ((mps[i] >> 9) & 3U) == 1 ? MALI_REGFMT_F16 : MALI_REGFMT_F32;
                unsigned vsz  = (mps[i] >> 11) & 3U;
                ok = msl_emit_load_var(&body, bases[i], vidx, false, vsz, rfmt, var_fmts_packed);
            } else if (type == 2) {
                unsigned vidx = (mps[i] >> 4) & 7U;
                unsigned tidx = (mps[i] >> 7) & 3U;
                bool is_f16   = ((mps[i] >> 9) & 3U) == 1;
                if (vidx >= MALI_METAL_MAX_VARS ||
                    !msl_register_tex(&tex_mask, tex_samp, tex_samp_set, tidx, tidx)) {
                    ok = false;
                } else {
                    char expr[96];
                    snprintf(expr, sizeof(expr), "tex%u.sample(samp%u, in.v%u.xy)", tidx, tidx, vidx);
                    msl_emit_pack_tex(&body, bases[i], is_f16, 0, 0xfU, expr);
                }
            }
        }
    }

    if (ok && has_branch) {
        msl_printf(&body, "  uint _ci = 0u; bool _done = false;\n");
        msl_printf(&body, "  for (uint _st = 0u; _st < 256u && !_done; _st++) {\n");
        msl_printf(&body, "    bool _br = false; uint _next_ci = _ci + 1u;\n");
        msl_printf(&body, "    switch (_ci) {\n");
    }

    for (uint32_t ci = 0; ci < sh->num_clauses && ok; ci++) {
        const BiDecodedClause *cl = &sh->clauses[ci];
        if (has_branch) {
            msl_printf(&body, "    case %uu: {\n", ci);
        }
        for (unsigned ti = 0; ti < cl->num_tuples && ok; ti++) {
            const BiDecodedTuple *tup = &cl->tuples[ti];
            if (!msl_emit_fma(&body, sh, cl, tup)) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-metal: unsupported FMA op=0x%06x fau_kind=%u fau_idx=%u sh=0x%" PRIx64 "\n",
                              tup->fma_bits, tup->fau_fast_kind, tup->fau_idx, shader_va);
                ok = false;
                break;
            }
            if (!msl_emit_add(&body, sh, cl, tup, rsd, rt0_reg_fmt, var_fmts_packed,
                              &tex_mask, tex_samp, tex_samp_set, &saw_blend)) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-metal: unsupported ADD op=0x%05x fau_kind=%u fau_idx=%u sh=0x%" PRIx64 "\n",
                              tup->add_bits, tup->fau_fast_kind, tup->fau_idx, shader_va);
                ok = false;
                break;
            }
            if (tup->wb_fma_op != BI_OP_IDLE) {
                msl_emit_wb(&body, tup->wb_fma_op, tup->wb_fma_reg, "fo");
            }
            if (tup->wb_add_op != BI_OP_IDLE) {
                msl_emit_wb(&body, tup->wb_add_op, tup->wb_add_reg, "ao");
            }
            msl_printf(&body, "  t0 = fo; t1 = ao;\n");
        }
        if (has_branch) {
            if (cl->flow_control == BI_FLOW_END) {
                msl_printf(&body, "      if (!_br) _done = true;\n");
            }
            msl_printf(&body, "      break; }\n");
        } else if (cl->flow_control == BI_FLOW_END) {
            break;
        }
    }

    if (ok && has_branch) {
        msl_printf(&body, "    default: _done = true; break;\n    }\n");
        msl_printf(&body, "    if (!_done) { _ci = _br ? _next_ci : (_ci + 1u); if (_ci >= %uu) _done = true; }\n  }\n",
                   sh->num_clauses);
    }

    bool compiled = false;
    if (ok && saw_blend && !body.oom) {
        MslBuf full;
        msl_init(&full);
        msl_printf(&full, "%sfragment float4 mali_fs(MaliFragIn in [[stage_in]],\n"
                          "                        constant MaliUniforms &u [[buffer(1)]]",
                   kMslPrologue);
        for (uint32_t t = 0; t < MALI_METAL_MAX_TEX; t++) {
            if (tex_mask & (1u << t)) {
                msl_printf(&full, ",\n                        texture2d<float> tex%u [[texture(%u)]]"
                                  ",\n                        sampler samp%u [[sampler(%u)]]",
                           t, t, t, t);
            }
        }
        msl_printf(&full, ") {\n"
                          "  uint r[64];\n"
                          "  for (uint _i = 0u; _i <= %uu; _i++) r[_i] = 0u;\n"
                          "  r[57] = u.prim_id; r[58] = 0u;\n"
                          "  r[59] = (uint(in.pos.x) & 0xffffu) | ((uint(in.pos.y) & 0xffffu) << 16);\n"
                          "  r[60] = u.coverage; r[61] = u.coverage; r[62] = 0u; r[63] = 0u;\n"
                          "  uint t0 = 0u, t1 = 0u, fo = 0u, ao = 0u;\n"
                          "  float4 _out = float4(0.0f); bool _wrote = false;\n"
                          "%s"
                          "  if (!_wrote) discard_fragment();\n"
                          "  return _out;\n"
                          "}\n",
                   (sh->max_reg < 55u) ? sh->max_reg : 55u,
                   body.buf);
        if (!full.oom) {
            compiled = mali_metal_compile_shader(key, full.buf);
        }
        msl_free(&full);
    }
    msl_free(&body);

    g_msl_cache[victim].valid = true;
    g_msl_cache[victim].supported = compiled;
    g_msl_cache[victim].shader_key = key;
    g_msl_cache[victim].tex_mask = tex_mask;
    memcpy(g_msl_cache[victim].tex_samp, tex_samp, MALI_METAL_MAX_TEX);
    g_msl_cache[victim].lru = ++g_msl_lru;

    if (compiled) {
        if (out_shader_key) *out_shader_key = key;
        if (out_tex_mask)   *out_tex_mask   = tex_mask;
        if (out_tex_samp)   memcpy(out_tex_samp, tex_samp, MALI_METAL_MAX_TEX);
    }
    return compiled;
}

#else

bool mali_bifrost_get_metal_shader(MtkMaliState *s, unsigned as_nr,
                                   uint64_t shader_va, const uint32_t rsd[16],
                                   uint32_t rt0_reg_fmt,
                                   uint32_t var_fmts_packed,
                                   uint64_t *out_shader_key,
                                   uint32_t *out_tex_mask,
                                   uint8_t out_tex_samp[MALI_METAL_MAX_TEX])
{
    (void)s; (void)as_nr; (void)shader_va; (void)rsd;
    (void)rt0_reg_fmt; (void)var_fmts_packed;
    (void)out_shader_key; (void)out_tex_mask; (void)out_tex_samp;
    return false;
}

#endif /* __APPLE__ */
