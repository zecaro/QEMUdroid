/*
 * Apple Metal Hardware Acceleration Backend for ARM Mali-G52 (Bifrost v7)
 *
 * Uses Apple Silicon Unified Memory (MTLResourceStorageModeShared) to execute
 * translated Bifrost v7 fragment shaders directly on the host Metal GPU with
 * hardware triangle rasterization, hardware texture sampling, and hardware
 * fixed-function alpha blending.
 */

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include "mt6768_mali_metal.h"

#if __has_feature(objc_arc)
#define MTL_RETAIN(x)      (x)
#define MTL_RELEASE(x)     do { (x) = nil; } while (0)
#define MTL_AUTORELEASE(x) (x)
#else
#define MTL_RETAIN(x)      [(x) retain]
#define MTL_RELEASE(x)     do { [(x) release]; (x) = nil; } while (0)
#define MTL_AUTORELEASE(x) [(x) autorelease]
#endif

#define METAL_SHADER_CACHE_SIZE    256
#define METAL_PIPELINE_CACHE_SIZE  512
#define METAL_TEX_CACHE_SIZE       64
#define METAL_SAMP_CACHE_SIZE      32
#define METAL_VTX_RING_BYTES       (8u * 1024u * 1024u)
#define METAL_UNI_RING_BYTES       (4u * 1024u * 1024u)

/* Shared passthrough vertex shader (screen-space Mali pos -> Metal NDC) */
static NSString *const kMaliVertexMSL = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct MaliVertexIn {\n"
"    float4 pos;\n"
"    float4 v0; float4 v1; float4 v2; float4 v3;\n"
"    float4 v4; float4 v5; float4 v6; float4 v7;\n"
"    uint4  u0; uint4  u1; uint4  u2; uint4  u3;\n"
"    uint4  u4; uint4  u5; uint4  u6; uint4  u7;\n"
"};\n"
"\n"
"struct MaliUniforms {\n"
"    uint2  push_u[128];\n"
"    float4 tex_dims[4];\n"
"    uint   fb_w;\n"
"    uint   fb_h;\n"
"    uint   prim_id;\n"
"    uint   coverage;\n"
"};\n"
"\n"
"struct MaliFragIn {\n"
"    float4 pos [[position]];\n"
"    float4 v0; float4 v1; float4 v2; float4 v3;\n"
"    float4 v4; float4 v5; float4 v6; float4 v7;\n"
"    float4 f0 [[flat]]; float4 f1 [[flat]]; float4 f2 [[flat]]; float4 f3 [[flat]];\n"
"    float4 f4 [[flat]]; float4 f5 [[flat]]; float4 f6 [[flat]]; float4 f7 [[flat]];\n"
"    uint4  u0 [[flat]]; uint4  u1 [[flat]]; uint4  u2 [[flat]]; uint4  u3 [[flat]];\n"
"    uint4  u4 [[flat]]; uint4  u5 [[flat]]; uint4  u6 [[flat]]; uint4  u7 [[flat]];\n"
"};\n"
"\n"
"vertex MaliFragIn mali_vs(const device MaliVertexIn *verts [[buffer(0)]],\n"
"                          constant MaliUniforms &u [[buffer(1)]],\n"
"                          uint vid [[vertex_id]]) {\n"
"    MaliVertexIn in = verts[vid];\n"
"    float inv_w = in.pos.w;\n"
"    float clip_w = (abs(inv_w) > 1e-6f) ? (1.0f / inv_w) : 1.0f;\n"
"    float ndc_x = (in.pos.x / float(u.fb_w)) * 2.0f - 1.0f;\n"
"    float ndc_y = 1.0f - (in.pos.y / float(u.fb_h)) * 2.0f;\n"
"    MaliFragIn out;\n"
"    out.pos = float4(ndc_x * clip_w, ndc_y * clip_w, clamp(in.pos.z, 0.0f, 1.0f) * clip_w, clip_w);\n"
"    out.v0 = in.v0; out.v1 = in.v1; out.v2 = in.v2; out.v3 = in.v3;\n"
"    out.v4 = in.v4; out.v5 = in.v5; out.v6 = in.v6; out.v7 = in.v7;\n"
"    out.f0 = in.v0; out.f1 = in.v1; out.f2 = in.v2; out.f3 = in.v3;\n"
"    out.f4 = in.v4; out.f5 = in.v5; out.f6 = in.v6; out.f7 = in.v7;\n"
"    out.u0 = in.u0; out.u1 = in.u1; out.u2 = in.u2; out.u3 = in.u3;\n"
"    out.u4 = in.u4; out.u5 = in.u5; out.u6 = in.u6; out.u7 = in.u7;\n"
"    return out;\n"
"}\n";

typedef struct {
    bool                 valid;
    uint64_t             shader_key;
    uint64_t             lru;
    __strong id<MTLLibrary>  lib;
    __strong id<MTLFunction> fn;
} MetalShaderEntry;

typedef struct {
    bool                 valid;
    uint64_t             shader_key;
    uint64_t             blend_hash;
    uint64_t             lru;
    __strong id<MTLRenderPipelineState> pso;
} MetalPipelineEntry;

typedef struct {
    bool                 valid;
    uint64_t             cache_key;
    uint32_t             width;
    uint32_t             height;
    bool                 srgb;
    uint64_t             lru;
    __strong id<MTLTexture> tex;
} MetalTexEntry;

typedef struct {
    bool                 valid;
    uint32_t             key;
    __strong id<MTLSamplerState> samp;
} MetalSampEntry;

struct MaliMetalPass {
    uint32_t               *rt0_rgba;
    uint32_t                fb_w;
    uint32_t                fb_h;
    bool                    zero_copy;
    bool                    has_draws;
    bool                    cpu_dirty;
    __strong id<MTLTexture> rt_tex;
    __strong id<MTLCommandBuffer>        cmd_buf;
    __strong id<MTLRenderCommandEncoder> enc;
};

static pthread_mutex_t          g_metal_lock = PTHREAD_MUTEX_INITIALIZER;
static bool                     g_metal_inited = false;
static bool                     g_metal_avail = false;
static __strong id<MTLDevice>       g_device = nil;
static __strong id<MTLCommandQueue> g_queue = nil;
static __strong id<MTLFunction>     g_vs_fn = nil;
static __strong id<MTLBuffer>       g_vtx_ring = nil;
static __strong id<MTLBuffer>       g_uni_ring = nil;
static __strong id<MTLTexture>      g_dummy_tex = nil;
static __strong id<MTLSamplerState> g_dummy_samp = nil;
static size_t                       g_vtx_off = 0;
static size_t                       g_uni_off = 0;
static NSUInteger                   g_linear_align = 64;

/* Cached zero-copy wrapper for rt0_rgba */
static uint32_t                    *g_zc_ptr = NULL;
static size_t                       g_zc_len = 0;
static __strong id<MTLBuffer>       g_zc_buf = nil;
/* Fallback staged RT texture for non-aligned widths */
static uint32_t                     g_stage_w = 0;
static uint32_t                     g_stage_h = 0;
static __strong id<MTLTexture>      g_stage_tex = nil;

static MetalShaderEntry   g_shaders[METAL_SHADER_CACHE_SIZE];
static MetalPipelineEntry g_pipelines[METAL_PIPELINE_CACHE_SIZE];
static MetalTexEntry      g_textures[METAL_TEX_CACHE_SIZE];
static MetalSampEntry     g_samplers[METAL_SAMP_CACHE_SIZE];
static uint64_t           g_lru_clock = 1;

static uint64_t           g_stat_draws = 0;
static uint64_t           g_stat_fallbacks = 0;
static uint64_t           g_stat_shaders = 0;
static MaliMetalPass      g_pass_singleton;

/* =========================================================================
 * Mali 12-bit Fixed-Function Blend -> Metal Blend Factors
 * ========================================================================= */

typedef enum {
    CF_ZERO = 0,
    CF_ONE,
    CF_SRC,
    CF_INV_SRC,
    CF_DST,
    CF_INV_DST,
    CF_SRC_A,
    CF_INV_SRC_A,
    CF_DST_A,
    CF_INV_DST_A,
    CF_CONST,
    CF_INV_CONST,
    CF_UNSUP,
} CombFactor;

static MTLBlendFactor cf_to_mtl(CombFactor f, bool is_alpha)
{
    switch (f) {
    case CF_ZERO:      return MTLBlendFactorZero;
    case CF_ONE:       return MTLBlendFactorOne;
    case CF_SRC:       return is_alpha ? MTLBlendFactorSourceAlpha : MTLBlendFactorSourceColor;
    case CF_INV_SRC:   return is_alpha ? MTLBlendFactorOneMinusSourceAlpha : MTLBlendFactorOneMinusSourceColor;
    case CF_DST:       return is_alpha ? MTLBlendFactorDestinationAlpha : MTLBlendFactorDestinationColor;
    case CF_INV_DST:   return is_alpha ? MTLBlendFactorOneMinusDestinationAlpha : MTLBlendFactorOneMinusDestinationColor;
    case CF_SRC_A:     return MTLBlendFactorSourceAlpha;
    case CF_INV_SRC_A: return MTLBlendFactorOneMinusSourceAlpha;
    case CF_DST_A:     return MTLBlendFactorDestinationAlpha;
    case CF_INV_DST_A: return MTLBlendFactorOneMinusDestinationAlpha;
    case CF_CONST:     return MTLBlendFactorBlendAlpha;
    case CF_INV_CONST: return MTLBlendFactorOneMinusBlendAlpha;
    default:           return MTLBlendFactorZero;
    }
}

/* Convert Mali Bifrost 12-bit A + (B * C) to (MTLBlendOperation, srcF, dstF) */
static bool decode_mali_blend_fn(uint32_t fn, bool is_alpha,
                                 MTLBlendOperation *out_op,
                                 MTLBlendFactor *out_src,
                                 MTLBlendFactor *out_dst)
{
    /* Fast path for the top 3 Android/Skia/GLES blend modes */
    if (fn == 0xd32u) { /* src + dst * (1 - src_a) : premul SRC_OVER */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorOne;
        *out_dst = MTLBlendFactorOneMinusSourceAlpha;
        return true;
    }
    if (fn == 0x503u) { /* dst + (src - dst) * src_a : straight SRC_OVER */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorSourceAlpha;
        *out_dst = MTLBlendFactorOneMinusSourceAlpha;
        return true;
    }
    if (fn == 0x002u || fn == 0x820u) { /* src */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorOne;
        *out_dst = MTLBlendFactorZero;
        return true;
    }
    if (fn == 0x003u || fn == 0x830u) { /* dst */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorZero;
        *out_dst = MTLBlendFactorOne;
        return true;
    }
    if (fn == 0x000u) { /* 0 */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorZero;
        *out_dst = MTLBlendFactorZero;
        return true;
    }
    if (fn == 0x832u || fn == 0x823u || fn == 0x810u) { /* src + dst */
        *out_op = MTLBlendOperationAdd;
        *out_src = MTLBlendFactorOne;
        *out_dst = MTLBlendFactorOne;
        return true;
    }

    uint32_t op_a  = (fn >> 0) & 0x3u;
    bool     neg_a = ((fn >> 3) & 1u) != 0;
    uint32_t op_b  = (fn >> 4) & 0x3u;
    bool     neg_b = ((fn >> 7) & 1u) != 0;
    uint32_t op_c  = (fn >> 8) & 0x7u;
    bool     inv_c = ((fn >> 11) & 1u) != 0;

    CombFactor c = CF_UNSUP;
    switch (op_c) {
    case 0: case 1: c = inv_c ? CF_ONE : CF_ZERO; break;
    case 2: c = inv_c ? CF_INV_SRC   : CF_SRC;    break;
    case 3: c = inv_c ? CF_INV_DST   : CF_DST;    break;
    case 4: return false; /* 2*src not directly representable */
    case 5: c = inv_c ? CF_INV_SRC_A : CF_SRC_A;  break;
    case 6: c = inv_c ? CF_INV_DST_A : CF_DST_A;  break;
    case 7: c = inv_c ? CF_INV_CONST : CF_CONST;  break;
    }

    /* Represent result as: sgn_s * src * fs + sgn_d * dst * fd */
    int sgn_s = 0, sgn_d = 0;
    CombFactor fs = CF_ZERO, fd = CF_ZERO;

    /* Helper: combine term with A */
    if (c == CF_ZERO) {
        if (op_a == 2) { sgn_s = neg_a ? -1 : 1; fs = CF_ONE; }
        else if (op_a == 3) { sgn_d = neg_a ? -1 : 1; fd = CF_ONE; }
    } else if (op_b == 2) {
        /* A +/- src * C */
        if (op_a == 2) { return false; } /* src +/- src*C */
        sgn_s = neg_b ? -1 : 1; fs = c;
        if (op_a == 3) { sgn_d = neg_a ? -1 : 1; fd = CF_ONE; }
    } else if (op_b == 3) {
        /* A +/- dst * C */
        if (op_a == 3) { return false; } /* dst +/- dst*C */
        sgn_d = neg_b ? -1 : 1; fd = c;
        if (op_a == 2) { sgn_s = neg_a ? -1 : 1; fs = CF_ONE; }
    } else if (op_b == 1) {
        /* A +/- (src + dst) * C */
        if (op_a == 2 || op_a == 3) { return false; }
        sgn_s = neg_b ? -1 : 1; fs = c;
        sgn_d = neg_b ? -1 : 1; fd = c;
    } else {
        /* op_b == 0: A +/- (src - dst) * C */
        CombFactor inv_cf = CF_UNSUP;
        switch (c) {
        case CF_ZERO:      inv_cf = CF_ONE;       break;
        case CF_ONE:       inv_cf = CF_ZERO;      break;
        case CF_SRC:       inv_cf = CF_INV_SRC;   break;
        case CF_INV_SRC:   inv_cf = CF_SRC;       break;
        case CF_DST:       inv_cf = CF_INV_DST;   break;
        case CF_INV_DST:   inv_cf = CF_DST;       break;
        case CF_SRC_A:     inv_cf = CF_INV_SRC_A; break;
        case CF_INV_SRC_A: inv_cf = CF_SRC_A;     break;
        case CF_DST_A:     inv_cf = CF_INV_DST_A; break;
        case CF_INV_DST_A: inv_cf = CF_DST_A;     break;
        case CF_CONST:     inv_cf = CF_INV_CONST; break;
        case CF_INV_CONST: inv_cf = CF_CONST;     break;
        default:           return false;
        }
        if (op_a == 3 && !neg_a && !neg_b) {
            /* dst + (src - dst)*C = src*C + dst*(1-C) */
            sgn_s = 1; fs = c;
            sgn_d = 1; fd = inv_cf;
        } else if (op_a == 2 && !neg_a && neg_b) {
            /* src - (src - dst)*C = src*(1-C) + dst*C */
            sgn_s = 1; fs = inv_cf;
            sgn_d = 1; fd = c;
        } else if (op_a <= 1) {
            /* +/- (src - dst) * C */
            sgn_s = neg_b ? -1 : 1; fs = c;
            sgn_d = neg_b ? 1 : -1; fd = c;
        } else {
            return false;
        }
    }

    if (sgn_s < 0 && sgn_d < 0) {
        return false;
    }
    if (sgn_s >= 0 && sgn_d >= 0) {
        *out_op = MTLBlendOperationAdd;
    } else if (sgn_s >= 0 && sgn_d < 0) {
        *out_op = MTLBlendOperationSubtract;
    } else {
        *out_op = MTLBlendOperationReverseSubtract;
    }
    *out_src = cf_to_mtl(fs, is_alpha);
    *out_dst = cf_to_mtl(fd, is_alpha);
    return true;
}

bool mali_metal_can_blend(const MaliMetalBlendDesc *bd)
{
    if (!bd) {
        return false;
    }
    if (bd->srgb || bd->alpha_to_one) {
        return false;
    }
    /* Mode 0 = blend shader, Mode 3 = off (let CPU handle mode 0/3) */
    if (bd->mode == 0 || bd->mode == 3) {
        return false;
    }
    if (!bd->enable || bd->mode == 1) { /* Opaque */
        return true;
    }
    MTLBlendOperation op;
    MTLBlendFactor sf, df;
    if (!decode_mali_blend_fn(bd->rgb_func, false, &op, &sf, &df)) {
        return false;
    }
    if (!decode_mali_blend_fn(bd->alpha_func, true, &op, &sf, &df)) {
        return false;
    }
    return true;
}

/* =========================================================================
 * Init / Shutdown
 * ========================================================================= */

bool mali_metal_init(void)
{
    pthread_mutex_lock(&g_metal_lock);
    if (g_metal_inited) {
        bool ok = g_metal_avail;
        pthread_mutex_unlock(&g_metal_lock);
        return ok;
    }
    g_metal_inited = true;
    g_metal_avail = false;

    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            fprintf(stderr, "[mali-metal] No Metal device available\n");
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        NSError *err = nil;
        id<MTLLibrary> vsLib = [g_device newLibraryWithSource:kMaliVertexMSL
                                                      options:nil
                                                        error:&err];
        if (!vsLib) {
            fprintf(stderr, "[mali-metal] Vertex MSL compile failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }
        g_vs_fn = [vsLib newFunctionWithName:@"mali_vs"];
        MTL_RELEASE(vsLib);
        if (!g_vs_fn) {
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        g_vtx_ring = [g_device newBufferWithLength:METAL_VTX_RING_BYTES
                                           options:MTLResourceStorageModeShared];
        g_uni_ring = [g_device newBufferWithLength:METAL_UNI_RING_BYTES
                                           options:MTLResourceStorageModeShared];
        if (!g_vtx_ring || !g_uni_ring) {
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        g_linear_align = [g_device minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatRGBA8Unorm];
        if (g_linear_align < 16) {
            g_linear_align = 64;
        }

        /* 1x1 transparent dummy texture + sampler for unbound slots */
        MTLTextureDescriptor *dtd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:1
                                        height:1
                                     mipmapped:NO];
        dtd.usage = MTLTextureUsageShaderRead;
        dtd.storageMode = MTLStorageModeShared;
        g_dummy_tex = [g_device newTextureWithDescriptor:dtd];
        uint32_t zero_px = 0;
        [g_dummy_tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                       mipmapLevel:0
                         withBytes:&zero_px
                       bytesPerRow:4];

        MTLSamplerDescriptor *dsd = [[MTLSamplerDescriptor alloc] init];
        dsd.minFilter = MTLSamplerMinMagFilterNearest;
        dsd.magFilter = MTLSamplerMinMagFilterNearest;
        dsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
        dsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        g_dummy_samp = [g_device newSamplerStateWithDescriptor:dsd];
        MTL_RELEASE(dsd);

        g_metal_avail = true;
        fprintf(stderr, "[mali-metal] Initialized Apple Metal GPU: %s (linearAlign=%lu)\n",
                [[g_device name] UTF8String], (unsigned long)g_linear_align);
    }

    pthread_mutex_unlock(&g_metal_lock);
    return g_metal_avail;
}

void mali_metal_shutdown(void)
{
    pthread_mutex_lock(&g_metal_lock);
    @autoreleasepool {
        for (int i = 0; i < METAL_SHADER_CACHE_SIZE; i++) {
            g_shaders[i].valid = false;
            MTL_RELEASE(g_shaders[i].lib);
            MTL_RELEASE(g_shaders[i].fn);
        }
        for (int i = 0; i < METAL_PIPELINE_CACHE_SIZE; i++) {
            g_pipelines[i].valid = false;
            MTL_RELEASE(g_pipelines[i].pso);
        }
        for (int i = 0; i < METAL_TEX_CACHE_SIZE; i++) {
            g_textures[i].valid = false;
            MTL_RELEASE(g_textures[i].tex);
        }
        for (int i = 0; i < METAL_SAMP_CACHE_SIZE; i++) {
            g_samplers[i].valid = false;
            MTL_RELEASE(g_samplers[i].samp);
        }
        MTL_RELEASE(g_zc_buf); g_zc_ptr = NULL; g_zc_len = 0;
        MTL_RELEASE(g_stage_tex); g_stage_w = 0; g_stage_h = 0;
        MTL_RELEASE(g_vtx_ring); MTL_RELEASE(g_uni_ring);
        MTL_RELEASE(g_dummy_tex); MTL_RELEASE(g_dummy_samp);
        MTL_RELEASE(g_vs_fn); MTL_RELEASE(g_queue); MTL_RELEASE(g_device);
        g_metal_inited = false;
        g_metal_avail = false;
    }
    pthread_mutex_unlock(&g_metal_lock);
}

bool mali_metal_is_available(void)
{
    if (!g_metal_inited) {
        return mali_metal_init();
    }
    return g_metal_avail;
}

/* =========================================================================
 * Shader & Pipeline Cache
 * ========================================================================= */

static MetalShaderEntry *find_shader_locked(uint64_t shader_key)
{
    for (int i = 0; i < METAL_SHADER_CACHE_SIZE; i++) {
        if (g_shaders[i].valid && g_shaders[i].shader_key == shader_key) {
            g_shaders[i].lru = ++g_lru_clock;
            return &g_shaders[i];
        }
    }
    return NULL;
}

bool mali_metal_has_shader(uint64_t shader_key)
{
    pthread_mutex_lock(&g_metal_lock);
    bool found = (find_shader_locked(shader_key) != NULL);
    pthread_mutex_unlock(&g_metal_lock);
    return found;
}

bool mali_metal_compile_shader(uint64_t shader_key, const char *msl_src)
{
    if (!msl_src || !mali_metal_is_available()) {
        return false;
    }

    pthread_mutex_lock(&g_metal_lock);
    if (find_shader_locked(shader_key) != NULL) {
        pthread_mutex_unlock(&g_metal_lock);
        return true;
    }

    bool ok = false;
    @autoreleasepool {
        NSString *src = [NSString stringWithUTF8String:msl_src];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [g_device newLibraryWithSource:src
                                                    options:opts
                                                      error:&err];
        MTL_RELEASE(opts);
        if (!lib) {
            static uint32_t g_err_log = 0;
            if (g_err_log++ < 12) {
                fprintf(stderr, "[mali-metal] MSL compile error (key=0x%llx): %s\n",
                        (unsigned long long)shader_key,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"mali_fs"];
        if (!fn) {
            MTL_RELEASE(lib);
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        /* Pick free or LRU slot */
        int victim = 0;
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < METAL_SHADER_CACHE_SIZE; i++) {
            if (!g_shaders[i].valid) {
                victim = i;
                break;
            }
            if (g_shaders[i].lru < best_lru) {
                best_lru = g_shaders[i].lru;
                victim = i;
            }
        }
        if (g_shaders[victim].valid) {
            uint64_t old_key = g_shaders[victim].shader_key;
            for (int p = 0; p < METAL_PIPELINE_CACHE_SIZE; p++) {
                if (g_pipelines[p].valid && g_pipelines[p].shader_key == old_key) {
                    g_pipelines[p].valid = false;
                    MTL_RELEASE(g_pipelines[p].pso);
                }
            }
            MTL_RELEASE(g_shaders[victim].lib);
            MTL_RELEASE(g_shaders[victim].fn);
        }
        g_shaders[victim].valid = true;
        g_shaders[victim].shader_key = shader_key;
        g_shaders[victim].lru = ++g_lru_clock;
        g_shaders[victim].lib = lib;
        g_shaders[victim].fn = fn;
        g_stat_shaders++;
        ok = true;
    }

    pthread_mutex_unlock(&g_metal_lock);
    return ok;
}

static uint64_t hash_blend_desc(const MaliMetalBlendDesc *bd)
{
    uint64_t h = (uint64_t)bd->enable
               | ((uint64_t)bd->mode << 2)
               | ((uint64_t)bd->color_mask << 4)
               | ((uint64_t)bd->rgb_func << 8)
               | ((uint64_t)bd->alpha_func << 20);
    return h;
}

static id<MTLRenderPipelineState> get_pipeline_locked(uint64_t shader_key,
                                                      const MaliMetalBlendDesc *bd)
{
    uint64_t bhash = hash_blend_desc(bd);
    for (int i = 0; i < METAL_PIPELINE_CACHE_SIZE; i++) {
        if (g_pipelines[i].valid &&
            g_pipelines[i].shader_key == shader_key &&
            g_pipelines[i].blend_hash == bhash) {
            g_pipelines[i].lru = ++g_lru_clock;
            return g_pipelines[i].pso;
        }
    }

    MetalShaderEntry *se = find_shader_locked(shader_key);
    if (!se || !se->fn) {
        return nil;
    }

    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = g_vs_fn;
    pd.fragmentFunction = se->fn;

    MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
    ca.pixelFormat = MTLPixelFormatRGBA8Unorm;

    uint32_t cm = bd->color_mask;
    if (!bd->enable && cm == 0 && bd->rgb_func == 0 && bd->alpha_func == 0) {
        cm = 0xfu;
    }
    MTLColorWriteMask wm = MTLColorWriteMaskNone;
    if (cm & 1u) wm |= MTLColorWriteMaskRed;
    if (cm & 2u) wm |= MTLColorWriteMaskGreen;
    if (cm & 4u) wm |= MTLColorWriteMaskBlue;
    if (cm & 8u) wm |= MTLColorWriteMaskAlpha;
    ca.writeMask = wm;

    if (!bd->enable || bd->mode == 1) {
        ca.blendingEnabled = NO;
    } else {
        MTLBlendOperation rop, aop;
        MTLBlendFactor rsf, rdf, asf, adf;
        if (!decode_mali_blend_fn(bd->rgb_func, false, &rop, &rsf, &rdf) ||
            !decode_mali_blend_fn(bd->alpha_func, true, &aop, &asf, &adf)) {
            MTL_RELEASE(pd);
            return nil;
        }
        ca.blendingEnabled = YES;
        ca.rgbBlendOperation = rop;
        ca.sourceRGBBlendFactor = rsf;
        ca.destinationRGBBlendFactor = rdf;
        ca.alphaBlendOperation = aop;
        ca.sourceAlphaBlendFactor = asf;
        ca.destinationAlphaBlendFactor = adf;
    }

    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [g_device newRenderPipelineStateWithDescriptor:pd
                                                                              error:&err];
    MTL_RELEASE(pd);
    if (!pso) {
        return nil;
    }

    int victim = 0;
    uint64_t best_lru = UINT64_MAX;
    for (int i = 0; i < METAL_PIPELINE_CACHE_SIZE; i++) {
        if (!g_pipelines[i].valid) {
            victim = i;
            break;
        }
        if (g_pipelines[i].lru < best_lru) {
            best_lru = g_pipelines[i].lru;
            victim = i;
        }
    }
    if (g_pipelines[victim].valid) {
        MTL_RELEASE(g_pipelines[victim].pso);
    }
    g_pipelines[victim].valid = true;
    g_pipelines[victim].shader_key = shader_key;
    g_pipelines[victim].blend_hash = bhash;
    g_pipelines[victim].lru = ++g_lru_clock;
    g_pipelines[victim].pso = pso;
    return pso;
}

/* =========================================================================
 * Texture & Sampler Cache
 * ========================================================================= */

static MTLSamplerAddressMode mali_wrap_to_mtl(uint8_t w)
{
    switch (w) {
    case 8:  return MTLSamplerAddressModeRepeat;
    case 9:  return MTLSamplerAddressModeClampToEdge;
    case 11: return MTLSamplerAddressModeClampToZero;
    case 12: return MTLSamplerAddressModeMirrorRepeat;
    case 13: return MTLSamplerAddressModeMirrorClampToEdge;
    case 15: return MTLSamplerAddressModeClampToZero;
    default: return MTLSamplerAddressModeClampToEdge;
    }
}

static id<MTLSamplerState> get_sampler_locked(const MaliMetalTexBinding *tb)
{
    uint8_t ws = tb->wrap_s;
    uint8_t wt = tb->wrap_t;
    /* Metal forbids Repeat/MirrorRepeat with non-normalized coordinates */
    if (!tb->normalized_coords) {
        if (ws != 11 && ws != 15) ws = 9;
        if (wt != 11 && wt != 15) wt = 9;
    }
    uint32_t key = ((uint32_t)ws)
                 | ((uint32_t)wt << 4)
                 | ((uint32_t)(tb->min_nearest ? 1u : 0u) << 8)
                 | ((uint32_t)(tb->mag_nearest ? 1u : 0u) << 9)
                 | ((uint32_t)(tb->normalized_coords ? 1u : 0u) << 10);
    for (int i = 0; i < METAL_SAMP_CACHE_SIZE; i++) {
        if (g_samplers[i].valid && g_samplers[i].key == key) {
            return g_samplers[i].samp;
        }
    }

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = tb->min_nearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
    sd.magFilter = tb->mag_nearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sd.sAddressMode = mali_wrap_to_mtl(ws);
    sd.tAddressMode = mali_wrap_to_mtl(wt);
    sd.normalizedCoordinates = tb->normalized_coords ? YES : NO;

    id<MTLSamplerState> samp = [g_device newSamplerStateWithDescriptor:sd];
    MTL_RELEASE(sd);
    if (!samp) {
        return g_dummy_samp;
    }

    for (int i = 0; i < METAL_SAMP_CACHE_SIZE; i++) {
        if (!g_samplers[i].valid) {
            g_samplers[i].valid = true;
            g_samplers[i].key = key;
            g_samplers[i].samp = samp;
            return samp;
        }
    }
    return MTL_AUTORELEASE(samp);
}

static id<MTLTexture> get_texture_locked(const MaliMetalTexBinding *tb)
{
    if (!tb || !tb->valid || !tb->rgba8 || tb->width == 0 || tb->height == 0) {
        return g_dummy_tex;
    }

    for (int i = 0; i < METAL_TEX_CACHE_SIZE; i++) {
        if (g_textures[i].valid &&
            g_textures[i].cache_key == tb->cache_key &&
            g_textures[i].width == tb->width &&
            g_textures[i].height == tb->height &&
            g_textures[i].srgb == tb->srgb) {
            g_textures[i].lru = ++g_lru_clock;
            return g_textures[i].tex;
        }
    }

    /* Try to reuse an LRU texture of exact same dimensions/format (avoids alloc) */
    int victim = -1;
    uint64_t best_lru = UINT64_MAX;
    for (int i = 0; i < METAL_TEX_CACHE_SIZE; i++) {
        if (!g_textures[i].valid) {
            victim = i;
            break;
        }
        if (g_textures[i].lru < best_lru) {
            best_lru = g_textures[i].lru;
            victim = i;
        }
    }

    MTLPixelFormat pf = tb->srgb ? MTLPixelFormatRGBA8Unorm_sRGB
                                 : MTLPixelFormatRGBA8Unorm;
    id<MTLTexture> tex = nil;
    if (g_textures[victim].valid &&
        g_textures[victim].width == tb->width &&
        g_textures[victim].height == tb->height &&
        g_textures[victim].srgb == tb->srgb &&
        g_textures[victim].tex != nil) {
        tex = g_textures[victim].tex;
    } else {
        MTLTextureDescriptor *td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:pf
                                         width:tb->width
                                        height:tb->height
                                     mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        tex = [g_device newTextureWithDescriptor:td];
        if (!tex) {
            return g_dummy_tex;
        }
        if (g_textures[victim].valid) {
            MTL_RELEASE(g_textures[victim].tex);
        }
    }

    [tex replaceRegion:MTLRegionMake2D(0, 0, tb->width, tb->height)
           mipmapLevel:0
             withBytes:tb->rgba8
           bytesPerRow:(NSUInteger)tb->width * 4u];

    g_textures[victim].valid = true;
    g_textures[victim].cache_key = tb->cache_key;
    g_textures[victim].width = tb->width;
    g_textures[victim].height = tb->height;
    g_textures[victim].srgb = tb->srgb;
    g_textures[victim].lru = ++g_lru_clock;
    g_textures[victim].tex = tex;
    return tex;
}

/* =========================================================================
 * Batched Metal Render Pass Execution
 * ========================================================================= */

static bool ensure_pass_encoder_locked(MaliMetalPass *p)
{
    if (p->enc) {
        return true;
    }
    if (!p->rt_tex) {
        return false;
    }

    if (!p->zero_copy && p->cpu_dirty) {
        [p->rt_tex replaceRegion:MTLRegionMake2D(0, 0, p->fb_w, p->fb_h)
                     mipmapLevel:0
                       withBytes:p->rt0_rgba
                     bytesPerRow:(NSUInteger)p->fb_w * 4u];
        p->cpu_dirty = false;
    }

    p->cmd_buf = MTL_RETAIN([g_queue commandBuffer]);
    if (!p->cmd_buf) {
        return false;
    }

    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = p->rt_tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    p->enc = MTL_RETAIN([p->cmd_buf renderCommandEncoderWithDescriptor:rpd]);
    if (!p->enc) {
        MTL_RELEASE(p->cmd_buf);
        return false;
    }

    MTLViewport vp = { 0.0, 0.0, (double)p->fb_w, (double)p->fb_h, 0.0, 1.0 };
    [p->enc setViewport:vp];
    return true;
}

MaliMetalPass *mali_metal_pass_begin(uint32_t *rt0_rgba, uint32_t fb_w, uint32_t fb_h)
{
    if (!rt0_rgba || fb_w == 0 || fb_h == 0 || !mali_metal_is_available()) {
        return NULL;
    }

    pthread_mutex_lock(&g_metal_lock);
    MaliMetalPass *p = &g_pass_singleton;
    p->rt0_rgba = rt0_rgba;
    p->fb_w = fb_w;
    p->fb_h = fb_h;
    p->has_draws = false;
    p->cpu_dirty = true;
    p->cmd_buf = nil;
    p->enc = nil;
    p->rt_tex = nil;
    p->zero_copy = false;
    g_vtx_off = 0;
    g_uni_off = 0;

    @autoreleasepool {
        size_t row_bytes = (size_t)fb_w * 4u;
        size_t img_bytes = row_bytes * (size_t)fb_h;
        size_t page_bytes = (img_bytes + 16383u) & ~(size_t)16383u;
        bool ptr_aligned = (((uintptr_t)rt0_rgba & 16383u) == 0);
        bool row_aligned = ((row_bytes % g_linear_align) == 0);

        if (ptr_aligned && row_aligned) {
            if (g_zc_ptr != rt0_rgba || g_zc_len < page_bytes || g_zc_buf == nil) {
                MTL_RELEASE(g_zc_buf);
                g_zc_buf = [g_device newBufferWithBytesNoCopy:rt0_rgba
                                                       length:page_bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
                g_zc_ptr = rt0_rgba;
                g_zc_len = page_bytes;
            }
            if (g_zc_buf) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:fb_w
                                                height:fb_h
                                             mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                p->rt_tex = [g_zc_buf newTextureWithDescriptor:td
                                                        offset:0
                                                   bytesPerRow:row_bytes];
                if (p->rt_tex) {
                    p->zero_copy = true;
                }
            }
        }

        if (!p->rt_tex) {
            if (!g_stage_tex || g_stage_w != fb_w || g_stage_h != fb_h) {
                MTL_RELEASE(g_stage_tex);
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:fb_w
                                                height:fb_h
                                             mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                g_stage_tex = [g_device newTextureWithDescriptor:td];
                g_stage_w = fb_w;
                g_stage_h = fb_h;
            }
            p->rt_tex = MTL_RETAIN(g_stage_tex);
            p->zero_copy = false;
        }
    }

    pthread_mutex_unlock(&g_metal_lock);
    return p->rt_tex ? p : NULL;
}

static void flush_pass_locked(MaliMetalPass *p)
{
    if (!p || !p->enc) {
        return;
    }
    @autoreleasepool {
        [p->enc endEncoding];
        MTL_RELEASE(p->enc);
        [p->cmd_buf commit];
        [p->cmd_buf waitUntilCompleted];
        MTL_RELEASE(p->cmd_buf);

        if (!p->zero_copy && p->has_draws && p->rt_tex) {
            [p->rt_tex getBytes:p->rt0_rgba
                    bytesPerRow:(NSUInteger)p->fb_w * 4u
                     fromRegion:MTLRegionMake2D(0, 0, p->fb_w, p->fb_h)
                    mipmapLevel:0];
        }
        p->has_draws = false;
        g_vtx_off = 0;
        g_uni_off = 0;
    }
}

bool mali_metal_pass_draw(MaliMetalPass *p, const MaliMetalDraw *draw)
{
    if (!p || !draw || draw->vert_count < 3u || !draw->verts || !draw->uniforms) {
        return false;
    }
    if (!mali_metal_can_blend(&draw->blend)) {
        g_stat_fallbacks++;
        return false;
    }

    size_t vbytes = (size_t)draw->vert_count * sizeof(MaliMetalVertex);
    size_t ubytes = (sizeof(MaliMetalUniforms) + 255u) & ~(size_t)255u;
    if (vbytes > METAL_VTX_RING_BYTES || ubytes > METAL_UNI_RING_BYTES) {
        g_stat_fallbacks++;
        return false;
    }

    pthread_mutex_lock(&g_metal_lock);
    @autoreleasepool {
        id<MTLRenderPipelineState> pso = get_pipeline_locked(draw->shader_key, &draw->blend);
        if (!pso) {
            g_stat_fallbacks++;
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        /* Flush ring buffers if near capacity */
        size_t v_aligned = (g_vtx_off + 15u) & ~(size_t)15u;
        size_t u_aligned = (g_uni_off + 255u) & ~(size_t)255u;
        if (v_aligned + vbytes > METAL_VTX_RING_BYTES ||
            u_aligned + ubytes > METAL_UNI_RING_BYTES) {
            flush_pass_locked(p);
            v_aligned = 0;
            u_aligned = 0;
        }

        if (!ensure_pass_encoder_locked(p)) {
            g_stat_fallbacks++;
            pthread_mutex_unlock(&g_metal_lock);
            return false;
        }

        memcpy((uint8_t *)[g_vtx_ring contents] + v_aligned, draw->verts, vbytes);
        memcpy((uint8_t *)[g_uni_ring contents] + u_aligned, draw->uniforms, sizeof(MaliMetalUniforms));
        g_vtx_off = v_aligned + vbytes;
        g_uni_off = u_aligned + ubytes;

        /* Inclusive clip rect -> Metal scissor rect */
        int32_t sx0 = draw->clip_x0 < 0 ? 0 : draw->clip_x0;
        int32_t sy0 = draw->clip_y0 < 0 ? 0 : draw->clip_y0;
        int32_t sx1 = draw->clip_x1 >= (int32_t)p->fb_w ? (int32_t)p->fb_w - 1 : draw->clip_x1;
        int32_t sy1 = draw->clip_y1 >= (int32_t)p->fb_h ? (int32_t)p->fb_h - 1 : draw->clip_y1;
        if (sx1 < sx0 || sy1 < sy0) {
            pthread_mutex_unlock(&g_metal_lock);
            return true;
        }

        MTLScissorRect sc = {
            (NSUInteger)sx0,
            (NSUInteger)sy0,
            (NSUInteger)(sx1 - sx0 + 1),
            (NSUInteger)(sy1 - sy0 + 1)
        };
        [p->enc setScissorRect:sc];
        [p->enc setRenderPipelineState:pso];
        [p->enc setBlendColorRed:draw->blend.constant
                           green:draw->blend.constant
                            blue:draw->blend.constant
                           alpha:draw->blend.constant];
        [p->enc setVertexBuffer:g_vtx_ring offset:v_aligned atIndex:0];
        [p->enc setVertexBuffer:g_uni_ring offset:u_aligned atIndex:1];
        [p->enc setFragmentBuffer:g_uni_ring offset:u_aligned atIndex:1];

        for (uint32_t t = 0; t < MALI_METAL_MAX_TEX; t++) {
            if (draw->tex_mask & (1u << t)) {
                id<MTLTexture> mtex = get_texture_locked(&draw->tex[t]);
                id<MTLSamplerState> msamp = get_sampler_locked(&draw->tex[t]);
                [p->enc setFragmentTexture:mtex atIndex:t];
                [p->enc setFragmentSamplerState:msamp atIndex:t];
            }
        }

        [p->enc drawPrimitives:MTLPrimitiveTypeTriangle
                   vertexStart:0
                   vertexCount:draw->vert_count];
        p->has_draws = true;
        g_stat_draws++;
    }

    pthread_mutex_unlock(&g_metal_lock);
    return true;
}

void mali_metal_pass_flush(MaliMetalPass *p)
{
    if (!p) {
        return;
    }
    pthread_mutex_lock(&g_metal_lock);
    flush_pass_locked(p);
    pthread_mutex_unlock(&g_metal_lock);
}

void mali_metal_pass_notify_cpu_write(MaliMetalPass *p)
{
    if (!p) {
        return;
    }
    p->cpu_dirty = true;
}

void mali_metal_pass_end(MaliMetalPass *p)
{
    if (!p) {
        return;
    }
    pthread_mutex_lock(&g_metal_lock);
    flush_pass_locked(p);
    @autoreleasepool {
        MTL_RELEASE(p->rt_tex);
    }
    pthread_mutex_unlock(&g_metal_lock);
}

void mali_metal_get_stats(uint64_t *out_draws, uint64_t *out_fallbacks,
                          uint64_t *out_shaders)
{
    if (out_draws)     *out_draws     = g_stat_draws;
    if (out_fallbacks) *out_fallbacks = g_stat_fallbacks;
    if (out_shaders)   *out_shaders   = g_stat_shaders;
}

#endif /* __APPLE__ */
