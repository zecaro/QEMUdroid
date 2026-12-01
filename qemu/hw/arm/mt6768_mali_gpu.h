/*
 * ARM Mali-G52 MC2 (Bifrost v7) Internal GPU Pipeline Contract
 *
 * Shared interface between:
 *   - mt6768_mali_exec.c    (Job chain queuing, FBD/RTD parsing, diagnostics)
 *   - mt6768_mali_bifrost.c (Bifrost v7 clause/tuple decoder & shader VM)
 *   - mt6768_mali_mem.c     (U-Interleaved, AFBC, Texture/Sampler, Blend)
 *   - mt6768_mali_raster.c  (Vertex/IDVS/Tiler assembly, rasterizer, pass exec)
 */

#ifndef HW_ARM_MT6768_MALI_GPU_H
#define HW_ARM_MT6768_MALI_GPU_H

#ifdef MALI_EMU_DYLIB
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>

typedef struct MtkMaliState MtkMaliState;

typedef struct {
    bool (*va_read)(MtkMaliState *s, unsigned as_nr, uint64_t va, void *buf, size_t len);
    bool (*va_write)(MtkMaliState *s, unsigned as_nr, uint64_t va, const void *buf, size_t len);
    void (*log_msg)(const char *msg);
    void (*rcu_reg)(void);
    void (*rcu_unreg)(void);
} MaliHostOps;

extern MaliHostOps g_mali_host_ops;
void mali_emu_set_ops(const MaliHostOps *ops);
void mali_emu_shutdown(void);

static inline void rcu_register_thread(void)
{
    if (g_mali_host_ops.rcu_reg) {
        g_mali_host_ops.rcu_reg();
    }
}

static inline void rcu_unregister_thread(void)
{
    if (g_mali_host_ops.rcu_unreg) {
        g_mali_host_ops.rcu_unreg();
    }
}

static inline bool mt6768_mali_va_read(MtkMaliState *s, unsigned as_nr,
                                       uint64_t va, void *buf, size_t len)
{
    return g_mali_host_ops.va_read(s, as_nr, va, buf, len);
}

static inline bool mt6768_mali_va_write(MtkMaliState *s, unsigned as_nr,
                                        uint64_t va, const void *buf, size_t len)
{
    return g_mali_host_ops.va_write(s, as_nr, va, buf, len);
}

#define LOG_UNIMP 1
static inline void mali_dylib_log(const char *fmt, ...)
{
    if (!g_mali_host_ops.log_msg) {
        return;
    }
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_mali_host_ops.log_msg(buf);
}
#define qemu_log_mask(mask, fmt, ...) mali_dylib_log(fmt, ##__VA_ARGS__)
#define g_malloc(sz) malloc(sz)
#define g_malloc0(sz) calloc(1, (sz))
#define g_realloc(p, sz) realloc((p), (sz))
#define g_free(p) free(p)
#define g_new(t, n) ((t *)malloc(sizeof(t) * (size_t)(n)))
#define g_new0(t, n) ((t *)calloc((size_t)(n), sizeof(t)))
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#ifndef CLAMP
#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))
#endif
#ifndef ARRAY_SIZE
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#endif
#else
#include "qemu/osdep.h"
#include "mt6768_mali.h"

typedef struct {
    bool (*va_read)(MtkMaliState *s, unsigned as_nr, uint64_t va, void *buf, size_t len);
    bool (*va_write)(MtkMaliState *s, unsigned as_nr, uint64_t va, const void *buf, size_t len);
    void (*log_msg)(const char *msg);
    void (*rcu_reg)(void);
    void (*rcu_unreg)(void);
} MaliHostOps;
#endif

/* Bifrost v7 Job Types */
#define MALI_JOB_COMPUTE        4
#define MALI_JOB_VERTEX         5
#define MALI_JOB_TILER          7
#define MALI_JOB_FRAGMENT       9
#define MALI_JOB_IDVS           10

/* Bifrost v7 Draw Modes */
#define MALI_DRAW_NONE           0
#define MALI_DRAW_POINTS         1
#define MALI_DRAW_LINES          2
#define MALI_DRAW_LINE_STRIP     4
#define MALI_DRAW_LINE_LOOP      6
#define MALI_DRAW_TRIANGLES      8
#define MALI_DRAW_TRIANGLE_STRIP 10
#define MALI_DRAW_TRIANGLE_FAN   12
#define MALI_DRAW_POLYGON        13
#define MALI_DRAW_QUADS          14

/* Bifrost v7 Index Types */
#define MALI_INDEX_NONE         0
#define MALI_INDEX_UINT8        1
#define MALI_INDEX_UINT16       2
#define MALI_INDEX_UINT32       3

/* Bifrost v7 Block Formats */
#define MALI_BLOCK_NO_WRITE     0
#define MALI_BLOCK_TILED_U      1
#define MALI_BLOCK_LINEAR       2
#define MALI_BLOCK_AFBC         12
#define MALI_BLOCK_AFBC_TILED   13

/* Bifrost v7 Color Writeback Formats */
#define MALI_CFMT_RAW8          0
#define MALI_CFMT_RAW16         1
#define MALI_CFMT_RAW24         2
#define MALI_CFMT_RAW32         3
#define MALI_CFMT_R8            16
#define MALI_CFMT_R8G8          17
#define MALI_CFMT_R8G8B8        18
#define MALI_CFMT_R8G8B8A8      19
#define MALI_CFMT_R4G4B4A4      20
#define MALI_CFMT_R5G6B5        21
#define MALI_CFMT_NATIVE        31

/* Bifrost v7 Internal Formats */
#define MALI_IFMT_RAW           0
#define MALI_IFMT_R8G8B8A8      1
#define MALI_IFMT_R10G10B10A2   2
#define MALI_IFMT_R8G8B8A2      3
#define MALI_IFMT_R4G4B4A4      4
#define MALI_IFMT_R5G6B5A0      5
#define MALI_IFMT_R5G5B5A1      6

/* Bifrost shader register format hints for LD_VAR / LD_ATTR */
#define MALI_REGFMT_F16         0
#define MALI_REGFMT_F32         1
#define MALI_REGFMT_S32         2
#define MALI_REGFMT_U32         3
#define MALI_REGFMT_AUTO        4

#define MALI_MAX_RTS            8
#define MALI_MAX_VARYINGS       16

typedef struct {
    uint32_t job_type;
    uint32_t draw_mode;
    uint32_t index_type;
    uint32_t index_count;
    int32_t  base_vertex;
    uint64_t indices_va;
    uint32_t invocation_count;
    uint32_t invocation_info;

    /* Fragment (or Tiler) Draw Call Descriptor (DCD @ +128) */
    uint32_t dcd_flags;
    int32_t  offset_start;
    uint64_t pos_va;
    uint64_t ubos_va;
    uint64_t textures_va;
    uint64_t samplers_va;
    uint64_t push_uniforms_va;
    uint64_t state_va;
    uint64_t attr_bufs_va;
    uint64_t attrs_va;
    uint64_t var_bufs_va;
    uint64_t vars_va;
    uint64_t viewport_va;
    uint64_t thread_storage_va;

    /* Vertex DCD (@ +256, only for IDVS) */
    uint64_t v_pos_va;
    uint64_t v_ubos_va;
    uint64_t v_textures_va;
    uint64_t v_samplers_va;
    uint64_t v_push_va;
    uint64_t v_state_va;
    uint64_t v_attr_bufs_va;
    uint64_t v_attrs_va;
    uint64_t v_var_bufs_va;
    uint64_t v_vars_va;
} MaliQueuedDraw;

typedef struct {
    uint64_t fbd_va;
    uint32_t width;
    uint32_t height;
    uint32_t bound_min_x;
    uint32_t bound_min_y;
    uint32_t bound_max_x;
    uint32_t bound_max_y;
    uint32_t rt_count;
    bool     has_zs_crc;
    uint64_t tiler_va;
    uint64_t frame_shader_dcds;
    uint32_t pre_frame0;
    uint32_t pre_frame1;
    uint32_t post_frame;
    uint8_t  x_downscale;
    uint8_t  y_downscale;
    bool     has_tem;
    uint64_t tem_va;
    uint32_t tem_stride;
} MaliFbdInfo;

typedef struct {
    uint32_t internal_fmt;
    bool     write_enable;
    bool     clean_tile_write;
    bool     srgb;
    uint8_t  x_downscale;
    uint8_t  y_downscale;
    uint32_t wb_fmt;
    uint32_t wb_block;
    uint32_t swizzle;
    uint64_t wb_base;
    uint32_t row_stride;
    uint32_t surface_stride;
    /* AFBC fields (valid when wb_block == AFBC or AFBC_TILED) */
    uint64_t afbc_header_va;
    uint32_t afbc_row_stride;
    uint32_t afbc_chunk_size;
    bool     afbc_yuv_transform;
    bool     afbc_split_block;
    bool     afbc_wide_block;
    uint64_t afbc_body_va;
    uint32_t afbc_body_size;
    /* Clear color */
    uint32_t clear_raw[4];
    uint32_t clear_rgba8; /* decoded RGBA8888 (R=byte0, G=byte1, B=byte2, A=byte3) */
} MaliRtdInfo;

typedef struct {
    MtkMaliState *mali;
    unsigned      as_nr;

    uint32_t fb_width;
    uint32_t fb_height;
    uint32_t rt_count;

    /* Current stage bindings (from active DCD & RSD) */
    uint64_t push_uniforms_va;
    uint32_t push_uniform_count;
    uint64_t ubos_va;
    uint32_t ubo_count;
    uint64_t textures_va;
    uint32_t texture_count;
    uint64_t samplers_va;
    uint32_t sampler_count;
    uint64_t attr_bufs_va;
    uint64_t attrs_va;
    uint32_t attr_count;
    uint64_t var_bufs_va;
    uint64_t vars_va;
    uint32_t var_count;
    uint64_t blend_descs_va; /* RSD + 64 (16 bytes per RT) */
    uint64_t blend_descs_raw[MALI_MAX_RTS]; /* FAU blend_descriptor_0..7 */
    uint32_t blend_descs[MALI_MAX_RTS][4];  /* Preloaded full 16B blend descriptors */
    bool     blend_descs_valid;
    const uint64_t *push_u_ptr;             /* Preloaded push uniforms (up to 128 qwords) */
    uint32_t push_u_len;
    uint32_t atest_datum;    /* FAU 5 */
    uint64_t tls_va;

    /* Vertex invocation inputs/outputs */
    uint32_t vertex_id;
    uint32_t instance_id;
    uint64_t pos_write_va;   /* r58/r59 preloaded position output pointer */
    float    out_pos[4];
    bool     out_pos_written;

    /* Compute invocation inputs */
    bool     is_compute;
    uint32_t local_id[3];
    uint32_t wg_id[3];
    uint32_t global_id[3];

    /* Fragment invocation inputs/outputs */
    uint32_t px;
    uint32_t py;
    float    frag_z;
    float    frag_w;
    uint32_t prim_id;
    uint32_t coverage;
    bool     discarded;

    /* Interpolated & flat varyings (filled by rasterizer for current fragment) */
    float    var_interp[MALI_MAX_VARYINGS][4];
    float    var_flat[MALI_MAX_VARYINGS][4];
    uint32_t var_flat_u32[MALI_MAX_VARYINGS][4];
    bool     var_valid[MALI_MAX_VARYINGS];

    /* Active RT tile/framebuffer pointers (RGBA8888, size fb_width * fb_height) */
    uint32_t *rt_rgba[MALI_MAX_RTS];
    uint32_t  out_rt_rgba8[MALI_MAX_RTS];
    bool      out_rt_written[MALI_MAX_RTS];
} MaliDrawCtx;

#include "mt6768_mali_metal.h"

/* =========================================================================
 * Worker 1: Bifrost v7 Shader VM & Metal MSL Compiler (mt6768_mali_bifrost.c)
 * ========================================================================= */
bool mali_bifrost_run_shader(MaliDrawCtx *ctx, uint64_t shader_va,
                             bool is_fragment, const uint32_t rsd[16]);
const void *mali_bifrost_get_shader_handle(MtkMaliState *s, unsigned as_nr,
                                           uint64_t shader_va);
bool mali_bifrost_run_shader_handle(MaliDrawCtx *ctx, const void *sh_handle,
                                    bool is_fragment, const uint32_t rsd[16]);
uint32_t mali_bifrost_shader_var_count(MtkMaliState *s, unsigned as_nr,
                                       uint64_t shader_va,
                                       const uint32_t rsd[16]);
bool mali_bifrost_get_metal_shader(MtkMaliState *s, unsigned as_nr,
                                   uint64_t shader_va, const uint32_t rsd[16],
                                   uint32_t rt0_reg_fmt,
                                   uint32_t var_fmts_packed,
                                   uint64_t *out_shader_key,
                                   uint32_t *out_tex_mask,
                                   uint8_t out_tex_samp[MALI_METAL_MAX_TEX]);
void mali_bifrost_invalidate_shaders(void);

/* =========================================================================
 * Worker 2: Memory, AFBC, Texture/Sampler & Fixed-Function Blend (mt6768_mali_mem.c)
 * ========================================================================= */
void mali_mem_sample_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx, uint32_t samp_idx,
                           float u, float v, float lod, float out_rgba[4]);
void mali_mem_fetch_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx,
                          int32_t ix, int32_t iy, uint32_t mip,
                          float out_rgba[4]);
bool mali_mem_export_tex2d(MaliDrawCtx *ctx, uint32_t tex_idx, uint32_t samp_idx,
                           MaliMetalTexBinding *out);

void mali_mem_blend_rt(MaliDrawCtx *ctx, uint32_t rt_idx,
                       const float src_rgba[4], uint32_t dst_rgba8,
                       uint32_t *out_rgba8);

void mali_mem_invalidate_caches(void);
void mali_mem_rt_load(MtkMaliState *s, unsigned as_nr, const MaliRtdInfo *rtd,
                      uint32_t fb_w, uint32_t fb_h,
                      uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                      uint32_t *rgba_buf);

void mali_mem_rt_store(MtkMaliState *s, unsigned as_nr, const MaliRtdInfo *rtd,
                       uint32_t fb_w, uint32_t fb_h,
                       uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                       const uint32_t *rgba_buf);

void mali_mem_decode_pixel_fmt(uint32_t pixel_fmt, const uint8_t *src,
                               float out_f[4], uint32_t out_u[4]);

uint32_t mali_mem_pixel_fmt_bpp(uint32_t pixel_fmt);

/* =========================================================================
 * Worker 3: Geometry, Tiler & Rasterizer Pipeline (mt6768_mali_raster.c)
 * ========================================================================= */
void mali_raster_exec_vertex(MtkMaliState *s, unsigned as_nr, uint64_t jc);
void mali_raster_exec_compute(MtkMaliState *s, unsigned as_nr, uint64_t jc);
void mali_raster_shutdown_pool(void);

void mali_raster_exec_pass(MtkMaliState *s, unsigned as_nr,
                           const MaliFbdInfo *fbd,
                           const MaliRtdInfo *rtds, uint32_t rt_count,
                           const MaliQueuedDraw *draws, uint32_t draw_count);

void mali_raster_load_attr(MaliDrawCtx *ctx, uint32_t attr_idx,
                           uint32_t vtx_id, uint32_t inst_id,
                           uint32_t vecsize, uint32_t fmt, uint32_t out_regs[4]);

void mali_raster_lea_attr(MaliDrawCtx *ctx, uint32_t attr_idx,
                          uint32_t vtx_id, uint32_t inst_id,
                          uint32_t reg_fmt, uint32_t out_regs[3]);

void mali_raster_st_cvt(MaliDrawCtx *ctx, uint64_t addr, uint32_t fmt_desc,
                        uint32_t vecsize, const uint32_t in_regs[4]);

void mali_raster_load_var(MaliDrawCtx *ctx, uint32_t var_idx, bool flat,
                          uint32_t vecsize, uint32_t reg_fmt, uint32_t out_regs[4]);

#endif /* HW_ARM_MT6768_MALI_GPU_H */
