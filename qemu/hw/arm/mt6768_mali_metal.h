/*
 * Apple Metal Hardware Acceleration Backend for ARM Mali-G52 (Bifrost v7)
 *
 * Translates decoded Bifrost v7 fragment shaders into Metal Shading Language
 * (MSL) and executes batched triangle draws + hardware texture sampling +
 * hardware fixed-function alpha blending on Apple Silicon GPUs via zero-copy
 * Unified Memory (MTLResourceStorageModeShared).
 */

#ifndef HW_ARM_MT6768_MALI_METAL_H
#define HW_ARM_MT6768_MALI_METAL_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#define MALI_METAL_MAX_VARS  8u
#define MALI_METAL_MAX_TEX   4u

typedef struct {
    float    pos[4];
    float    var[MALI_METAL_MAX_VARS][4];
    uint32_t var_u[MALI_METAL_MAX_VARS][4];
} MaliMetalVertex;

/* Must match struct MaliUniforms in MSL prologue byte-for-byte */
typedef struct {
    uint32_t push_u[256]; /* 128 x uint64 as (lo, hi) pairs */
    float    tex_dims[MALI_METAL_MAX_TEX][4]; /* (w, h, 1/w, 1/h) */
    uint32_t fb_w;
    uint32_t fb_h;
    uint32_t prim_id;
    uint32_t coverage;
} MaliMetalUniforms;

typedef struct {
    uint8_t  enable;
    uint8_t  mode;
    uint8_t  color_mask;
    uint8_t  srgb;
    uint8_t  alpha_to_one;
    uint8_t  pad[3];
    uint16_t rgb_func;
    uint16_t alpha_func;
    float    constant;
} MaliMetalBlendDesc;

typedef struct {
    bool            valid;
    uint32_t        width;
    uint32_t        height;
    uint8_t         wrap_s;
    uint8_t         wrap_t;
    bool            min_nearest;
    bool            mag_nearest;
    bool            normalized_coords;
    bool            srgb;
    uint64_t        cache_key; /* (surf_ptr ^ hash) for MTLTexture reuse */
    const uint32_t *rgba8;     /* width * height RGBA8888 pixels */
} MaliMetalTexBinding;

typedef struct {
    uint64_t                shader_key;
    MaliMetalBlendDesc      blend;
    int32_t                 clip_x0, clip_y0, clip_x1, clip_y1;
    const MaliMetalVertex  *verts;
    uint32_t                vert_count;
    const MaliMetalUniforms *uniforms;
    uint32_t                tex_mask;
    MaliMetalTexBinding     tex[MALI_METAL_MAX_TEX];
} MaliMetalDraw;

typedef struct MaliMetalPass MaliMetalPass;

#ifdef __APPLE__

bool mali_metal_init(void);
void mali_metal_shutdown(void);
bool mali_metal_is_available(void);

/* Compile & cache MSL fragment shader source under shader_key */
bool mali_metal_compile_shader(uint64_t shader_key, const char *msl_src);
bool mali_metal_has_shader(uint64_t shader_key);

/* Check if Mali fixed-function blend descriptor maps cleanly to Metal */
bool mali_metal_can_blend(const MaliMetalBlendDesc *bd);

/* Begin a batched Metal render pass targeting rt0_rgba (fb_w x fb_h RGBA8888) */
MaliMetalPass *mali_metal_pass_begin(uint32_t *rt0_rgba, uint32_t fb_w, uint32_t fb_h);

/* Queue a triangle draw into the active Metal pass (no GPU stall!) */
bool mali_metal_pass_draw(MaliMetalPass *pass, const MaliMetalDraw *draw);

/* Flush pending Metal draws to rt0_rgba before a CPU-fallback draw */
void mali_metal_pass_flush(MaliMetalPass *pass);

/* Notify Metal pass that CPU modified rt0_rgba directly */
void mali_metal_pass_notify_cpu_write(MaliMetalPass *pass);

/* Finish the pass (commits remaining draws and synchronizes rt0_rgba) */
void mali_metal_pass_end(MaliMetalPass *pass);

/* Optional diagnostic counters */
void mali_metal_get_stats(uint64_t *out_draws, uint64_t *out_fallbacks,
                          uint64_t *out_shaders);

#else

static inline bool mali_metal_init(void) { return false; }
static inline void mali_metal_shutdown(void) {}
static inline bool mali_metal_is_available(void) { return false; }
static inline bool mali_metal_compile_shader(uint64_t k, const char *s) { (void)k; (void)s; return false; }
static inline bool mali_metal_has_shader(uint64_t k) { (void)k; return false; }
static inline bool mali_metal_can_blend(const MaliMetalBlendDesc *b) { (void)b; return false; }
static inline MaliMetalPass *mali_metal_pass_begin(uint32_t *r, uint32_t w, uint32_t h) { (void)r; (void)w; (void)h; return NULL; }
static inline bool mali_metal_pass_draw(MaliMetalPass *p, const MaliMetalDraw *d) { (void)p; (void)d; return false; }
static inline void mali_metal_pass_flush(MaliMetalPass *p) { (void)p; }
static inline void mali_metal_pass_notify_cpu_write(MaliMetalPass *p) { (void)p; }
static inline void mali_metal_pass_end(MaliMetalPass *p) { (void)p; }
static inline void mali_metal_get_stats(uint64_t *a, uint64_t *b, uint64_t *c) {
    if (a) *a = 0; if (b) *b = 0; if (c) *c = 0;
}

#endif

#endif /* HW_ARM_MT6768_MALI_METAL_H */
