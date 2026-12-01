/*
 * ARM Mali-G52 MC2 (Bifrost v7) Command & Framebuffer Execution Orchestrator
 *
 * Bridges Bifrost v7 job chains (mt6768_mali.c) to the full GPU pipeline:
 *   - MALI_JOB_VERTEX   -> mali_raster_exec_vertex()
 *   - MALI_JOB_TILER / MALI_JOB_IDVS -> per-Tiler-Context draw call queue
 *   - MALI_JOB_FRAGMENT -> FBD/RTD parsing + mali_raster_exec_pass()
 */

#ifndef MALI_EMU_DYLIB
#include "qemu/osdep.h"
#include "qemu/log.h"
#endif
#include "mt6768_mali_gpu.h"

#ifdef MALI_EMU_DYLIB
MaliHostOps g_mali_host_ops;
void mali_raster_shutdown_pool(void);
void mali_emu_set_ops(const MaliHostOps *ops)
{
    if (ops) {
        g_mali_host_ops = *ops;
    }
}
void mali_emu_shutdown(void)
{
    mali_raster_shutdown_pool();
}
#endif

#define MAX_TILER_CTXS          64
#define MAX_DRAWS_PER_CTX       2048

typedef struct {
    bool     active;
    bool     consumed;
    unsigned as_nr;
    uint64_t tiler_va;
    uint64_t last_fbd_va;
    uint64_t last_rt0_base;
    uint32_t last_w;
    uint32_t last_h;
    uint32_t count;
    uint64_t seq;
    MaliQueuedDraw draws[MAX_DRAWS_PER_CTX];
} MaliTilerQueue;

static MaliTilerQueue g_tiler_queues[MAX_TILER_CTXS];
static uint64_t g_queue_seq;
static uint32_t g_frag_exec_cnt;
static uint32_t g_diag_small_cnt;
static uint32_t g_diag_large_cnt;

static inline uint64_t rd64(const uint32_t *w, unsigned idx)
{
    return (uint64_t)w[idx] | ((uint64_t)w[idx + 1] << 32);
}

static MaliTilerQueue *tiler_queue_get(unsigned as_nr, uint64_t tiler_va,
                                       bool create)
{
    int free_idx = -1;
    int oldest_idx = 0;
    uint64_t oldest_seq = UINT64_MAX;

    for (int i = 0; i < MAX_TILER_CTXS; i++) {
        if (g_tiler_queues[i].active &&
            g_tiler_queues[i].as_nr == as_nr &&
            g_tiler_queues[i].tiler_va == tiler_va) {
            return &g_tiler_queues[i];
        }
        if (!g_tiler_queues[i].active && free_idx < 0) {
            free_idx = i;
        }
        if (g_tiler_queues[i].seq < oldest_seq) {
            oldest_seq = g_tiler_queues[i].seq;
            oldest_idx = i;
        }
    }
    if (!create) {
        return NULL;
    }
    int slot = (free_idx >= 0) ? free_idx : oldest_idx;
    MaliTilerQueue *q = &g_tiler_queues[slot];
    q->active = true;
    q->consumed = false;
    q->as_nr = as_nr;
    q->tiler_va = tiler_va;
    q->last_fbd_va = 0;
    q->last_rt0_base = 0;
    q->last_w = 0;
    q->last_h = 0;
    q->count = 0;
    q->seq = ++g_queue_seq;
    return q;
}

static void parse_dcd_frag(const uint32_t *d, MaliQueuedDraw *out)
{
    out->dcd_flags         = d[0];
    out->offset_start      = (int32_t)d[1];
    out->pos_va            = rd64(d, 4);
    out->ubos_va           = rd64(d, 6);
    out->textures_va       = rd64(d, 8);
    out->samplers_va       = rd64(d, 10);
    out->push_uniforms_va  = rd64(d, 12);
    out->state_va          = rd64(d, 14);
    out->attr_bufs_va      = rd64(d, 16);
    out->attrs_va          = rd64(d, 18);
    out->var_bufs_va       = rd64(d, 20);
    out->vars_va           = rd64(d, 22);
    out->viewport_va       = rd64(d, 24);
    out->thread_storage_va = rd64(d, 28) & ~1ULL;
}

static uint32_t decode_clear_rgba8(uint32_t int_fmt, const uint32_t clr[4])
{
    switch (int_fmt) {
    case MALI_IFMT_R5G6B5A0: {
        uint32_t p = clr[0] & 0xffff;
        uint8_t r = (uint8_t)(((p >> 0) & 0x1f) * 255 / 31);
        uint8_t g = (uint8_t)(((p >> 5) & 0x3f) * 255 / 63);
        uint8_t b = (uint8_t)(((p >> 11) & 0x1f) * 255 / 31);
        return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | 0xff000000u;
    }
    case MALI_IFMT_R4G4B4A4: {
        uint32_t p = clr[0] & 0xffff;
        uint8_t r = (uint8_t)(((p >> 0) & 0xf) * 17);
        uint8_t g = (uint8_t)(((p >> 4) & 0xf) * 17);
        uint8_t b = (uint8_t)(((p >> 8) & 0xf) * 17);
        uint8_t a = (uint8_t)(((p >> 12) & 0xf) * 17);
        return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
    }
    case MALI_IFMT_R5G5B5A1: {
        uint32_t p = clr[0] & 0xffff;
        uint8_t r = (uint8_t)(((p >> 0) & 0x1f) * 255 / 31);
        uint8_t g = (uint8_t)(((p >> 5) & 0x1f) * 255 / 31);
        uint8_t b = (uint8_t)(((p >> 10) & 0x1f) * 255 / 31);
        uint8_t a = (p & 0x8000) ? 0xff : 0x00;
        return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
    }
    default:
        /* R8G8B8A8 / RAW32: packed 0xAABBGGRR in clear_color[0] */
        return clr[0];
    }
}

void mt6768_mali_exec_tiler(MtkMaliState *s, unsigned as_nr,
                            uint32_t job_type, uint64_t jc)
{
    if (job_type == MALI_JOB_VERTEX) {
        mali_raster_exec_vertex(s, as_nr, jc);
        return;
    }
    if (job_type == MALI_JOB_COMPUTE) {
        mali_raster_exec_compute(s, as_nr, jc);
        return;
    }
    if (job_type != MALI_JOB_TILER && job_type != MALI_JOB_IDVS) {
        return;
    }

    uint32_t job[96] = { 0 }; /* 384 bytes covers full IDVS job */
    size_t sz = (job_type == MALI_JOB_IDVS) ? 384 : 256;
    if (!mt6768_mali_va_read(s, as_nr, jc, job, sz)) {
        return;
    }

    /* Primitive @ +40 (dword 10..15), Tiler Pointer @ +72 (dword 18..19) */
    uint32_t prim0 = job[10];
    uint64_t tiler_va = rd64(job, 18) & ~0x3fULL;
    if (!tiler_va) {
        return;
    }

    MaliTilerQueue *q = tiler_queue_get(as_nr, tiler_va, true);
    if (q && q->consumed) {
        q->count = 0;
        q->consumed = false;
        q->last_fbd_va = 0;
        q->last_rt0_base = 0;
    }
    if (!q || q->count >= MAX_DRAWS_PER_CTX) {
        static uint32_t g_drop_log;
        if (q && g_drop_log < 10) {
            g_drop_log++;
            qemu_log_mask(LOG_UNIMP, "mali-exec: DROP draw (queue full %u >= %u) AS%u tiler=0x%" PRIx64 "\n",
                          q->count, MAX_DRAWS_PER_CTX, as_nr, tiler_va);
        }
        return;
    }

    MaliQueuedDraw *dr = &q->draws[q->count++];
    memset(dr, 0, sizeof(*dr));
    dr->job_type         = job_type;
    dr->draw_mode        = prim0 & 0xff;
    dr->index_type       = (prim0 >> 8) & 0x7;
    dr->base_vertex      = (int32_t)job[11];
    dr->index_count      = job[13] + 1; /* v7.xml: Index count has modifier minus(1) */
    dr->indices_va       = rd64(job, 14);
    dr->invocation_count = job[8];
    dr->invocation_info  = job[9];

    /* Fragment Draw @ +128 (dword 32..63) */
    parse_dcd_frag(&job[32], dr);

    /* Preserve secondary shader flag (Primitive.w0 bit 18) in upper dcd_flags if needed */
    if (prim0 & (1u << 18)) {
        dr->dcd_flags |= (1u << 31);
    }

    /* Vertex Draw @ +256 (dword 64..95) for IDVS */
    if (job_type == MALI_JOB_IDVS) {
        dr->v_pos_va       = rd64(&job[64], 4);
        dr->v_ubos_va      = rd64(&job[64], 6);
        dr->v_textures_va  = rd64(&job[64], 8);
        dr->v_samplers_va  = rd64(&job[64], 10);
        dr->v_push_va      = rd64(&job[64], 12);
        dr->v_state_va     = rd64(&job[64], 14);
        dr->v_attr_bufs_va = rd64(&job[64], 16);
        dr->v_attrs_va     = rd64(&job[64], 18);
        dr->v_var_bufs_va  = rd64(&job[64], 20);
        dr->v_vars_va      = rd64(&job[64], 22);
    }
}

void mt6768_mali_exec_fragment(MtkMaliState *s, unsigned as_nr, uint64_t jc)
{
    uint32_t payload[8] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, jc + 32, payload, sizeof(payload))) {
        return;
    }

    uint64_t fbd_va = rd64(payload, 2) & ~0x3fULL;
    if (!fbd_va) {
        return;
    }

    uint32_t fbd_raw[16] = { 0 };
    if (!mt6768_mali_va_read(s, as_nr, fbd_va, fbd_raw, sizeof(fbd_raw))) {
        return;
    }

    MaliFbdInfo fbd = { 0 };
    fbd.fbd_va            = fbd_va;
    fbd.pre_frame0        = fbd_raw[0] & 0x7;
    fbd.pre_frame1        = (fbd_raw[0] >> 3) & 0x7;
    fbd.post_frame        = (fbd_raw[0] >> 6) & 0x7;
    fbd.frame_shader_dcds = rd64(fbd_raw, 6);
    fbd.width             = (fbd_raw[8] & 0xffff) + 1;
    fbd.height            = ((fbd_raw[8] >> 16) & 0xffff) + 1;
    fbd.bound_min_x       = fbd_raw[9] & 0xffff;
    fbd.bound_min_y       = (fbd_raw[9] >> 16) & 0xffff;
    fbd.bound_max_x       = MIN((fbd_raw[10] & 0xffff), fbd.width - 1);
    fbd.bound_max_y       = MIN(((fbd_raw[10] >> 16) & 0xffff), fbd.height - 1);

    /* Intersect with Fragment Job Payload tile bounding box (v7.xml:1353-1360) */
    uint32_t jmin_x = (payload[0] & 0xfffu) << 4;
    uint32_t jmin_y = ((payload[0] >> 16) & 0xfffu) << 4;
    uint32_t jmax_x = ((payload[1] & 0xfffu) << 4) + 15u;
    uint32_t jmax_y = (((payload[1] >> 16) & 0xfffu) << 4) + 15u;
    if (jmax_x >= jmin_x && jmax_y >= jmin_y) {
        if (jmin_x > fbd.bound_min_x) {
            fbd.bound_min_x = jmin_x;
        }
        if (jmin_y > fbd.bound_min_y) {
            fbd.bound_min_y = jmin_y;
        }
        if (jmax_x < fbd.bound_max_x) {
            fbd.bound_max_x = jmax_x;
        }
        if (jmax_y < fbd.bound_max_y) {
            fbd.bound_max_y = jmax_y;
        }
    }
    fbd.has_tem    = ((payload[1] >> 31) & 1u) != 0;
    fbd.tem_va     = rd64(payload, 4);
    fbd.tem_stride = payload[6] & 0xffu;

    fbd.x_downscale       = (fbd_raw[11] >> 13) & 0x7;
    fbd.y_downscale       = (fbd_raw[11] >> 16) & 0x7;
    fbd.rt_count          = MIN(((fbd_raw[11] >> 19) & 0xf) + 1, (uint32_t)MALI_MAX_RTS);
    fbd.has_zs_crc        = ((fbd_raw[12] >> 21) & 1) != 0;
    fbd.tiler_va          = rd64(fbd_raw, 14) & ~0x3fULL;

    MaliTilerQueue *q = fbd.tiler_va
        ? tiler_queue_get(as_nr, fbd.tiler_va, false)
        : NULL;

    MaliRtdInfo rtds[MALI_MAX_RTS];
    memset(rtds, 0, sizeof(rtds));
    uint64_t rtd_base = fbd_va + 0x80 + (fbd.has_zs_crc ? 0x40 : 0);

    for (uint32_t rt = 0; rt < fbd.rt_count; rt++) {
        uint32_t w[16] = { 0 };
        if (!mt6768_mali_va_read(s, as_nr, rtd_base + rt * 0x40, w, sizeof(w))) {
            continue;
        }
        MaliRtdInfo *r = &rtds[rt];
        r->internal_fmt     = (w[0] >> 26) & 0x3f;
        r->write_enable     = (w[1] & 1) != 0;
        r->wb_fmt           = (w[1] >> 3) & 0x1f;
        r->wb_block         = (w[1] >> 8) & 0xf;
        r->srgb             = ((w[1] >> 14) & 1) != 0;
        r->x_downscale      = fbd.x_downscale;
        r->y_downscale      = fbd.y_downscale;
        r->swizzle          = (w[1] >> 16) & 0xfff;
        r->clean_tile_write = ((w[1] >> 31) & 1) != 0;

        if (r->wb_block == MALI_BLOCK_AFBC || r->wb_block == MALI_BLOCK_AFBC_TILED) {
            r->afbc_header_va     = rd64(w, 4);
            r->afbc_row_stride    = w[6] & 0x1fff;
            r->afbc_chunk_size    = w[7] & 0xfff;
            r->afbc_yuv_transform = ((w[7] >> 17) & 1) != 0;
            r->afbc_split_block   = ((w[7] >> 18) & 1) != 0;
            r->afbc_wide_block    = ((w[7] >> 19) & 1) != 0;
            r->afbc_body_va       = rd64(w, 8);
            r->afbc_body_size     = w[10];
        } else {
            r->wb_base        = rd64(w, 8);
            r->row_stride     = w[10];
            r->surface_stride = w[11];
        }

        memcpy(r->clear_raw, &w[12], sizeof(r->clear_raw));
        r->clear_rgba8 = decode_clear_rgba8(r->internal_fmt, r->clear_raw);
    }

    uint64_t rt0_base = (rtds[0].wb_block >= MALI_BLOCK_AFBC)
                      ? rtds[0].afbc_header_va : rtds[0].wb_base;
    if (q && q->consumed &&
        (q->last_fbd_va != fbd_va || q->last_rt0_base != rt0_base ||
         q->last_w != fbd.width || q->last_h != fbd.height)) {
        /* Different render pass / RT reusing tiler_va with 0 draws */
        q->count = 0;
        q->consumed = false;
        q->active = false;
        q = NULL;
    }
    uint32_t draw_cnt = q ? q->count : 0;

    g_frag_exec_cnt++;
    bool is_large = (fbd.width >= 360 || fbd.height >= 360);
    bool post_boot = (g_frag_exec_cnt >= 320);
    if ((post_boot && is_large && g_diag_large_cnt < 120) ||
        (post_boot && !is_large && g_diag_small_cnt < 25) ||
        (fbd.pre_frame0 != 0 && g_diag_large_cnt < 140)) {
        if (is_large) {
            g_diag_large_cnt++;
        } else {
            g_diag_small_cnt++;
        }
        qemu_log_mask(LOG_UNIMP,
                      "mali-exec: FRAG #%u AS%u %ux%u bound=[%u,%u..%u,%u] ds=%u/%u pre=%u/%u post=%u fsd=0x%" PRIx64
                      " rts=%u zs=%u draws=%u rtd0(we=%u ctw=%u blk=%u fmt=%u ifmt=%u srgb=%u swz=0x%x base=0x%" PRIx64
                      " stride=%u body=0x%" PRIx64 " bsz=%u wide=%u clr=0x%08x)\n",
                      g_frag_exec_cnt, as_nr, fbd.width, fbd.height,
                      fbd.bound_min_x, fbd.bound_min_y, fbd.bound_max_x, fbd.bound_max_y,
                      fbd.x_downscale, fbd.y_downscale,
                      fbd.pre_frame0, fbd.pre_frame1, fbd.post_frame, fbd.frame_shader_dcds,
                      fbd.rt_count, fbd.has_zs_crc, draw_cnt,
                      rtds[0].write_enable, rtds[0].clean_tile_write,
                      rtds[0].wb_block, rtds[0].wb_fmt, rtds[0].internal_fmt,
                      rtds[0].srgb, rtds[0].swizzle,
                      (rtds[0].wb_block >= MALI_BLOCK_AFBC)
                          ? rtds[0].afbc_header_va : rtds[0].wb_base,
                      (rtds[0].wb_block >= MALI_BLOCK_AFBC)
                          ? rtds[0].afbc_row_stride : rtds[0].row_stride,
                      rtds[0].afbc_body_va, rtds[0].afbc_body_size, rtds[0].afbc_wide_block,
                      rtds[0].clear_rgba8);
    }

    /* Execute full TBDR render pass */
    mali_raster_exec_pass(s, as_nr, &fbd, rtds, fbd.rt_count,
                          q ? q->draws : NULL, draw_cnt);

    if (q) {
        /* Keep draws alive for sibling Fragment Jobs in a multi-rect pass sharing fbd_va & RT0 */
        q->consumed = true;
        q->last_fbd_va = fbd_va;
        q->last_rt0_base = rt0_base;
        q->last_w = fbd.width;
        q->last_h = fbd.height;
        q->seq = ++g_queue_seq;
    }
}
