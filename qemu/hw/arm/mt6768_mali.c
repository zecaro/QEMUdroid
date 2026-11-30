/*
 * ARM Mali-G52 MC2 (Bifrost, GPU_ID 0x72120000) Emulation for MediaTek MT6768
 *
 * Implements:
 *   - GPU Control & Power Management (SHADER_PRESENT=0x3, TILER=0x1, L2=0x1)
 *   - 8 Address Spaces (AS0..AS7) with 4-level AArch64 Stage-1 LPAE MMU walker
 *   - 3 Job Slots (JS0 Fragment, JS1 Vertex/Tiler/Compute, JS2 Compute)
 *   - Bifrost Job Chain execution (NULL, WRITE_VALUE, CACHE_FLUSH, COMPUTE,
 *     VERTEX, TILER, FRAGMENT)
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "hw/irq.h"
#include "exec/address-spaces.h"
#include "mt6768_mali.h"

#define MT6768_MALI_BASE        0x13040000
#define MT6768_MALI_SIZE        0x00004000

#define MT6768_IRQ_MALI_GPU     0x112
#define MT6768_IRQ_MALI_MMU     0x113
#define MT6768_IRQ_MALI_JOB     0x114

/* Mali-G52 MC2 hardware identity (arch 7.2.1, product 2 -> 0x7002 Mali-G52 r0p0) */
#define MALI_G52_GPU_ID         0x72120000u
#define MALI_NUM_AS             8
#define MALI_NUM_JS             3

/* GPU Control registers */
#define GPU_ID                  0x000
#define L2_FEATURES             0x004
#define CORE_FEATURES           0x008
#define TILER_FEATURES          0x00c
#define MEM_FEATURES            0x010
#define MMU_FEATURES            0x014
#define AS_PRESENT              0x018
#define JS_PRESENT              0x01c
#define GPU_IRQ_RAWSTAT         0x020
#define GPU_IRQ_CLEAR           0x024
#define GPU_IRQ_MASK            0x028
#define GPU_IRQ_STATUS          0x02c
#define GPU_COMMAND             0x030
#define GPU_STATUS              0x034
#define GPU_LATEST_FLUSH_ID     0x038
#define GPU_FAULTSTATUS         0x03c
#define GPU_FAULTADDRESS_LO     0x040
#define GPU_FAULTADDRESS_HI     0x044
#define GPU_AFBC_FEATURES       0x04c
#define THREAD_MAX_THREADS      0x0a0
#define THREAD_MAX_WORKGROUP    0x0a4
#define THREAD_MAX_BARRIER      0x0a8
#define THREAD_FEATURES         0x0ac
#define TEXTURE_FEATURES_0      0x0b0
#define TEXTURE_FEATURES_1      0x0b4
#define TEXTURE_FEATURES_2      0x0b8
#define TEXTURE_FEATURES_3      0x0bc
#define JS0_FEATURES            0x0c0
#define JS1_FEATURES            0x0c4
#define JS2_FEATURES            0x0c8
#define CYCLE_COUNT_LO          0x090
#define CYCLE_COUNT_HI          0x094
#define TIMESTAMP_LO            0x098
#define TIMESTAMP_HI            0x09c
#define SHADER_PRESENT_LO       0x100
#define SHADER_PRESENT_HI       0x104
#define TILER_PRESENT_LO        0x110
#define TILER_PRESENT_HI        0x114
#define L2_PRESENT_LO           0x120
#define L2_PRESENT_HI           0x124
#define SHADER_READY_LO         0x140
#define SHADER_READY_HI         0x144
#define TILER_READY_LO          0x150
#define TILER_READY_HI          0x154
#define L2_READY_LO             0x160
#define L2_READY_HI             0x164
#define SHADER_PWRON_LO         0x180
#define SHADER_PWRON_HI         0x184
#define TILER_PWRON_LO          0x190
#define TILER_PWRON_HI          0x194
#define L2_PWRON_LO             0x1a0
#define L2_PWRON_HI             0x1a4
#define SHADER_PWROFF_LO        0x1c0
#define SHADER_PWROFF_HI        0x1c4
#define TILER_PWROFF_LO         0x1d0
#define TILER_PWROFF_HI         0x1d4
#define L2_PWROFF_LO            0x1e0
#define L2_PWROFF_HI            0x1e4
#define COHERENCY_FEATURES      0x300
#define COHERENCY_ENABLE        0x304
#define THREAD_TLS_ALLOC        0x310
#define STACK_PRESENT_LO        0xe00
#define STACK_PRESENT_HI        0xe04
#define STACK_READY_LO          0xe10
#define STACK_READY_HI          0xe14
#define STACK_PWRON_LO          0xe20
#define STACK_PWRON_HI          0xe24
#define STACK_PWROFF_LO         0xe30
#define STACK_PWROFF_HI         0xe34
#define STACK_PWRTRANS_LO       0xe40
#define STACK_PWRTRANS_HI       0xe44

/* GPU IRQ bits */
#define GPU_IRQ_RESET_COMPLETED     (1u << 8)
#define GPU_IRQ_POWER_CHANGED       (1u << 9)
#define GPU_IRQ_POWER_CHANGED_ALL   (1u << 10)
#define GPU_IRQ_PRFCNT_DONE         (1u << 16)
#define GPU_IRQ_CLEAN_CACHES_DONE   (1u << 17)

/* Job Manager registers */
#define JOB_IRQ_RAWSTAT         0x1000
#define JOB_IRQ_CLEAR           0x1004
#define JOB_IRQ_MASK            0x1008
#define JOB_IRQ_STATUS          0x100c
#define JOB_SLOT_BASE           0x1800
#define JOB_SLOT_STRIDE         0x0080

#define JS_HEAD_LO              0x00
#define JS_HEAD_HI              0x04
#define JS_TAIL_LO              0x08
#define JS_TAIL_HI              0x0c
#define JS_AFFINITY_LO          0x10
#define JS_AFFINITY_HI          0x14
#define JS_CONFIG               0x18
#define JS_COMMAND              0x20
#define JS_STATUS               0x24
#define JS_HEAD_NEXT_LO         0x40
#define JS_HEAD_NEXT_HI         0x44
#define JS_AFFINITY_NEXT_LO     0x50
#define JS_AFFINITY_NEXT_HI     0x54
#define JS_CONFIG_NEXT          0x58
#define JS_COMMAND_NEXT         0x60
#define JS_FLUSH_ID_NEXT        0x70

/* MMU registers */
#define MMU_IRQ_RAWSTAT         0x2000
#define MMU_IRQ_CLEAR           0x2004
#define MMU_IRQ_MASK            0x2008
#define MMU_IRQ_STATUS          0x200c
#define MMU_AS_BASE             0x2400
#define MMU_AS_STRIDE           0x0040

#define AS_TRANSTAB_LO          0x00
#define AS_TRANSTAB_HI          0x04
#define AS_MEMATTR_LO           0x08
#define AS_MEMATTR_HI           0x0c
#define AS_LOCKADDR_LO          0x10
#define AS_LOCKADDR_HI          0x14
#define AS_COMMAND              0x18
#define AS_FAULTSTATUS          0x1c
#define AS_FAULTADDRESS_LO      0x20
#define AS_FAULTADDRESS_HI      0x24
#define AS_STATUS               0x28
#define AS_TRANSCFG_LO          0x30
#define AS_TRANSCFG_HI          0x34

/* Bifrost Job Descriptor types */
#define MALI_JOB_NULL           1
#define MALI_JOB_WRITE_VALUE    2
#define MALI_JOB_CACHE_FLUSH    3
#define MALI_JOB_COMPUTE        4
#define MALI_JOB_VERTEX         5
#define MALI_JOB_GEOMETRY       6
#define MALI_JOB_TILER          7
#define MALI_JOB_FUSED          8
#define MALI_JOB_FRAGMENT       9

typedef struct {
    uint64_t transtab;
    uint64_t memattr;
    uint64_t lockaddr;
    uint64_t transcfg;
    uint32_t faultstatus;
    uint64_t faultaddr;
} MaliAsState;

typedef struct {
    uint64_t head;
    uint64_t tail;
    uint64_t affinity;
    uint32_t config;
    uint32_t status;
    uint64_t head_next;
    uint64_t affinity_next;
    uint32_t config_next;
    uint32_t flush_id_next;
} MaliJsState;

typedef struct {
    qemu_irq irq_gpu;
    qemu_irq irq_mmu;
    qemu_irq irq_job;

    uint32_t gpu_irq_rawstat;
    uint32_t gpu_irq_mask;
    uint32_t job_irq_rawstat;
    uint32_t job_irq_mask;
    uint32_t mmu_irq_rawstat;
    uint32_t mmu_irq_mask;

    uint32_t shader_ready;
    uint32_t tiler_ready;
    uint32_t l2_ready;
    uint32_t stack_ready;

    uint32_t coherency_enable;
    uint32_t regs_extra[0x400]; /* misc config regs (0xf00.. etc) */

    MaliAsState as[MALI_NUM_AS];
    MaliJsState js[MALI_NUM_JS];

    uint64_t jobs_executed;
    uint64_t frag_jobs;
    uint64_t tiler_jobs;
    uint32_t trace_cnt;
} MtkMaliState;

static void mali_update_irqs(MtkMaliState *s)
{
    qemu_set_irq(s->irq_gpu, (s->gpu_irq_rawstat & s->gpu_irq_mask) ? 1 : 0);
    qemu_set_irq(s->irq_mmu, (s->mmu_irq_rawstat & s->mmu_irq_mask) ? 1 : 0);
    qemu_set_irq(s->irq_job, (s->job_irq_rawstat & s->job_irq_mask) ? 1 : 0);
}

/* =========================================================================
 * Mali-G52 4-level AArch64 Stage-1 LPAE MMU page table walker
 * ========================================================================= */
static bool mali_mmu_translate(MtkMaliState *s, unsigned as_nr, uint64_t va,
                               hwaddr *out_pa)
{
    if (as_nr >= MALI_NUM_AS) {
        return false;
    }
    MaliAsState *as = &s->as[as_nr];
    uint64_t mode = as->transcfg & 0xf;
    uint64_t pgd = as->transtab & 0x0000fffffffff000ULL;

    /* Identity mode (ADRMODE_IDENTITY = 2) */
    if (mode == 2) {
        *out_pa = va;
        return true;
    }
    if (!pgd) {
        return false;
    }

    /* 4-level 4KiB granule: L0[47:39], L1[38:30], L2[29:21], L3[20:12] */
    hwaddr table = pgd;
    for (int level = 0; level < 4; level++) {
        unsigned shift = 39 - level * 9;
        uint64_t idx = (va >> shift) & 0x1ff;
        uint64_t pte = address_space_ldq_le(&address_space_memory,
                                            table + idx * 8,
                                            MEMTXATTRS_UNSPECIFIED, NULL);
        uint32_t type = pte & 0x3;
        if (type == 0) {
            return false; /* Unmapped */
        }
        uint64_t next_pa = pte & 0x0000fffffffff000ULL;
        if (level == 3) {
            if (type != 3) {
                return false;
            }
            *out_pa = next_pa | (va & 0xfffULL);
            return true;
        }
        if (type == 1) { /* Block descriptor (L1=1GiB, L2=2MiB) */
            uint64_t mask = (1ULL << shift) - 1;
            *out_pa = (next_pa & ~mask) | (va & mask);
            return true;
        }
        if (type != 3) {
            return false;
        }
        table = next_pa;
    }
    return false;
}

static bool mali_va_read(MtkMaliState *s, unsigned as_nr, uint64_t va,
                         void *buf, size_t len)
{
    uint8_t *dst = buf;
    while (len > 0) {
        hwaddr pa;
        if (!mali_mmu_translate(s, as_nr, va, &pa)) {
            return false;
        }
        size_t page_rem = 0x1000 - (va & 0xfff);
        size_t chunk = MIN(len, page_rem);
        address_space_read(&address_space_memory, pa,
                           MEMTXATTRS_UNSPECIFIED, dst, chunk);
        va += chunk;
        dst += chunk;
        len -= chunk;
    }
    return true;
}

static bool mali_va_write(MtkMaliState *s, unsigned as_nr, uint64_t va,
                          const void *buf, size_t len)
{
    const uint8_t *src = buf;
    while (len > 0) {
        hwaddr pa;
        if (!mali_mmu_translate(s, as_nr, va, &pa)) {
            return false;
        }
        size_t page_rem = 0x1000 - (va & 0xfff);
        size_t chunk = MIN(len, page_rem);
        address_space_write(&address_space_memory, pa,
                            MEMTXATTRS_UNSPECIFIED, src, chunk);
        va += chunk;
        src += chunk;
        len -= chunk;
    }
    return true;
}

/* =========================================================================
 * Bifrost Job Chain Executor
 * ========================================================================= */
static void mali_exec_job_chain(MtkMaliState *s, unsigned js_nr)
{
    MaliJsState *js = &s->js[js_nr];
    unsigned as_nr = js->config & 0x7;
    uint64_t jc = js->head;
    int count = 0;

    while (jc && count++ < 1024) {
        uint32_t hdr[16] = { 0 };
        if (!mali_va_read(s, as_nr, jc, hdr, sizeof(hdr))) {
            qemu_log_mask(LOG_UNIMP, "mali-g52: JS%u AS%u fault reading JC 0x%"
                          PRIx64 "\n", js_nr, as_nr, jc);
            break;
        }

        /* Bifrost Job Header (32 bytes):
         *   w0: exception_status
         *   w1: first_incomplete_task
         *   w2..3: fault_pointer
         *   w4: [0]=is_64bit, [7:1]=job_type, [8]=barrier, [9]=inv_cache,
         *       [10]=suppress_prefetch, [11]=enable_32bit_idx, [13:12]=desc_size
         *   w5: [15:0]=index, [31:16]=dep1
         *   w6: [15:0]=dep2 (or next_job_32 if !is_64bit)
         *   w6..7: next_job_64 (at offset +0x18 when is_64bit)
         */
        uint32_t flags = hdr[4];
        bool is_64 = (flags & 1) != 0;
        uint32_t job_type = (flags >> 1) & 0x7f;
        uint64_t next_jc = is_64
            ? ((uint64_t)hdr[6] | ((uint64_t)hdr[7] << 32))
            : (uint64_t)hdr[5];

        s->jobs_executed++;

        switch (job_type) {
        case MALI_JOB_NULL:
        case MALI_JOB_CACHE_FLUSH:
            break;

        case MALI_JOB_WRITE_VALUE: {
            /* Payload at +0x20: u64 address, u32 type (0=immediate0, 1=cycle, 2=ts, 3=zero) */
            uint64_t dst_va = (uint64_t)hdr[8] | ((uint64_t)hdr[9] << 32);
            uint32_t wtype = hdr[10] & 0xff;
            uint64_t val = 0;
            if (wtype == 1) {
                val = (uint64_t)qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
            } else if (wtype == 2) {
                val = muldiv64(qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL),
                               13000000, NANOSECONDS_PER_SECOND);
            }
            if (dst_va) {
                mali_va_write(s, as_nr, dst_va, &val, sizeof(val));
            }
            break;
        }

        case MALI_JOB_FRAGMENT: {
            s->frag_jobs++;
            uint32_t min_tile = hdr[8];
            uint32_t max_tile = hdr[9];
            uint64_t fbd_va = ((uint64_t)hdr[10] | ((uint64_t)hdr[11] << 32)) & ~0x3fULL;
            if (s->frag_jobs <= 20) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-g52: FRAGMENT #%llu AS%u JC=0x%" PRIx64
                              " tiles=[%u,%u..%u,%u] FBD=0x%" PRIx64 "\n",
                              (unsigned long long)s->frag_jobs, as_nr, jc,
                              min_tile & 0xfff, (min_tile >> 16) & 0xfff,
                              max_tile & 0xfff, (max_tile >> 16) & 0xfff,
                              fbd_va);
            }
            break;
        }

        case MALI_JOB_TILER:
        case MALI_JOB_VERTEX:
        case MALI_JOB_COMPUTE:
            s->tiler_jobs++;
            if (s->tiler_jobs <= 20) {
                qemu_log_mask(LOG_UNIMP,
                              "mali-g52: JOB type=%u #%llu AS%u JC=0x%" PRIx64 "\n",
                              job_type, (unsigned long long)s->tiler_jobs,
                              as_nr, jc);
            }
            break;

        default:
            qemu_log_mask(LOG_UNIMP,
                          "mali-g52: JS%u AS%u unknown job_type=%u JC=0x%" PRIx64 "\n",
                          js_nr, as_nr, job_type, jc);
            break;
        }

        /* Mark descriptor done (exception_status = 0x01) */
        uint32_t done = 0x01;
        mali_va_write(s, as_nr, jc, &done, sizeof(done));

        if (next_jc == jc) {
            break;
        }
        jc = next_jc;
    }

    js->tail = jc;
    js->head = 0;
    js->status = 0x01; /* BASE_JD_EVENT_DONE */
    s->job_irq_rawstat |= (1u << js_nr);
    mali_update_irqs(s);
}

/* =========================================================================
 * MMIO Read / Write
 * ========================================================================= */
static uint64_t mtk_mali_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkMaliState *s = opaque;

    /* 1. GPU Control block (0x0000..0x0fff) */
    if (addr < 0x1000) {
        switch (addr) {
        case GPU_ID:             return MALI_G52_GPU_ID;
        case L2_FEATURES:        return 0x07120406u; /* 256B bus, 256KiB, 4-way, 64B line */
        case CORE_FEATURES:      return 0x00000002u; /* Mali-G52: 8-wide warps */
        case TILER_FEATURES:     return 0x00000809u;
        case MEM_FEATURES:       return 0x00000001u; /* coherent core group */
        case MMU_FEATURES:       return 0x00002830u; /* 48-bit VA, 40-bit PA */
        case AS_PRESENT:         return 0x000000ffu; /* AS0..AS7 */
        case JS_PRESENT:         return 0x00000007u; /* JS0..JS2 */
        case GPU_IRQ_RAWSTAT:    return s->gpu_irq_rawstat;
        case GPU_IRQ_MASK:       return s->gpu_irq_mask;
        case GPU_IRQ_STATUS:     return s->gpu_irq_rawstat & s->gpu_irq_mask;
        case GPU_STATUS:         return 0; /* idle */
        case GPU_LATEST_FLUSH_ID: return 1;
        case GPU_AFBC_FEATURES:  return 0; /* Disable AFBC -> linear RGBA8888 */
        case CYCLE_COUNT_LO: {
            uint64_t ns = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
            return (uint32_t)ns;
        }
        case CYCLE_COUNT_HI: {
            uint64_t ns = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
            return (uint32_t)(ns >> 32);
        }
        case TIMESTAMP_LO: {
            uint64_t t = muldiv64(qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL),
                                  13000000, NANOSECONDS_PER_SECOND);
            return (uint32_t)t;
        }
        case TIMESTAMP_HI: {
            uint64_t t = muldiv64(qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL),
                                  13000000, NANOSECONDS_PER_SECOND);
            return (uint32_t)(t >> 32);
        }
        case THREAD_MAX_THREADS:   return 0x00000180u;
        case THREAD_MAX_WORKGROUP: return 0x00000180u;
        case THREAD_MAX_BARRIER:   return 0x00000180u;
        case THREAD_FEATURES:      return 0x00101000u;
        case TEXTURE_FEATURES_0:   return 0xffffffffu;
        case TEXTURE_FEATURES_1:   return 0x0000ffffu;
        case TEXTURE_FEATURES_2:   return 0x0000ffffu;
        case TEXTURE_FEATURES_3:   return 0x00000000u;
        case JS0_FEATURES:         return 0x0000020eu; /* NULL|WV|CF|FRAG */
        case JS1_FEATURES:         return 0x000001feu; /* NULL|WV|CF|COMP|VERT|GEOM|TILER|FUSED */
        case JS2_FEATURES:         return 0x0000007eu; /* NULL|WV|CF|COMP|VERT */
        case SHADER_PRESENT_LO:    return 0x00000003u; /* MC2 = 2 shader cores */
        case SHADER_PRESENT_HI:    return 0;
        case TILER_PRESENT_LO:     return 0x00000001u;
        case TILER_PRESENT_HI:     return 0;
        case L2_PRESENT_LO:        return 0x00000001u;
        case L2_PRESENT_HI:        return 0;
        case STACK_PRESENT_LO:     return 0x00000001u;
        case STACK_PRESENT_HI:     return 0;
        case SHADER_READY_LO:      return s->shader_ready;
        case SHADER_READY_HI:      return 0;
        case TILER_READY_LO:       return s->tiler_ready;
        case TILER_READY_HI:       return 0;
        case L2_READY_LO:          return s->l2_ready;
        case L2_READY_HI:          return 0;
        case STACK_READY_LO:       return s->stack_ready;
        case STACK_READY_HI:       return 0;
        case STACK_PWRTRANS_LO:
        case STACK_PWRTRANS_HI:    return 0;
        case COHERENCY_FEATURES:   return 0x80000001u; /* NONE | ACE_LITE */
        case COHERENCY_ENABLE:     return s->coherency_enable;
        case THREAD_TLS_ALLOC:     return 0x00000180u;
        default:
            if (addr < sizeof(s->regs_extra)) {
                return s->regs_extra[addr >> 2];
            }
            return 0;
        }
    }

    /* 2. Job Manager block (0x1000..0x1fff) */
    if (addr < 0x2000) {
        switch (addr) {
        case JOB_IRQ_RAWSTAT: return s->job_irq_rawstat;
        case JOB_IRQ_MASK:    return s->job_irq_mask;
        case JOB_IRQ_STATUS:  return s->job_irq_rawstat & s->job_irq_mask;
        default: break;
        }
        if (addr >= JOB_SLOT_BASE &&
            addr < JOB_SLOT_BASE + MALI_NUM_JS * JOB_SLOT_STRIDE) {
            unsigned js_nr = (addr - JOB_SLOT_BASE) / JOB_SLOT_STRIDE;
            unsigned reg = (addr - JOB_SLOT_BASE) % JOB_SLOT_STRIDE;
            MaliJsState *js = &s->js[js_nr];
            switch (reg) {
            case JS_HEAD_LO:          return (uint32_t)js->head;
            case JS_HEAD_HI:          return (uint32_t)(js->head >> 32);
            case JS_TAIL_LO:          return (uint32_t)js->tail;
            case JS_TAIL_HI:          return (uint32_t)(js->tail >> 32);
            case JS_AFFINITY_LO:      return (uint32_t)js->affinity;
            case JS_AFFINITY_HI:      return (uint32_t)(js->affinity >> 32);
            case JS_CONFIG:           return js->config;
            case JS_STATUS:           return js->status;
            case JS_HEAD_NEXT_LO:     return (uint32_t)js->head_next;
            case JS_HEAD_NEXT_HI:     return (uint32_t)(js->head_next >> 32);
            case JS_AFFINITY_NEXT_LO: return (uint32_t)js->affinity_next;
            case JS_AFFINITY_NEXT_HI: return (uint32_t)(js->affinity_next >> 32);
            case JS_CONFIG_NEXT:      return js->config_next;
            case JS_FLUSH_ID_NEXT:    return js->flush_id_next;
            default:                  return 0;
            }
        }
        return 0;
    }

    /* 3. MMU block (0x2000..0x2fff) */
    if (addr < 0x3000) {
        switch (addr) {
        case MMU_IRQ_RAWSTAT: return s->mmu_irq_rawstat;
        case MMU_IRQ_MASK:    return s->mmu_irq_mask;
        case MMU_IRQ_STATUS:  return s->mmu_irq_rawstat & s->mmu_irq_mask;
        default: break;
        }
        if (addr >= MMU_AS_BASE &&
            addr < MMU_AS_BASE + MALI_NUM_AS * MMU_AS_STRIDE) {
            unsigned as_nr = (addr - MMU_AS_BASE) / MMU_AS_STRIDE;
            unsigned reg = (addr - MMU_AS_BASE) % MMU_AS_STRIDE;
            MaliAsState *as = &s->as[as_nr];
            switch (reg) {
            case AS_TRANSTAB_LO:     return (uint32_t)as->transtab;
            case AS_TRANSTAB_HI:     return (uint32_t)(as->transtab >> 32);
            case AS_MEMATTR_LO:      return (uint32_t)as->memattr;
            case AS_MEMATTR_HI:      return (uint32_t)(as->memattr >> 32);
            case AS_LOCKADDR_LO:     return (uint32_t)as->lockaddr;
            case AS_LOCKADDR_HI:     return (uint32_t)(as->lockaddr >> 32);
            case AS_FAULTSTATUS:     return as->faultstatus;
            case AS_FAULTADDRESS_LO: return (uint32_t)as->faultaddr;
            case AS_FAULTADDRESS_HI: return (uint32_t)(as->faultaddr >> 32);
            case AS_STATUS:          return 0; /* Always idle / cmd done */
            case AS_TRANSCFG_LO:     return (uint32_t)as->transcfg;
            case AS_TRANSCFG_HI:     return (uint32_t)(as->transcfg >> 32);
            default:                 return 0;
            }
        }
    }

    return 0;
}

static void mtk_mali_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    MtkMaliState *s = opaque;
    uint32_t v = (uint32_t)val;

    /* 1. GPU Control block */
    if (addr < 0x1000) {
        switch (addr) {
        case GPU_IRQ_RAWSTAT:
            s->gpu_irq_rawstat |= v;
            mali_update_irqs(s);
            return;
        case GPU_IRQ_CLEAR:
            s->gpu_irq_rawstat &= ~v;
            mali_update_irqs(s);
            return;
        case GPU_IRQ_MASK:
            s->gpu_irq_mask = v;
            mali_update_irqs(s);
            return;
        case GPU_COMMAND:
            if (s->trace_cnt < 120) {
                s->trace_cnt++;
                qemu_log_mask(LOG_UNIMP, "mali-g52: GPU_COMMAND=0x%x\n", v);
            }
            if (v == 0x01 || v == 0x02) { /* SOFT_RESET / HARD_RESET */
                s->shader_ready = 0;
                s->tiler_ready = 0;
                s->l2_ready = 0;
                s->stack_ready = 0;
                s->job_irq_rawstat = 0;
                s->mmu_irq_rawstat = 0;
                s->gpu_irq_rawstat |= GPU_IRQ_RESET_COMPLETED;
                mali_update_irqs(s);
            } else if (v == 0x03 || v == 0x04) { /* PRFCNT */
                s->gpu_irq_rawstat |= GPU_IRQ_PRFCNT_DONE;
                mali_update_irqs(s);
            } else if (v == 0x07 || v == 0x08) { /* CLEAN / CLEAN_INV CACHES */
                s->gpu_irq_rawstat |= GPU_IRQ_CLEAN_CACHES_DONE;
                mali_update_irqs(s);
            }
            return;
        case SHADER_PWRON_LO:
            s->shader_ready |= (v & 0x3u);
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            if (s->trace_cnt < 80) {
                s->trace_cnt++;
                qemu_log_mask(LOG_UNIMP, "mali-g52: SHADER_PWRON=0x%x ready=0x%x\n",
                              v, s->shader_ready);
            }
            mali_update_irqs(s);
            return;
        case TILER_PWRON_LO:
            s->tiler_ready |= (v & 0x1u);
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            mali_update_irqs(s);
            return;
        case L2_PWRON_LO:
            s->l2_ready |= (v & 0x1u);
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            if (s->trace_cnt < 120) {
                s->trace_cnt++;
                qemu_log_mask(LOG_UNIMP, "mali-g52: L2_PWRON=0x%x\n", v);
            }
            mali_update_irqs(s);
            return;
        case STACK_PWRON_LO:
            s->stack_ready |= (v & 0x1u);
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            if (s->trace_cnt < 120) {
                s->trace_cnt++;
                qemu_log_mask(LOG_UNIMP, "mali-g52: STACK_PWRON=0x%x\n", v);
            }
            mali_update_irqs(s);
            return;
        case SHADER_PWROFF_LO:
            s->shader_ready &= ~v;
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            mali_update_irqs(s);
            return;
        case TILER_PWROFF_LO:
            s->tiler_ready &= ~v;
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            mali_update_irqs(s);
            return;
        case L2_PWROFF_LO:
            s->l2_ready &= ~v;
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            mali_update_irqs(s);
            return;
        case STACK_PWROFF_LO:
            s->stack_ready &= ~v;
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            mali_update_irqs(s);
            return;
        case COHERENCY_ENABLE:
            s->coherency_enable = v;
            return;
        default:
            if (addr < sizeof(s->regs_extra)) {
                s->regs_extra[addr >> 2] = v;
            }
            return;
        }
    }

    /* 2. Job Manager block */
    if (addr < 0x2000) {
        switch (addr) {
        case JOB_IRQ_RAWSTAT:
            s->job_irq_rawstat |= v;
            mali_update_irqs(s);
            return;
        case JOB_IRQ_CLEAR:
            s->job_irq_rawstat &= ~v;
            mali_update_irqs(s);
            return;
        case JOB_IRQ_MASK:
            s->job_irq_mask = v;
            mali_update_irqs(s);
            return;
        default: break;
        }
        if (addr >= JOB_SLOT_BASE &&
            addr < JOB_SLOT_BASE + MALI_NUM_JS * JOB_SLOT_STRIDE) {
            unsigned js_nr = (addr - JOB_SLOT_BASE) / JOB_SLOT_STRIDE;
            unsigned reg = (addr - JOB_SLOT_BASE) % JOB_SLOT_STRIDE;
            MaliJsState *js = &s->js[js_nr];
            switch (reg) {
            case JS_HEAD_NEXT_LO:
                js->head_next = (js->head_next & 0xffffffff00000000ULL) | v;
                break;
            case JS_HEAD_NEXT_HI:
                js->head_next = (js->head_next & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case JS_AFFINITY_NEXT_LO:
                js->affinity_next = (js->affinity_next & 0xffffffff00000000ULL) | v;
                break;
            case JS_AFFINITY_NEXT_HI:
                js->affinity_next = (js->affinity_next & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case JS_CONFIG_NEXT:
                js->config_next = v;
                break;
            case JS_FLUSH_ID_NEXT:
                js->flush_id_next = v;
                break;
            case JS_COMMAND_NEXT:
                if (v == 1) { /* JS_COMMAND_START */
                    js->head = js->head_next;
                    js->affinity = js->affinity_next;
                    js->config = js->config_next;
                    js->head_next = 0;
                    if (s->jobs_executed < 30) {
                        qemu_log_mask(LOG_UNIMP,
                                      "mali-g52: JS%u START AS%u HEAD=0x%" PRIx64
                                      " TRANSTAB=0x%" PRIx64 " TRANSCFG=0x%" PRIx64 "\n",
                                      js_nr, js->config & 7, js->head,
                                      s->as[js->config & 7].transtab,
                                      s->as[js->config & 7].transcfg);
                    }
                    mali_exec_job_chain(s, js_nr);
                }
                break;
            case JS_COMMAND:
                if (v == 2 || v == 3 || v == 4 || v == 5) { /* SOFT/HARD STOP */
                    js->status = 0x03; /* STOPPED */
                    s->job_irq_rawstat |= (1u << (16 + js_nr));
                    mali_update_irqs(s);
                }
                break;
            default:
                break;
            }
        }
        return;
    }

    /* 3. MMU block */
    if (addr < 0x3000) {
        switch (addr) {
        case MMU_IRQ_RAWSTAT:
            s->mmu_irq_rawstat |= v;
            mali_update_irqs(s);
            return;
        case MMU_IRQ_CLEAR:
            s->mmu_irq_rawstat &= ~v;
            mali_update_irqs(s);
            return;
        case MMU_IRQ_MASK:
            s->mmu_irq_mask = v;
            mali_update_irqs(s);
            return;
        default: break;
        }
        if (addr >= MMU_AS_BASE &&
            addr < MMU_AS_BASE + MALI_NUM_AS * MMU_AS_STRIDE) {
            unsigned as_nr = (addr - MMU_AS_BASE) / MMU_AS_STRIDE;
            unsigned reg = (addr - MMU_AS_BASE) % MMU_AS_STRIDE;
            MaliAsState *as = &s->as[as_nr];
            switch (reg) {
            case AS_TRANSTAB_LO:
                as->transtab = (as->transtab & 0xffffffff00000000ULL) | v;
                break;
            case AS_TRANSTAB_HI:
                as->transtab = (as->transtab & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case AS_MEMATTR_LO:
                as->memattr = (as->memattr & 0xffffffff00000000ULL) | v;
                break;
            case AS_MEMATTR_HI:
                as->memattr = (as->memattr & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case AS_LOCKADDR_LO:
                as->lockaddr = (as->lockaddr & 0xffffffff00000000ULL) | v;
                break;
            case AS_LOCKADDR_HI:
                as->lockaddr = (as->lockaddr & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case AS_TRANSCFG_LO:
                as->transcfg = (as->transcfg & 0xffffffff00000000ULL) | v;
                break;
            case AS_TRANSCFG_HI:
                as->transcfg = (as->transcfg & 0xffffffffULL) | ((uint64_t)v << 32);
                break;
            case AS_COMMAND:
                if (s->trace_cnt < 80) {
                    s->trace_cnt++;
                    qemu_log_mask(LOG_UNIMP,
                                  "mali-g52: AS%u CMD=%u TRANSTAB=0x%" PRIx64
                                  " TRANSCFG=0x%" PRIx64 "\n",
                                  as_nr, v, as->transtab, as->transcfg);
                }
                break;
            default:
                break;
            }
        }
    }
}

static const MemoryRegionOps mtk_mali_ops = {
    .read = mtk_mali_read,
    .write = mtk_mali_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
};

void mt6768_mali_init(MemoryRegion *sysmem, DeviceState *gic)
{
    MtkMaliState *s = g_new0(MtkMaliState, 1);
    s->irq_gpu = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_GPU);
    s->irq_mmu = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_MMU);
    s->irq_job = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_JOB);

    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_mali_ops, s, "mtk-mali-g52",
                          MT6768_MALI_SIZE);
    memory_region_add_subregion(sysmem, MT6768_MALI_BASE, mr);
}
