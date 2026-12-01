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
#include "qemu/rcu.h"
#include "qemu/main-loop.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "exec/address-spaces.h"
#include "mt6768_soc.h"
#include "mt6768_mali.h"
#include "mt6768_mali_gpu.h"
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

/* =========================================================================
 * Live GPU Backend Hot-Reload (/tmp/qemudroid_mali.path -> dlopen dylib)
 * ========================================================================= */
typedef void (*MaliExecTilerFn)(MtkMaliState *, unsigned, uint32_t, uint64_t);
typedef void (*MaliExecFragmentFn)(MtkMaliState *, unsigned, uint64_t);
typedef void (*MaliVoidFn)(void);
typedef void (*MaliSetOpsFn)(const MaliHostOps *);

static void *g_mali_dl_handle;
static MaliVoidFn g_mali_dl_shutdown;
static time_t g_mali_dl_mtime;
static MaliExecTilerFn    g_mali_exec_tiler    = mt6768_mali_exec_tiler;
static MaliExecFragmentFn g_mali_exec_fragment = mt6768_mali_exec_fragment;
static MaliVoidFn         g_mali_inval_caches  = mali_mem_invalidate_caches;
static MaliVoidFn         g_mali_inval_shaders = mali_bifrost_invalidate_shaders;

static void mali_host_log_msg(const char *msg)
{
    qemu_log_mask(LOG_UNIMP, "%s", msg);
}

static void mt6768_mali_maybe_reload(void)
{
    static int64_t last_check_ns;
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    if (now - last_check_ns < 250000000LL) {
        return;
    }
    last_check_ns = now;

    struct stat st;
    if (stat("/tmp/qemudroid_mali.path", &st) != 0 || st.st_mtime == g_mali_dl_mtime) {
        return;
    }
    FILE *fp = fopen("/tmp/qemudroid_mali.path", "r");
    if (!fp) {
        return;
    }
    char path[256] = { 0 };
    if (!fgets(path, sizeof(path), fp)) {
        fclose(fp);
        return;
    }
    fclose(fp);
    size_t n = strlen(path);
    while (n > 0 && (path[n - 1] == '\n' || path[n - 1] == '\r')) {
        path[--n] = '\0';
    }
    if (!n) {
        return;
    }

    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "mtk-mali: hot-reload dlopen(%s) failed: %s\n", path, dlerror());
        g_mali_dl_mtime = st.st_mtime;
        return;
    }
    MaliSetOpsFn set_ops = (MaliSetOpsFn)dlsym(h, "mali_emu_set_ops");
    MaliVoidFn fn_shutdown = (MaliVoidFn)dlsym(h, "mali_emu_shutdown");
    MaliExecTilerFn fn_tiler = (MaliExecTilerFn)dlsym(h, "mt6768_mali_exec_tiler");
    MaliExecFragmentFn fn_frag = (MaliExecFragmentFn)dlsym(h, "mt6768_mali_exec_fragment");
    MaliVoidFn fn_ic = (MaliVoidFn)dlsym(h, "mali_mem_invalidate_caches");
    MaliVoidFn fn_is = (MaliVoidFn)dlsym(h, "mali_bifrost_invalidate_shaders");
    if (!set_ops || !fn_tiler || !fn_frag || !fn_ic || !fn_is) {
        fprintf(stderr, "mtk-mali: hot-reload missing symbol in %s\n", path);
        dlclose(h);
        g_mali_dl_mtime = st.st_mtime;
        return;
    }
    MaliHostOps ops = {
        .va_read = mt6768_mali_va_read,
        .va_write = mt6768_mali_va_write,
        .log_msg = mali_host_log_msg,
        .rcu_reg = rcu_register_thread,
        .rcu_unreg = rcu_unregister_thread,
    };
    set_ops(&ops);

    void *old_h = g_mali_dl_handle;
    MaliVoidFn old_shutdown = g_mali_dl_shutdown;
    g_mali_dl_handle = h;
    g_mali_dl_shutdown = fn_shutdown;
    g_mali_exec_tiler = fn_tiler;
    g_mali_exec_fragment = fn_frag;
    g_mali_inval_caches = fn_ic;
    g_mali_inval_shaders = fn_is;
    g_mali_dl_mtime = st.st_mtime;
    if (old_shutdown) {
        old_shutdown();
    }
    if (old_h) {
        dlclose(old_h);
    }
    fprintf(stderr, "mtk-mali: HOT-RELOADED GPU backend -> %s\n", path);
    fflush(stderr);
}

#define MT6768_MALI_BASE        0x13040000
#define MT6768_MALI_SIZE        0x00004000

#define MT6768_IRQ_MALI_GPU     0x112
#define MT6768_IRQ_MALI_MMU     0x113
#define MT6768_IRQ_MALI_JOB     0x114

/* Real MT6768 Mali-G52 MC2 hardware identity (arch 7.4.0 r1p0 status 0) */
#define MALI_G52_GPU_ID         0x74021000u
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
#define MALI_JOB_IDVS           10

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

struct MtkMaliState {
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

    /* Serializes GPU job chains while running completely OFF QEMU BQL */
    pthread_mutex_t gpu_exec_lock;

    uint64_t jobs_executed;
    uint64_t frag_jobs;
    uint64_t tiler_jobs;
    uint32_t trace_cnt;
    uint32_t as_trace_cnt;
};

/* Lock-free per-thread 256-entry direct-mapped Mali MMU TLB */
#define MALI_TLB_SIZE 256u
typedef struct {
    uint64_t gen;
    uint64_t va_page;
    uint8_t *host_page;
    unsigned as_nr;
} MaliTlbEntry;

static uint64_t g_mali_tlb_gen = 1;
static _Thread_local MaliTlbEntry tls_mali_tlb[MALI_TLB_SIZE];

static inline void mali_tlb_invalidate(void)
{
    __atomic_add_fetch(&g_mali_tlb_gen, 1ULL, __ATOMIC_RELEASE);
}

static inline uint64_t mali_phys_ldq_le(hwaddr pa)
{
    uint8_t *p = mt6768_ram_direct_ptr(pa, 8);
    if (likely(p != NULL)) {
        uint64_t v;
        memcpy(&v, p, 8);
        return le64_to_cpu(v);
    }
    return address_space_ldq_le(&address_space_memory, pa,
                                MEMTXATTRS_UNSPECIFIED, NULL);
}

static void mali_update_irqs(MtkMaliState *s)
{
    qemu_set_irq(s->irq_gpu, (s->gpu_irq_rawstat & s->gpu_irq_mask) ? 1 : 0);
    qemu_set_irq(s->irq_mmu, (s->mmu_irq_rawstat & s->mmu_irq_mask) ? 1 : 0);
    qemu_set_irq(s->irq_job, (s->job_irq_rawstat & s->job_irq_mask) ? 1 : 0);
}

/* =========================================================================
 * Mali-G52 4-level AArch64 Stage-1 LPAE MMU page table walker + Direct TLB
 * ========================================================================= */
static bool mali_mmu_translate(MtkMaliState *s, unsigned as_nr, uint64_t va,
                               hwaddr *out_pa)
{
    if (as_nr >= MALI_NUM_AS) {
        return false;
    }
    MaliAsState *as = &s->as[as_nr];
    uint64_t transcfg = __atomic_load_n(&as->transcfg, __ATOMIC_ACQUIRE);
    uint64_t transtab = __atomic_load_n(&as->transtab, __ATOMIC_ACQUIRE);
    uint64_t mode = transcfg & 0xf;
    uint64_t pgd = transtab & 0x0000fffffffff000ULL;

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
        uint64_t pte = mali_phys_ldq_le(table + idx * 8);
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

static inline uint8_t *mali_tlb_lookup_page(MtkMaliState *s, unsigned as_nr,
                                            uint64_t va, hwaddr *fallback_pa)
{
    uint64_t va_page = va >> 12;
    uint64_t gen = __atomic_load_n(&g_mali_tlb_gen, __ATOMIC_ACQUIRE);
    unsigned slot = (unsigned)((va_page ^ ((uint64_t)as_nr * 53u)) & (MALI_TLB_SIZE - 1u));
    MaliTlbEntry *e = &tls_mali_tlb[slot];
    if (likely(e->gen == gen && e->va_page == va_page && e->as_nr == as_nr)) {
        return e->host_page;
    }

    hwaddr pa = 0;
    if (!mali_mmu_translate(s, as_nr, va & ~0xfffULL, &pa)) {
        *fallback_pa = UINT64_MAX;
        return NULL;
    }
    uint8_t *hp = mt6768_ram_direct_ptr(pa, 0x1000);
    if (likely(hp != NULL)) {
        e->gen = gen;
        e->va_page = va_page;
        e->as_nr = as_nr;
        e->host_page = hp;
        return hp;
    }
    *fallback_pa = pa | (va & 0xfffULL);
    return NULL;
}

bool mt6768_mali_va_read(MtkMaliState *s, unsigned as_nr, uint64_t va,
                         void *buf, size_t len)
{
    uint8_t *dst = buf;
    while (len > 0) {
        size_t off = (size_t)(va & 0xfffULL);
        size_t chunk = MIN(len, 0x1000u - off);
        hwaddr fallback_pa = 0;
        uint8_t *hp = mali_tlb_lookup_page(s, as_nr, va, &fallback_pa);
        if (likely(hp != NULL)) {
            memcpy(dst, hp + off, chunk);
        } else {
            if (fallback_pa == UINT64_MAX) {
                return false;
            }
            address_space_read(&address_space_memory, fallback_pa,
                               MEMTXATTRS_UNSPECIFIED, dst, chunk);
        }
        va += chunk;
        dst += chunk;
        len -= chunk;
    }
    return true;
}

bool mt6768_mali_va_write(MtkMaliState *s, unsigned as_nr, uint64_t va,
                          const void *buf, size_t len)
{
    const uint8_t *src = buf;
    while (len > 0) {
        size_t off = (size_t)(va & 0xfffULL);
        size_t chunk = MIN(len, 0x1000u - off);
        hwaddr fallback_pa = 0;
        uint8_t *hp = mali_tlb_lookup_page(s, as_nr, va, &fallback_pa);
        if (likely(hp != NULL)) {
            memcpy(hp + off, src, chunk);
        } else {
            if (fallback_pa == UINT64_MAX) {
                return false;
            }
            address_space_write(&address_space_memory, fallback_pa,
                                MEMTXATTRS_UNSPECIFIED, src, chunk);
        }
        va += chunk;
        src += chunk;
        len -= chunk;
    }
    return true;
}

/* =========================================================================
 * BQL-Free Bifrost Job Chain Executor (Deterministic, Zero Global BQL Hold!)
 * ========================================================================= */
static uint64_t mali_run_job_chain_unlocked(MtkMaliState *s, unsigned js_nr,
                                            unsigned as_nr, uint64_t jc)
{
    int count = 0;

    while (jc && count++ < 1024) {
        uint32_t hdr[16] = { 0 };
        if (!mt6768_mali_va_read(s, as_nr, jc, hdr, sizeof(hdr))) {
            qemu_log_mask(LOG_UNIMP, "mali-g52: JS%u AS%u fault reading JC 0x%"
                          PRIx64 "\n", js_nr, as_nr, jc);
            break;
        }

        uint32_t flags = hdr[4];
        bool is_64 = (flags & 1) != 0;
        uint32_t job_type = (flags >> 1) & 0x7f;
        uint64_t next_jc = is_64
            ? ((uint64_t)hdr[6] | ((uint64_t)hdr[7] << 32))
            : (uint64_t)hdr[5];

        __atomic_add_fetch(&s->jobs_executed, 1ULL, __ATOMIC_RELAXED);

        switch (job_type) {
        case MALI_JOB_NULL:
            break;
        case MALI_JOB_CACHE_FLUSH:
            mali_tlb_invalidate();
            g_mali_inval_caches();
            g_mali_inval_shaders();
            break;

        case MALI_JOB_WRITE_VALUE: {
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
                mt6768_mali_va_write(s, as_nr, dst_va, &val, sizeof(val));
            }
            break;
        }

        case MALI_JOB_FRAGMENT:
            __atomic_add_fetch(&s->frag_jobs, 1ULL, __ATOMIC_RELAXED);
            g_mali_exec_fragment(s, as_nr, jc);
            mt6768_mali_maybe_reload();
            break;

        case MALI_JOB_TILER:
        case MALI_JOB_VERTEX:
        case MALI_JOB_COMPUTE:
        case MALI_JOB_IDVS:
            __atomic_add_fetch(&s->tiler_jobs, 1ULL, __ATOMIC_RELAXED);
            g_mali_exec_tiler(s, as_nr, job_type, jc);
            break;

        default:
            qemu_log_mask(LOG_UNIMP,
                          "mali-g52: JS%u AS%u unknown job_type=%u JC=0x%" PRIx64 "\n",
                          js_nr, as_nr, job_type, jc);
            break;
        }

        /* Mark descriptor done (exception_status = 0x01) */
        uint32_t done = 0x01;
        mt6768_mali_va_write(s, as_nr, jc, &done, sizeof(done));

        if (next_jc == jc) {
            break;
        }
        jc = next_jc;
    }

    return jc;
}

static void mali_exec_job_chain(MtkMaliState *s, unsigned js_nr)
{
    MaliJsState *js = &s->js[js_nr];
    unsigned as_nr = js->config & 0x7u;
    uint64_t jc = js->head;

    /* Release global QEMU BQL during heavy Mali rendering so all other 7 vCPUs,
     * Cocoa display, VSYNC, USB-Net, and eMMC run concurrently at full speed,
     * while preserving 100% deterministic Mali job/MMU ordering! */
    bool had_bql = bql_locked();
    if (had_bql) {
        bql_unlock();
    }
    pthread_mutex_lock(&s->gpu_exec_lock);
    uint64_t tail_jc = mali_run_job_chain_unlocked(s, js_nr, as_nr, jc);
    pthread_mutex_unlock(&s->gpu_exec_lock);
    if (had_bql) {
        bql_lock();
    }

    js->tail = tail_jc;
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
        case L2_FEATURES:        return 0x07120206u; /* 128-bit bus, 256KiB, 4-way, 64B line */
        case CORE_FEATURES:      return 0x00000002u; /* Mali-G52 r1p0: 8-wide warps */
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
        case THREAD_FEATURES:      return 0x0c044000u; /* 16384 regs, 4 taskq, split=12 */
        case TEXTURE_FEATURES_0:   return 0x00fe001eu;
        case TEXTURE_FEATURES_1:   return 0x0000ffffu;
        case TEXTURE_FEATURES_2:   return 0x00009f81u;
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
        case THREAD_TLS_ALLOC:     return 0x00000300u;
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
                mali_tlb_invalidate();
                g_mali_inval_caches();
                g_mali_inval_shaders();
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
                mali_tlb_invalidate();
                g_mali_inval_caches();
                s->gpu_irq_rawstat |= GPU_IRQ_CLEAN_CACHES_DONE;
                mali_update_irqs(s);
            }
            return;
        case SHADER_PWRON_LO:
            s->shader_ready |= (v & 0x3u);
            if (v & 0x3u) {
                /* Bifrost HW dependency: shader cores implicitly power on L2 & core stack */
                s->l2_ready |= 0x1u;
                s->stack_ready |= 0x1u;
            }
            s->gpu_irq_rawstat |= GPU_IRQ_POWER_CHANGED | GPU_IRQ_POWER_CHANGED_ALL;
            if (s->trace_cnt < 120) {
                s->trace_cnt++;
                qemu_log_mask(LOG_UNIMP, "mali-g52: SHADER_PWRON=0x%x ready=0x%x\n",
                              v, s->shader_ready);
            }
            mali_update_irqs(s);
            return;
        case TILER_PWRON_LO:
            s->tiler_ready |= (v & 0x1u);
            if (v & 0x1u) {
                /* Bifrost HW dependency: tiler implicitly powers on L2 cache */
                s->l2_ready |= 0x1u;
            }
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
            case AS_TRANSTAB_LO: {
                uint64_t nv = (as->transtab & 0xffffffff00000000ULL) | v;
                __atomic_store_n(&as->transtab, nv, __ATOMIC_RELEASE);
                break;
            }
            case AS_TRANSTAB_HI: {
                uint64_t nv = (as->transtab & 0xffffffffULL) | ((uint64_t)v << 32);
                __atomic_store_n(&as->transtab, nv, __ATOMIC_RELEASE);
                break;
            }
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
            case AS_TRANSCFG_LO: {
                uint64_t nv = (as->transcfg & 0xffffffff00000000ULL) | v;
                __atomic_store_n(&as->transcfg, nv, __ATOMIC_RELEASE);
                break;
            }
            case AS_TRANSCFG_HI: {
                uint64_t nv = (as->transcfg & 0xffffffffULL) | ((uint64_t)v << 32);
                __atomic_store_n(&as->transcfg, nv, __ATOMIC_RELEASE);
                break;
            }
            case AS_COMMAND:
                mali_tlb_invalidate();
                g_mali_inval_caches();
                g_mali_inval_shaders();
                if (s->as_trace_cnt < 12 && as->transtab != 0) {
                    s->as_trace_cnt++;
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

static const VMStateDescription vmstate_mali_as = {
    .name = "mtk-mali-as",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT64(transtab, MaliAsState),
        VMSTATE_UINT64(memattr, MaliAsState),
        VMSTATE_UINT64(lockaddr, MaliAsState),
        VMSTATE_UINT64(transcfg, MaliAsState),
        VMSTATE_UINT32(faultstatus, MaliAsState),
        VMSTATE_UINT64(faultaddr, MaliAsState),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mali_js = {
    .name = "mtk-mali-js",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT64(head, MaliJsState),
        VMSTATE_UINT64(tail, MaliJsState),
        VMSTATE_UINT64(affinity, MaliJsState),
        VMSTATE_UINT32(config, MaliJsState),
        VMSTATE_UINT32(status, MaliJsState),
        VMSTATE_UINT64(head_next, MaliJsState),
        VMSTATE_UINT64(affinity_next, MaliJsState),
        VMSTATE_UINT32(config_next, MaliJsState),
        VMSTATE_UINT32(flush_id_next, MaliJsState),
        VMSTATE_END_OF_LIST()
    }
};

static int mtk_mali_post_load(void *opaque, int version_id)
{
    MtkMaliState *s = opaque;
    mali_mem_invalidate_caches();
    mali_bifrost_invalidate_shaders();
    mali_update_irqs(s);
    return 0;
}

static const VMStateDescription vmstate_mtk_mali = {
    .name = "mtk-mali-g52",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = mtk_mali_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(gpu_irq_rawstat, MtkMaliState),
        VMSTATE_UINT32(gpu_irq_mask, MtkMaliState),
        VMSTATE_UINT32(job_irq_rawstat, MtkMaliState),
        VMSTATE_UINT32(job_irq_mask, MtkMaliState),
        VMSTATE_UINT32(mmu_irq_rawstat, MtkMaliState),
        VMSTATE_UINT32(mmu_irq_mask, MtkMaliState),
        VMSTATE_UINT32(shader_ready, MtkMaliState),
        VMSTATE_UINT32(tiler_ready, MtkMaliState),
        VMSTATE_UINT32(l2_ready, MtkMaliState),
        VMSTATE_UINT32(stack_ready, MtkMaliState),
        VMSTATE_UINT32(coherency_enable, MtkMaliState),
        VMSTATE_UINT32_ARRAY(regs_extra, MtkMaliState, 0x400),
        VMSTATE_STRUCT_ARRAY(as, MtkMaliState, MALI_NUM_AS, 1,
                             vmstate_mali_as, MaliAsState),
        VMSTATE_STRUCT_ARRAY(js, MtkMaliState, MALI_NUM_JS, 1,
                             vmstate_mali_js, MaliJsState),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_mali_init(MemoryRegion *sysmem, DeviceState *gic)
{
    MtkMaliState *s = g_new0(MtkMaliState, 1);
    s->irq_gpu = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_GPU);
    s->irq_mmu = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_MMU);
    s->irq_job = qdev_get_gpio_in(gic, MT6768_IRQ_MALI_JOB);

    pthread_mutex_init(&s->gpu_exec_lock, NULL);

    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_mali_ops, s, "mtk-mali-g52",
                          MT6768_MALI_SIZE);
    memory_region_add_subregion(sysmem, MT6768_MALI_BASE, mr);
    vmstate_register_any(NULL, &vmstate_mtk_mali, s);
}
