/*
 * MediaTek MT6768 Hybrid HVF <-> TCG-TEE Sidecar SMC Bridge.
 */

#include "qemu/osdep.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#ifdef __APPLE__
#include <libkern/OSCacheControl.h>
#endif

#include "qemu/error-report.h"
#include "qemu/log.h"
#include "qemu/main-loop.h"
#include "system/reset.h"
#include "hw/core/cpu.h"
#include "exec/address-spaces.h"
#include "hw/intc/arm_gicv3_common.h"
#include "target/arm/cpu.h"
#include "system/hvf.h"
#include "mt6768_tee.h"
#include "mt6768_tee_bridge.h"
#include "mt6768_audio_hal64.h"
#include "mt6768_zygote32_stub64.h"
#include "mt6768_media_hal64.h"

#define MT6768_GICD_BASE        0x0c000000ULL
#define GICD_ISPENDR_OFF        0x0200ULL
#define GICD_ICPENDR_OFF        0x0280ULL

#define PSCI_0_2_FN_BASE        0x84000000u
#define PSCI_0_2_FN64_BASE      0xC4000000u
#define PSCI_0_2_FN_CPU_ON      0x84000003u
#define PSCI_0_2_FN64_CPU_ON    0xC4000003u
#define SMCCC_ARCH_BASE         0x80000000u

typedef struct TeeSmcReq {
    uint32_t cpu_id;
    uint32_t flags;
    uint64_t x[8];
} TeeSmcReq;

typedef struct TeeSmcRep {
    uint32_t num_spis;
    uint32_t reserved;
    uint64_t x[8];
    uint32_t spis[MT6768_TEE_MAX_SPIS];
} TeeSmcRep;

static bool read_full(int fd, void *buf, size_t len)
{
    uint8_t *p = buf;
    while (len > 0) {
        ssize_t n = read(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

static bool write_full(int fd, const void *buf, size_t len)
{
    const uint8_t *p = buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

/* =========================================================================
 * Sidecar (TCG EL3/S-EL1) Server Implementation
 * ========================================================================= */

typedef struct TeeCpuSlot {
    pthread_mutex_t lock;
    pthread_cond_t  cond_req;
    pthread_cond_t  cond_done;
    bool            has_req;
    bool            has_done;
    bool            online;
    uint64_t        x[8];
    uint32_t        num_spis;
    uint32_t        spis[MT6768_TEE_MAX_SPIS];
} TeeCpuSlot;

typedef struct TeeBridgeServer {
    MemoryRegion iomem;
    DeviceState *gic;
    char *sock_path;
    int listen_fd;
    bool started;
    pthread_mutex_t start_lock;
    TeeCpuSlot slots[MT6768_TEE_MAX_CPUS];
} TeeBridgeServer;

typedef struct TeeConnArg {
    TeeBridgeServer *srv;
    int fd;
} TeeConnArg;

static void *tee_conn_thread(void *opaque)
{
    TeeConnArg *arg = opaque;
    TeeBridgeServer *srv = arg->srv;
    int fd = arg->fd;
    g_free(arg);

    TeeSmcReq req;
    TeeSmcRep rep;

    while (read_full(fd, &req, sizeof(req))) {
        uint32_t cpu_id = req.cpu_id;
        if (cpu_id >= MT6768_TEE_MAX_CPUS) {
            cpu_id = 0;
        }
        TeeCpuSlot *slot = &srv->slots[cpu_id];

        /*
         * Wait briefly if this secondary sidecar CPU is still coming out of
         * ATF warm-boot after PSCI_CPU_ON; fall back to CPU0 only if needed.
         */
        pthread_mutex_lock(&slot->lock);
        while (slot->has_req) {
            pthread_cond_wait(&slot->cond_done, &slot->lock);
        }
        memcpy(slot->x, req.x, sizeof(slot->x));
        slot->has_done = false;
        slot->has_req = true;
        CPUState *cs = qemu_get_cpu(cpu_id);
        if (cs && slot->online) {
            qatomic_set(&cs->halted, 0);
            qemu_cpu_kick(cs);
        }

        while (!slot->has_done) {
            pthread_cond_wait(&slot->cond_done, &slot->lock);
        }
        memset(&rep, 0, sizeof(rep));
        memcpy(rep.x, slot->x, sizeof(rep.x));
        rep.num_spis = slot->num_spis;
        if (rep.num_spis > MT6768_TEE_MAX_SPIS) {
            rep.num_spis = MT6768_TEE_MAX_SPIS;
        }
        memcpy(rep.spis, slot->spis, rep.num_spis * sizeof(uint32_t));
        slot->has_req = false;
        slot->has_done = false;
        pthread_cond_broadcast(&slot->cond_done);
        pthread_mutex_unlock(&slot->lock);

        if (!write_full(fd, &rep, sizeof(rep))) {
            break;
        }
    }

    close(fd);
    return NULL;
}

static void *tee_accept_thread(void *opaque)
{
    TeeBridgeServer *srv = opaque;

    for (;;) {
        int cfd = accept(srv->listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        TeeConnArg *arg = g_new0(TeeConnArg, 1);
        arg->srv = srv;
        arg->fd = cfd;
        pthread_t tid;
        if (pthread_create(&tid, NULL, tee_conn_thread, arg) == 0) {
            pthread_detach(tid);
        } else {
            close(cfd);
            g_free(arg);
        }
    }
    return NULL;
}

static void tee_server_start_listening(TeeBridgeServer *srv)
{
    pthread_mutex_lock(&srv->start_lock);
    if (srv->started) {
        pthread_mutex_unlock(&srv->start_lock);
        return;
    }

    unlink(srv->sock_path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        error_report("mt6768-tee-sidecar: socket() failed: %s", strerror(errno));
        exit(1);
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    g_strlcpy(addr.sun_path, srv->sock_path, sizeof(addr.sun_path));

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        error_report("mt6768-tee-sidecar: bind('%s') failed: %s",
                     srv->sock_path, strerror(errno));
        exit(1);
    }
    if (listen(fd, 16) < 0) {
        error_report("mt6768-tee-sidecar: listen() failed: %s", strerror(errno));
        exit(1);
    }

    srv->listen_fd = fd;
    srv->started = true;
    pthread_mutex_unlock(&srv->start_lock);

    pthread_t tid;
    if (pthread_create(&tid, NULL, tee_accept_thread, srv) != 0) {
        error_report("mt6768-tee-sidecar: accept thread failed");
        exit(1);
    }
    pthread_detach(tid);

    fprintf(stderr, "mt6768-tee-sidecar: READY listening on %s\n", srv->sock_path);
    fflush(stderr);
}

static uint32_t tee_harvest_pending_spis(TeeBridgeServer *srv, uint32_t *out,
                                         uint32_t max_out)
{
    if (!srv->gic) {
        return 0;
    }
    GICv3State *g = ARM_GICV3_COMMON(srv->gic);
    uint32_t count = 0;

    for (uint32_t intid = GIC_INTERNAL; intid < g->num_irq && count < max_out; intid++) {
        if ((g->pending[intid >> 5] >> (intid & 31u)) & 1u) {
            /* Harvest Group-1 NS SPIs (such as TEEGRIS 0x106=INTID 294, 0x107=INTID 295) */
            if ((g->group[intid >> 5] >> (intid & 31u)) & 1u) {
                out[count++] = intid;
                uint32_t bit = cpu_to_le32(1u << (intid & 31u));
                hwaddr icpendr = MT6768_GICD_BASE + GICD_ICPENDR_OFF +
                                 (hwaddr)(intid / 32u) * 4u;
                address_space_write(&address_space_memory, icpendr,
                                    MEMTXATTRS_UNSPECIFIED, &bit, sizeof(bit));
            }
        }
    }
    return count;
}

static uint64_t tee_proxy_mmio_read(void *opaque, hwaddr offset, unsigned size)
{
    TeeBridgeServer *srv = opaque;
    uint32_t cpu_id = (uint32_t)(offset >> 8);
    uint32_t reg = (uint32_t)(offset & 0xffu);

    if (cpu_id >= MT6768_TEE_MAX_CPUS) {
        return 0;
    }
    TeeCpuSlot *slot = &srv->slots[cpu_id];

    if (reg == 0x40) {
        /* CPU0 reaching WAIT_CMD means ATF + TEEGRIS + TZAR boot is complete! */
        if (cpu_id == 0 && !srv->started) {
            tee_server_start_listening(srv);
        }

        /*
         * Non-blocking MTTCG-safe park: if no SMC request is queued for this
         * CPU, mark cs->halted = 1 and exit cpu_exec() so QEMU's MTTCG
         * start_exclusive() (TLBI/IC/QMP) never stalls on idle sidecar CPUs!
         */
        pthread_mutex_lock(&slot->lock);
        if (!slot->online) {
            slot->online = true;
            fprintf(stderr, "mt6768-tee-sidecar: CPU%u ONLINE in proxy loop\n", cpu_id);
            fflush(stderr);
        }
        if (slot->has_req && !slot->has_done) {
            static uint32_t srv_log_cnt;
            if (srv_log_cnt < 30) {
                srv_log_cnt++;
                fprintf(stderr, "mt6768-tee-sidecar: CPU%u EXEC smc x0=0x%" PRIx64 " x1=0x%" PRIx64 " x2=0x%" PRIx64 "\n",
                        cpu_id, slot->x[0], slot->x[1], slot->x[2]);
                fflush(stderr);
            }
            pthread_mutex_unlock(&slot->lock);
            return 1;
        }
        CPUState *cs = qemu_get_cpu(cpu_id);
        if (cs) {
            qatomic_set(&cs->halted, 1);
            cpu_exit(cs);
        }
        pthread_mutex_unlock(&slot->lock);
        return 0;
    }

    if (reg < 0x40 && (reg & 7u) == 0) {
        return slot->x[reg >> 3];
    }
    return 0;
}

static void tee_proxy_mmio_write(void *opaque, hwaddr offset, uint64_t val,
                                 unsigned size)
{
    TeeBridgeServer *srv = opaque;
    uint32_t cpu_id = (uint32_t)(offset >> 8);
    uint32_t reg = (uint32_t)(offset & 0xffu);

    if (cpu_id >= MT6768_TEE_MAX_CPUS) {
        return;
    }
    TeeCpuSlot *slot = &srv->slots[cpu_id];

    if (reg < 0x40 && (reg & 7u) == 0) {
        slot->x[reg >> 3] = val;
        return;
    }

    if (reg == 0x48) {
        /* Harvest any NS SPIs raised by TEEGRIS during this SMC (BQL is held) */
        uint32_t spis[MT6768_TEE_MAX_SPIS];
        uint32_t nspis = tee_harvest_pending_spis(srv, spis, MT6768_TEE_MAX_SPIS);

        pthread_mutex_lock(&slot->lock);
        slot->num_spis = nspis;
        if (nspis) {
            memcpy(slot->spis, spis, nspis * sizeof(uint32_t));
        }
        static uint32_t done_log_cnt;
        if (done_log_cnt < 30) {
            done_log_cnt++;
            fprintf(stderr, "mt6768-tee-sidecar: CPU%u DONE ret x0=0x%" PRIx64 " spis=%u\n",
                    cpu_id, slot->x[0], nspis);
            fflush(stderr);
        }
        slot->has_done = true;
        pthread_cond_broadcast(&slot->cond_done);
        pthread_mutex_unlock(&slot->lock);
    }
}

static const MemoryRegionOps tee_proxy_mmio_ops = {
    .read = tee_proxy_mmio_read,
    .write = tee_proxy_mmio_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .impl = { .min_access_size = 4, .max_access_size = 8 },
};

void mt6768_tee_bridge_server_init(MemoryRegion *sysmem, DeviceState *gic,
                                   const char *sock_path)
{
    TeeBridgeServer *srv = g_new0(TeeBridgeServer, 1);
    srv->gic = gic;
    srv->sock_path = g_strdup(sock_path);
    srv->listen_fd = -1;
    pthread_mutex_init(&srv->start_lock, NULL);

    for (int i = 0; i < MT6768_TEE_MAX_CPUS; i++) {
        pthread_mutex_init(&srv->slots[i].lock, NULL);
        pthread_cond_init(&srv->slots[i].cond_req, NULL);
        pthread_cond_init(&srv->slots[i].cond_done, NULL);
    }

    memory_region_init_io(&srv->iomem, NULL, &tee_proxy_mmio_ops, srv,
                          "mt6768.tee_proxy", MT6768_TEE_PROXY_SIZE);
    memory_region_add_subregion(sysmem, MT6768_TEE_PROXY_MMIO, &srv->iomem);
}

/* =========================================================================
 * Client (HVF EL1/EL0) Implementation
 * ========================================================================= */

typedef struct TeeBridgeClient {
    char *sock_path;
    int fds[MT6768_TEE_MAX_CPUS];
    pthread_mutex_t locks[MT6768_TEE_MAX_CPUS];
    uint32_t smc_count;
    uint32_t spi_count;
    bool compat32_armed;
} TeeBridgeClient;

static TeeBridgeClient *g_tee_client;

static int tee_client_connect_cpu(TeeBridgeClient *cli, uint32_t cpu_id)
{
    if (cli->fds[cpu_id] >= 0) {
        return cli->fds[cpu_id];
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    g_strlcpy(addr.sun_path, cli->sock_path, sizeof(addr.sun_path));

    /* Retry briefly in case sidecar is still finishing the 0.3s ATF boot */
    for (int attempt = 0; attempt < 50; attempt++) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            cli->fds[cpu_id] = fd;
            return fd;
        }
        usleep(100000); /* 100ms */
    }

    error_report("mt6768-tee-client: failed to connect to '%s' for CPU%u: %s",
                 cli->sock_path, cpu_id, strerror(errno));
    close(fd);
    return -1;
}

static bool tee_client_rpc(TeeBridgeClient *cli, uint32_t cpu_id,
                           const uint64_t in_x[8], uint64_t out_x[8],
                           uint32_t *out_spis, uint32_t *out_nspis)
{
    if (cpu_id >= MT6768_TEE_MAX_CPUS) {
        cpu_id = 0;
    }
    TeeSmcReq req;
    TeeSmcRep rep;
    memset(&req, 0, sizeof(req));
    req.cpu_id = cpu_id;
    memcpy(req.x, in_x, sizeof(req.x));

    /* Release BQL during blocking Unix socket round-trip */
    bql_unlock();
    pthread_mutex_lock(&cli->locks[cpu_id]);

    int fd = tee_client_connect_cpu(cli, cpu_id);
    bool ok = false;
    if (fd >= 0 &&
        write_full(fd, &req, sizeof(req)) &&
        read_full(fd, &rep, sizeof(rep))) {
        ok = true;
    }

    pthread_mutex_unlock(&cli->locks[cpu_id]);
    bql_lock();

    if (!ok) {
        return false;
    }

    memcpy(out_x, rep.x, sizeof(rep.x));
    *out_nspis = MIN(rep.num_spis, (uint32_t)MT6768_TEE_MAX_SPIS);
    if (*out_nspis) {
        memcpy(out_spis, rep.spis, (*out_nspis) * sizeof(uint32_t));
    }
    return true;
}

static void tee_client_inject_spis(const uint32_t *spis, uint32_t nspis)
{
    for (uint32_t i = 0; i < nspis; i++) {
        uint32_t intid = spis[i];
        if (intid < GIC_INTERNAL || intid >= 512) {
            continue;
        }
        uint32_t bit = cpu_to_le32(1u << (intid & 31u));
        hwaddr ispendr = MT6768_GICD_BASE + GICD_ISPENDR_OFF +
                         (hwaddr)(intid / 32u) * 4u;
        address_space_write(&address_space_memory, ispendr,
                            MEMTXATTRS_UNSPECIFIED, &bit, sizeof(bit));
        if (g_tee_client->spi_count < 16) {
            g_tee_client->spi_count++;
            qemu_log_mask(LOG_UNIMP, "mt6768-tee-client: injected SPI intid=%u (SPI 0x%x)\n",
                          intid, intid - GIC_INTERNAL);
        }
    }
}

#define MT6768_COMPAT_ELF_PA    (0x40080000ULL + 0x2712a8ULL)
#define MT6768_COMPAT_ELF_ORIG  0xd10403ffu
#define MT6768_COMPAT_ELF_HVC   0xd4000643u /* smc #0x32 */
#define MT6768_LOAD_ELF64_VA    0xffffff80082ee7a0ULL
#define MT6768_DO_GROUP_EXIT_VA 0xffffff80080bbb18ULL
#define MT6768_SYS_PAUSE_VA     0xffffff80080d0970ULL

static void mt6768_hvf_compat32_arm(TeeBridgeClient *cli)
{
    if (cli->compat32_armed) {
        return;
    }
    cli->compat32_armed = true;

    uint32_t orig = 0;
    address_space_read(&address_space_memory, MT6768_COMPAT_ELF_PA,
                       MEMTXATTRS_UNSPECIFIED, &orig, sizeof(orig));
    if (le32_to_cpu(orig) == MT6768_COMPAT_ELF_ORIG) {
        uint32_t hvc = cpu_to_le32(MT6768_COMPAT_ELF_HVC);
        hwaddr len = sizeof(hvc);
        void *ptr = address_space_map(&address_space_memory,
                                      MT6768_COMPAT_ELF_PA, &len, true,
                                      MEMTXATTRS_UNSPECIFIED);
        if (ptr && len == sizeof(hvc)) {
            memcpy(ptr, &hvc, sizeof(hvc));
#ifdef __APPLE__
            sys_icache_invalidate(ptr, sizeof(hvc));
#endif
            address_space_unmap(&address_space_memory, ptr, len, true, len);
            qemu_log_mask(LOG_UNIMP,
                          "hvf-compat32: armed HVC #0x32 at PA 0x%" PRIx64 " (orig=0x%08x)\n",
                          MT6768_COMPAT_ELF_PA, le32_to_cpu(orig));
        }
    } else {
        qemu_log_mask(LOG_UNIMP,
                      "hvf-compat32: unexpected word 0x%08x at PA 0x%" PRIx64 "\n",
                      le32_to_cpu(orig), MT6768_COMPAT_ELF_PA);
    }
}

static bool mt6768_hvf_smc_handler(CPUState *cpu)
{
    TeeBridgeClient *cli = g_tee_client;
    if (!cli) {
        return false;
    }
    mt6768_hvf_compat32_arm(cli);

    ARMCPU *arm_cpu = ARM_CPU(cpu);
    CPUARMState *env = &arm_cpu->env;
    uint32_t fn = (uint32_t)env->xregs[0];

    /*
     * PSCI_CPU_ON: boot the corresponding secondary CPU in the TEE sidecar
     * first (at MT6768_TEE_PROXY_BASE so ATF + TEEGRIS initialize its per-CPU
     * context), then return false so HVF boots the real Linux secondary CPU!
     */
    if (fn == PSCI_0_2_FN_CPU_ON || fn == PSCI_0_2_FN64_CPU_ON) {
        uint64_t in_x[8] = {
            PSCI_0_2_FN64_CPU_ON,
            env->xregs[1],           /* target MPIDR */
            MT6768_TEE_PROXY_BASE,   /* sidecar NS-EL1 proxy loop */
            0, 0, 0, 0, 0,
        };
        uint64_t out_x[8] = { 0 };
        uint32_t spis[MT6768_TEE_MAX_SPIS];
        uint32_t nspis = 0;

        tee_client_rpc(cli, (uint32_t)cpu->cpu_index, in_x, out_x, spis, &nspis);
        tee_client_inject_spis(spis, nspis);
        /* Fall through to QEMU HVF's native hvf_handle_psci_call() */
        return false;
    }

    /* Let QEMU HVF handle standard PSCI and SMCCC Arch calls locally */
    if ((fn & 0xFFFF0000u) == PSCI_0_2_FN_BASE ||
        (fn & 0xFFFF0000u) == PSCI_0_2_FN64_BASE ||
        (fn & 0xFFFF0000u) == SMCCC_ARCH_BASE) {
        return false;
    }

    /* Forward all vendor/TEE/SiP SMCs (TEEGRIS 0xB200xxxx/0x3200xxxx, MTK 0x8200xxxx/0xC200xxxx) */
    uint64_t in_x[8];
    uint64_t out_x[8] = { 0 };
    uint32_t spis[MT6768_TEE_MAX_SPIS];
    uint32_t nspis = 0;

    for (int i = 0; i < 8; i++) {
        in_x[i] = env->xregs[i];
    }

    if (cli->smc_count < 24) {
        cli->smc_count++;
        qemu_log_mask(LOG_UNIMP,
                      "mt6768-tee-client: CPU%d SMC fn=0x%08x x1=0x%" PRIx64 " x2=0x%" PRIx64 "\n",
                      cpu->cpu_index, fn, in_x[1], in_x[2]);
    }

    if (!tee_client_rpc(cli, (uint32_t)cpu->cpu_index, in_x, out_x, spis, &nspis)) {
        env->xregs[0] = (uint64_t)-1;
        return true;
    }

    for (int i = 0; i < 8; i++) {
        env->xregs[i] = out_x[i];
    }
    tee_client_inject_spis(spis, nspis);
    return true;
}

extern void hvf_arm_register_smc_handler(bool (*fn)(CPUState *cpu));
extern void hvf_arm_register_hvc_handler(bool (*fn)(CPUState *cpu));

/*
 * Apple Silicon HVF lacks AArch32 EL0. Stock SM-A055M Android 13 runs 32-bit
 * boringssl_self_test32* with `reboot_on_failure` during init even though all
 * core graphics/TEE/One UI services are 64-bit. Intercept compat_binfmt_elf's
 * load_elf_binary via a 1-instruction in-RAM HVC #0x32 (zero ROM files modified)
 * so boringssl_self_test32* exits 0 while real boringssl_self_test64* runs!
 */
static bool mt6768_hvf_promote_elf64(CPUState *cpu, uint64_t bprm,
                                     const uint8_t head32[32],
                                     const uint8_t tail32[32],
                                     const uint8_t elf64[4096],
                                     const char *label)
{
    hwaddr ram_len = 0x100000000ULL;
    uint8_t *ram = address_space_map(&address_space_memory, 0x40000000ULL,
                                     &ram_len, true, MEMTXATTRS_UNSPECIFIED);
    int patched = 0;
    if (ram && ram_len >= 0x40000000ULL) {
        uint64_t magic64;
        memcpy(&magic64, head32, sizeof(magic64));
        for (hwaddr off = 0; off + 4096 <= ram_len; off += 4096) {
            uint8_t *pg = ram + off;
            uint64_t w0;
            memcpy(&w0, pg, sizeof(w0));
            if (w0 == magic64 &&
                memcmp(pg, head32, 32) == 0 &&
                memcmp(pg + 4064, tail32, 32) == 0) {
                memcpy(pg, elf64, 4096);
#ifdef __APPLE__
                sys_icache_invalidate(pg, 4096);
#endif
                patched++;
            }
        }
        address_space_unmap(&address_space_memory, ram, ram_len, true, ram_len);
    }
    if (patched > 0) {
        uint8_t hdr128[128];
        memcpy(hdr128, elf64, sizeof(hdr128));
        cpu_memory_rw_debug(cpu, bprm, hdr128, sizeof(hdr128), true);
        qemu_log_mask(LOG_UNIMP,
                      "hvf-compat32: promoted %s to 64-bit PIE (%d page(s) swapped)\n",
                      label, patched);
        return true;
    }
    return false;
}

/*
 * Build a minimal 1-page (4096B) static ARM64 PIE ELF64 containing a tiny
 * EL0 syscall loop:
 *   - exit_only=true:  exit_group(0) immediately (for one-shot 32-bit tests)
 *   - exit_only=false: ppoll(NULL, 0, NULL, NULL) forever (for parked 32-bit
 *     daemons — crucially lets execve() finish and unlock cred_guard_mutex so
 *     vold/lmkd mm_access() on /proc/<pid> NEVER deadlocks!).
 */
static void mt6768_hvf_build_stub_elf64(uint8_t out[4096], int exit_code)
{
    memset(out, 0, 4096);
    /* ELF64 header (ET_DYN=3, EM_AARCH64=183, e_entry=0x100, e_phoff=64, e_phnum=2) */
    static const uint8_t ehdr[64] = {
        0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        3, 0, 183, 0, 1, 0, 0, 0,
        0x00, 0x01, 0, 0, 0, 0, 0, 0, /* e_entry = 0x100 */
        64, 0, 0, 0, 0, 0, 0, 0,      /* e_phoff = 64 */
        0, 0, 0, 0, 0, 0, 0, 0,       /* e_shoff = 0 */
        0, 0, 0, 0,                   /* e_flags */
        64, 0, 56, 0, 2, 0,           /* e_ehsize, e_phentsize, e_phnum */
        0, 0, 0, 0, 0, 0
    };
    /* PHDR 0: PT_LOAD (RX, entire 4096B page) */
    static const uint8_t phdr_load[56] = {
        1, 0, 0, 0, 5, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0x00, 0x10, 0, 0, 0, 0, 0, 0, /* p_filesz = 0x1000 */
        0x00, 0x10, 0, 0, 0, 0, 0, 0, /* p_memsz  = 0x1000 */
        0x00, 0x10, 0, 0, 0, 0, 0, 0  /* p_align  = 0x1000 */
    };
    /* PHDR 1: PT_GNU_STACK (RW) */
    static const uint8_t phdr_stack[56] = {
        0x51, 0xe5, 0x74, 0x64, 6, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        16, 0, 0, 0, 0, 0, 0, 0
    };
    memcpy(out, ehdr, 64);
    memcpy(out + 64, phdr_load, 56);
    memcpy(out + 120, phdr_stack, 56);

    if (exit_code >= 0) {
        uint32_t code[4] = {
            0xd2800000u | (((uint32_t)exit_code & 0xffffu) << 5), /* mov x0, #exit_code */
            0xd2800bc8u, /* mov x8, #94 (__NR_exit_group) */
            0xd4000001u, /* svc #0 */
            0x17fffffdu, /* b .-12 */
        };
        memcpy(out + 0x100, code, sizeof(code));
    } else {
        static const uint32_t code[8] = {
            0xd2800000u, /* mov x0, #0 */
            0xd2800001u, /* mov x1, #0 */
            0xd2800002u, /* mov x2, #0 */
            0xd2800003u, /* mov x3, #0 */
            0xd2800004u, /* mov x4, #0 */
            0xd2800928u, /* mov x8, #73 (__NR_ppoll) */
            0xd4000001u, /* svc #0 */
            0x17fffff9u, /* b .-28 */
        };
        memcpy(out + 0x100, code, sizeof(code));
    }
}

static bool mt6768_hvf_promote_any_elf64(CPUState *cpu, uint64_t bprm,
                                         const uint8_t elf64[4096],
                                         const char *label)
{
    uint8_t bprm_buf[128];
    if (cpu_memory_rw_debug(cpu, bprm, bprm_buf, sizeof(bprm_buf), false) != 0) {
        return false;
    }
    hwaddr bprm_pa = cpu_get_phys_page_debug(cpu, bprm);
    hwaddr ram_len = 0x100000000ULL;
    uint8_t *ram = address_space_map(&address_space_memory, 0x40000000ULL,
                                     &ram_len, true, MEMTXATTRS_UNSPECIFIED);
    int patched = 0;
    if (ram && ram_len >= 0x40000000ULL) {
        uint64_t magic64;
        memcpy(&magic64, bprm_buf, sizeof(magic64));
        for (hwaddr off = 0; off + 4096 <= ram_len; off += 4096) {
            if ((0x40000000ULL + off) == bprm_pa) {
                continue;
            }
            uint8_t *pg = ram + off;
            uint64_t w0;
            memcpy(&w0, pg, sizeof(w0));
            if (w0 == magic64 && memcmp(pg, bprm_buf, sizeof(bprm_buf)) == 0) {
                memcpy(pg, elf64, 4096);
#ifdef __APPLE__
                sys_icache_invalidate(pg, 4096);
#endif
                patched++;
            }
        }
        address_space_unmap(&address_space_memory, ram, ram_len, true, ram_len);
    }
    if (patched > 0) {
        uint8_t hdr128[128];
        memcpy(hdr128, elf64, sizeof(hdr128));
        cpu_memory_rw_debug(cpu, bprm, hdr128, sizeof(hdr128), true);
        qemu_log_mask(LOG_UNIMP,
                      "hvf-compat32: promoted %s to 64-bit EL0 stub (%d page(s) swapped)\n",
                      label, patched);
        return true;
    }
    return false;
}

static bool mt6768_hvf_hvc_handler(CPUState *cpu)
{
    ARMCPU *arm_cpu = ARM_CPU(cpu);
    CPUARMState *env = &arm_cpu->env;

    if (env->pc != (0xffffff8008080000ULL + 0x2712a8ULL)) {
        return false;
    }

    uint64_t bprm = env->xregs[0];
    uint8_t hdr[8] = { 0 };
    if (cpu_memory_rw_debug(cpu, bprm, hdr, sizeof(hdr), false) == 0 &&
        hdr[0] == 0x7f && hdr[1] == 'E' && hdr[2] == 'L' && hdr[3] == 'F' &&
        hdr[4] == 1) {
        char fname[128] = { 0 };
        uint64_t ptrs[12] = { 0 };
        if (cpu_memory_rw_debug(cpu, bprm + 0xb8, ptrs, sizeof(ptrs), false) == 0) {
            for (int i = 0; i < 12; i++) {
                uint64_t p = le64_to_cpu(ptrs[i]);
                if ((p >> 48) == 0xffff) {
                    char tmp[128] = { 0 };
                    if (cpu_memory_rw_debug(cpu, p, tmp, sizeof(tmp) - 1, false) == 0 &&
                        tmp[0] == '/') {
                        g_strlcpy(fname, tmp, sizeof(fname));
                        break;
                    }
                }
            }
        }
        qemu_log_mask(LOG_UNIMP, "hvf-compat32: execve('%s')\n",
                      fname[0] ? fname : "<unknown>");
        if (strstr(fname, "android.hardware.audio.service.mediatek") &&
            mt6768_hvf_promote_elf64(cpu, bprm,
                                     mt6768_stock_audio_hal32_head,
                                     mt6768_stock_audio_hal32_tail,
                                     mt6768_audio_hal64_elf,
                                     "vendor.audio-hal")) {
            env->pc = MT6768_LOAD_ELF64_VA;
            return true;
        }
        if (strstr(fname, "app_process32") &&
            mt6768_hvf_promote_elf64(cpu, bprm,
                                     mt6768_stock_app_proc32_head,
                                     mt6768_stock_app_proc32_tail,
                                     mt6768_zygote32_stub64_elf,
                                     "zygote_secondary")) {
            env->pc = MT6768_LOAD_ELF64_VA;
            return true;
        }
        if (strstr(fname, "android.hardware.media.omx@1.0-service") &&
            mt6768_hvf_promote_any_elf64(cpu, bprm,
                                         mt6768_media_omx64_elf,
                                         "media.omx64")) {
            env->pc = MT6768_LOAD_ELF64_VA;
            return true;
        }
        if (strstr(fname, "android.hardware.media.c2@1.2-mediatek") &&
            mt6768_hvf_promote_any_elf64(cpu, bprm,
                                         mt6768_media_c2_64_elf,
                                         "media.c2_64")) {
            env->pc = MT6768_LOAD_ELF64_VA;
            return true;
        }
        if (strstr(fname, "dex2oat32") ||
            strstr(fname, "art_exec")) {
            /* 32-bit AOT compiler: exit(1) immediately so installd skips 32-bit odex
             * cleanly and completes APK installation with the 64-bit dex2oat64 output! */
            static uint8_t exit1_elf64[4096];
            static bool exit1_init;
            if (!exit1_init) {
                mt6768_hvf_build_stub_elf64(exit1_elf64, 1);
                exit1_init = true;
            }
            if (mt6768_hvf_promote_any_elf64(cpu, bprm, exit1_elf64,
                                             fname[0] ? fname : "dex2oat32")) {
                env->pc = MT6768_LOAD_ELF64_VA;
                return true;
            }
            env->xregs[0] = 1;
            env->pc = MT6768_DO_GROUP_EXIT_VA;
            return true;
        }
        if (strstr(fname, "boringssl_self_test32") ||
            strstr(fname, "samsungpowersoundplay") ||
            strstr(fname, "thermal_manager")) {
            /* One-shot 32-bit self-test / utility: promote to EL0 exit_group(0) */
            static uint8_t exit_elf64[4096];
            static bool exit_init;
            if (!exit_init) {
                mt6768_hvf_build_stub_elf64(exit_elf64, 0);
                exit_init = true;
            }
            if (mt6768_hvf_promote_any_elf64(cpu, bprm, exit_elf64,
                                             fname[0] ? fname : "oneshot32")) {
                env->pc = MT6768_LOAD_ELF64_VA;
                return true;
            }
            env->xregs[0] = 0;
            env->pc = MT6768_DO_GROUP_EXIT_VA;
            return true;
        }
        /*
         * Long-running 32-bit daemon: promote to a tiny static 64-bit EL0
         * ppoll(NULL,0,NULL,NULL) sleeper so execve() completes cleanly and
         * unlocks current->signal->cred_guard_mutex (avoiding vold mm_access
         * deadlocks when scanning /proc/<pid>!).
         */
        static uint8_t idle_elf64[4096];
        static bool idle_init;
        if (!idle_init) {
            mt6768_hvf_build_stub_elf64(idle_elf64, -1);
            idle_init = true;
        }
        if (mt6768_hvf_promote_any_elf64(cpu, bprm, idle_elf64,
                                         fname[0] ? fname : "daemon32")) {
            env->pc = MT6768_LOAD_ELF64_VA;
            return true;
        }
        env->pc = MT6768_SYS_PAUSE_VA;
        return true;
    }

    /* Non-ELF or unsupported 32-bit binary: return -ENOEXEC (-8) to caller */
    env->xregs[0] = (uint64_t)(int64_t)-8;
    env->pc = env->xregs[30];
    return true;
}

void mt6768_tee_bridge_client_init(const char *sock_path)
{
    TeeBridgeClient *cli = g_new0(TeeBridgeClient, 1);
    cli->sock_path = g_strdup(sock_path);
    for (int i = 0; i < MT6768_TEE_MAX_CPUS; i++) {
        cli->fds[i] = -1;
        pthread_mutex_init(&cli->locks[i], NULL);
    }
    g_tee_client = cli;
#ifdef CONFIG_HVF
    if (hvf_enabled()) {
        hvf_arm_register_smc_handler(mt6768_hvf_smc_handler);
        hvf_arm_register_hvc_handler(mt6768_hvf_hvc_handler);
    }
#endif
}
