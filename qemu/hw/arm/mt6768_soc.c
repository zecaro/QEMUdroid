/*
 * MediaTek MT6768 (Helio G85) SoC Peripherals
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "qemu/guest-random.h"
#include "qapi/error.h"
#include "hw/sysbus.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "hw/qdev-properties.h"
#include "hw/qdev-properties-system.h"
#include "chardev/char-fe.h"
#include "exec/address-spaces.h"
#include "system/system.h"
#include "target/arm/arm-powerctl.h"
#include "mt6768_soc.h"

#define MT6768_CHIPID_BASE      0x08000000
#define MT6768_CHIPID_SIZE      0x00001000
#define MT6768_MCUCFG_BASE      0x0c530000
#define MT6768_MCUCFG_SIZE      0x00010000
#define MT6768_TOPCKGEN_BASE    0x10000000
#define MT6768_INFRACFG_BASE    0x10001000
#define MT6768_PERICFG_BASE     0x10003000
#define MT6768_SPM_BASE         0x10006000
#define MT6768_TOPRGU_BASE      0x10007000
#define MT6768_APMIXED_BASE     0x1000c000
#define MT6768_SYSTIMER_BASE    0x10017000
#define MT6768_M4U_BASE         0x10205000
#define MT6768_TRNG_BASE        0x1020f000
#define MT6768_APUART0_BASE     0x11002000
#define MT6768_APUART1_BASE     0x11003000
#define MT6768_MFGCFG_BASE      0x13000000

#define MT6768_IRQ_APUART0      0x70
#define MT6768_IRQ_APUART1      0x71
#define MT6768_IRQ_SYSTIMER     0xcf

/* Generic poll detector: logs once if any MMIO offset is read 1000 times */
void mt6768_poll_check(const char *name, hwaddr addr, uint32_t val)
{
    static const char *last_name;
    static hwaddr last_addr = -1;
    static uint32_t cnt;
    static uint32_t total_logged;
    if (total_logged >= 16) {
        return;
    }
    if (name == last_name && addr == last_addr) {
        if (++cnt == 1000) {
            total_logged++;
            qemu_log_mask(LOG_UNIMP, "mt6768: POLLING %s[0x%03" HWADDR_PRIx
                          "] = 0x%08x\n", name, addr, val);
        }
    } else {
        last_name = name;
        last_addr = addr;
        cnt = 0;
    }
}

/* =========================================================================
 * MediaTek MT6577 / 8250-compatible APUART (TX + RX + IRQ)
 * ========================================================================= */
OBJECT_DECLARE_SIMPLE_TYPE(MtkApUartState, MTK_APUART)

#define MTK_UART_RX_FIFO_SIZE 64
#define MTK_UART_TX_BUF_SIZE  256

uint8_t *mt6768_ram_host_base;
uint64_t mt6768_ram_host_size;

struct MtkApUartState {
    SysBusDevice parent_obj;
    MemoryRegion mmio;
    CharBackend chr;
    qemu_irq irq;

    uint8_t ier;
    uint8_t fcr;
    uint8_t lcr;
    uint8_t mcr;
    uint8_t scr;
    uint8_t dll;
    uint8_t dlh;
    uint8_t highspeed;
    uint8_t sample_count;
    uint8_t sample_point;
    uint8_t dma_en;
    uint8_t thre_ipending;

    uint8_t rx_fifo[MTK_UART_RX_FIFO_SIZE];
    unsigned rx_head;
    unsigned rx_count;
    bool break_pending;

    uint8_t tx_buf[MTK_UART_TX_BUF_SIZE];
    unsigned tx_len;
};

static inline void mtk_apuart_flush_tx(MtkApUartState *s)
{
    if (s->tx_len > 0) {
        if (qemu_chr_fe_backend_connected(&s->chr)) {
            qemu_chr_fe_write_all(&s->chr, s->tx_buf, s->tx_len);
        }
        s->tx_len = 0;
    }
}

static void mtk_apuart_update_irq(MtkApUartState *s)
{
    bool rx_irq = (s->ier & 0x01) && (s->rx_count > 0 || s->break_pending);
    bool tx_irq = (s->ier & 0x02) && s->thre_ipending;
    qemu_set_irq(s->irq, (rx_irq || tx_irq) ? 1 : 0);
}

static uint64_t mtk_apuart_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkApUartState *s = opaque;
    bool dlab = (s->lcr & 0x80) != 0;
    uint64_t val = 0;

    switch (addr) {
    case 0x00: /* RBR / DLL */
        if (dlab) {
            val = s->dll;
        } else if (s->break_pending) {
            s->break_pending = false;
            val = 0;
            mtk_apuart_update_irq(s);
        } else if (s->rx_count > 0) {
            val = s->rx_fifo[s->rx_head];
            s->rx_head = (s->rx_head + 1) % MTK_UART_RX_FIFO_SIZE;
            s->rx_count--;
            mtk_apuart_update_irq(s);
        }
        break;
    case 0x04: /* IER / DLH */
        val = dlab ? s->dlh : s->ier;
        break;
    case 0x08: /* IIR */
        if ((s->ier & 0x01) && (s->rx_count > 0 || s->break_pending)) {
            val = 0x04; /* RDA */
        } else if ((s->ier & 0x02) && s->thre_ipending) {
            val = 0x02; /* THRE */
            s->thre_ipending = 0;
            mtk_apuart_update_irq(s);
        } else {
            val = 0x01; /* No interrupt pending */
        }
        if (s->fcr & 0x01) {
            val |= 0xc0; /* FIFOs enabled */
        }
        break;
    case 0x0c: val = s->lcr; break;
    case 0x10: val = s->mcr; break;
    case 0x14: /* LSR */
        val = 0x60; /* THRE | TEMT */
        if (s->break_pending) {
            val |= 0x11; /* BI | DR */
        } else if (s->rx_count > 0) {
            val |= 0x01; /* DR */
        }
        break;
    case 0x18: val = 0xb0; break; /* MSR: DCD | DSR | CTS */
    case 0x1c: val = s->scr; break;
    case 0x24: val = s->highspeed; break;
    case 0x28: val = s->sample_count; break;
    case 0x2c: val = s->sample_point; break;
    case 0x50: val = s->dma_en; break;
    case 0x60: val = s->fcr; break; /* FCR_RD */
    default:   val = 0; break;
    }
    return val;
}

static void mtk_apuart_write(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
    MtkApUartState *s = opaque;
    bool dlab = (s->lcr & 0x80) != 0;

    switch (addr) {
    case 0x00: /* THR / DLL */
        if (dlab) {
            s->dll = val & 0xff;
        } else {
            uint8_t ch = val & 0xff;
            if (qemu_chr_fe_backend_connected(&s->chr)) {
                s->tx_buf[s->tx_len++] = ch;
                if (ch == '\n' || s->tx_len >= MTK_UART_TX_BUF_SIZE) {
                    mtk_apuart_flush_tx(s);
                }
            }
            s->thre_ipending = 1;
            mtk_apuart_update_irq(s);
        }
        break;
    case 0x04: /* IER / DLH */
        if (dlab) {
            s->dlh = val & 0xff;
        } else {
            uint8_t old_ier = s->ier;
            s->ier = val & 0xff;
            if (!(old_ier & 0x02) && (s->ier & 0x02)) {
                s->thre_ipending = 1;
            }
            mtk_apuart_update_irq(s);
        }
        break;
    case 0x08: /* FCR */
        s->fcr = val & 0xff;
        if (val & 0x02) {
            s->rx_head = 0;
            s->rx_count = 0;
        }
        mtk_apuart_update_irq(s);
        break;
    case 0x0c: s->lcr = val & 0xff; break;
    case 0x10: s->mcr = val & 0xff; break;
    case 0x1c: s->scr = val & 0xff; break;
    case 0x24: s->highspeed = val & 0xff; break;
    case 0x28: s->sample_count = val & 0xff; break;
    case 0x2c: s->sample_point = val & 0xff; break;
    case 0x50: s->dma_en = val & 0xff; break;
    default:   break;
    }
}

static int mtk_apuart_can_receive(void *opaque)
{
    MtkApUartState *s = opaque;
    return MTK_UART_RX_FIFO_SIZE - s->rx_count;
}

static void mtk_apuart_receive(void *opaque, const uint8_t *buf, int size)
{
    MtkApUartState *s = opaque;
    for (int i = 0; i < size && s->rx_count < MTK_UART_RX_FIFO_SIZE; i++) {
        if (buf[i] == 0x05) { /* Ctrl+E -> inject UART BREAK for Linux Magic SysRq */
            s->break_pending = true;
            continue;
        }
        unsigned tail = (s->rx_head + s->rx_count) % MTK_UART_RX_FIFO_SIZE;
        s->rx_fifo[tail] = buf[i];
        s->rx_count++;
    }
    mtk_apuart_update_irq(s);
}

static const MemoryRegionOps mtk_apuart_ops = {
    .read = mtk_apuart_read,
    .write = mtk_apuart_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 4 },
};

static void mtk_apuart_realize(DeviceState *dev, Error **errp)
{
    MtkApUartState *s = MTK_APUART(dev);
    s->thre_ipending = 1;
    qemu_chr_fe_set_handlers(&s->chr, mtk_apuart_can_receive,
                             mtk_apuart_receive, NULL, NULL, s, NULL, true);
}

static const Property mtk_apuart_properties[] = {
    DEFINE_PROP_CHR("chardev", MtkApUartState, chr),
};

static void mtk_apuart_init(Object *obj)
{
    MtkApUartState *s = MTK_APUART(obj);
    memory_region_init_io(&s->mmio, obj, &mtk_apuart_ops, s,
                          TYPE_MTK_APUART, 0x1000);
    sysbus_init_mmio(SYS_BUS_DEVICE(obj), &s->mmio);
    sysbus_init_irq(SYS_BUS_DEVICE(obj), &s->irq);
}

static void mtk_apuart_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    dc->realize = mtk_apuart_realize;
    device_class_set_props(dc, mtk_apuart_properties);
}

static const TypeInfo mtk_apuart_info = {
    .name          = TYPE_MTK_APUART,
    .parent        = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(MtkApUartState),
    .instance_init = mtk_apuart_init,
    .class_init    = mtk_apuart_class_init,
};

/* =========================================================================
 * ChipID, TRNG, Systimer, SPM, INFRACFG_AO, I2C, M4U, Scratch, Catchall
 * ========================================================================= */
static uint64_t mtk_chipid_read(void *opaque, hwaddr addr, unsigned size)
{
    switch (addr) {
    case 0x00: return 0x0707; /* MT6768 hw_code */
    case 0x04: return 0x8a00; /* hw_subcode */
    case 0x08: return 0xca00; /* hw_ver */
    case 0x0c: return 0x0000; /* sw_ver */
    default:   return 0;
    }
}

static void mtk_ignore_write(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
}

static const MemoryRegionOps mtk_chipid_ops = {
    .read = mtk_chipid_read,
    .write = mtk_ignore_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

static uint64_t mtk_trng_read(void *opaque, hwaddr addr, unsigned size)
{
    switch (addr) {
    case 0x00: return 0x80000000; /* TRNG_CTRL: RDY */
    case 0x08: {
        uint32_t rnd = 0x12345678;
        qemu_guest_getrandom_nofail(&rnd, sizeof(rnd));
        return rnd;
    }
    default: return 0;
    }
}

static const MemoryRegionOps mtk_trng_ops = {
    .read = mtk_trng_read,
    .write = mtk_ignore_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

typedef struct {
    uint32_t regs[0x400];
    QEMUTimer *timer;
    qemu_irq irq;
    int64_t expire_ns;
    bool armed;
} MtkSystimerState;

static void mtk_systimer_cb(void *opaque)
{
    MtkSystimerState *s = opaque;
    s->armed = false;
    s->regs[0x44 >> 2] = 0; /* SYST_VAL reached 0 */
    if (s->regs[0x40 >> 2] & (1u << 1)) { /* SYST_CON_IRQ_EN */
        qemu_set_irq(s->irq, 1);
    }
}

static uint64_t mtk_systimer_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkSystimerState *s = opaque;
    int64_t now_ns = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    uint64_t ticks = muldiv64(now_ns, 13000000, NANOSECONDS_PER_SECOND);
    switch (addr) {
    case 0x08: return (uint32_t)(ticks & 0xffffffff);
    case 0x0c: return (uint32_t)(ticks >> 32);
    case 0x44: /* SYST_VAL: remaining countdown ticks */
        if (s->armed && s->expire_ns > now_ns) {
            return (uint32_t)muldiv64(s->expire_ns - now_ns,
                                      13000000, NANOSECONDS_PER_SECOND);
        }
        return 0;
    default:
        if (addr < sizeof(s->regs)) {
            return s->regs[addr >> 2];
        }
        return 0;
    }
}

static void mtk_systimer_write(void *opaque, hwaddr addr, uint64_t val,
                               unsigned size)
{
    MtkSystimerState *s = opaque;
    uint32_t v = (uint32_t)val;
    if (addr == 0x40) { /* SYST_CON */
        if (v & (1u << 4)) { /* SYST_CON_IRQ_CLR */
            qemu_set_irq(s->irq, 0);
            timer_del(s->timer);
            s->armed = false;
            v &= ~(1u << 4);
        }
        s->regs[0x40 >> 2] = v;
        if (!(v & 1u)) { /* SYST_CON_EN == 0: disable */
            timer_del(s->timer);
            s->armed = false;
            qemu_set_irq(s->irq, 0);
        } else if ((v & 0x3u) == 0x3u && s->armed) {
            timer_mod(s->timer, s->expire_ns);
        }
        return;
    }
    if (addr == 0x44) { /* SYST_VAL: load countdown ticks at 13 MHz */
        s->regs[0x44 >> 2] = v;
        if (s->regs[0x40 >> 2] & 1u) {
            int64_t now_ns = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
            int64_t delay_ns = muldiv64(v, NANOSECONDS_PER_SECOND, 13000000ULL);
            s->expire_ns = now_ns + (delay_ns > 0 ? delay_ns : 1);
            s->armed = true;
            if (s->regs[0x40 >> 2] & (1u << 1)) {
                timer_mod(s->timer, s->expire_ns);
            }
        }
        return;
    }
    if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_systimer_ops = {
    .read = mtk_systimer_read,
    .write = mtk_systimer_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* MediaTek MT6768 SPM (0x10006000): power-domain status, SRAM PDN & CPU_ON */
typedef struct {
    uint32_t regs[0x400];
    uint32_t *mcucfg_regs;
    bool secure_mode;
} MtkSpmState;

static uint64_t mtk_spm_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkSpmState *s = opaque;
    uint32_t v = (addr < sizeof(s->regs)) ? s->regs[addr >> 2] : 0;
    mt6768_poll_check("mtk-spm", addr, v);
    return v;
}

static void mtk_spm_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
    MtkSpmState *s = opaque;
    if (addr >= sizeof(s->regs)) {
        return;
    }
    uint32_t v = (uint32_t)val;
    if (addr >= 0x208 && addr <= 0x224) {
        /* CPU0..7 SPMC power-on control (0x10006208 + cpu * 4, bit 2 = PWR_ON) */
        unsigned int cpu = (addr - 0x208) >> 2;
        if (v & (1u << 2)) {
            s->regs[0x180 >> 2] |= (1u << (16 + cpu));
            s->regs[0x184 >> 2] |= (1u << (16 + cpu));
            if (s->secure_mode && cpu > 0 && s->mcucfg_regs) {
                uint32_t rvaddr = s->mcucfg_regs[(0xC900 + cpu * 8) >> 2];
                if (rvaddr) {
                    arm_set_cpu_on((uint64_t)cpu << 8, rvaddr, 0, 3, true);
                }
            }
        }
    } else if (addr >= 0x300 && addr <= 0x37c) {
        /* Mirror SRAM_PDN (bits 8..11) to SRAM_PDN_ACK (bits 12..15) */
        v = (v & ~(0xfu << 12)) | (((v >> 8) & 0xfu) << 12);
        if ((v & 0x0cu) == 0x0cu) {
            s->regs[0x180 >> 2] |= 0x0000feffu;
            s->regs[0x184 >> 2] |= 0x0000feffu;
        } else if ((v & 0x0cu) == 0) {
            s->regs[0x180 >> 2] &= ~0x0000feffu;
            s->regs[0x184 >> 2] &= ~0x0000feffu;
        }
    }
    s->regs[addr >> 2] = v;
}

static const MemoryRegionOps mtk_spm_ops = {
    .read = mtk_spm_read,
    .write = mtk_spm_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* MediaTek MT6768 INFRACFG_AO (0x10001000): SET/CLR bus-protect + clock gates */
typedef struct {
    uint32_t regs[0x400];
} MtkInfracfgState;

static uint64_t mtk_infracfg_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkInfracfgState *s = opaque;
    uint32_t v = (addr < sizeof(s->regs)) ? s->regs[addr >> 2] : 0;
    mt6768_poll_check("mtk-infracfg", addr, v);
    return v;
}

static void mtk_infracfg_write(void *opaque, hwaddr addr, uint64_t val,
                               unsigned size)
{
    MtkInfracfgState *s = opaque;
    uint32_t v = (uint32_t)val;
    if (addr >= sizeof(s->regs)) {
        return;
    }
    switch (addr) {
    case 0x2a0: /* INFRA_TOPAXI_PROTECTEN_SET */
        s->regs[0x220 >> 2] |= v;
        s->regs[0x228 >> 2] |= v;
        break;
    case 0x2a4: /* INFRA_TOPAXI_PROTECTEN_CLR */
        s->regs[0x220 >> 2] &= ~v;
        s->regs[0x228 >> 2] &= ~v;
        break;
    case 0x2a8: /* INFRA_TOPAXI_PROTECTEN_1_SET */
        s->regs[0x250 >> 2] |= v;
        s->regs[0x258 >> 2] |= v;
        break;
    case 0x2ac: /* INFRA_TOPAXI_PROTECTEN_1_CLR */
        s->regs[0x250 >> 2] &= ~v;
        s->regs[0x258 >> 2] &= ~v;
        break;
    case 0x710: /* INFRA_TOPAXI_PROTECTEN_2_SET */
        s->regs[0x714 >> 2] |= v;
        s->regs[0x724 >> 2] |= v;
        break;
    case 0x718: /* INFRA_TOPAXI_PROTECTEN_2_CLR */
        s->regs[0x714 >> 2] &= ~v;
        s->regs[0x724 >> 2] &= ~v;
        break;
    default:
        s->regs[addr >> 2] = v;
        break;
    }
}

static const MemoryRegionOps mtk_infracfg_ops = {
    .read = mtk_infracfg_read,
    .write = mtk_infracfg_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* MediaTek MT6768 I2C controller stub (immediate NACK for unattached slaves) */
typedef struct {
    uint32_t intr_stat;
    uint32_t intr_mask;
    uint32_t regs[0x40];
    qemu_irq irq;
} MtkI2cState;

static uint64_t mtk_i2c_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkI2cState *s = opaque;
    if (addr == 0x08) {
        return s->intr_mask;
    }
    if (addr == 0x0c) {
        return s->intr_stat;
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_i2c_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
    MtkI2cState *s = opaque;
    uint32_t v = (uint32_t)val;
    if (addr == 0x08) {
        s->intr_mask = v;
    } else if (addr == 0x0c) {
        s->intr_stat &= ~v;
        if (!s->intr_stat) {
            qemu_set_irq(s->irq, 0);
        }
    } else if (addr == 0x24) {
        if (v & 1) {
            s->intr_stat |= 0x03; /* I2C_TRANSAC_COMP | I2C_ACKERR */
            qemu_set_irq(s->irq, 1);
        }
    } else if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_i2c_ops = {
    .read = mtk_i2c_read,
    .write = mtk_i2c_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* MediaTek MT6768 TOPCKGEN (0x10000000): clock muxes + frequency meter */
typedef struct {
    uint32_t regs[0x400];
} MtkTopckgenState;

static uint64_t mtk_topckgen_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkTopckgenState *s = opaque;
    if (addr == 0x220) { /* CLK26CALI_0: bit 4 (busy) always cleared */
        return s->regs[0x220 >> 2] & ~0x10u;
    }
    if (addr == 0x224) { /* CLK26CALI_1: frequency meter count */
        return 0x0400u;
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_topckgen_write(void *opaque, hwaddr addr, uint64_t val,
                               unsigned size)
{
    MtkTopckgenState *s = opaque;
    if (addr < sizeof(s->regs)) {
        uint32_t v = (uint32_t)val;
        if (addr == 0x220) {
            v &= ~0x10u; /* Complete frequency meter measurement immediately */
        }
        s->regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_topckgen_ops = {
    .read = mtk_topckgen_read,
    .write = mtk_topckgen_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* MediaTek MT6768 M4U (0x10205000): TLB invalidate CPE_DONE + MVA PT walker */
typedef struct {
    uint32_t regs[0x400];
} MtkM4uState;

static MtkM4uState *g_mtk_m4u;

static inline uint32_t m4u_read_u32(hwaddr pa)
{
    uint8_t *p = mt6768_ram_direct_ptr(pa, 4);
    if (likely(p != NULL)) {
        uint32_t v;
        memcpy(&v, p, 4);
        return le32_to_cpu(v);
    }
    return address_space_ldl_le(&address_space_memory, pa,
                                MEMTXATTRS_UNSPECIFIED, NULL);
}

bool mt6768_m4u_translate(uint32_t mva, hwaddr *out_pa)
{
    if (!g_mtk_m4u) {
        return false;
    }
    uint32_t pt_reg = g_mtk_m4u->regs[0]; /* REG_MMU_PT_BASE_ADDR */
    uint64_t pt_base = ((uint64_t)(pt_reg & 0x3u) << 32) | (pt_reg & ~0x3fffu);
    if (!pt_base) {
        return false;
    }
    uint32_t l1_idx = mva >> 20;
    uint32_t l1 = m4u_read_u32((hwaddr)(pt_base + l1_idx * 4));
    uint32_t l1_type = l1 & 0x3;
    if (l1_type == 2) { /* 1 MiB section */
        uint64_t hi = (((uint64_t)((l1 >> 9) & 1) << 32) |
                       ((uint64_t)((l1 >> 4) & 1) << 33));
        *out_pa = hi | (l1 & 0xfff00000u) | (mva & 0x000fffffu);
        return true;
    }
    if (l1_type == 1) { /* Page table (256 x 4KiB) */
        uint64_t l2_hi = (((uint64_t)((l1 >> 9) & 1) << 32) |
                          ((uint64_t)((l1 >> 4) & 1) << 33));
        uint64_t l2_base = l2_hi | (l1 & 0xfffffc00u);
        uint32_t l2_idx = (mva >> 12) & 0xff;
        uint32_t l2 = m4u_read_u32((hwaddr)(l2_base + l2_idx * 4));
        if ((l2 & 0x3) == 2 || (l2 & 0x3) == 3) { /* Small 4KiB page */
            uint64_t hi = (((uint64_t)((l2 >> 9) & 1) << 32) |
                           ((uint64_t)((l2 >> 4) & 1) << 33));
            *out_pa = hi | (l2 & 0xfffff000u) | (mva & 0x00000fffu);
            return true;
        }
        if ((l2 & 0x3) == 1) { /* Large 64KiB page */
            uint64_t hi = (((uint64_t)((l2 >> 9) & 1) << 32) |
                           ((uint64_t)((l2 >> 4) & 1) << 33));
            *out_pa = hi | (l2 & 0xffff0000u) | (mva & 0x0000ffffu);
            return true;
        }
    }
    return false;
}

static uint64_t mtk_m4u_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkM4uState *s = opaque;
    if (addr == 0x128 || addr == 0x12c) {
        return 1;
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_m4u_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
    MtkM4uState *s = opaque;
    if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = (uint32_t)val;
    }
}

static const MemoryRegionOps mtk_m4u_ops = {
    .read = mtk_m4u_read,
    .write = mtk_m4u_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* Backing-RAM scratchpad MMIO for clocks/syscon/mcucfg */
static uint64_t mtk_scratch_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkScratchState *s = opaque;
    uint32_t v = (addr + size <= s->size) ? s->regs[addr >> 2] : 0;
    mt6768_poll_check(s->name, addr, v);
    return v;
}

static void mtk_scratch_write(void *opaque, hwaddr addr, uint64_t val,
                              unsigned size)
{
    MtkScratchState *s = opaque;
    if (addr + size <= s->size) {
        s->regs[addr >> 2] = (uint32_t)val;
    }
}

static const MemoryRegionOps mtk_scratch_ops = {
    .read = mtk_scratch_read,
    .write = mtk_scratch_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

static const VMStateDescription vmstate_mtk_scratch = {
    .name = "mtk-scratch",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_VBUFFER_UINT32(regs, MtkScratchState, 1, NULL, size),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_m4u = {
    .name = "mtk-m4u",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkM4uState, 0x400),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_systimer = {
    .name = "mtk-systimer",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkSystimerState, 0x400),
        VMSTATE_INT64(expire_ns, MtkSystimerState),
        VMSTATE_BOOL(armed, MtkSystimerState),
        VMSTATE_TIMER_PTR(timer, MtkSystimerState),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_spm = {
    .name = "mtk-spm",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkSpmState, 0x400),
        VMSTATE_BOOL(secure_mode, MtkSpmState),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_infracfg = {
    .name = "mtk-infracfg",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkInfracfgState, 0x400),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_topckgen = {
    .name = "mtk-topckgen",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkTopckgenState, 0x400),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_i2c = {
    .name = "mtk-i2c",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(intr_stat, MtkI2cState),
        VMSTATE_UINT32(intr_mask, MtkI2cState),
        VMSTATE_UINT32_ARRAY(regs, MtkI2cState, 0x40),
        VMSTATE_END_OF_LIST()
    }
};

MtkScratchState *mt6768_add_scratch(MemoryRegion *sysmem, const char *name,
                                    hwaddr base, uint32_t size)
{
    MtkScratchState *s = g_new0(MtkScratchState, 1);
    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    s->name = name;
    s->size = size;
    s->regs = g_malloc0(size);
    memory_region_init_io(mr, NULL, &mtk_scratch_ops, s, name, size);
    memory_region_add_subregion(sysmem, base, mr);
    vmstate_register_any(NULL, &vmstate_mtk_scratch, s);
    return s;
}

/* Catch-all MMIO stub that logs each unemulated 4KiB page once under -d unimp */
typedef struct {
    GHashTable *seen_pages;
} MtkCatchallState;

static uint64_t mtk_catchall_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkCatchallState *s = opaque;
    hwaddr full = 0x00300000 + addr;
    hwaddr page = full & ~0xfffULL;
    if (!g_hash_table_contains(s->seen_pages, GSIZE_TO_POINTER(page))) {
        g_hash_table_add(s->seen_pages, GSIZE_TO_POINTER(page));
        qemu_log_mask(LOG_UNIMP, "mt6768: unimp MMIO READ  0x%08" HWADDR_PRIx
                      " (size=%u)\n", full, size);
    }
    mt6768_poll_check("catchall", full, 0);
    return 0;
}

static void mtk_catchall_write(void *opaque, hwaddr addr, uint64_t val,
                               unsigned size)
{
    MtkCatchallState *s = opaque;
    hwaddr full = 0x00300000 + addr;
    hwaddr page = full & ~0xfffULL;
    if (!g_hash_table_contains(s->seen_pages, GSIZE_TO_POINTER(page))) {
        g_hash_table_add(s->seen_pages, GSIZE_TO_POINTER(page));
        qemu_log_mask(LOG_UNIMP, "mt6768: unimp MMIO WRITE 0x%08" HWADDR_PRIx
                      " = 0x%" PRIx64 " (size=%u)\n", full, val, size);
    }
}

static const MemoryRegionOps mtk_catchall_ops = {
    .read = mtk_catchall_read,
    .write = mtk_catchall_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

void mt6768_soc_init(MemoryRegion *sysmem, DeviceState *gic, bool secure_mode)
{
    /* Catch-all MMIO region (low priority) covering 0x00300000..0x40000000 */
    MtkCatchallState *ca = g_new0(MtkCatchallState, 1);
    MemoryRegion *mr_ca = g_new0(MemoryRegion, 1);
    ca->seen_pages = g_hash_table_new(g_direct_hash, g_direct_equal);
    memory_region_init_io(mr_ca, NULL, &mtk_catchall_ops, ca,
                          "mt6768-mmio-catchall", 0x40000000 - 0x00300000);
    memory_region_add_subregion_overlap(sysmem, 0x00300000, mr_ca, -1);

    /* MediaTek APUART0 (ttyS0) & APUART1 */
    DeviceState *uart0 = qdev_new(TYPE_MTK_APUART);
    qdev_prop_set_chr(uart0, "chardev", serial_hd(0));
    sysbus_realize_and_unref(SYS_BUS_DEVICE(uart0), &error_fatal);
    sysbus_mmio_map(SYS_BUS_DEVICE(uart0), 0, MT6768_APUART0_BASE);
    sysbus_connect_irq(SYS_BUS_DEVICE(uart0), 0,
                       qdev_get_gpio_in(gic, MT6768_IRQ_APUART0));

    DeviceState *uart1 = qdev_new(TYPE_MTK_APUART);
    qdev_prop_set_chr(uart1, "chardev", serial_hd(1));
    sysbus_realize_and_unref(SYS_BUS_DEVICE(uart1), &error_fatal);
    sysbus_mmio_map(SYS_BUS_DEVICE(uart1), 0, MT6768_APUART1_BASE);
    sysbus_connect_irq(SYS_BUS_DEVICE(uart1), 0,
                       qdev_get_gpio_in(gic, MT6768_IRQ_APUART1));

    /* ChipID, TRNG, M4U, Systimer */
    MemoryRegion *mr_chipid = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_chipid, NULL, &mtk_chipid_ops, NULL,
                          "mtk-chipid", MT6768_CHIPID_SIZE);
    memory_region_add_subregion(sysmem, MT6768_CHIPID_BASE, mr_chipid);

    MemoryRegion *mr_trng = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_trng, NULL, &mtk_trng_ops, NULL,
                          "mtk-trng", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_TRNG_BASE, mr_trng);

    MtkM4uState *m4u = g_new0(MtkM4uState, 1);
    g_mtk_m4u = m4u;
    MemoryRegion *mr_m4u = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_m4u, NULL, &mtk_m4u_ops, m4u, "mtk-m4u", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_M4U_BASE, mr_m4u);
    vmstate_register_any(NULL, &vmstate_mtk_m4u, m4u);

    MtkSystimerState *st = g_new0(MtkSystimerState, 1);
    st->irq = qdev_get_gpio_in(gic, MT6768_IRQ_SYSTIMER);
    st->timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, mtk_systimer_cb, st);
    MemoryRegion *mr_st = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_st, NULL, &mtk_systimer_ops, st,
                          "mtk-systimer", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_SYSTIMER_BASE, mr_st);
    vmstate_register_any(NULL, &vmstate_mtk_systimer, st);

    /* MCUCFG + SPM (wired for ATF PSCI CPU_ON) */
    MtkScratchState *mcucfg = mt6768_add_scratch(sysmem, "mtk-mcucfg",
                                                 MT6768_MCUCFG_BASE,
                                                 MT6768_MCUCFG_SIZE);
    mcucfg->regs[0xA840 >> 2] = 0xC001;

    MtkSpmState *spm = g_new0(MtkSpmState, 1);
    spm->mcucfg_regs = mcucfg->regs;
    spm->secure_mode = secure_mode;
    spm->regs[0x180 >> 2] = (1u << 2) | (1u << 3) | (1u << 6) |
                            (1u << 8) | (1u << 16);
    spm->regs[0x184 >> 2] = spm->regs[0x180 >> 2];
    MemoryRegion *mr_spm = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_spm, NULL, &mtk_spm_ops, spm, "mtk-spm", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_SPM_BASE, mr_spm);
    vmstate_register_any(NULL, &vmstate_mtk_spm, spm);

    /* INFRACFG_AO + clock/reset/MFG scratchpad controllers */
    MtkInfracfgState *infra = g_new0(MtkInfracfgState, 1);
    MemoryRegion *mr_infra = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_infra, NULL, &mtk_infracfg_ops, infra,
                          "mtk-infracfg", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_INFRACFG_BASE, mr_infra);
    vmstate_register_any(NULL, &vmstate_mtk_infracfg, infra);

    MtkTopckgenState *topck = g_new0(MtkTopckgenState, 1);
    MemoryRegion *mr_topck = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_topck, NULL, &mtk_topckgen_ops, topck,
                          "mtk-topckgen", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_TOPCKGEN_BASE, mr_topck);
    vmstate_register_any(NULL, &vmstate_mtk_topckgen, topck);
    mt6768_add_scratch(sysmem, "mtk-pericfg",  MT6768_PERICFG_BASE,  0x1000);
    mt6768_add_scratch(sysmem, "mtk-toprgu",   MT6768_TOPRGU_BASE,   0x1000);
    mt6768_add_scratch(sysmem, "mtk-apmixed",  MT6768_APMIXED_BASE,  0x1000);

    MtkScratchState *mfgcfg = mt6768_add_scratch(sysmem, "mtk-mfgcfg",
                                                 MT6768_MFGCFG_BASE, 0x1000);
    mfgcfg->regs[0x178 >> 2] = (1u << 2); /* MFG_DEBUG_TOP: GPU BUS idle */

    /* MediaTek I2C0..I2C8 controllers */
    static const struct { hwaddr base; int spi; } i2c_devs[] = {
        { 0x11007000, 0x69 }, { 0x11008000, 0x6a }, { 0x11009000, 0x6b },
        { 0x1100f000, 0x6c }, { 0x11011000, 0x6d }, { 0x11016000, 0x93 },
        { 0x1100d000, 0x94 }, { 0x11004000, 0x6e }, { 0x11005000, 0x6f },
    };
    for (size_t i = 0; i < ARRAY_SIZE(i2c_devs); i++) {
        MtkI2cState *ic = g_new0(MtkI2cState, 1);
        ic->irq = qdev_get_gpio_in(gic, i2c_devs[i].spi);
        MemoryRegion *mr_ic = g_new0(MemoryRegion, 1);
        char iname[32];
        snprintf(iname, sizeof(iname), "mtk-i2c%zu", i);
        memory_region_init_io(mr_ic, NULL, &mtk_i2c_ops, ic, iname, 0x1000);
        memory_region_add_subregion(sysmem, i2c_devs[i].base, mr_ic);
        vmstate_register_any(NULL, &vmstate_mtk_i2c, ic);
    }
}

static void mt6768_soc_register_types(void)
{
    type_register_static(&mtk_apuart_info);
}

type_init(mt6768_soc_register_types)
