/*
 * MediaTek MT6768 Global Command Engine (GCE / CMDQ)
 *
 * Executes 64-bit CMDQ command buffers from guest RAM, translates subsys
 * register writes onto the system address space (dispsys/mmsys/ovl/rdma/dsi),
 * and signals per-thread completion IRQs.
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "migration/vmstate.h"
#include "exec/address-spaces.h"
#include "mt6768_cmdq.h"

#define MT6768_GCE_BASE         0x10238000
#define MT6768_GCE_SIZE         0x4000
#define MT6768_GCE_NUM_THREADS  24

/* Global registers */
#define GCE_CURR_IRQ_STATUS     0x004
#define GCE_GCTL_VALUE          0x030
#define GCE_THR_SLOT_CYCLES     0x040

/* Per-thread register block: 0x100 + tid * 0x80 */
#define GCE_THR_BASE            0x100
#define GCE_THR_STRIDE          0x080
#define GCE_THR_WARM_RESET      0x00
#define GCE_THR_ENABLE_TASK     0x04
#define GCE_THR_SUSPEND_TASK    0x08
#define GCE_THR_CURR_STATUS     0x0c
#define GCE_THR_IRQ_STATUS      0x10
#define GCE_THR_IRQ_ENABLE      0x14
#define GCE_THR_CURR_ADDR       0x20
#define GCE_THR_END_ADDR        0x24
#define GCE_THR_WAIT_TOKEN      0x28
#define GCE_THR_CFG             0x2c
#define GCE_THR_INST_CYCLES     0x40
#define GCE_THR_INST_THRESX     0x44

/* CMDQ opcodes (top byte of high 32-bit word) */
#define CMDQ_CODE_MASK          0x02
#define CMDQ_CODE_MOVE          0x02
#define CMDQ_CODE_READ          0x01
#define CMDQ_CODE_WRITE         0x04
#define CMDQ_CODE_POLL          0x08
#define CMDQ_CODE_JUMP          0x10
#define CMDQ_CODE_WFE           0x20
#define CMDQ_CODE_EOC           0x40
#define CMDQ_CODE_READ_S        0x80
#define CMDQ_CODE_WRITE_S       0x90
#define CMDQ_CODE_WRITE_S_MASK  0x91
#define CMDQ_CODE_LOGIC         0xa0
#define CMDQ_CODE_JUMP_C_ABS    0xb0
#define CMDQ_CODE_JUMP_C_REL    0xb1

/* MT6768 subsys ID -> physical MMIO base (from boot_dtb_0.dts gce@10238000) */
static const hwaddr mt6768_gce_subsys[32] = {
    [0x00] = 0x13000000, /* g3d_config_base */
    [0x01] = 0x14000000, /* mmsys_config / ovl0 / rdma0 / wdma0 / color0 */
    [0x02] = 0x14010000, /* ccorr0 / aal0 / gamma0 / dither0 / dsi0 / mm_mutex */
    [0x03] = 0x14020000, /* mm_na_base */
    [0x04] = 0x15020000, /* imgsys_base */
    [0x05] = 0x18800000, /* vdec_gcon_base */
    [0x06] = 0x18810000, /* venc_gcon_base */
    [0x07] = 0x18820000, /* conn_peri_base */
    [0x08] = 0x18830000, /* topckgen_base */
    [0x09] = 0x18840000, /* kp_base */
    [0x0a] = 0x10000000, /* scp_sram_base / topckgen / infracfg */
    [0x0b] = 0x10010000, /* infra_na3_base */
    [0x0c] = 0x10020000, /* infra_na4_base */
    [0x0d] = 0x10030000, /* scp_base */
    [0x0e] = 0x10040000, /* mcucfg_base */
    [0x0f] = 0x10050000, /* gcpu_base */
    [0x10] = 0x10200000, /* usb0_base / gce */
    [0x11] = 0x10280000, /* usb_sif_base */
    [0x12] = 0x17000000, /* audio_base */
    [0x13] = 0x17010000, /* vdec_base */
    [0x14] = 0x17020000, /* msdc2_base */
    [0x15] = 0x17030000, /* vdec1_base */
    [0x16] = 0x18000000, /* msdc3_base */
    [0x17] = 0x18010000, /* ap_dma_base */
    [0x18] = 0x18020000, /* gce_base */
    [0x19] = 0x18040000, /* vdec2_base */
    [0x1a] = 0x18050000, /* vdec3_base */
    [0x1b] = 0x18080000, /* camsys_base */
    [0x1c] = 0x180a0000, /* camsys1_base */
    [0x1d] = 0x180b0000, /* camsys2_base */
};

typedef struct {
    uint32_t enable;
    uint32_t suspend;
    uint32_t irq_status;
    uint32_t irq_enable;
    uint32_t curr_addr;
    uint32_t end_addr;
    uint32_t wait_token;
    uint32_t cfg;
    uint32_t inst_cycles;
    uint32_t inst_thresx;
    uint32_t mask_val;
    bool has_mask;
    uint32_t spr[4]; /* Per-thread Special Purpose Registers (SPR0..3) */
} MtkGceThread;

typedef struct {
    MtkGceThread thr[MT6768_GCE_NUM_THREADS];
    uint32_t gctl;
    uint32_t slot_cycles;
    uint32_t misc[0x40];
    uint32_t gpr[16];    /* Global 32-bit GPRs R0..R15 (paired as 64-bit P0..P7) */
    uint32_t cpr[2048];  /* Common Purpose Registers (0x8000..0x87ff) */
    uint8_t events[1024];
    qemu_irq irq;
} MtkCmdqState;

static uint32_t mtk_cmdq_reg_read(MtkCmdqState *s, MtkGceThread *t, uint16_t idx)
{
    if (idx < 4) {
        return t->spr[idx];
    }
    if (idx >= 0x8000 && idx < 0x8800) {
        return s->cpr[idx - 0x8000];
    }
    if (idx == 56) { /* CMDQ_TPR_ID: 26 MHz timer */
        return (uint32_t)((qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) * 26ULL) / 1000ULL);
    }
    if (idx < 16) {
        return s->gpr[idx];
    }
    if (idx >= 0x10 && idx < 0x18) {
        return s->gpr[(idx - 0x10) * 2];
    }
    return 0;
}

static void mtk_cmdq_reg_write(MtkCmdqState *s, MtkGceThread *t, uint16_t idx,
                               uint32_t val)
{
    if (idx < 4) {
        t->spr[idx] = val;
    } else if (idx >= 0x8000 && idx < 0x8800) {
        s->cpr[idx - 0x8000] = val;
    } else if (idx < 16) {
        s->gpr[idx] = val;
    } else if (idx >= 0x10 && idx < 0x18) {
        s->gpr[(idx - 0x10) * 2] = val;
    }
}

static uint64_t mtk_cmdq_gpr64_read(MtkCmdqState *s, uint8_t reg)
{
    if (reg >= 0x10 && reg < 0x18) {
        unsigned r = (reg - 0x10) * 2;
        return (uint64_t)s->gpr[r] | ((uint64_t)s->gpr[r + 1] << 32);
    }
    return s->gpr[reg & 15];
}

static void mtk_cmdq_pa_write(hwaddr pa, uint32_t val, bool masked,
                              uint32_t mask_arg)
{
    if (pa == 0) {
        return;
    }
    if (masked) {
        /* CMDQ MASK instruction passes ~mask; bit=0 in mask_arg means write */
        uint32_t wmask = ~mask_arg;
        uint32_t cur = address_space_ldl_le(&address_space_memory, pa,
                                            MEMTXATTRS_UNSPECIFIED, NULL);
        val = (cur & ~wmask) | (val & wmask);
    }
    address_space_stl_le(&address_space_memory, pa, val,
                         MEMTXATTRS_UNSPECIFIED, NULL);
}

static uint32_t mtk_cmdq_pa_read(hwaddr pa)
{
    if (pa == 0) {
        return 0;
    }
    return address_space_ldl_le(&address_space_memory, pa,
                                MEMTXATTRS_UNSPECIFIED, NULL);
}

static void mtk_cmdq_update_irq(MtkCmdqState *s)
{
    bool pending = false;
    for (int i = 0; i < MT6768_GCE_NUM_THREADS; i++) {
        if (s->thr[i].irq_status & s->thr[i].irq_enable) {
            pending = true;
            break;
        }
    }
    qemu_set_irq(s->irq, pending ? 1 : 0);
}

static void mtk_cmdq_mmio_write(uint8_t subsys, uint16_t offset, uint32_t val,
                                bool masked, uint32_t mask_arg)
{
    if (subsys >= ARRAY_SIZE(mt6768_gce_subsys) || !mt6768_gce_subsys[subsys]) {
        return;
    }
    hwaddr pa = mt6768_gce_subsys[subsys] + (offset & ~3u);
    mtk_cmdq_pa_write(pa, val, masked, mask_arg);
}

static void mtk_cmdq_run_thread(MtkCmdqState *s, int tid)
{
    MtkGceThread *t = &s->thr[tid];
    if (!t->enable || (t->suspend & 1)) {
        return;
    }
    if (t->curr_addr == 0 || t->curr_addr == t->end_addr) {
        return;
    }

    int steps = 0;
    const int max_steps = 8192;
    while (t->enable && !(t->suspend & 1) && t->curr_addr != t->end_addr &&
           steps++ < max_steps) {
        uint64_t inst = address_space_ldq_le(&address_space_memory,
                                             t->curr_addr,
                                             MEMTXATTRS_UNSPECIFIED, NULL);
        uint32_t lo = (uint32_t)inst;
        uint32_t hi = (uint32_t)(inst >> 32);
        uint16_t arg_c = lo & 0xffffu;
        uint16_t arg_b = (lo >> 16) & 0xffffu;
        uint16_t arg_a = hi & 0xffffu;
        uint8_t  s_op = (hi >> 16) & 0x1fu;
        bool     arg_c_type = (hi >> 21) & 1u;
        bool     arg_b_type = (hi >> 22) & 1u;
        bool     arg_a_type = (hi >> 23) & 1u;
        uint8_t  op = (hi >> 24) & 0xffu;
        uint32_t next_pc = t->curr_addr + 8;

        switch (op) {
        case CMDQ_CODE_MOVE: { /* 0x02: MASK when s_op==0 && arg_a==0 && !arg_a_type */
            if (!arg_a_type && s_op == 0 && arg_a == 0) {
                t->mask_val = lo;
                t->has_mask = true;
            } else if (s_op >= 0x10 && s_op < 0x18) {
                unsigned r = (s_op - 0x10) * 2;
                s->gpr[r] = lo;
                s->gpr[r + 1] = arg_a;
            } else {
                s->gpr[s_op & 15] = lo;
            }
            break;
        }

        case CMDQ_CODE_READ: { /* 0x01: legacy GPR read */
            hwaddr pa = 0;
            if (arg_a_type) {
                pa = mtk_cmdq_gpr64_read(s, s_op);
            } else if (s_op < ARRAY_SIZE(mt6768_gce_subsys) &&
                       mt6768_gce_subsys[s_op]) {
                pa = mt6768_gce_subsys[s_op] + (arg_a & ~3u);
            }
            uint32_t val = mtk_cmdq_pa_read(pa);
            if (arg_b_type) {
                s->gpr[arg_c & 15] = val;
            }
            break;
        }

        case CMDQ_CODE_WRITE: { /* 0x04: legacy MMIO or GPR-indirect RAM write */
            bool masked = (arg_a & 1) && t->has_mask;
            uint32_t val = arg_b_type ? s->gpr[arg_c & 15] : lo;
            if (arg_a_type) {
                hwaddr pa = mtk_cmdq_gpr64_read(s, s_op);
                mtk_cmdq_pa_write(pa, val, masked, t->mask_val);
            } else {
                mtk_cmdq_mmio_write(s_op, arg_a & ~1u, val, masked, t->mask_val);
            }
            t->has_mask = false;
            break;
        }

        case CMDQ_CODE_READ_S: { /* 0x80: GCE v3 read to SPR/CPR */
            hwaddr pa = 0;
            if (arg_b_type) {
                pa = mtk_cmdq_reg_read(s, t, arg_b);
            } else if (arg_b & 0x2) {
                /* CMDQ_ADDR_LOW_BIT: s_op holds SPR with PA[47:16], arg_b has PA[15:0]|2 */
                pa = ((hwaddr)mtk_cmdq_reg_read(s, t, s_op) << 16) | (arg_b & ~3u);
            } else if (s_op < ARRAY_SIZE(mt6768_gce_subsys) &&
                       mt6768_gce_subsys[s_op]) {
                pa = mt6768_gce_subsys[s_op] + (arg_b & ~3u);
            }
            uint32_t val = mtk_cmdq_pa_read(pa);
            mtk_cmdq_reg_write(s, t, arg_a, val);
            break;
        }

        case CMDQ_CODE_WRITE_S:
        case CMDQ_CODE_WRITE_S_MASK: { /* 0x90 / 0x91: GCE v3 write (MMIO or DRAM slot) */
            bool masked = (op == CMDQ_CODE_WRITE_S_MASK) && t->has_mask;
            uint32_t val = arg_b_type ? mtk_cmdq_reg_read(s, t, arg_b) : lo;
            hwaddr pa = 0;
            if (arg_a_type) {
                pa = mtk_cmdq_reg_read(s, t, arg_a);
            } else if (arg_a & 0x2) {
                /* CMDQ_ADDR_LOW_BIT: s_op holds SPR with PA[47:16], arg_a has PA[15:0]|2 */
                pa = ((hwaddr)mtk_cmdq_reg_read(s, t, s_op) << 16) | (arg_a & ~3u);
            } else if (s_op < ARRAY_SIZE(mt6768_gce_subsys) &&
                       mt6768_gce_subsys[s_op]) {
                pa = mt6768_gce_subsys[s_op] + (arg_a & ~3u);
            }
            mtk_cmdq_pa_write(pa, val, masked, t->mask_val);
            t->has_mask = false;
            break;
        }

        case CMDQ_CODE_LOGIC: { /* 0xa0: GCE v3 assign / ALU into SPR/CPR */
            uint32_t res = 0;
            if (s_op == 0 && !arg_b_type && !arg_c_type) {
                /* CMDQ_LOGIC_ASSIGN with 32-bit immediate */
                res = lo;
            } else {
                uint32_t lhs = arg_b_type ? mtk_cmdq_reg_read(s, t, arg_b) : arg_b;
                uint32_t rhs = arg_c_type ? mtk_cmdq_reg_read(s, t, arg_c) : arg_c;
                switch (s_op) {
                case 0:  res = lhs; break;
                case 1:  res = lhs + rhs; break;
                case 2:  res = lhs - rhs; break;
                case 3:  res = lhs * rhs; break;
                case 8:  res = lhs ^ rhs; break;
                case 9:  res = ~lhs; break;
                case 10: res = lhs | rhs; break;
                case 11: res = lhs & rhs; break;
                case 12: res = lhs << (rhs & 31u); break;
                case 13: res = lhs >> (rhs & 31u); break;
                default: res = lo; break;
                }
            }
            mtk_cmdq_reg_write(s, t, arg_a, res);
            break;
        }

        case CMDQ_CODE_JUMP: { /* 0x10 */
            if (hi & 1) {
                /* Absolute jump to PA (shift=0 on MT6768) */
                next_pc = lo;
            } else {
                /* Relative jump in bytes */
                next_pc = t->curr_addr + (int32_t)lo;
            }
            break;
        }

        case CMDQ_CODE_JUMP_C_ABS:
        case CMDQ_CODE_JUMP_C_REL: { /* 0xb0 / 0xb1: conditional jump */
            uint32_t lhs = arg_b_type ? mtk_cmdq_reg_read(s, t, arg_b) : arg_b;
            uint32_t rhs = arg_c_type ? mtk_cmdq_reg_read(s, t, arg_c) : arg_c;
            bool take = false;
            switch (s_op) {
            case 0: take = (lhs == rhs); break;
            case 1: take = (lhs != rhs); break;
            case 2: take = (lhs >= rhs); break;
            case 3: take = (lhs <= rhs); break;
            case 4: take = (lhs > rhs); break;
            case 5: take = (lhs < rhs); break;
            default: break;
            }
            if (take) {
                uint32_t target = arg_a_type ? mtk_cmdq_reg_read(s, t, arg_a) : arg_a;
                if (op == CMDQ_CODE_JUMP_C_ABS) {
                    next_pc = target;
                } else {
                    next_pc = t->curr_addr + (int32_t)target;
                }
            }
            break;
        }

        case CMDQ_CODE_WFE: { /* 0x20: wait/clear/set event */
            uint16_t ev = hi & 0x3ff;
            bool update = (lo >> 31) & 1;
            uint8_t update_val = (lo >> 16) & 1;
            if (update) {
                s->events[ev] = update_val;
            }
            break;
        }

        case CMDQ_CODE_EOC: { /* 0x40: End Of Command */
            if (lo & 1) { /* CMDQ_EOC_IRQ_EN */
                t->irq_status |= 0x1;
            }
            break;
        }

        case CMDQ_CODE_POLL:
        default:
            break;
        }

        t->curr_addr = next_pc;
        if (next_pc == 0) {
            break;
        }
    }

    mtk_cmdq_update_irq(s);
}

static uint64_t mtk_cmdq_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkCmdqState *s = opaque;

    if (addr == GCE_CURR_IRQ_STATUS) {
        /* Active-low bitmask: 0 means IRQ pending on that thread */
        uint32_t active = 0;
        for (int i = 0; i < MT6768_GCE_NUM_THREADS; i++) {
            if (s->thr[i].irq_status & s->thr[i].irq_enable) {
                active |= (1u << i);
            }
        }
        return ~active;
    }
    if (addr == GCE_GCTL_VALUE) {
        return s->gctl;
    }
    if (addr == GCE_THR_SLOT_CYCLES) {
        return s->slot_cycles;
    }
    if (addr < GCE_THR_BASE) {
        return s->misc[addr >> 2];
    }

    hwaddr rel = addr - GCE_THR_BASE;
    unsigned tid = rel / GCE_THR_STRIDE;
    unsigned reg = rel % GCE_THR_STRIDE;
    if (tid >= MT6768_GCE_NUM_THREADS) {
        return 0;
    }
    MtkGceThread *t = &s->thr[tid];
    switch (reg) {
    case GCE_THR_WARM_RESET:   return 0; /* Always reset-complete */
    case GCE_THR_ENABLE_TASK:  return t->enable;
    case GCE_THR_SUSPEND_TASK: return t->suspend;
    case GCE_THR_CURR_STATUS:  return (t->suspend & 1) ? 0x2 : 0x0; /* bit1=SUSPENDED */
    case GCE_THR_IRQ_STATUS:   return t->irq_status;
    case GCE_THR_IRQ_ENABLE:   return t->irq_enable;
    case GCE_THR_CURR_ADDR:    return t->curr_addr;
    case GCE_THR_END_ADDR:     return t->end_addr;
    case GCE_THR_WAIT_TOKEN:   return t->wait_token;
    case GCE_THR_CFG:          return t->cfg;
    case GCE_THR_INST_CYCLES:  return t->inst_cycles;
    case GCE_THR_INST_THRESX:  return t->inst_thresx;
    default:                   return 0;
    }
}

static void mtk_cmdq_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    MtkCmdqState *s = opaque;
    uint32_t v = (uint32_t)val;

    if (addr == GCE_GCTL_VALUE) {
        s->gctl = v;
        return;
    }
    if (addr == GCE_THR_SLOT_CYCLES) {
        s->slot_cycles = v;
        return;
    }
    if (addr < GCE_THR_BASE) {
        s->misc[addr >> 2] = v;
        return;
    }

    hwaddr rel = addr - GCE_THR_BASE;
    unsigned tid = rel / GCE_THR_STRIDE;
    unsigned reg = rel % GCE_THR_STRIDE;
    if (tid >= MT6768_GCE_NUM_THREADS) {
        return;
    }
    MtkGceThread *t = &s->thr[tid];

    switch (reg) {
    case GCE_THR_WARM_RESET:
        if (v & 1) {
            t->enable = 0;
            t->suspend = 0;
            t->irq_status = 0;
            t->has_mask = false;
            mtk_cmdq_update_irq(s);
        }
        break;
    case GCE_THR_ENABLE_TASK:
        t->enable = v & 1;
        if (t->enable) {
            mtk_cmdq_run_thread(s, tid);
        }
        break;
    case GCE_THR_SUSPEND_TASK:
        t->suspend = v & 1;
        if (!t->suspend && t->enable) {
            mtk_cmdq_run_thread(s, tid);
        }
        break;
    case GCE_THR_IRQ_STATUS:
        /* MediaTek GCE writes ~irq_flag (write-0-to-clear) */
        t->irq_status &= v;
        mtk_cmdq_update_irq(s);
        break;
    case GCE_THR_IRQ_ENABLE:
        t->irq_enable = v;
        mtk_cmdq_update_irq(s);
        break;
    case GCE_THR_CURR_ADDR:
        t->curr_addr = v;
        break;
    case GCE_THR_END_ADDR:
        t->end_addr = v;
        if (t->enable && !(t->suspend & 1)) {
            mtk_cmdq_run_thread(s, tid);
        }
        break;
    case GCE_THR_WAIT_TOKEN:
        t->wait_token = v;
        break;
    case GCE_THR_CFG:
        t->cfg = v;
        break;
    case GCE_THR_INST_CYCLES:
        t->inst_cycles = v;
        break;
    case GCE_THR_INST_THRESX:
        t->inst_thresx = v;
        break;
    default:
        break;
    }
}

static const MemoryRegionOps mtk_cmdq_ops = {
    .read = mtk_cmdq_read,
    .write = mtk_cmdq_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
};

static const VMStateDescription vmstate_gce_thread = {
    .name = "mtk-gce-thread",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(enable, MtkGceThread),
        VMSTATE_UINT32(suspend, MtkGceThread),
        VMSTATE_UINT32(irq_status, MtkGceThread),
        VMSTATE_UINT32(irq_enable, MtkGceThread),
        VMSTATE_UINT32(curr_addr, MtkGceThread),
        VMSTATE_UINT32(end_addr, MtkGceThread),
        VMSTATE_UINT32(wait_token, MtkGceThread),
        VMSTATE_UINT32(cfg, MtkGceThread),
        VMSTATE_UINT32(inst_cycles, MtkGceThread),
        VMSTATE_UINT32(inst_thresx, MtkGceThread),
        VMSTATE_UINT32(mask_val, MtkGceThread),
        VMSTATE_BOOL(has_mask, MtkGceThread),
        VMSTATE_UINT32_ARRAY(spr, MtkGceThread, 4),
        VMSTATE_END_OF_LIST()
    }
};

static int mtk_cmdq_post_load(void *opaque, int version_id)
{
    mtk_cmdq_update_irq(opaque);
    return 0;
}

static const VMStateDescription vmstate_mtk_cmdq = {
    .name = "mtk-gce-cmdq",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = mtk_cmdq_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_STRUCT_ARRAY(thr, MtkCmdqState, MT6768_GCE_NUM_THREADS, 1,
                             vmstate_gce_thread, MtkGceThread),
        VMSTATE_UINT32(gctl, MtkCmdqState),
        VMSTATE_UINT32(slot_cycles, MtkCmdqState),
        VMSTATE_UINT32_ARRAY(misc, MtkCmdqState, 0x40),
        VMSTATE_UINT32_ARRAY(gpr, MtkCmdqState, 16),
        VMSTATE_UINT32_ARRAY(cpr, MtkCmdqState, 2048),
        VMSTATE_UINT8_ARRAY(events, MtkCmdqState, 1024),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_cmdq_create(MemoryRegion *sysmem, qemu_irq irq)
{
    MtkCmdqState *s = g_new0(MtkCmdqState, 1);
    s->irq = irq;
    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_cmdq_ops, s, "mtk-gce-cmdq",
                          MT6768_GCE_SIZE);
    memory_region_add_subregion(sysmem, MT6768_GCE_BASE, mr);
    vmstate_register_any(NULL, &vmstate_mtk_cmdq, s);
}
