/*
 * MediaTek MT6768 PMIC Wrapper (MT6358), SSPM Mailboxes, EEM/PTPOD & DVFSP
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "mt6768_soc.h"
#include "mt6768_pmic.h"

#define MT6768_PWRAP_BASE       0x1000d000
#define MT6768_EEM_BASE         0x1100b000
#define MT6768_DVFSP_BASE       0x00110800
#define MT6768_IRQ_EEM          0x8e
#define MT6768_IRQ_SSPM_BASE    0xda

/* =========================================================================
 * MediaTek MT6768 PMIC Wrapper (0x1000d000) + MT6358 PMIC (16-bit reg space)
 * ========================================================================= */
typedef struct {
    uint32_t regs[0x400];
    uint16_t pmic_regs[0x8000]; /* 64 KiB PMIC address space (word-aligned) */
    uint32_t wacs2_fsm;         /* 0 = IDLE, 6 = WFVLDCLR */
    uint16_t wacs2_rdata;
} MtkPwrapState;

static void mtk_pmic_write_reg(MtkPwrapState *s, uint16_t addr, uint16_t wdata)
{
    if ((addr >> 1) >= ARRAY_SIZE(s->pmic_regs)) {
        return;
    }
    s->pmic_regs[addr >> 1] = wdata;

    /* MT6358 Fuel Gauge (FGADC_CON0=0x0d00): mirror SW latch trigger -> CON1[15] ready */
    if (addr == 0x0d00) {
        if (wdata & 0x6000) { /* FG_SW_READ_PRE / FG_SW_CLEAR */
            s->pmic_regs[0x0d02 >> 1] |= 0x8000; /* FG_LATCHDATA_ST = ready */
        } else {
            s->pmic_regs[0x0d02 >> 1] &= ~0x8000;
        }
    }

    /* Mirror MT6358 buck/VSRAM VOSEL -> DA_VOSEL and EN -> DA_EN status regs */
    static const struct { uint16_t src, dst; uint8_t shift; } mirrors[] = {
        { 0x13a6, 0x139e, 0 }, /* VPROC11 */
        { 0x1426, 0x141e, 0 }, /* VPROC12 */
        { 0x14aa, 0x149e, 0 }, /* VCORE */
        { 0x1526, 0x151e, 0 }, /* VGPU */
        { 0x15a6, 0x159e, 0 }, /* VMODEM */
        { 0x1626, 0x161e, 0 }, /* VDRAM1 */
        { 0x16ae, 0x169e, 0 }, /* VS1 */
        { 0x172e, 0x171e, 0 }, /* VS2 */
        { 0x1bee, 0x1b60, 8 }, /* VSRAM_PROC11 */
        { 0x1bf0, 0x1ba2, 8 }, /* VSRAM_PROC12 */
        { 0x1bf2, 0x1bc0, 8 }, /* VSRAM_OTHERS */
        { 0x1bf4, 0x1be2, 8 }, /* VSRAM_GPU */
        { 0x1388, 0x13a0, 0 }, { 0x1408, 0x1420, 0 },
        { 0x1488, 0x14a0, 0 }, { 0x1508, 0x1520, 0 },
        { 0x1588, 0x15a0, 0 }, { 0x1608, 0x1620, 0 },
        { 0x1688, 0x16a0, 0 }, { 0x1708, 0x1720, 0 },
        { 0x1b46, 0x1b62, 0 }, { 0x1b88, 0x1ba4, 0 },
        { 0x1ba6, 0x1bc2, 0 }, { 0x1bc8, 0x1be4, 0 },
    };
    for (size_t i = 0; i < ARRAY_SIZE(mirrors); i++) {
        if (addr == mirrors[i].src) {
            if (mirrors[i].shift) {
                uint16_t cur = s->pmic_regs[mirrors[i].dst >> 1];
                cur = (cur & ~(0x7fu << mirrors[i].shift)) |
                      ((wdata & 0x7fu) << mirrors[i].shift);
                s->pmic_regs[mirrors[i].dst >> 1] = cur;
            } else {
                s->pmic_regs[mirrors[i].dst >> 1] = wdata;
            }
            break;
        }
    }
}

static uint64_t mtk_pwrap_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkPwrapState *s = opaque;
    uint32_t v = 0;
    if (addr == 0xc24) { /* WACS2_RDATA: bit 22 = INIT_DONE0, bits 18:16 = FSM */
        v = (1u << 22) | (s->wacs2_fsm << 16) | s->wacs2_rdata;
    } else if (addr < sizeof(s->regs)) {
        v = s->regs[addr >> 2];
    }
    mt6768_poll_check("mtk-pwrap", addr, v);
    return v;
}

static void mtk_pwrap_write(void *opaque, hwaddr addr, uint64_t val,
                            unsigned size)
{
    MtkPwrapState *s = opaque;
    uint32_t v = (uint32_t)val;
    if (addr == 0xc20) { /* WACS2_CMD */
        bool is_write = (v >> 31) & 1;
        uint16_t pmic_addr = ((v >> 16) & 0x7fff) << 1;
        uint16_t wdata = v & 0xffff;
        if (is_write) {
            mtk_pmic_write_reg(s, pmic_addr, wdata);
            s->wacs2_fsm = 0; /* IDLE */
        } else {
            s->wacs2_rdata = s->pmic_regs[pmic_addr >> 1];
            s->wacs2_fsm = 6; /* WFVLDCLR */
        }
        return;
    }
    if (addr == 0xc28) { /* WACS2_VLDCLR */
        if (v & 1) {
            s->wacs2_fsm = 0; /* IDLE */
        }
        return;
    }
    if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_pwrap_ops = {
    .read = mtk_pwrap_read,
    .write = mtk_pwrap_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * MediaTek MT6768 SSPM Mailbox IN/OUT IRQ controller (0x10451000 + m*0x10000)
 * ========================================================================= */
typedef struct {
    int mbox_id;
    uint32_t out_irq;
    qemu_irq irq;
    MtkScratchState *mbox;
    MtkPwrapState *pwrap;
} MtkSspmMboxCtrlState;

static uint64_t mtk_sspm_ctrl_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkSspmMboxCtrlState *s = opaque;
    if (addr == 0x04) { /* OUT_IRQ */
        return s->out_irq;
    }
    return 0;
}

static void mtk_sspm_handle_ipi(MtkSspmMboxCtrlState *s, uint32_t irq_bits)
{
    static const uint8_t mb0_offs[6] = { 0, 3, 7, 11, 15, 24 };
    static const uint8_t mb1_offs[7] = { 0, 2, 10, 15, 22, 26, 30 };

    if (!s->mbox) {
        return;
    }
    if (s->mbox_id == 0) {
        for (int bit = 0; bit < 6; bit++) {
            if (irq_bits & (1u << bit)) {
                s->mbox->regs[mb0_offs[bit]] = 0;
            }
        }
    } else if (s->mbox_id == 1) {
        for (int bit = 0; bit < 7; bit++) {
            if (!(irq_bits & (1u << bit))) {
                continue;
            }
            uint32_t off = mb1_offs[bit];
            if (bit == 2 && s->pwrap) { /* IPI_ID_PMIC (slot 10..14) */
                uint32_t cmd = s->mbox->regs[off];
                uint32_t reg = s->mbox->regs[off + 1];
                if (cmd == 0x201) { /* MAIN_PMIC_WRITE_REGISTER */
                    uint32_t val = s->mbox->regs[off + 2];
                    uint32_t mask = s->mbox->regs[off + 3];
                    uint32_t shift = s->mbox->regs[off + 4];
                    if ((reg >> 1) < ARRAY_SIZE(s->pwrap->pmic_regs)) {
                        uint16_t cur = s->pwrap->pmic_regs[reg >> 1];
                        cur = (cur & ~((mask & 0xffffu) << shift)) |
                              ((val & mask) << shift);
                        mtk_pmic_write_reg(s->pwrap, (uint16_t)reg, cur);
                    }
                    s->mbox->regs[off] = 0;
                } else if (cmd == 0x202) { /* MAIN_PMIC_READ_REGISTER */
                    uint32_t mask = s->mbox->regs[off + 2];
                    uint32_t shift = s->mbox->regs[off + 3];
                    uint16_t cur = 0;
                    if ((reg >> 1) < ARRAY_SIZE(s->pwrap->pmic_regs)) {
                        cur = s->pwrap->pmic_regs[reg >> 1];
                    }
                    s->mbox->regs[off] = 0;
                    s->mbox->regs[off + 1] = (cur >> shift) & mask;
                } else {
                    s->mbox->regs[off] = 0;
                }
            } else {
                s->mbox->regs[off] = 0;
            }
        }
    }
}

static void mtk_sspm_ctrl_write(void *opaque, hwaddr addr, uint64_t val,
                                unsigned size)
{
    MtkSspmMboxCtrlState *s = opaque;
    uint32_t v = (uint32_t)val;
    if (addr == 0x00 && v) { /* IN_IRQ */
        mtk_sspm_handle_ipi(s, v);
        s->out_irq |= v;
        qemu_set_irq(s->irq, 1);
    } else if (addr == 0x04) { /* OUT_IRQ (W1C) */
        s->out_irq &= ~v;
        if (!s->out_irq) {
            qemu_set_irq(s->irq, 0);
        }
    }
}

static const MemoryRegionOps mtk_sspm_ctrl_ops = {
    .read = mtk_sspm_ctrl_read,
    .write = mtk_sspm_ctrl_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * MediaTek MT6768 EEM/PTPOD FSM (0x1100b000, SPI 0x8e)
 * ========================================================================= */
typedef struct {
    uint32_t regs[0x400];
    uint32_t coresel;
    uint32_t eemen[8];
    uint32_t eemintsts[8];
    uint32_t pending_mask;
    qemu_irq irq;
} MtkEemState;

static uint64_t mtk_eem_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkEemState *s = opaque;
    uint32_t bank = s->coresel & 7;
    if (addr == 0xf00) {
        return s->coresel;
    }
    if (addr == 0xf08) {
        return ~s->pending_mask;
    }
    if (addr == 0xc38) {
        return s->eemen[bank];
    }
    if (addr == 0xc54) {
        return s->eemintsts[bank];
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_eem_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
    MtkEemState *s = opaque;
    uint32_t v = (uint32_t)val;
    uint32_t bank = s->coresel & 7;
    if (addr == 0xf00) {
        s->coresel = v;
    } else if (addr == 0xc38) {
        qemu_log_mask(LOG_UNIMP, "mtk-eem: bank=%u EEMEN=0x%x\n", bank, v);
        s->eemen[bank] = v;
        if ((v & 0x7) == 0x1 || (v & 0x7) == 0x5) { /* INIT01 or INIT02 */
            s->eemintsts[bank] = 0x1;
            s->pending_mask |= (1u << bank);
            qemu_set_irq(s->irq, 1);
        }
    } else if (addr == 0xc54) {
        s->eemintsts[bank] &= ~v;
        if (s->eemintsts[bank] == 0) {
            s->pending_mask &= ~(1u << bank);
            if (!s->pending_mask) {
                qemu_set_irq(s->irq, 0);
            }
        }
    } else if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_eem_ops = {
    .read = mtk_eem_read,
    .write = mtk_eem_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * MediaTek MT6768 CPU-DVFS CSRAM (0x00110800, 0x1400)
 * ========================================================================= */
typedef struct {
    uint32_t regs[0x1400 >> 2];
} MtkDvfspState;

static uint64_t mtk_dvfsp_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkDvfspState *s = opaque;
    if (addr >= 0x32c && addr <= 0x338) { /* OFFS_CUR_VPROC_S: 0.80V */
        uint32_t v = s->regs[addr >> 2];
        return v ? v : 80000;
    }
    if (addr == 0x11dc) { /* OFFS_VPROC_CHANGE_ACK */
        return 1;
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_dvfsp_write(void *opaque, hwaddr addr, uint64_t val,
                            unsigned size)
{
    MtkDvfspState *s = opaque;
    if (addr < sizeof(s->regs)) {
        s->regs[addr >> 2] = (uint32_t)val;
    }
}

static const MemoryRegionOps mtk_dvfsp_ops = {
    .read = mtk_dvfsp_read,
    .write = mtk_dvfsp_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

void mt6768_dvfsp_create(MemoryRegion *sysmem)
{
    MtkDvfspState *dvfsp = g_new0(MtkDvfspState, 1);
    MemoryRegion *mr_dvfsp = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_dvfsp, NULL, &mtk_dvfsp_ops, dvfsp,
                          "mtk-dvfsp-csram", 0x1400);
    memory_region_add_subregion_overlap(sysmem, MT6768_DVFSP_BASE, mr_dvfsp, 1);
}

static const VMStateDescription vmstate_mtk_pwrap = {
    .name = "mtk-pwrap",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkPwrapState, 0x400),
        VMSTATE_UINT16_ARRAY(pmic_regs, MtkPwrapState, 0x8000),
        VMSTATE_UINT32(wacs2_fsm, MtkPwrapState),
        VMSTATE_UINT16(wacs2_rdata, MtkPwrapState),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_sspm_ctrl = {
    .name = "mtk-sspm-ctrl",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(out_irq, MtkSspmMboxCtrlState),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_mtk_eem = {
    .name = "mtk-eem",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkEemState, 0x400),
        VMSTATE_UINT32(coresel, MtkEemState),
        VMSTATE_UINT32_ARRAY(eemen, MtkEemState, 8),
        VMSTATE_UINT32_ARRAY(eemintsts, MtkEemState, 8),
        VMSTATE_UINT32(pending_mask, MtkEemState),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_pmic_init(MemoryRegion *sysmem, DeviceState *gic)
{
    /* PMIC Wrapper + MT6358 PMIC */
    MtkPwrapState *pw = g_new0(MtkPwrapState, 1);
    pw->regs[0x090 >> 2] = 1;
    pw->regs[0x098 >> 2] = 1;
    pw->regs[0x09c >> 2] = 1;
    pw->regs[0x0a0 >> 2] = 1; /* PWRAP_INIT_DONE2 */
    pw->regs[0x0a8 >> 2] = 1;
    pw->pmic_regs[0x0008 >> 1] = 0x5820; /* MT6358_HWCID */
    pw->pmic_regs[0x000a >> 1] = 0x5820; /* MT6358_SWCID */
    mtk_pmic_write_reg(pw, 0x13a6, 0x30); /* VPROC11 = 0.80V */
    mtk_pmic_write_reg(pw, 0x1426, 0x30); /* VPROC12 = 0.80V */
    mtk_pmic_write_reg(pw, 0x14aa, 0x30); /* VCORE   = 0.80V */
    mtk_pmic_write_reg(pw, 0x1526, 0x30); /* VGPU    = 0.80V */
    mtk_pmic_write_reg(pw, 0x15a6, 0x30); /* VMODEM  = 0.80V */
    mtk_pmic_write_reg(pw, 0x1388, 1);
    mtk_pmic_write_reg(pw, 0x1408, 1);
    mtk_pmic_write_reg(pw, 0x1488, 1);
    mtk_pmic_write_reg(pw, 0x1508, 1);
    pw->pmic_regs[0x1e4c >> 1] = 0x0a00; /* MT6358_VMC_ANA_CON0 = 3.0V */
    for (uint32_t r = 0x1088; r <= 0x1116; r += 2) {
        pw->pmic_regs[r >> 1] = 0x8400; /* AUXADC RDY + room temp */
    }
    /* Healthy Li-Ion battery (~4.15V -> ~90% SOC) so healthd never powers off */
    pw->pmic_regs[0x1088 >> 1] = 0xe25d; /* AUXADC_ADC0 (BATADC): 0x625d => ~4150 mV */
    pw->pmic_regs[0x108a >> 1] = 0xe25d; /* AUXADC_ADC1 (ISENSE): ~4150 mV */
    pw->pmic_regs[0x0d02 >> 1] = 0x8000; /* FGADC_CON1: FG_LATCHDATA_ST ready */
    MemoryRegion *mr_pw = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_pw, NULL, &mtk_pwrap_ops, pw, "mtk-pwrap", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_PWRAP_BASE, mr_pw);
    vmstate_register_any(NULL, &vmstate_mtk_pwrap, pw);

    /* SSPM mailboxes (pre-populated with SSPM firmware IPI slot magics) */
    mt6768_add_scratch(sysmem, "mtk-sspm-cfg", 0x10440000, 0x10000);
    MtkScratchState *mbs[5];
    mbs[0] = mt6768_add_scratch(sysmem, "mtk-sspm-mb0", 0x10450000, 0x1000);
    mbs[1] = mt6768_add_scratch(sysmem, "mtk-sspm-mb1", 0x10460000, 0x1000);
    mbs[2] = mt6768_add_scratch(sysmem, "mtk-sspm-mb2", 0x10470000, 0x1000);
    mbs[3] = mt6768_add_scratch(sysmem, "mtk-sspm-mb3", 0x10480000, 0x1000);
    mbs[4] = mt6768_add_scratch(sysmem, "mtk-sspm-mb4", 0x10490000, 0x1000);
    for (int m = 0; m < 5; m++) {
        MtkSspmMboxCtrlState *mc = g_new0(MtkSspmMboxCtrlState, 1);
        mc->mbox_id = m;
        mc->mbox = mbs[m];
        mc->pwrap = pw;
        mc->irq = qdev_get_gpio_in(gic, MT6768_IRQ_SSPM_BASE + m);
        MemoryRegion *mr_mc = g_new0(MemoryRegion, 1);
        char mname[32];
        snprintf(mname, sizeof(mname), "mtk-sspm-ctrl%d", m);
        memory_region_init_io(mr_mc, NULL, &mtk_sspm_ctrl_ops, mc,
                              mname, 0x1000);
        memory_region_add_subregion(sysmem, 0x10451000 + m * 0x10000, mr_mc);
        vmstate_register_any(NULL, &vmstate_mtk_sspm_ctrl, mc);
    }
    /* mbox0: RX ids 0..5 */
    for (int i = 0; i <= 2; i++)   mbs[0]->regs[i] = 0x4d010003;
    for (int i = 3; i <= 6; i++)   mbs[0]->regs[i] = 0x4d010104;
    for (int i = 7; i <= 10; i++)  mbs[0]->regs[i] = 0x4d010204;
    for (int i = 11; i <= 14; i++) mbs[0]->regs[i] = 0x4d010304;
    for (int i = 15; i <= 23; i++) mbs[0]->regs[i] = 0x4d010409;
    for (int i = 24; i <= 26; i++) mbs[0]->regs[i] = 0x4d010503;
    /* mbox1: RX ids 6..12 */
    for (int i = 0; i <= 1; i++)   mbs[1]->regs[i] = 0x4d010602;
    for (int i = 2; i <= 9; i++)   mbs[1]->regs[i] = 0x4d010708;
    for (int i = 10; i <= 14; i++) mbs[1]->regs[i] = 0x4d010805;
    for (int i = 15; i <= 21; i++) mbs[1]->regs[i] = 0x4d010907;
    for (int i = 22; i <= 25; i++) mbs[1]->regs[i] = 0x4d010a04;
    for (int i = 26; i <= 29; i++) mbs[1]->regs[i] = 0x4d010b04;
    for (int i = 30; i <= 31; i++) mbs[1]->regs[i] = 0x4d010c02;
    /* mbox2: TX ids 0..3 */
    for (int i = 0; i <= 2; i++)   mbs[2]->regs[i] = 0x4d020003;
    for (int i = 3; i <= 6; i++)   mbs[2]->regs[i] = 0x4d020104;
    for (int i = 7; i <= 10; i++)  mbs[2]->regs[i] = 0x4d020204;
    for (int i = 11; i <= 14; i++) mbs[2]->regs[i] = 0x4d020304;

    /* EEM / PTPOD FSM */
    MtkEemState *eem = g_new0(MtkEemState, 1);
    eem->irq = qdev_get_gpio_in(gic, MT6768_IRQ_EEM);
    MemoryRegion *mr_eem = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_eem, NULL, &mtk_eem_ops, eem, "mtk-eem", 0x1000);
    memory_region_add_subregion(sysmem, MT6768_EEM_BASE, mr_eem);
    vmstate_register_any(NULL, &vmstate_mtk_eem, eem);
}
