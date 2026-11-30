/*
 * MediaTek MT6768 (Helio G85) SoC Peripherals
 *
 * APUART, Systimer, SPM (PSCI/power domains), INFRACFG_AO, I2C0..8,
 * M4U, ChipID, TRNG, Scratchpad MMIO, and Catch-all MMIO logger.
 */

#ifndef HW_ARM_MT6768_SOC_H
#define HW_ARM_MT6768_SOC_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

#define TYPE_MTK_APUART "mtk-apuart"

typedef struct MtkScratchState {
    const char *name;
    uint32_t *regs;
    uint32_t size;
} MtkScratchState;

void mt6768_poll_check(const char *name, hwaddr addr, uint32_t val);

MtkScratchState *mt6768_add_scratch(MemoryRegion *sysmem, const char *name,
                                    hwaddr base, uint32_t size);

void mt6768_soc_init(MemoryRegion *sysmem, DeviceState *gic, bool secure_mode);

/* Translate MediaTek M4U MVA (32-bit) to guest PA via M4U ARMv7 short-desc PT */
bool mt6768_m4u_translate(uint32_t mva, hwaddr *out_pa);

#endif /* HW_ARM_MT6768_SOC_H */
