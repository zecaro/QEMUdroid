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

/* Direct host pointer fast-path into MT6768 guest DRAM (0x40000000..+ram_size) */
extern uint8_t *mt6768_ram_host_base;
extern uint64_t mt6768_ram_host_size;

static inline uint8_t *mt6768_ram_direct_ptr(hwaddr pa, size_t len)
{
    if (likely(mt6768_ram_host_base != NULL && pa >= 0x40000000ULL)) {
        uint64_t off = pa - 0x40000000ULL;
        if (likely(off + len <= mt6768_ram_host_size && off + len >= off)) {
            return mt6768_ram_host_base + off;
        }
    }
    return NULL;
}

/* Translate MediaTek M4U MVA (32-bit) to guest PA via M4U ARMv7 short-desc PT */
bool mt6768_m4u_translate(uint32_t mva, hwaddr *out_pa);

#endif /* HW_ARM_MT6768_SOC_H */
