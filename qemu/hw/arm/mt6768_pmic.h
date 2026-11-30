/*
 * MediaTek MT6768 PMIC Wrapper (MT6358), SSPM Mailboxes, EEM/PTPOD & DVFSP
 */

#ifndef HW_ARM_MT6768_PMIC_H
#define HW_ARM_MT6768_PMIC_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

void mt6768_pmic_init(MemoryRegion *sysmem, DeviceState *gic);
void mt6768_dvfsp_create(MemoryRegion *sysmem);

#endif /* HW_ARM_MT6768_PMIC_H */
