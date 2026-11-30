/*
 * ARM Mali-G52 MC2 (Bifrost r32p1, GPU_ID 0x72120000) for MediaTek MT6768
 *
 * Base: 0x13040000 (size 0x4000)
 * IRQs: GPU=0x112, MMU=0x113, JOB=0x114, EVENT=0x115, PWR=0x116
 */

#ifndef HW_ARM_MT6768_MALI_H
#define HW_ARM_MT6768_MALI_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

void mt6768_mali_init(MemoryRegion *sysmem, DeviceState *gic);

#endif /* HW_ARM_MT6768_MALI_H */
