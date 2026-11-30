/*
 * MediaTek MT6768 Global Command Engine (GCE / CMDQ)
 *
 * Base: 0x10238000 (size 0x4000), SPI 0xaa
 */

#ifndef HW_ARM_MT6768_CMDQ_H
#define HW_ARM_MT6768_CMDQ_H

#include "exec/memory.h"
#include "hw/irq.h"

void mt6768_cmdq_create(MemoryRegion *sysmem, qemu_irq irq);

#endif /* HW_ARM_MT6768_CMDQ_H */
