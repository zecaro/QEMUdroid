#ifndef HW_ARM_MT6768_MSDC_H
#define HW_ARM_MT6768_MSDC_H

#include "exec/memory.h"
#include "hw/irq.h"
#include "system/block-backend.h"

void mt6768_msdc_create(MemoryRegion *sysmem, hwaddr base, qemu_irq irq,
                        const char *name, BlockBackend *blk);

#endif /* HW_ARM_MT6768_MSDC_H */
