/*
 * ARM Mali-G52 MC2 (Bifrost v7 r1p0, GPU_ID 0x74021000) for MediaTek MT6768
 *
 * Base: 0x13040000 (size 0x4000)
 * IRQs: GPU=0x112, MMU=0x113, JOB=0x114
 */

#ifndef HW_ARM_MT6768_MALI_H
#define HW_ARM_MT6768_MALI_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

typedef struct MtkMaliState MtkMaliState;

void mt6768_mali_init(MemoryRegion *sysmem, DeviceState *gic);

/* Internal MMU accessors & Bifrost v7 execution hooks (mt6768_mali_exec.c) */
bool mt6768_mali_va_read(MtkMaliState *s, unsigned as_nr, uint64_t va,
                         void *buf, size_t len);
bool mt6768_mali_va_write(MtkMaliState *s, unsigned as_nr, uint64_t va,
                          const void *buf, size_t len);
void mt6768_mali_exec_tiler(MtkMaliState *s, unsigned as_nr,
                            uint32_t job_type, uint64_t jc);
void mt6768_mali_exec_fragment(MtkMaliState *s, unsigned as_nr, uint64_t jc);

#endif /* HW_ARM_MT6768_MALI_H */
