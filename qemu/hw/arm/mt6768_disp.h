/*
 * MediaTek MT6768 Display Subsystem (dispsys + OVL0 + RDMA0 + DSI0 + VSYNC)
 *
 * Renders active OVL0 layers / RDMA0 / boot framebuffer (720x1600) to a
 * QEMU DisplaySurface (Cocoa window / screendump).
 */

#ifndef HW_ARM_MT6768_DISP_H
#define HW_ARM_MT6768_DISP_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

#define MT6768_FB_BASE          0x7c000000
#define MT6768_FB_SIZE          0x02000000 /* 32 MiB */
#define MT6768_DISP_WIDTH       720
#define MT6768_DISP_HEIGHT      1600

void mt6768_disp_init(MemoryRegion *sysmem, DeviceState *gic);

#endif /* HW_ARM_MT6768_DISP_H */
