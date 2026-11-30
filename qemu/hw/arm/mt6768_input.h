/*
 * MediaTek MT6768 Input Subsystem:
 *   - EINT controller (0x1000b000, SPI 0xba)
 *   - SPI2 master (0x11012000, SPI 0x91) + FocalTech FT8057S Touch slave
 *   - MTK Keypad (0x10010000, SPI 0x49) for Back / Home / Power / Volume
 *   - QEMU Cocoa mouse/touch & keyboard input handler
 */

#ifndef HW_ARM_MT6768_INPUT_H
#define HW_ARM_MT6768_INPUT_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

void mt6768_input_init(MemoryRegion *sysmem, DeviceState *gic);
void mt6768_input_inject_dtb(void *fdt);

#endif /* HW_ARM_MT6768_INPUT_H */
