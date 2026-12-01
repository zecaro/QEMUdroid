/*
 * MediaTek MT6768 MUSB HDRC USB 2.0 Host Controller + TPHY v1
 *
 * Emulates the MT6768 MUSB controller at 0x11200000 (SPI 0x61) and
 * generic-tphy-v1 at 0x11cc0000, bridged to QEMU's standard USBBus so
 * standard QEMU USB devices (such as -device usb-net,netdev=net0 for
 * CDC-ECM Ethernet networking) work with the unmodified Samsung stock kernel.
 *
 * Copyright (c) 2026 QEMUdroid Contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef HW_ARM_MT6768_USB_H
#define HW_ARM_MT6768_USB_H

#include "hw/sysbus.h"

#define TYPE_MT6768_USB "mt6768-usb"

#define MT6768_USB_BASE      0x11200000ULL
#define MT6768_USB_SIZE      0x10000ULL
#define MT6768_USB_PHY_BASE  0x11cc0000ULL
#define MT6768_USB_PHY_SIZE  0x10000ULL
#define MT6768_IRQ_USB       0x61 /* SPI 97 */

DeviceState *mt6768_usb_create(MemoryRegion *sysmem, qemu_irq irq);

#endif /* HW_ARM_MT6768_USB_H */
