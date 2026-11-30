/*
 * MediaTek MT6768 Hybrid HVF <-> TCG-TEE Sidecar SMC Bridge.
 *
 * Allows an Apple Silicon HVF QEMU instance (8 native EL1/EL0 vCPUs) to share
 * 4 GiB physical RAM (`memory-backend-file,share=on`) with a lightweight TCG
 * sidecar running unmodified stock ATF 1.6_s (EL3) + Samsung TEEGRIS 4.2.0.0
 * (S-EL1) + tzar.img, forwarding non-PSCI SMCs (and PSCI_CPU_ON) synchronously
 * over per-vCPU Unix domain sockets and relaying GICv3 NS SPIs back to HVF.
 */

#ifndef HW_ARM_MT6768_TEE_BRIDGE_H
#define HW_ARM_MT6768_TEE_BRIDGE_H

#include "exec/memory.h"
#include "hw/qdev-core.h"

#define MT6768_TEE_PROXY_BASE   0x4C401000ULL
#define MT6768_TEE_PROXY_MMIO   0x10290000ULL
#define MT6768_TEE_PROXY_SIZE   0x00001000ULL
#define MT6768_TEE_MAX_CPUS     8
#define MT6768_TEE_MAX_SPIS     16

/*
 * Sidecar (TCG EL3/S-EL1) side: maps the MMIO mailbox @ 0x10290000 and starts
 * a Unix domain socket server at `sock_path` once CPU0 finishes ATF/TEEGRIS
 * initialization and reaches the NS-EL1 proxy loop.
 */
void mt6768_tee_bridge_server_init(MemoryRegion *sysmem, DeviceState *gic,
                                   const char *sock_path);

/*
 * Client (HVF EL1/EL0) side: registers the HVF EC_AA64_SMC handler that
 * connects per-vCPU Unix sockets to `sock_path`, forwards SMCs to the
 * sidecar, and injects returned GICv3 NS SPIs into the HVF GICD.
 */
void mt6768_tee_bridge_client_init(const char *sock_path);

#endif /* HW_ARM_MT6768_TEE_BRIDGE_H */
