/*
 * MediaTek MT6768 (SM-A055M) EL3 ATF + Samsung TEEGRIS loader & handoff.
 */

#ifndef HW_ARM_MT6768_TEE_H
#define HW_ARM_MT6768_TEE_H

#include "exec/hwaddr.h"
#include "hw/arm/boot.h"

#define MT6768_ATF_ARG_BASE     0x4CE00000ULL
#define MT6768_TEE_BOOTARG_BASE 0x4CE00100ULL
#define MT6768_TZ_TAGS_BASE     0x4CE00200ULL
#define MT6768_ATF_BASE         0x4CE01000ULL
#define MT6768_ATF_LOG_BASE     0x4CE80000ULL
#define MT6768_ATF_LOG_SIZE     0x00040000ULL
#define MT6768_ATF_RSVD_SIZE    0x00100000ULL /* 1 MiB: 0x4CE00000..0x4CF00000 */

#define MT6768_BL_PARAM_BASE    0x4C080000ULL
#define MT6768_BOOT_TAGS_BASE   0x4C11DA80ULL
#define MT6768_BL33_TRAMP_BASE  0x4C400000ULL

#define MT6768_TEE_BASE         0x70000000ULL
#define MT6768_TEE_SIZE         0x02000000ULL /* 32 MiB: 0x70000000..0x72000000 */
#define MT6768_TZAR_BASE        0x72000000ULL
#define MT6768_TZAR_MAX_SIZE    0x00400000ULL /*  4 MiB: 0x72000000..0x72400000 */

typedef struct Mt6768TeeConfig {
    const char *atf_path;
    const char *tee_path;
    const char *tzar_path;
    struct arm_boot_info *bootinfo;
    uint64_t ram_size;
    uint64_t proxy_entry; /* Non-zero in hybrid HVF tee-sidecar mode */
} Mt6768TeeConfig;

#define MT6768_DXCC_BASE        0x10210000ULL
#define MT6768_DXCC_SIZE        0x00001000ULL

void mt6768_tee_register_reset(Mt6768TeeConfig *cfg);
void mt6768_dxcc_create(MemoryRegion *sysmem);

#endif
