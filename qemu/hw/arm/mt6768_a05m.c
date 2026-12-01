/*
 * Samsung Galaxy A05 (SM-A055M) - MediaTek MT6768 (Helio G85) Machine
 *
 * Board wiring, memory map, LK bootloader DTB fixups, and machine definition.
 * Peripherals are modularized across:
 *   mt6768_cpu.c  - Cortex-A55 IMPDEF/DSU/PMU/MPIDR_EL1
 *   mt6768_soc.c  - APUART, Systimer, SPM, INFRACFG, I2C, M4U, ChipID, TRNG
 *   mt6768_pmic.c - PWRAP, MT6358 PMIC, SSPM Mailboxes, EEM/PTPOD, DVFSP
 *   mt6768_msdc.c - MSDC0/1 eMMC 5.0 DMA controllers
 *   mt6768_tee.c  - ATF + Samsung TEEGRIS + TZAR EL3 loader & DXCC-312 HUK KDF
 */

#include "qemu/osdep.h"
#include <libfdt.h>
#include "qemu/units.h"
#include "qapi/error.h"
#include "qobject/qlist.h"
#include "hw/boards.h"
#include "hw/sysbus.h"
#include "hw/qdev-properties.h"
#include "hw/arm/boot.h"
#include "hw/intc/arm_gicv3_common.h"
#include "exec/address-spaces.h"
#include "system/block-backend.h"
#include "system/hvf.h"
#include "target/arm/cpu.h"
#include "target/arm/gtimer.h"
#include "mt6768_soc.h"
#include "mt6768_pmic.h"
#include "mt6768_msdc.h"
#include "mt6768_tee.h"
#include "mt6768_tee_bridge.h"
#include "mt6768_cmdq.h"
#include "mt6768_disp.h"
#include "mt6768_mali.h"
#include "mt6768_input.h"
#include "mt6768_usb.h"

#define TYPE_MT6768_A55_CPU     ARM_CPU_TYPE_NAME("mt6768-a55")

/* Hardware map from SM-A055M boot_dtb_0.dts */
#define MT6768_SRAM1_BASE       0x00100000
#define MT6768_SRAM1_SIZE       0x00100000
#define MT6768_SRAM2_BASE       0x00200000
#define MT6768_SRAM2_SIZE       0x00100000

#define MT6768_GICD_BASE        0x0c000000
#define MT6768_GICR_BASE        0x0c040000
#define MT6768_GIC_NUM_SPIS     480

#define MT6768_MSDC0_BASE       0x11230000
#define MT6768_MSDC1_BASE       0x11240000
#define MT6768_IRQ_MSDC0        0x64
#define MT6768_IRQ_MSDC1        0x65

#define MT6768_RAM_BASE         0x40000000

/* Standard ARMv8 PPIs (offset within internal 0..31 range, PPI = 16 + n) */
#define PPI_GIC_MAINT           (16 + 9)
#define PPI_TIMER_HYP           (16 + 10)
#define PPI_TIMER_VIRT          (16 + 11)
#define PPI_TIMER_SEC           (16 + 13)
#define PPI_TIMER_PHYS          (16 + 14)

static bool mt6768_reserve_tee_ram;

/* Emulate MediaTek LK bootloader DTB fixups in RAM (ROM remains untouched) */
static void mt6768_modify_dtb(const struct arm_boot_info *info, void *fdt)
{
    int off;

    /* 1. /memory: inject orig_dram_info (struct dram_info expected by mtk_dramc) */
    off = fdt_path_offset(fdt, "/memory");
    if (off >= 0) {
        struct {
            uint32_t rank_num;
            uint32_t reserved;
            struct {
                uint64_t start;
                uint64_t size;
            } rank_info[4];
        } orig_dram = {
            .rank_num = 2,
            .reserved = 0,
            .rank_info = {
                { MT6768_RAM_BASE, 0x80000000ULL },
                { MT6768_RAM_BASE + 0x80000000ULL, 0x80000000ULL },
                { 0, 0 },
                { 0, 0 },
            },
        };
        fdt_setprop(fdt, off, "orig_dram_info", &orig_dram, sizeof(orig_dram));
    }

    /* 2. /chosen: inject MediaTek LK ATAGs (atag,boot, atag,devinfo, videolfb) */
    off = fdt_path_offset(fdt, "/chosen");
    if (off >= 0) {
        uint32_t atag_boot[4] = {
            4,          /* size in u32s */
            0x41000802, /* ATAG_BOOT_TAG */
            0,          /* NORMAL_BOOT */
            1,          /* BOOTDEV_SDMMC (eMMC) */
        };
        fdt_setprop(fdt, off, "atag,boot", atag_boot, sizeof(atag_boot));

        uint32_t atag_devinfo[161] = { 0 };
        atag_devinfo[0] = 160; /* struct devinfo_tag.data_size */
        fdt_setprop(fdt, off, "atag,devinfo", atag_devinfo, sizeof(atag_devinfo));

        uint32_t fb_base_l = cpu_to_be32(MT6768_FB_BASE);
        uint32_t zero = 0;
        uint32_t one = cpu_to_be32(1);
        uint32_t fps = cpu_to_be32(6000);
        uint32_t vram = cpu_to_be32(MT6768_FB_SIZE);
        fdt_setprop(fdt, off, "atag,videolfb-fb_base_l", &fb_base_l, sizeof(fb_base_l));
        fdt_setprop(fdt, off, "atag,videolfb-fb_base_h", &zero, sizeof(zero));
        fdt_setprop(fdt, off, "atag,videolfb-vramSize", &vram, sizeof(vram));
        fdt_setprop(fdt, off, "atag,videolfb-fps", &fps, sizeof(fps));
        fdt_setprop(fdt, off, "atag,videolfb-islcmfound", &one, sizeof(one));
        fdt_setprop(fdt, off, "atag,videolfb-islcm_inited", &one, sizeof(one));
        fdt_setprop_string(fdt, off, "atag,videolfb-lcmname", "virtual_dsi_vdo_default");

        /* Preloader/LK log_store SRAM header location (struct mem_desc_ls) */
        uint32_t log_store[2] = { 0x0010f000, 0x800 };
        fdt_setprop(fdt, off, "log_store", log_store, sizeof(log_store));
    }

    /* Protect framebuffer VRAM with no-map so __ioremap(0x7c000000) succeeds */
    off = fdt_path_offset(fdt, "/reserved-memory");
    if (off >= 0) {
        int fb = fdt_add_subnode(fdt, off, "framebuffer@7c000000");
        if (fb >= 0) {
            uint64_t fb_reg[2] = {
                cpu_to_be64(MT6768_FB_BASE),
                cpu_to_be64(MT6768_FB_SIZE),
            };
            fdt_setprop(fdt, fb, "reg", fb_reg, sizeof(fb_reg));
            fdt_setprop(fdt, fb, "no-map", NULL, 0);
        }
    }

    /* Disable raw camera_hw node (board DTBO sensor I2C nodes absent -> avoids NULL pclient oops) */
    off = fdt_path_offset(fdt, "/kd_camera_hw1@1a040000");
    if (off >= 0) {
        fdt_setprop_string(fdt, off, "status", "disabled");
    }

    /* Inject FocalTech FT8057S touchscreen on SPI2 + MediaTek keypad */
    mt6768_input_inject_dtb(fdt);

    /* Ground USB OTG ID pin via /extcon_usb so MT6768 MUSB enters Host Mode for usb-net */
    off = fdt_path_offset(fdt, "/extcon_usb");
    if (off >= 0) {
        int pio_off = fdt_path_offset(fdt, "/pinctrl");
        uint32_t pio_ph = (pio_off >= 0) ? fdt_get_phandle(fdt, pio_off) : 0x20;
        if (pio_ph) {
            uint32_t id_gpio[3] = {
                cpu_to_be32(pio_ph),
                cpu_to_be32(41), /* GPIO 41 reads 0 (LOW) -> USB_ROLE_HOST */
                cpu_to_be32(0),  /* GPIO_ACTIVE_HIGH */
            };
            fdt_setprop(fdt, off, "id-gpios", id_gpio, sizeof(id_gpio));
        }
    }

    /* If a virtual microSD card (-drive id=sdcard) is attached, mark mmc1 non-removable */
    if (blk_by_name("sdcard")) {
        off = fdt_path_offset(fdt, "/mmc@11240000");
        if (off >= 0) {
            fdt_delprop(fdt, off, "cd-gpios");
            fdt_setprop_empty(fdt, off, "non-removable");
            /* Keep standard High-Speed 3.3V (no 1.8V UHS voltage switch needed) */
            fdt_delprop(fdt, off, "sd-uhs-sdr12");
            fdt_delprop(fdt, off, "sd-uhs-sdr25");
            fdt_delprop(fdt, off, "sd-uhs-sdr50");
            fdt_delprop(fdt, off, "sd-uhs-sdr104");
            fdt_delprop(fdt, off, "sd-uhs-ddr50");
        }
    }

    /* HVF host CPU adjustments (Apple Silicon 24 MHz arch_timer, no ARM DSU PMU) */
    if (hvf_enabled()) {
        off = fdt_path_offset(fdt, "/dsu-pmu-0");
        if (off >= 0) {
            fdt_setprop_string(fdt, off, "status", "disabled");
        }
        off = fdt_path_offset(fdt, "/timer");
        if (off >= 0 && first_cpu) {
            uint64_t freq = ARM_CPU(first_cpu)->gt_cntfrq_hz;
            if (freq) {
                uint32_t freq_be = cpu_to_be32((uint32_t)freq);
                fdt_setprop(fdt, off, "clock-frequency", &freq_be, sizeof(freq_be));
            }
        }
    }

    /* Protect resident ATF (0x4CE00000), TEEGRIS (0x70000000), TZAR (0x72000000), and proxy stub */
    if (info->psci_conduit == QEMU_PSCI_CONDUIT_DISABLED || mt6768_reserve_tee_ram) {
        fdt_add_mem_rsv(fdt, MT6768_BL33_TRAMP_BASE, 0x10000ULL);
        fdt_add_mem_rsv(fdt, MT6768_ATF_ARG_BASE, MT6768_ATF_RSVD_SIZE);
        fdt_add_mem_rsv(fdt, MT6768_TEE_BASE, MT6768_TEE_SIZE);
        fdt_add_mem_rsv(fdt, MT6768_TZAR_BASE, MT6768_TZAR_MAX_SIZE);
    }
}

/* =========================================================================
 * Machine definition: mt6768-a05m
 * ========================================================================= */
#define TYPE_MT6768_A05M_MACHINE MACHINE_TYPE_NAME("mt6768-a05m")
OBJECT_DECLARE_SIMPLE_TYPE(Mt6768MachineState, MT6768_A05M_MACHINE)

struct Mt6768MachineState {
    MachineState parent_obj;
    struct arm_boot_info bootinfo;
    char *atf_path;
    char *tee_path;
    char *tzar_path;
    char *tee_sidecar;
    char *tee_client;
};

static char *mt6768_get_atf(Object *obj, Error **errp)
{
    return g_strdup(MT6768_A05M_MACHINE(obj)->atf_path);
}

static void mt6768_set_atf(Object *obj, const char *val, Error **errp)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(obj);
    g_free(s->atf_path);
    s->atf_path = g_strdup(val);
}

static char *mt6768_get_tee(Object *obj, Error **errp)
{
    return g_strdup(MT6768_A05M_MACHINE(obj)->tee_path);
}

static void mt6768_set_tee(Object *obj, const char *val, Error **errp)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(obj);
    g_free(s->tee_path);
    s->tee_path = g_strdup(val);
}

static char *mt6768_get_tzar(Object *obj, Error **errp)
{
    return g_strdup(MT6768_A05M_MACHINE(obj)->tzar_path);
}

static void mt6768_set_tzar(Object *obj, const char *val, Error **errp)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(obj);
    g_free(s->tzar_path);
    s->tzar_path = g_strdup(val);
}

static char *mt6768_get_tee_sidecar(Object *obj, Error **errp)
{
    return g_strdup(MT6768_A05M_MACHINE(obj)->tee_sidecar);
}

static void mt6768_set_tee_sidecar(Object *obj, const char *val, Error **errp)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(obj);
    g_free(s->tee_sidecar);
    s->tee_sidecar = g_strdup(val);
}

static char *mt6768_get_tee_client(Object *obj, Error **errp)
{
    return g_strdup(MT6768_A05M_MACHINE(obj)->tee_client);
}

static void mt6768_set_tee_client(Object *obj, const char *val, Error **errp)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(obj);
    g_free(s->tee_client);
    s->tee_client = g_strdup(val);
}

static void mt6768_a05m_init(MachineState *machine)
{
    Mt6768MachineState *s = MT6768_A05M_MACHINE(machine);
    MemoryRegion *sysmem = get_system_memory();
    unsigned int smp_cpus = machine->smp.cpus;
    bool sidecar_mode = (s->tee_sidecar && s->tee_sidecar[0]);
    bool tee_client_mode = (s->tee_client && s->tee_client[0]);
    bool secure_mode = !hvf_enabled() &&
                       (s->atf_path && s->atf_path[0] &&
                        s->tee_path && s->tee_path[0]);
    mt6768_reserve_tee_ram = tee_client_mode;
    DeviceState *gic;
    SysBusDevice *gicbus;
    QList *redist_region_count;

    /* 1. RAM and On-Chip SRAM + Preloader/LK sram_log_header + DVFSP CSRAM */
    memory_region_add_subregion(sysmem, MT6768_RAM_BASE, machine->ram);
    mt6768_ram_host_base = memory_region_get_ram_ptr(machine->ram);
    mt6768_ram_host_size = machine->ram_size;
    {
        MemoryRegion *sram1 = g_new(MemoryRegion, 1);
        MemoryRegion *sram2 = g_new(MemoryRegion, 1);
        memory_region_init_ram(sram1, NULL, "mt6768.sram1",
                               MT6768_SRAM1_SIZE, &error_fatal);
        memory_region_init_ram(sram2, NULL, "mt6768.sram2",
                               MT6768_SRAM2_SIZE, &error_fatal);
        uint32_t *ls = (uint32_t *)((uint8_t *)memory_region_get_ram_ptr(sram1) + 0xf000);
        ls[0]  = 0xabcd1234; /* SRAM_HEADER_SIG */
        ls[3]  = 0x5678ef90; /* DRAM_HEADER_SIG */
        ls[4]  = 0x00000004; /* NEED_SAVE_TO_EMMC */
        ls[13] = 0xabcd1234; /* dram_curlog_header.sig */
        memory_region_add_subregion(sysmem, MT6768_SRAM1_BASE, sram1);
        memory_region_add_subregion(sysmem, MT6768_SRAM2_BASE, sram2);
        mt6768_dvfsp_create(sysmem);
    }

    /* 2. CPUs (matching DTB reg = 0x000..0x700 and 13 MHz cntfrq under TCG) */
    const char *cpu_type = machine->cpu_type;
    if (hvf_enabled() && strcmp(cpu_type, TYPE_MT6768_A55_CPU) == 0) {
        cpu_type = ARM_CPU_TYPE_NAME("host");
    }
    for (unsigned int i = 0; i < smp_cpus; i++) {
        Object *cpuobj = object_new(cpu_type);
        CPUState *cs = CPU(cpuobj);

        cs->cpu_index = i;
        object_property_set_int(cpuobj, "mp-affinity", i << 8, &error_fatal);
        if (!hvf_enabled() && object_property_find(cpuobj, "cntfrq")) {
            object_property_set_int(cpuobj, "cntfrq", 13000000, &error_fatal);
        }
        if (object_property_find(cpuobj, "has_el3")) {
            object_property_set_bool(cpuobj, "has_el3", secure_mode, &error_fatal);
        }
        if (object_property_find(cpuobj, "has_el2")) {
            object_property_set_bool(cpuobj, "has_el2", false, &error_fatal);
        }
        object_property_set_bool(cpuobj, "start-powered-off", i > 0, &error_fatal);
        object_property_set_int(cpuobj, "psci-conduit",
                                secure_mode ? QEMU_PSCI_CONDUIT_DISABLED
                                            : QEMU_PSCI_CONDUIT_SMC,
                                &error_fatal);
        qdev_realize(DEVICE(cpuobj), NULL, &error_fatal);
    }

    /* 3. GICv3 @ 0x0c000000 (GICD) & 0x0c040000 (GICR) */
    gic = qdev_new(gicv3_class_name());
    qdev_prop_set_uint32(gic, "revision", 3);
    qdev_prop_set_uint32(gic, "num-cpu", smp_cpus);
    qdev_prop_set_uint32(gic, "num-irq", MT6768_GIC_NUM_SPIS + 32);
    qdev_prop_set_bit(gic, "has-security-extensions", secure_mode);

    redist_region_count = qlist_new();
    qlist_append_int(redist_region_count, smp_cpus);
    qdev_prop_set_array(gic, "redist-region-count", redist_region_count);

    gicbus = SYS_BUS_DEVICE(gic);
    sysbus_realize_and_unref(gicbus, &error_fatal);
    sysbus_mmio_map(gicbus, 0, MT6768_GICD_BASE);
    sysbus_mmio_map(gicbus, 1, MT6768_GICR_BASE);

    for (unsigned int i = 0; i < smp_cpus; i++) {
        DeviceState *cpudev = DEVICE(qemu_get_cpu(i));
        int intidbase = MT6768_GIC_NUM_SPIS + i * GIC_INTERNAL;

        qdev_connect_gpio_out(cpudev, GTIMER_PHYS,
                              qdev_get_gpio_in(gic, intidbase + PPI_TIMER_PHYS));
        qdev_connect_gpio_out(cpudev, GTIMER_VIRT,
                              qdev_get_gpio_in(gic, intidbase + PPI_TIMER_VIRT));
        qdev_connect_gpio_out(cpudev, GTIMER_HYP,
                              qdev_get_gpio_in(gic, intidbase + PPI_TIMER_HYP));
        qdev_connect_gpio_out(cpudev, GTIMER_SEC,
                              qdev_get_gpio_in(gic, intidbase + PPI_TIMER_SEC));
        qdev_connect_gpio_out_named(cpudev, "gicv3-maintenance-interrupt", 0,
                              qdev_get_gpio_in(gic, intidbase + PPI_GIC_MAINT));

        sysbus_connect_irq(gicbus, i, qdev_get_gpio_in(cpudev, ARM_CPU_IRQ));
        sysbus_connect_irq(gicbus, i + smp_cpus,
                           qdev_get_gpio_in(cpudev, ARM_CPU_FIQ));
        sysbus_connect_irq(gicbus, i + 2 * smp_cpus,
                           qdev_get_gpio_in(cpudev, ARM_CPU_VIRQ));
        sysbus_connect_irq(gicbus, i + 3 * smp_cpus,
                           qdev_get_gpio_in(cpudev, ARM_CPU_VFIQ));
    }

    /* 4. SoC Peripherals, PMIC/SSPM/EEM, DXCC-312, (+ full Android devices when not sidecar) */
    mt6768_soc_init(sysmem, gic, secure_mode);
    mt6768_pmic_init(sysmem, gic);
    mt6768_dxcc_create(sysmem);

    if (sidecar_mode) {
        mt6768_tee_bridge_server_init(sysmem, gic, s->tee_sidecar);
        Mt6768TeeConfig *tcfg = g_new0(Mt6768TeeConfig, 1);
        tcfg->atf_path = s->atf_path;
        tcfg->tee_path = s->tee_path;
        tcfg->tzar_path = s->tzar_path;
        tcfg->bootinfo = &s->bootinfo;
        tcfg->ram_size = machine->ram_size;
        tcfg->proxy_entry = MT6768_TEE_PROXY_BASE;
        mt6768_tee_register_reset(tcfg);
        return;
    }

    mt6768_cmdq_create(sysmem, qdev_get_gpio_in(gic, 0xaa));
    mt6768_disp_init(sysmem, gic);
    mt6768_mali_init(sysmem, gic);
    mt6768_input_init(sysmem, gic);
    mt6768_usb_create(sysmem, qdev_get_gpio_in(gic, MT6768_IRQ_USB));
    mt6768_msdc_create(sysmem, MT6768_MSDC0_BASE,
                       qdev_get_gpio_in(gic, MT6768_IRQ_MSDC0),
                       "mtk-msdc0", blk_by_name("emmc"));
    mt6768_msdc_create(sysmem, MT6768_MSDC1_BASE,
                       qdev_get_gpio_in(gic, MT6768_IRQ_MSDC1),
                       "mtk-msdc1", blk_by_name("sdcard"));

    /* 5. Load Linux kernel + initrd + DTB (+ real ATF/TEEGRIS/TZAR EL3 reset) */
    s->bootinfo.ram_size = machine->ram_size;
    s->bootinfo.loader_start = MT6768_RAM_BASE;
    s->bootinfo.secure_boot = false;
    s->bootinfo.psci_conduit = secure_mode ? QEMU_PSCI_CONDUIT_DISABLED
                                           : QEMU_PSCI_CONDUIT_SMC;
    s->bootinfo.modify_dtb = mt6768_modify_dtb;
    arm_load_kernel(ARM_CPU(first_cpu), machine, &s->bootinfo);

    if (tee_client_mode) {
        mt6768_tee_bridge_client_init(s->tee_client);
    }

    if (secure_mode) {
        Mt6768TeeConfig *tcfg = g_new0(Mt6768TeeConfig, 1);
        tcfg->atf_path = s->atf_path;
        tcfg->tee_path = s->tee_path;
        tcfg->tzar_path = s->tzar_path;
        tcfg->bootinfo = &s->bootinfo;
        tcfg->ram_size = machine->ram_size;
        mt6768_tee_register_reset(tcfg);
    }
}

static void mt6768_a05m_class_init(ObjectClass *oc, void *data)
{
    MachineClass *mc = MACHINE_CLASS(oc);

    mc->desc = "Samsung Galaxy A05 (SM-A055M / MediaTek MT6768)";
    mc->init = mt6768_a05m_init;
    mc->default_cpu_type = TYPE_MT6768_A55_CPU;
    mc->max_cpus = 8;
    mc->default_ram_size = 4 * GiB;
    mc->default_ram_id = "mt6768.ram";
    mc->ignore_memory_transaction_failures = true;

    object_class_property_add_str(oc, "atf", mt6768_get_atf, mt6768_set_atf);
    object_class_property_add_str(oc, "tee", mt6768_get_tee, mt6768_set_tee);
    object_class_property_add_str(oc, "tzar", mt6768_get_tzar, mt6768_set_tzar);
    object_class_property_add_str(oc, "tee-sidecar",
                                  mt6768_get_tee_sidecar, mt6768_set_tee_sidecar);
    object_class_property_add_str(oc, "tee-client",
                                  mt6768_get_tee_client, mt6768_set_tee_client);
}

static const TypeInfo mt6768_a05m_machine_info = {
    .name          = TYPE_MT6768_A05M_MACHINE,
    .parent        = TYPE_MACHINE,
    .instance_size = sizeof(Mt6768MachineState),
    .class_init    = mt6768_a05m_class_init,
};

static void mt6768_a05m_register_types(void)
{
    type_register_static(&mt6768_a05m_machine_info);
}

type_init(mt6768_a05m_register_types)
