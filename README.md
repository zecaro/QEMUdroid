# QEMUdroid

Full-system **QEMU 10.0.0 (ARM64)** machine emulation for an **unmodified Samsung Galaxy A05 (`SM-A055M`)** stock Android 13 / One UI Core ROM (**MediaTek Helio G85 / `MT6768`**, **Mali-G52 MC2**, **MT6358 PMIC**, **ARM Trusted Firmware 1.6_s + Samsung TEEGRIS 4.2.0.0**).

> **Zero ROM Modification Policy:** Every stock binary (`Image`, `boot_dtb_0.dtb`, `ramdisk.raw`, `super.img`, `vbmeta`, `prism`, `optics`, `tee-verified.img`, `tzar.img`) is booted unmodified. All bootloader handoffs, DTB fixups, and hardware behaviors live in QEMU.

## Architecture (`qemu/hw/arm/`)

| Module | Description |
|---|---|
| `mt6768_a05m.c` | Board wiring, 4 GiB RAM + SRAM1/2, 8× Cortex-A55, GICv3, LK DTB fixups |
| `mt6768_cpu.c` | Cortex-A55 IMPDEF/DSU/PMU registers + `MPIDR_EL1.MT=1` (`0x81000000..0x81000700`) |
| `mt6768_soc.c/.h` | APUART0/1, Systimer 13 MHz, SPM (ATF PSCI `CPU_ON` + power domains), INFRACFG_AO, TOPCKGEN, I2C0..8, M4U IOMMU (MVA→PA), ChipID, TRNG |
| `mt6768_pmic.c/.h` | PMIC Wrapper + MT6358 PMIC (bucks/LDOs/AUXADC), SSPM IPI mailboxes, EEM/PTPOD, CPU-DVFS CSRAM |
| `mt6768_msdc.c/.h` | MSDC0/1 eMMC 5.0 GPD/BD DMA controller |
| `mt6768_tee.c/.h` | Real EL3 boot of stock ATF `1.6_s` → Samsung TEEGRIS `4.2.0.0` + `tzar.img` (`SMC 0xb2000014`) + ARM CryptoCell DXCC-312 HUK KDF |
| `mt6768_cmdq.c/.h` | MediaTek Global Command Engine (GCE / CMDQ @ `0x10238000`) 64-bit instruction executor |
| `mt6768_disp.c/.h` | MediaTek `dispsys` (`OVL0`, `OVL0_2L`, `RDMA0`, `DSI0`, `mm_mutex`) + 60 Hz VSYNC + QEMU Cocoa 720×1600 display console |
| `mt6768_mali.c/.h` | ARM Mali-G52 MC2 (Bifrost v7, `GPU_ID 0x72120000`) GPU control, power management, 4-level LPAE MMU, and Job Manager (`JS0..JS2`) |

## Milestones

- [x] **M1 — Kernel Boot:** Unmodified stock Samsung Linux 4.19 kernel + DTB + ramdisk on 8 CPUs to Android `/init`.
- [x] **M2 — eMMC & Android Userspace:** Sparse 16 GiB GPT eMMC (`tools/build_emmc.py`) + `mtk-msdc0` DMA; mounts EROFS `super` (`system`/`vendor`/`product`/`odm`) with `dm-verity`, `prism`, `optics`, `efs`, `sec_efs`.
- [x] **M3 — Real TrustZone & FBE `/data`:** Boots real stock ATF `1.6_s` (EL3) → Samsung TEEGRIS `4.2.0.0` (S-EL1) + `tzar.img` + Keymint `100.2.05` + `tzdaemon`/`tzts_daemon`; mounts encrypted `/data` (`init_user0` = 0), activates all 13 APEXes, starts `zygote`, `gralloc`, `hwcomposer-2-1`, and `surfaceflinger`.
- [ ] **M4 — Display (`mtkfb`/`dispsys`), Mali-G52 GPU & Touch:**
  - [x] GCE/CMDQ (`10238000.gce_mbox`) executes display command buffers with zero timeouts
  - [x] `mtkfb` probes `virtual_dsi_vdo_default` (720×1600 HD+) and creates `/dev/graphics/fb0`
  - [x] `hwcomposer-2-1` configures `OVL1` 720×1600 layers (translated via M4U IOMMU)
  - [x] Stock `mali` DDK `r32p1-00bet5` probes `Mali-G52 MC2` (`arch 7.2.1 r0p0`) as `/dev/mali0`
  - [ ] Full Mali-G52 Bifrost job/shader execution for `SurfaceFlinger` & One UI + touch input

## Building & Running

1. Extract QEMU 10.0.0 into `qemu/` (overlaying the tracked `qemu/hw/arm/*` files) and build `qemu-system-aarch64`:
   ```bash
   cd qemu
   ./configure --target-list=aarch64-softmmu --enable-cocoa
   ninja -C build qemu-system-aarch64
   ```
2. Place your stock `SM-A055M` Odin firmware `.tar.md5` archives in `firmware/`, unpack the boot/TEE images into `unpacked/extracted/`, and generate the sparse 16 GiB eMMC image:
   ```bash
   python3 tools/build_emmc.py
   ```
3. Boot with real ATF + TEEGRIS + Cocoa display window:
   ```bash
   ./tools/boot_m4.sh
   ```
