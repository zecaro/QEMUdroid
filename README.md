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
| `mt6768_tee_bridge.c/.h` | Shared-RAM TCG-TEE Sidecar + HVF `SMC`/`HVC` bridge (routes all vendor/TEEGRIS/PSCI SMCs & Group-1 NS SPIs `INTID 294` between native Apple Silicon HVF and real EL3/S-EL1 TEEGRIS) + in-RAM 64-bit EL0 compat32 promotion (`vendor.audio-hal`, `zygote_secondary`, EL0 sleeper/exit stubs) |
| `mt6768_audio_hal64.h`, `mt6768_zygote32_stub64.h` | Auto-generated 1-page static/PIE ARM64 shims (`tools/gen_audio_hal64.py`, `tools/gen_zygote32_stub64.py`) for Apple Silicon HVF (no AArch32 EL0) |
| `qemu/target/arm/hvf/hvf.c` | Minimal HVF hooks: `hvf_emulate_mmio_non_isv()` (`DC ZVA`, `LDP/STP`, SIMD/pre-post-index MMIO) + `hvf_arm_register_smc_handler()` / `hvf_arm_register_hvc_handler()` |
| `mt6768_cmdq.c/.h` | MediaTek Global Command Engine (GCE / CMDQ @ `0x10238000`) 64-bit instruction executor |
| `mt6768_disp.c/.h` | MediaTek `dispsys` (`OVL0`, `OVL0_2L`, `RDMA0`, `DSI0`, `mm_mutex`) + atomic OVL frame latch + 60 Hz VSYNC + QEMU Cocoa 720×1600 display console |
| `mt6768_mali.c/.h` | ARM Mali-G52 MC2 (Bifrost v7, `GPU_ID 0x72120000`) GPU control, power management, 4-level LPAE MMU, Job Manager (`JS0..JS2`), and `VMState` |
| `mt6768_mali_bifrost.c`, `mt6768_mali_exec.c`, `mt6768_mali_raster.c`, `mt6768_mali_mem.c`, `mt6768_mali_gpu.h` | Complete software Bifrost v7 GPU backend: Job Chain walker, Bifrost ISA v7 interpreter (`+TEXC` incl. `texelFetch`, `+LD_VAR`, `+BLEND`, `+ATEST`, Pre/Post-Frame Shaders), 16-thread tile rasterizer, Fragment Job tile bounds & Tile Enable Map, AFBC/u-interleaved/linear texture & RT codecs |
| `mt6768_input.c/.h` | FocalTech FT8057S SPI2 touchscreen + EINT0 IRQ controller (wired to QEMU Cocoa mouse/pointer) and MTK Keypad (`mtk-kpd`) |
| `tools/qmp_ctl.py` | Lightweight QMP automation CLI (`status`, `shot`, `tap`, `swipe`, `key`, `savevm`, `loadvm`, `snapshots`, `quit`) |

## Milestones

- [x] **M1 — Kernel Boot:** Unmodified stock Samsung Linux 4.19 kernel + DTB + ramdisk on 8 CPUs to Android `/init`.
- [x] **M2 — eMMC & Android Userspace:** Sparse 16 GiB GPT eMMC (`tools/build_emmc.py`) + `mtk-msdc0` DMA; mounts EROFS `super` (`system`/`vendor`/`product`/`odm`) with `dm-verity`, `prism`, `optics`, `efs`, `sec_efs`.
- [x] **M3 — Real TrustZone & FBE `/data`:** Boots real stock ATF `1.6_s` (EL3) → Samsung TEEGRIS `4.2.0.0` (S-EL1) + `tzar.img` + Keymint `100.2.05` + `tzdaemon`/`tzts_daemon`; mounts encrypted `/data` (`init_user0` = 0), activates all 13 APEXes, starts `zygote`, `gralloc`, `hwcomposer-2-1`, and `surfaceflinger`.
- [x] **M4 — Display (`mtkfb`/`dispsys`), Mali-G52 Bifrost v7 GPU & Touch:**
  - [x] GCE/CMDQ (`10238000.gce_mbox`) executes display command buffers with zero timeouts
  - [x] `mtkfb` probes `virtual_dsi_vdo_default` (720×1600 HD+) with atomic `OVL0_2L` + `OVL0` frame latching (immune to `disp_idlemgr` idle clear race)
  - [x] Stock `mali` DDK `r32p1-00bet5` & `libGLES_mali.so` run live on emulated Mali-G52 MC2 (`arch 7.2.1 r0p0`): full Bifrost v7 ISA, Pre/Post-Frame Shaders, `texelFetch`, Fragment Job tile bounds & Tile Enable Map, multi-threaded tile rasterization
  - [x] Interactive mouse/touch via FocalTech FT8057S SPI2 + EINT0 and hardware keys via `mtk-kpd`
- [x] **M5 — Samsung One UI 5.1 Home Launcher & Instant Snapshots (`savevm`/`loadvm`):**
  - [x] Full `VMState` serialization across all MT6768 SoC, PMIC, MSDC, CMDQ, Display, Mali GPU, and Input devices
  - [x] Live Samsung One UI 5.1 Lock Screen, Home Launcher, App Drawer, and Settings interactive in QEMU Cocoa window (`-display cocoa,show-cursor=on`)
  - [x] 2-second instant resume via `SNAP=launcher ./tools/boot_m4.sh` (`emmc/a05m_snap.qcow2`)
- [ ] **M6 — Hybrid HVF Acceleration (`-accel hvf` + SMC TEE Bridge) & GPU Debug APK:**
  - [x] Run all 8 Android EL1/EL0 vCPUs natively on Apple Silicon via Hypervisor.framework (`./tools/boot_hvf.sh`), bridging real ATF `1.6_s` + Samsung TEEGRIS `4.2.0.0` via a shared-RAM TCG-TEE sidecar (~30s cold boot to One UI 5.1 Home Launcher, ~12× faster than TCG, zero ROM files modified)
  - [ ] Build a dedicated Mali-G52 GLES 3.0 GPU diagnostic APK to rapidly validate remaining Bifrost shader/blending edge cases (e.g., `ImageWallpaper`)

## Building & Running

1. Extract QEMU 10.0.0 into `qemu/` (overlaying the tracked `qemu/hw/arm/*` and `qemu/target/arm/hvf/hvf.c` files) and build `qemu-system-aarch64`:
   ```bash
   cd qemu
   ./configure --target-list=aarch64-softmmu --enable-cocoa
   ninja -C build qemu-system-aarch64
   ```
2. Place your stock `SM-A055M` Odin firmware `.tar.md5` archives in `firmware/`, unpack the boot/TEE images into `unpacked/extracted/`, and generate the sparse 16 GiB eMMC image:
   ```bash
   python3 tools/build_emmc.py
   ```
3. **Recommended (Apple Silicon Mac — Hybrid HVF, ~30s cold boot):**
   ```bash
   ./tools/boot_hvf.sh
   ```
4. **Pure TCG mode** (real ATF + TEEGRIS in single process, or 2-second QCOW2 snapshot resume):
   ```bash
   ./tools/boot_m4.sh
   # or resume a saved QCOW2 snapshot in ~2 seconds:
   SNAP=launcher ./tools/boot_m4.sh
   ```
