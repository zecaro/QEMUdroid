# QEMUdroid

Full-system **QEMU 10.0.0 (ARM64)** machine emulation that boots an **unmodified Samsung Galaxy A05 (`SM-A055M`)** stock Android 13 / One UI 5.1 ROM — complete with real **ARM Trusted Firmware `1.6_s`**, **Samsung TEEGRIS `4.2.0.0`**, **FBE-encrypted `/data`**, **MediaTek `dispsys` + `CMDQ`**, and a from-scratch **ARM Mali-G52 MC2 (Bifrost v7)** hardware GPU emulator — in **~30 seconds** on Apple Silicon via native Hypervisor.framework (`-accel hvf`).

> **Zero ROM Modification Policy:** Every stock Samsung binary (`Image`, `boot_dtb_0.dtb`, `ramdisk.raw`, `super.img`, `vbmeta`, `prism`, `optics`, `tee-verified.img`, `tzar.img`) is booted completely unmodified. All bootloader handoffs, DTB fixups, TrustZone plumbing, and SoC/GPU hardware behaviors live in QEMU.

---

## Showcase

| One UI 5.1 Home Launcher | One UI 5.1 Recents | Mali-G52 MC2 GLES 3.2 Audit (`7/7 PASS`) |
| :---: | :---: | :---: |
| ![One UI 5.1 Home](docs/screenshots/oneui_home.png) | ![One UI 5.1 Recents](docs/screenshots/oneui_recents.png) | ![Mali-G52 Audit](docs/screenshots/mali_gles_audit.png) |

---

## Highlights & Performance

| Metric | Hybrid HVF (`./tools/boot_hvf.sh`) | Pure TCG (`./tools/boot_m4.sh`) |
| :--- | :--- | :--- |
| **Cold Boot to One UI 5.1 Home** | **~30 seconds** (8× Apple Silicon HVF vCPUs) | ~5–6 minutes (8× multi-threaded TCG) |
| **Instant Resume (`loadvm`)** | — | **~2 seconds** (`SNAP=launcher`) |
| **TrustZone & Keymint** | **Real stock ATF `1.6_s` + TEEGRIS `4.2.0.0`** via Shared-RAM TCG-TEE Sidecar | Real stock ATF `1.6_s` + TEEGRIS `4.2.0.0` in-process |
| **GPU Acceleration** | Stock `mali` DDK `r32p1` + `libGLES_mali.so` on **Mali-G52 MC2 → Native Apple Metal** (Bifrost v7 → MSL, **~60 FPS**, >99% Metal offload, ~24–28% idle CPU, 1.5s hot-reload) | Software Bifrost v7 CPU backend (or Apple Metal on macOS) |
| **Networking** | **Live Internet (`eth0`)** via emulated MediaTek MUSB OTG + USB-Ethernet CDC-ECM (`slirp` NAT + DHCP + DNS) | Same |
| **Storage** | 16 GiB sparse GPT eMMC (`MSDC0`) + virtual FAT32 microSD (`MSDC1`) | Same |
| **Display & Input** | 720×1600 HD+ Cocoa window + native toolbar (`Power`, `Unlock`, `Vol±`, `Awake`) + FocalTech touch | Same |

---

## Architecture

Because Apple Silicon's `Hypervisor.framework` (`HVF`) runs guest vCPUs at EL1/EL0 without EL3/Secure World, QEMUdroid uses a **Hybrid HVF + Shared-RAM TCG-TEE Sidecar** design:

```mermaid
flowchart LR
    subgraph HVF["Host Process 1: Native Apple Silicon HVF (-accel hvf, 8 vCPUs)"]
        K["Stock Samsung Linux 4.19 + Android 13 / One UI 5.1"]
        B["SMC / HVC Bridge (mt6768_tee_bridge.c)"]
        M["Mali-G52 MC2 Bifrost v7 Emulator (mt6768_mali_*.c)"]
        D["MediaTek dispsys + CMDQ + FocalTech Touch + Cocoa UI"]
        K --> B
        K --> M
        K --> D
    end

    RAM[("4 GiB Shared Guest RAM<br/>(memory-backend-file, share=on)")]

    subgraph TEE["Host Process 2: TCG-TEE Sidecar (-accel tcg, EL3 / S-EL1)"]
        ATF["Real Stock ARM Trusted Firmware 1.6_s (EL3)"]
        TGR["Real Stock Samsung TEEGRIS 4.2.0.0 + tzar.img (S-EL1)"]
        DXCC["ARM CryptoCell DXCC-312 HUK KDF"]
        ATF <--> TGR
        TGR <--> DXCC
    end

    HVF <--> RAM
    TEE <--> RAM
    B <-->|"Unix socket SMC RPC + Group-1 NS SPIs (INTID 294)"| ATF
```

### Repository Layout (`qemu/` & `tools/`)

| Module | Description |
| :--- | :--- |
| `qemu/hw/arm/mt6768_a05m.c` | Board wiring, 4 GiB RAM + SRAM1/2, 8× Cortex-A55, GICv3, LK DTB fixups |
| `qemu/hw/arm/mt6768_cpu.c` | Cortex-A55 IMPDEF/DSU/PMU registers + `MPIDR_EL1.MT=1` (`0x81000000..0x81000700`) |
| `qemu/hw/arm/mt6768_soc.c/.h` | APUART0/1, Systimer 13 MHz, SPM (ATF PSCI `CPU_ON` + power domains), INFRACFG_AO, TOPCKGEN, I2C0..8, M4U IOMMU (MVA→PA), ChipID, TRNG |
| `qemu/hw/arm/mt6768_pmic.c/.h` | PMIC Wrapper + MT6358 PMIC (bucks/LDOs/AUXADC), SSPM IPI mailboxes, EEM/PTPOD, CPU-DVFS CSRAM |
| `qemu/hw/arm/mt6768_msdc.c/.h` | `MSDC0` eMMC 5.0 (GPD/BD DMA) + `MSDC1` SDHC v2.0 virtual microSD card (`vold`/FUSE) |
| `qemu/hw/arm/mt6768_tee.c/.h` | Real EL3 boot of stock ATF `1.6_s` → Samsung TEEGRIS `4.2.0.0` + `tzar.img` (`SMC 0xb2000014`) + ARM CryptoCell DXCC-312 HUK KDF |
| `qemu/hw/arm/mt6768_tee_bridge.c/.h` | Shared-RAM TCG-TEE Sidecar + HVF `SMC`/`HVC` bridge + in-RAM 64-bit EL0 promotion (`vendor.audio-hal`, `media.omx`, `media.c2`, `zygote_secondary` WebView64 proxy, `dex2oat32` fast fallback) |
| `qemu/hw/arm/mt6768_{audio_hal64,media_hal64,zygote32_stub64}.h` | Auto-generated 1-page ARM64 PIE shims (`tools/gen_*.py`) for Apple Silicon HVF (no hardware AArch32 EL0) |
| `qemu/target/arm/hvf/hvf.c` | Minimal HVF hooks: `hvf_emulate_mmio_non_isv()` (`DC ZVA`, `LDP/STP`, SIMD/pre-post-index MMIO) + `SMC`/`HVC` handler registration |
| `qemu/hw/arm/mt6768_cmdq.c/.h` | MediaTek Global Command Engine (GCE / CMDQ @ `0x10238000`) 64-bit instruction executor |
| `qemu/hw/arm/mt6768_disp.c/.h` | MediaTek `dispsys` (`OVL0`, `OVL0_2L`, `RDMA0`, `DSI0`, `mm_mutex`) + atomic OVL frame latch + 60 Hz VSYNC + 720×1600 display console |
| `qemu/hw/arm/mt6768_mali.c/.h` | ARM Mali-G52 MC2 (Bifrost v7, `GPU_ID 0x72120000`) control, PM, 4-level LPAE MMU, Job Manager (`JS0..JS2`), `VMState`, and `dlopen` hot-reload |
| `qemu/hw/arm/mt6768_mali_metal.m/.h` | Native **Apple Metal** hardware GPU backend (macOS / Apple Silicon Unified Memory zero-copy RT, Bifrost v7 → MSL 2.x fragment shader compiler, hardware triangle rasterization, texture sampling, fixed-function alpha blending) |
| `qemu/hw/arm/mt6768_mali_{bifrost,exec,raster,mem}.c`, `mt6768_mali_gpu.h` | Mali-G52 Bifrost v7 GPU engine: Job Chain walker, Bifrost v7 ISA + Bifrost→MSL compiler (`+TEXC`/`texelFetch`, `+LD_VAR`, `+LEA_ATTR_IMM`, `*FMA_RSCALE` `.left`/`.n`/`.scale16`, `*FREXPE`/`*FREXPM`/`+FLOGD`, `+BLEND` & recursive Blend Shaders, `+ATEST`, Pre/Post-Frame Shaders), Metal pass batching + CPU fallback, 32×32 Tile Enable Map, AFBC/u-interleaved/linear codecs |
| `qemu/hw/arm/mt6768_usb.c/.h` | MediaTek MUSB OTG host controller + virtual USB-Ethernet CDC-ECM adapter wired to QEMU user-mode networking (`slirp` NAT, live `eth0` in Android) |
| `qemu/hw/arm/mt6768_input.c/.h` | FocalTech FT8057S SPI2 touchscreen + EINT0 IRQ controller and MTK Keypad (`mtk-kpd`) |
| `qemu/ui/cocoa.m` | Native macOS Cocoa titlebar toolbar (`Power`, `Unlock`, `Vol+`, `Vol-`, `Awake`) + accurate ABS touch dispatch |
| `tools/reload_gpu.sh` | Live-compiles & hot-swaps the Mali-G52 GPU backend into a running VM in **~0.85s** without rebooting Android |
| `tools/gpu_debug_apk/` | Pure Java + OpenGL ES 3.0 8-scene GPU diagnostic APK (`7: AUDIT` automated `glReadPixels` scoreboard) |
| `tools/qmp_ctl.py` | QMP automation CLI (`status`, `shot`, `tap`, `swipe`, `key`, `savevm`, `loadvm`, `snapshots`, `quit`) |

---

## Milestones

- [x] **M1 — Kernel Boot:** Unmodified stock Samsung Linux 4.19 kernel + DTB + ramdisk on 8 CPUs to Android `/init`.
- [x] **M2 — eMMC & Android Userspace:** Sparse 16 GiB GPT eMMC (`tools/build_emmc.py`) + `mtk-msdc0` DMA; mounts EROFS `super` (`system`/`vendor`/`product`/`odm`) with `dm-verity`, `prism`, `optics`, `efs`, `sec_efs`.
- [x] **M3 — Real TrustZone & FBE `/data`:** Boots real stock ATF `1.6_s` (EL3) → Samsung TEEGRIS `4.2.0.0` (S-EL1) + `tzar.img` + Keymint `100.2.05` + `tzdaemon`/`tzts_daemon`; mounts encrypted `/data` (`init_user0` = 0), activates all 13 APEXes, starts `zygote`, `gralloc`, `hwcomposer-2-1`, and `surfaceflinger`.
- [x] **M4 — Display (`mtkfb`/`dispsys`), Mali-G52 Bifrost v7 GPU & Touch:**
  - GCE/CMDQ executes display command buffers with zero timeouts
  - `mtkfb` drives `virtual_dsi_vdo_default` (720×1600 HD+) with atomic `OVL0_2L` + `OVL0` frame latching
  - Stock `mali` DDK `r32p1-00bet5` & `libGLES_mali.so` run live on emulated Mali-G52 MC2 (`arch 7.2.1 r0p0`)
  - Interactive touch via FocalTech FT8057S SPI2 + EINT0 and hardware keys via `mtk-kpd`
- [x] **M5 — Samsung One UI 5.1 Home Launcher & Instant Snapshots (`savevm`/`loadvm`):**
  - Full `VMState` serialization across all MT6768 SoC, PMIC, MSDC, CMDQ, Display, Mali GPU, and Input devices
  - Live Samsung One UI 5.1 Lock Screen, Home Launcher, Recents, App Drawer, and Settings interactive in QEMU Cocoa window
  - ~2-second instant resume via `SNAP=launcher ./tools/boot_m4.sh`
- [x] **M6 — Hybrid HVF Acceleration, Live GPU Hot-Reload, Virtual microSD & Mali-G52 Audit:**
  - Native 8-core Apple Silicon HVF (`./tools/boot_hvf.sh`) bridged to real ATF + TEEGRIS sidecar (~30s cold boot, ~12× faster than TCG)
  - Dedicated Mali-G52 GLES 3.0 diagnostic APK (`tools/gpu_debug_apk/`) achieving **`7/7 PASS`** + `0.85s` live `dlopen` GPU hot-reload (`./tools/reload_gpu.sh`)
  - Fixed Bifrost `+LEA_ATTR_IMM`, multi-rect Fragment Jobs, `pre_frame0==0` clear writeback, recursive `BLEND_SHADER`, `*FMA_RSCALE` `.left`/`.n`/`.scale16` (Skia rounded rects), and 32×32 Tile Enable Map
  - Virtual FAT32 microSD (`MSDC1` SDHC v2.0) + 64-bit `media.omx`/`media.c2` & `WebViewZygote` proxy + macOS Cocoa toolbar

- [x] **M7 — Native Apple Metal GPU Backend (60 FPS), USB-Ethernet Internet & OVL Cascade:**
  - **Native Apple Metal Backend (`mt6768_mali_metal.m/.h` + Bifrost v7 → MSL compiler):** Translates stock `libGLES_mali.so` Bifrost v7 fragment shaders directly to Metal Shading Language (MSL 2.x) on Apple Silicon Unified Memory (zero-copy RT, hardware rasterization, hardware texture sampling, algebraic Mali 12-bit blend → Metal pipeline solver). Achieves **`60 FPS` (`59.6–61.7 FPS`)**, **`7/7 PASS`** on `GpuDebug`, **>99% Metal offload** in One UI, **22× lower CPU shader load**, and **~24–28% idle CPU**.
  - **Live Internet (`eth0`):** Emulated MediaTek `MUSB` OTG host controller + virtual USB-Ethernet CDC-ECM (`mt6768_usb.c/.h`) wired to QEMU `slirp` NAT for full DHCP/DNS/HTTPS connectivity in Android.
  - **Display OVL Cascade & Blending:** Dynamic `OVL_SRC_CON.BG_IN` (`OVL0_2L → OVL0`) ordering, `CONST_BLD`, `COLOR`/`DIM` constant layers, and interleaved `OVL_DATAPATH_EXT_CON` (`EL0..EL2`) for crisp Status Bar, Navigation Bar, and Notification Shade transparency.

### Roadmap (M8+)

- [ ] **GPU Polish:** Hardware depth/stencil attachment in Metal passes, Home screen `ImageWallpaper` / notification blur polish, and Vulkan/OpenGL host backend for Linux.
- [ ] **Native ADB over USB:** Emulate MediaTek `MUSB` peripheral/gadget mode (`FunctionFS`) for direct `adb` over USB alongside `eth0`.
- [ ] **32-bit App Execution on Apple Silicon HVF:** Route AArch32 EL0 apps transparently via a TCG helper or user-mode translation path while keeping the kernel and 64-bit userspace on HVF.

---

## Known Limitations

- **Apple Silicon HVF & 32-bit APKs:** Apple Silicon CPUs do not support hardware AArch32 EL0 (`EL0_32`). 64-bit apps and universal 32/64-bit apps (including WebView) run natively under HVF, while legacy 32-bit-only (`armeabi`/`armeabi-v7a`) APKs require pure TCG mode (`./tools/boot_m4.sh`).
- **Wireless Radios:** Wi-Fi (`mtk-wmt`/Connsys) and cellular modem (`CCCI`) are not yet emulated; internet access is provided automatically over USB-Ethernet (`eth0`).
- **Minor GPU Visual Quirks:** Hardware stencil testing is not yet enabled, and passes requiring depth buffers or custom blend shaders transparently fall back to the CPU Bifrost engine.

---

## Building & Running

### Prerequisites

- **macOS (Apple Silicon recommended)** for HVF mode (`-accel hvf`), or macOS/Linux for pure TCG mode
- **QEMU 10.0.0** source tarball + standard QEMU build dependencies (`meson`, `ninja`, `pkg-config`, `glib`, `pixman`, `lz4`)
- Your own unmodified stock **Samsung Galaxy A05 (`SM-A055M`)** Android 13 Odin firmware archives (`AP`, `BL`, `CP`, `CSC`) — *not included in this repository*

### 1. Overlay onto QEMU 10.0.0 and Build

Extract the official QEMU 10.0.0 source into `qemu/` without overwriting the tracked QEMUdroid files (or copy the tracked files from `qemu/` over a fresh QEMU 10.0.0 tree), then configure and build:

```bash
cd qemu
./configure --target-list=aarch64-softmmu --enable-cocoa
ninja -C build qemu-system-aarch64
```

### 2. Unpack Your Stock Firmware & Build the Sparse eMMC Image

Place your stock `SM-A055M` Odin `.tar.md5` archives in `firmware/`, unpack the images (`boot.img`, `tee-verified.img`, `tzar.img`, `A05M_EUR_OPEN.pit`) into `unpacked/` and extract `Image`, `ramdisk.raw`, `boot_dtb_0.dtb`, `tee-verified_0_atf.bin`, and `tee-verified_3_tee.bin` into `unpacked/extracted/` (see `tools/inspect_firmware.py`), then build the sparse 16 GiB GPT eMMC image:

```bash
python3 tools/build_emmc.py
```

### 3. Boot Samsung One UI 5.1

**Recommended — Hybrid Apple Silicon HVF (~30s cold boot):**

```bash
./tools/boot_hvf.sh
```

**Pure TCG mode (single-process ATF + TEEGRIS, or ~2s QCOW2 snapshot resume):**

```bash
./tools/boot_m4.sh

# Or resume a saved QCOW2 snapshot in ~2 seconds:
SNAP=launcher ./tools/boot_m4.sh
```

### 4. Developer Workflow (QMP, GPU Hot-Reload & Diagnostic APK)

```bash
# Take a screenshot or send touch/key events via QMP:
python3 tools/qmp_ctl.py shot /tmp/screen.png
python3 tools/qmp_ctl.py tap 360 800
python3 tools/qmp_ctl.py swipe 360 1300 360 400

# Live hot-reload changes to qemu/hw/arm/mt6768_mali_*.c in ~0.85s (no reboot):
./tools/reload_gpu.sh

# Build the Mali-G52 GLES 3.0 diagnostic APK & pack it onto emmc/sdcard.img:
ANDROID_HOME=~/Library/Android/sdk ./tools/gpu_debug_apk/build.sh
```

---

## Legal & Disclaimer

- **License:** [GNU General Public License v2.0](LICENSE) (matching QEMU).
- **No Proprietary Firmware Included:** This repository contains **zero** Samsung, MediaTek, or ARM proprietary firmware, ROM images, or APKs. Users must legally supply their own stock `SM-A055M` firmware.
- **Trademarks:** Samsung, Galaxy, One UI, TEEGRIS, MediaTek, Helio, ARM, Mali, and Android are trademarks of their respective owners. This is an independent systems emulation and security research project and is not affiliated with or endorsed by Samsung Electronics, MediaTek, or Arm Ltd.
