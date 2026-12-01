/*
 * MediaTek MT6768 MSDC0/MSDC1 eMMC/SD Host Controller + eMMC 5.0 Card Model
 *
 * Implements the GPD/BD scatter-gather DMA engine and JEDEC eMMC command set
 * expected by Linux drivers/mmc/host/mtk-sd.c (support_64g = true, 36-bit DMA).
 * Backed directly by a QEMU BlockBackend (-drive if=none,id=emmc,...).
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/bswap.h"
#include "qapi/error.h"
#include "block/block-common.h"
#include "exec/address-spaces.h"
#include "system/block-backend.h"
#include "system/dma.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "mt6768_msdc.h"

/* MSDC register offsets (drivers/mmc/host/mtk-sd.c) */
#define MSDC_CFG         0x00
#define MSDC_IOCON       0x04
#define MSDC_PS          0x08
#define MSDC_INT         0x0c
#define MSDC_INTEN       0x10
#define MSDC_FIFOCS      0x14
#define MSDC_TXDATA      0x18
#define MSDC_RXDATA      0x1c
#define SDC_CFG          0x30
#define SDC_CMD          0x34
#define SDC_ARG          0x38
#define SDC_STS          0x3c
#define SDC_RESP0        0x40
#define SDC_RESP1        0x44
#define SDC_RESP2        0x48
#define SDC_RESP3        0x4c
#define SDC_BLK_NUM      0x50
#define SDC_ACMD_RESP    0x80
#define DMA_SA_H4BIT     0x8c
#define MSDC_DMA_SA      0x90
#define MSDC_DMA_CTRL    0x98
#define MSDC_DMA_CFG     0x9c

/* MSDC_INT bits */
#define MSDC_INT_ACMDRDY     (1u << 3)
#define MSDC_INT_CMDRDY      (1u << 8)
#define MSDC_INT_CMDTMO      (1u << 9)
#define MSDC_INT_XFER_COMPL  (1u << 12)
#define MSDC_INT_DXFER_DONE  (1u << 13)
#define MSDC_INT_DATTMO      (1u << 14)

/* MSDC_DMA_CTRL bits */
#define MSDC_DMA_CTRL_START  (1u << 0)
#define MSDC_DMA_CTRL_STOP   (1u << 1)

/* GPD/BD descriptor flags */
#define GPDMA_DESC_HWO       (1u << 0)
#define GPDMA_DESC_BDP       (1u << 1)
#define BDMA_DESC_EOL        (1u << 0)

/* Standard eMMC R1 status: CURRENT_STATE=TRAN(4) | READY_FOR_DATA(1) */
#define MMC_R1_TRAN_READY    0x00000900u

typedef struct {
    const char *name;
    uint32_t regs[0x100];
    qemu_irq irq;
    BlockBackend *blk;
    uint64_t total_sectors;

    /* eMMC card state */
    uint8_t ext_csd[512];
    uint16_t rca;
    uint32_t erase_start;
    uint32_t erase_end;

    /* Pending data transfer armed by SDC_CMD, executed by MSDC_DMA_CTRL_START or PIO */
    bool data_pending;
    bool data_is_write;
    bool data_is_extcsd;
    uint64_t data_lba;
    uint32_t data_blocks;
    uint32_t data_blksz;

    /* SDHC card state (transient, for mtk-msdc1 virtual microSD) */
    bool is_sd;
    bool app_cmd;
    uint8_t data_buf[64];
    uint32_t data_buf_len;
    uint32_t pio_pos;
} MtkMsdcDev;

static void mtk_msdc_update_irq(MtkMsdcDev *s)
{
    bool level = (s->regs[MSDC_INT >> 2] & s->regs[MSDC_INTEN >> 2]) != 0;
    qemu_set_irq(s->irq, level ? 1 : 0);
}

static void mtk_msdc_init_ext_csd(MtkMsdcDev *s)
{
    uint8_t *e = s->ext_csd;
    memset(e, 0, sizeof(s->ext_csd));

    /* Supported command sets & basic eMMC 5.0 metadata */
    e[160] = 0x00; /* PARTITIONING_SUPPORT */
    e[166] = 0x15; /* WR_REL_PARAM */
    e[167] = 0x1f; /* WR_REL_SET */
    e[175] = 0x01; /* ERASE_GROUP_DEF */
    e[179] = 0x00; /* PARTITION_CONFIG */
    e[181] = 0x00; /* ERASED_MEM_CONT */
    e[183] = 0x00; /* BUS_WIDTH */
    e[185] = 0x00; /* HS_TIMING */
    e[192] = 0x07; /* EXT_CSD_REV = 7 (eMMC 5.0) */
    e[194] = 0x02; /* CSD_STRUCTURE = 2 */
    /* CARD_TYPE: HS 26MHz + HS 52MHz + DDR 52MHz 1.8V (skip HS200/400 tuning) */
    e[196] = 0x07;
    e[212] = (uint8_t)(s->total_sectors & 0xff);
    e[213] = (uint8_t)((s->total_sectors >> 8) & 0xff);
    e[214] = (uint8_t)((s->total_sectors >> 16) & 0xff);
    e[215] = (uint8_t)((s->total_sectors >> 24) & 0xff);
    e[221] = 0x01; /* HC_WP_GRP_SIZE */
    e[222] = 0x01; /* REL_WR_SEC_C */
    e[224] = 0x01; /* HC_ERASE_GRP_SIZE */
    e[225] = 0x10; /* S_A_TIMEOUT */
    e[226] = 0x00; /* BOOT_SIZE_MULT (user area only) */
    e[228] = 0x00; /* BOOT_INFO */
    e[247] = 0x01; /* S_CMD_SET */
    e[248] = 0x0a; /* GENERIC_CMD6_TIME (100ms) */
    e[268] = 0x00; /* BKOPS_SUPPORT */
    e[308] = 0x00; /* CMDQ_SUPPORT = 0 (use standard GPD/BD DMA) */
}

static void mtk_msdc_exec_cmd(MtkMsdcDev *s, uint32_t rawcmd)
{
    uint32_t opcode = rawcmd & 0x3f;
    uint32_t arg = s->regs[SDC_ARG >> 2];
    uint32_t blksz = (rawcmd >> 16) & 0xfff;
    uint32_t auto_cmd = (rawcmd >> 28) & 0x3;

    bool is_app = s->app_cmd;
    s->app_cmd = false;

    s->data_pending = false;
    s->data_buf_len = 0;
    s->pio_pos = 0;
    s->regs[SDC_RESP0 >> 2] = 0;
    s->regs[SDC_RESP1 >> 2] = 0;
    s->regs[SDC_RESP2 >> 2] = 0;
    s->regs[SDC_RESP3 >> 2] = 0;

    if (!s->blk) {
        /* No card attached (e.g. MSDC1 microSD slot) */
        s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
        mtk_msdc_update_irq(s);
        return;
    }

    if (auto_cmd) {
        s->regs[SDC_ACMD_RESP >> 2] = MMC_R1_TRAN_READY;
        s->regs[MSDC_INT >> 2] |= MSDC_INT_ACMDRDY;
    }

    if (s->is_sd && is_app) {
        switch (opcode) {
        case 6:  /* ACMD6: SET_BUS_WIDTH */
        case 23: /* ACMD23: SET_WR_BLK_ERASE_COUNT */
        case 42: /* ACMD42: SET_CLR_CARD_DETECT */
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY | 0x20u;
            break;
        case 13: /* ACMD13: SD_STATUS (64 bytes) */
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY | 0x20u;
            memset(s->data_buf, 0, 64);
            s->data_buf_len = 64;
            s->data_pending = true;
            s->data_is_write = false;
            s->data_is_extcsd = false;
            s->data_blocks = 1;
            s->data_blksz = blksz ? blksz : 64;
            break;
        case 22: /* ACMD22: SEND_NUM_WR_BLOCKS (4 bytes) */
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY | 0x20u;
            memset(s->data_buf, 0, 4);
            s->data_buf_len = 4;
            s->data_pending = true;
            s->data_is_write = false;
            s->data_is_extcsd = false;
            s->data_blocks = 1;
            s->data_blksz = 4;
            break;
        case 41: /* ACMD41: SD_SEND_OP_COND (ready + SDHC CCS=1 + 3.2-3.4V, no S18A) */
            s->regs[SDC_RESP0 >> 2] = 0xC0FF8000u;
            break;
        case 51: /* ACMD51: SEND_SCR (8 bytes: SD_SPEC=2, 1/4-bit bus width) */
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY | 0x20u;
            memset(s->data_buf, 0, 8);
            s->data_buf[0] = 0x02; /* SCR_STRUCTURE=0, SD_SPEC=2 (v2.00+) */
            s->data_buf[1] = 0x35; /* DATA_STAT_AFTER_ERASE=0, SD_SECURITY=3, SD_BUS_WIDTHS=5 (1|4-bit) */
            s->data_buf_len = 8;
            s->data_pending = true;
            s->data_is_write = false;
            s->data_is_extcsd = false;
            s->data_blocks = 1;
            s->data_blksz = blksz ? blksz : 8;
            break;
        default:
            s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
            mtk_msdc_update_irq(s);
            return;
        }
        s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDRDY;
        mtk_msdc_update_irq(s);
        return;
    }

    switch (opcode) {
    case 0: /* GO_IDLE_STATE */
        s->rca = 0;
        break;
    case 1: /* SEND_OP_COND (MMC only; SD cards must timeout) */
        if (s->is_sd) {
            s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
            mtk_msdc_update_irq(s);
            return;
        }
        s->regs[SDC_RESP0 >> 2] = 0xC0FF8080u;
        break;
    case 2: /* ALL_SEND_CID (128-bit R2: rsp[0]=RESP3 .. rsp[3]=RESP0) */
        /* MID=0x15 (Samsung), CBX=0x01 (BGA), OID=0x00, PNM="A05QEM" */
        s->regs[SDC_RESP3 >> 2] = 0x15010041u;
        s->regs[SDC_RESP2 >> 2] = 0x30355145u;
        s->regs[SDC_RESP1 >> 2] = 0x4d000001u;
        s->regs[SDC_RESP0 >> 2] = 0x23456781u;
        break;
    case 3: /* SET_RELATIVE_ADDR (MMC) / SEND_RELATIVE_ADDR (SD) */
        if (s->is_sd) {
            s->rca = 0x1234;
            s->regs[SDC_RESP0 >> 2] = ((uint32_t)s->rca << 16) | 0x0500u;
        } else {
            s->rca = (uint16_t)(arg >> 16);
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        }
        break;
    case 5: /* SLEEP_AWAKE (MMC) / IO_SEND_OP_COND (SDIO -> timeout for SD mem) */
        if (s->is_sd) {
            s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
            mtk_msdc_update_irq(s);
            return;
        }
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    case 6: { /* SWITCH (MMC EXT_CSD) / SD_SWITCH (SD 64-byte status) */
        if (s->is_sd) {
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
            memset(s->data_buf, 0, 64);
            s->data_buf[1] = 0x01;  /* max current = 1 mA */
            s->data_buf[12] = 0x80;
            s->data_buf[13] = 0x03; /* Group 1 supports Default(0) + High-Speed(1) */
            s->data_buf[16] = (uint8_t)(arg & 0x0fu); /* selected group 1 function */
            s->data_buf_len = 64;
            s->data_pending = true;
            s->data_is_write = false;
            s->data_is_extcsd = false;
            s->data_blocks = 1;
            s->data_blksz = blksz ? blksz : 64;
            break;
        }
        uint8_t access = (arg >> 24) & 0x3;
        uint8_t index = (arg >> 16) & 0xff;
        uint8_t value = (arg >> 8) & 0xff;
        if (access == 3) {
            s->ext_csd[index] = value;
        } else if (access == 1) {
            s->ext_csd[index] |= value;
        } else if (access == 2) {
            s->ext_csd[index] &= ~value;
        }
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    }
    case 7: /* SELECT_CARD */
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    case 8: /* SEND_EXT_CSD (MMC) / SEND_IF_COND (SD v2.0) */
        if (s->is_sd) {
            s->regs[SDC_RESP0 >> 2] = arg;
            break;
        }
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        s->data_pending = true;
        s->data_is_write = false;
        s->data_is_extcsd = true;
        s->data_lba = 0;
        s->data_blocks = 1;
        s->data_blksz = blksz ? blksz : 512;
        break;
    case 9: /* SEND_CSD (128-bit R2) */
        if (s->is_sd) {
            /* SDHC CSD v2.0: capacity = (C_SIZE + 1) * 512 KiB */
            uint32_t c_size = (s->total_sectors >= 1024ULL)
                              ? (uint32_t)((s->total_sectors / 1024ULL) - 1ULL) : 0;
            s->regs[SDC_RESP3 >> 2] = 0x400E0032u;
            s->regs[SDC_RESP2 >> 2] = 0x5B590000u | ((c_size >> 16) & 0x3fu);
            s->regs[SDC_RESP1 >> 2] = ((c_size & 0xffffu) << 16) | 0x7F80u;
            s->regs[SDC_RESP0 >> 2] = 0x0A400001u;
            break;
        }
        s->regs[SDC_RESP3 >> 2] = 0xD0270132u;
        s->regs[SDC_RESP2 >> 2] = 0x0F5903FFu;
        s->regs[SDC_RESP1 >> 2] = 0xFFFFFFE7u;
        s->regs[SDC_RESP0 >> 2] = 0x8A404000u;
        break;
    case 55: /* APP_CMD (SD prefix) */
        if (s->is_sd) {
            s->app_cmd = true;
            s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY | 0x20u;
            break;
        }
        s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
        mtk_msdc_update_irq(s);
        return;
    case 10: /* SEND_CID */
        s->regs[SDC_RESP3 >> 2] = 0x15010041u;
        s->regs[SDC_RESP2 >> 2] = 0x30355145u;
        s->regs[SDC_RESP1 >> 2] = 0x4d000001u;
        s->regs[SDC_RESP0 >> 2] = 0x23456781u;
        break;
    case 12: /* STOP_TRANSMISSION */
    case 13: /* SEND_STATUS */
    case 16: /* SET_BLOCKLEN */
    case 23: /* SET_BLOCK_COUNT */
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    case 17: /* READ_SINGLE_BLOCK */
    case 18: /* READ_MULTIPLE_BLOCK */
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        s->data_pending = true;
        s->data_is_write = false;
        s->data_is_extcsd = false;
        s->data_lba = arg;
        s->data_blocks = s->regs[SDC_BLK_NUM >> 2] ? s->regs[SDC_BLK_NUM >> 2] : 1;
        s->data_blksz = blksz ? blksz : 512;
        break;
    case 24: /* WRITE_SINGLE_BLOCK */
    case 25: /* WRITE_MULTIPLE_BLOCK */
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        s->data_pending = true;
        s->data_is_write = true;
        s->data_is_extcsd = false;
        s->data_lba = arg;
        s->data_blocks = s->regs[SDC_BLK_NUM >> 2] ? s->regs[SDC_BLK_NUM >> 2] : 1;
        s->data_blksz = blksz ? blksz : 512;
        break;
    case 35: /* ERASE_GROUP_START */
        s->erase_start = arg;
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    case 36: /* ERASE_GROUP_END */
        s->erase_end = arg;
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    case 38: /* ERASE / TRIM / DISCARD */
        if (s->erase_end >= s->erase_start && s->erase_end < s->total_sectors) {
            int64_t off = (int64_t)s->erase_start * 512;
            int64_t len = (int64_t)(s->erase_end - s->erase_start + 1) * 512;
            if (len <= 32 * 1024 * 1024) {
                blk_pwrite_zeroes(s->blk, off, len, BDRV_REQ_MAY_UNMAP);
            }
        }
        s->regs[SDC_RESP0 >> 2] = MMC_R1_TRAN_READY;
        break;
    default:
        /* Unknown or SD-only command -> timeout */
        qemu_log_mask(LOG_UNIMP, "%s: unsupported CMD%u arg=0x%x\n",
                      s->name, opcode, arg);
        s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDTMO;
        mtk_msdc_update_irq(s);
        return;
    }

    s->regs[MSDC_INT >> 2] |= MSDC_INT_CMDRDY;
    mtk_msdc_update_irq(s);
}

static void mtk_msdc_transfer_chunk(MtkMsdcDev *s, hwaddr buf_addr,
                                    uint32_t len, uint64_t *byte_off)
{
    if (!len) {
        return;
    }

    if (s->data_buf_len > 0) {
        uint64_t off = *byte_off;
        if (off < s->data_buf_len) {
            uint32_t n = MIN(len, (uint32_t)(s->data_buf_len - off));
            dma_memory_write(&address_space_memory, buf_addr,
                             s->data_buf + off, n, MEMTXATTRS_UNSPECIFIED);
        }
        *byte_off += len;
        return;
    }

    if (s->data_is_extcsd) {
        uint64_t off = *byte_off;
        if (off < sizeof(s->ext_csd)) {
            uint32_t n = MIN(len, (uint32_t)(sizeof(s->ext_csd) - off));
            dma_memory_write(&address_space_memory, buf_addr,
                             s->ext_csd + off, n, MEMTXATTRS_UNSPECIFIED);
        }
        *byte_off += len;
        return;
    }

    uint8_t *tmp = g_malloc(len);
    if (s->data_is_write) {
        dma_memory_read(&address_space_memory, buf_addr, tmp, len,
                        MEMTXATTRS_UNSPECIFIED);
        if (!s->is_sd && *byte_off < 34 * 512) {
            /* Protect eMMC MBR + Primary GPT from raw RPMB/boot0 probes */
        } else if (blk_pwrite(s->blk, *byte_off, len, tmp, 0) < 0) {
            qemu_log_mask(LOG_GUEST_ERROR, "%s: blk_pwrite failed @ 0x%" PRIx64 "\n",
                          s->name, *byte_off);
        }
    } else {
        if (blk_pread(s->blk, *byte_off, len, tmp, 0) < 0) {
            memset(tmp, 0, len);
            qemu_log_mask(LOG_GUEST_ERROR, "%s: blk_pread failed @ 0x%" PRIx64 "\n",
                          s->name, *byte_off);
        }
        dma_memory_write(&address_space_memory, buf_addr, tmp, len,
                         MEMTXATTRS_UNSPECIFIED);
    }
    g_free(tmp);
    *byte_off += len;
}

static void mtk_msdc_exec_dma(MtkMsdcDev *s)
{
    if (!s->blk || !s->data_pending) {
        s->regs[MSDC_INT >> 2] |= MSDC_INT_DATTMO;
        mtk_msdc_update_irq(s);
        return;
    }

    uint64_t gpd_addr = ((uint64_t)(s->regs[DMA_SA_H4BIT >> 2] & 0xf) << 32) |
                        s->regs[MSDC_DMA_SA >> 2];
    uint32_t gpd[4] = { 0 };
    dma_memory_read(&address_space_memory, gpd_addr, gpd, sizeof(gpd),
                    MEMTXATTRS_UNSPECIFIED);
    uint32_t gpd_info = le32_to_cpu(gpd[0]);
    uint32_t gpd_ptr  = le32_to_cpu(gpd[2]);
    uint32_t gpd_len  = le32_to_cpu(gpd[3]);

    uint64_t byte_off = (s->data_is_extcsd || s->data_buf_len > 0)
                        ? 0 : (s->data_lba * 512ULL);
    uint64_t total_expected = (uint64_t)s->data_blocks * s->data_blksz;
    uint64_t transferred = 0;

    if (gpd_info & GPDMA_DESC_BDP) {
        uint64_t bd_addr = ((uint64_t)((gpd_info >> 28) & 0xf) << 32) | gpd_ptr;
        for (int i = 0; i < 4096 && transferred < total_expected; i++) {
            uint32_t bd[4] = { 0 };
            dma_memory_read(&address_space_memory, bd_addr, bd, sizeof(bd),
                            MEMTXATTRS_UNSPECIFIED);
            uint32_t bd_info = le32_to_cpu(bd[0]);
            uint32_t bd_next = le32_to_cpu(bd[1]);
            uint32_t bd_ptr  = le32_to_cpu(bd[2]);
            uint32_t bd_len  = le32_to_cpu(bd[3]) & 0xffffffu; /* BUFLEN_EXT */

            uint64_t buf_addr = ((uint64_t)((bd_info >> 28) & 0xf) << 32) | bd_ptr;
            uint32_t chunk = (uint32_t)MIN((uint64_t)bd_len,
                                           total_expected - transferred);
            mtk_msdc_transfer_chunk(s, buf_addr, chunk, &byte_off);
            transferred += chunk;

            if (bd_info & BDMA_DESC_EOL) {
                break;
            }
            bd_addr = ((uint64_t)((bd_info >> 24) & 0xf) << 32) | bd_next;
        }
    } else {
        uint64_t buf_addr = ((uint64_t)((gpd_info >> 28) & 0xf) << 32) | gpd_ptr;
        uint32_t len = gpd_len & 0xffffu;
        mtk_msdc_transfer_chunk(s, buf_addr, len, &byte_off);
    }

    /* Clear HWO in GPD */
    uint32_t new_gpd_info = cpu_to_le32(gpd_info & ~GPDMA_DESC_HWO);
    dma_memory_write(&address_space_memory, gpd_addr, &new_gpd_info, 4,
                     MEMTXATTRS_UNSPECIFIED);

    s->data_pending = false;
    s->regs[MSDC_INT >> 2] |= MSDC_INT_XFER_COMPL | MSDC_INT_DXFER_DONE;
    mtk_msdc_update_irq(s);
}

static uint64_t mtk_msdc_dev_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkMsdcDev *s = opaque;
    if (addr == MSDC_CFG) {
        /* Always CKSTB (bit 7) and RST cleared (bit 2) */
        return (s->regs[0] & ~(1u << 2)) | (1u << 7);
    }
    if (addr == MSDC_PS) {
        /* DAT0..DAT7 idle high (bit 16 = DAT0 not busy), CMD high (bit 24) */
        return (s->regs[MSDC_PS >> 2] & 0x0000ffffu) | 0x01ff0000u;
    }
    if (addr == MSDC_FIFOCS) {
        uint32_t rxcnt = 0;
        if (s->data_pending && !s->data_is_write) {
            uint32_t total = s->data_buf_len ? s->data_buf_len
                             : (s->data_blocks * s->data_blksz);
            if (s->pio_pos < total) {
                rxcnt = MIN(128u, total - s->pio_pos);
            }
        }
        return (s->regs[MSDC_FIFOCS >> 2] & ~0xffu) | rxcnt;
    }
    if (addr == MSDC_RXDATA) {
        uint32_t val = 0;
        if (s->data_pending && !s->data_is_write) {
            uint32_t total = s->data_buf_len ? s->data_buf_len
                             : (s->data_blocks * s->data_blksz);
            uint8_t tmp[4] = { 0 };
            uint32_t n = MIN((uint32_t)size, (s->pio_pos < total) ? (total - s->pio_pos) : 0u);
            if (s->data_buf_len) {
                memcpy(tmp, s->data_buf + s->pio_pos, n);
            } else if (s->data_is_extcsd) {
                memcpy(tmp, s->ext_csd + s->pio_pos, n);
            } else if (s->blk && n) {
                blk_pread(s->blk, s->data_lba * 512ULL + s->pio_pos, n, tmp, 0);
            }
            s->pio_pos += n;
            memcpy(&val, tmp, 4);
            if (s->pio_pos >= total) {
                s->data_pending = false;
                s->regs[MSDC_INT >> 2] |= MSDC_INT_XFER_COMPL | MSDC_INT_DXFER_DONE;
                mtk_msdc_update_irq(s);
            }
        }
        return val;
    }
    if (addr == MSDC_DMA_CFG) {
        /* DMA never busy (STS bit 0 = 0) */
        return s->regs[MSDC_DMA_CFG >> 2] & ~1u;
    }
    if (addr == SDC_STS) {
        /* Never CMDBUSY / SDCBUSY */
        return 0;
    }
    if (addr < sizeof(s->regs)) {
        return s->regs[addr >> 2];
    }
    return 0;
}

static void mtk_msdc_dev_write(void *opaque, hwaddr addr, uint64_t val,
                               unsigned size)
{
    MtkMsdcDev *s = opaque;
    uint32_t v = (uint32_t)val;

    switch (addr) {
    case MSDC_CFG:
        s->regs[0] = (v & ~(1u << 2)) | (1u << 7);
        break;
    case MSDC_FIFOCS:
        /* Self-clearing FIFO CLR (bit 31) */
        s->regs[MSDC_FIFOCS >> 2] = v & ~(1u << 31);
        break;
    case MSDC_INT:
        /* Write-1-to-clear */
        s->regs[MSDC_INT >> 2] &= ~v;
        mtk_msdc_update_irq(s);
        break;
    case MSDC_INTEN:
        s->regs[MSDC_INTEN >> 2] = v;
        mtk_msdc_update_irq(s);
        break;
    case SDC_CMD:
        s->regs[SDC_CMD >> 2] = v;
        mtk_msdc_exec_cmd(s, v);
        break;
    case MSDC_DMA_CTRL:
        /* Self-clearing START (bit 0) and STOP (bit 1) */
        s->regs[MSDC_DMA_CTRL >> 2] = v & ~(MSDC_DMA_CTRL_START | MSDC_DMA_CTRL_STOP);
        if (v & MSDC_DMA_CTRL_START) {
            mtk_msdc_exec_dma(s);
        }
        break;
    default:
        if (addr < sizeof(s->regs)) {
            s->regs[addr >> 2] = v;
        }
        break;
    }
}

static const MemoryRegionOps mtk_msdc_dev_ops = {
    .read = mtk_msdc_dev_read,
    .write = mtk_msdc_dev_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

static int mtk_msdc_post_load(void *opaque, int version_id)
{
    mtk_msdc_update_irq(opaque);
    return 0;
}

static const VMStateDescription vmstate_mtk_msdc = {
    .name = "mtk-msdc",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = mtk_msdc_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(regs, MtkMsdcDev, 0x100),
        VMSTATE_UINT8_ARRAY(ext_csd, MtkMsdcDev, 512),
        VMSTATE_UINT16(rca, MtkMsdcDev),
        VMSTATE_UINT32(erase_start, MtkMsdcDev),
        VMSTATE_UINT32(erase_end, MtkMsdcDev),
        VMSTATE_BOOL(data_pending, MtkMsdcDev),
        VMSTATE_BOOL(data_is_write, MtkMsdcDev),
        VMSTATE_BOOL(data_is_extcsd, MtkMsdcDev),
        VMSTATE_UINT64(data_lba, MtkMsdcDev),
        VMSTATE_UINT32(data_blocks, MtkMsdcDev),
        VMSTATE_UINT32(data_blksz, MtkMsdcDev),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_msdc_create(MemoryRegion *sysmem, hwaddr base, qemu_irq irq,
                        const char *name, BlockBackend *blk)
{
    MtkMsdcDev *s = g_new0(MtkMsdcDev, 1);
    s->name = name;
    s->is_sd = (strcmp(name, "mtk-msdc1") == 0);
    s->irq = irq;
    s->blk = blk;
    if (blk) {
        blk_set_perm(blk, BLK_PERM_CONSISTENT_READ | BLK_PERM_WRITE,
                     BLK_PERM_ALL, &error_fatal);
        int64_t sz = blk_getlength(blk);
        s->total_sectors = (sz > 0) ? (uint64_t)(sz / 512) : 0;
        mtk_msdc_init_ext_csd(s);
        qemu_log_mask(LOG_UNIMP, "%s: attached %s image (%" PRIu64 " sectors = %.2f MiB)\n",
                      name, s->is_sd ? "SDHC" : "eMMC", s->total_sectors,
                      (double)(s->total_sectors * 512ULL) / (1024.0 * 1024.0));
    }

    MemoryRegion *mr = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr, NULL, &mtk_msdc_dev_ops, s, name, 0x10000);
    memory_region_add_subregion(sysmem, base, mr);
    vmstate_register_any(NULL, &vmstate_mtk_msdc, s);
}
