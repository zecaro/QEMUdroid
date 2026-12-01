/*
 * MediaTek MT6768 Touchscreen (SPI2 + FocalTech FT8057S + EINT0) & Keypad
 *
 * Allows direct mouse click/drag in the QEMU Cocoa window and hardware keys
 * (Esc=Back, Home/F1=Home, F3/PgUp=Vol+, F4/PgDn=Vol-, F12=Power) to drive
 * the unmodified Samsung Galaxy A05 stock Android kernel.
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "hw/irq.h"
#include "migration/vmstate.h"
#include "system/dma.h"
#include "ui/input.h"
#include "ui/console.h"
#include "mt6768_disp.h"
#include "mt6768_input.h"
#include <libfdt.h>

#define MT6768_EINT_BASE        0x1000b000
#define MT6768_EINT_SIZE        0x00001000
#define MT6768_IRQ_EINT         0xba

#define MT6768_SPI2_BASE        0x11012000
#define MT6768_SPI2_SIZE        0x00001000
#define MT6768_IRQ_SPI2         0x91

#define MT6768_KPD_BASE         0x10010000
#define MT6768_KPD_SIZE         0x00001000
#define MT6768_IRQ_KPD          0x49

/* SPI_MT65XX register offsets */
#define SPI_CFG0_REG            0x00
#define SPI_CFG1_REG            0x04
#define SPI_TX_SRC_REG          0x08
#define SPI_RX_DST_REG          0x0c
#define SPI_TX_DATA_REG         0x10
#define SPI_RX_DATA_REG         0x14
#define SPI_CMD_REG             0x18
#define SPI_STATUS0_REG         0x1c
#define SPI_STATUS1_REG         0x20
#define SPI_PAD_SEL_REG         0x24
#define SPI_CFG2_REG            0x28
#define SPI_TX_SRC_REG_64       0x2c
#define SPI_RX_DST_REG_64       0x30

#define SPI_CMD_ACT             (1u << 0)
#define SPI_CMD_RESUME          (1u << 1)
#define SPI_CMD_RST             (1u << 2)
#define SPI_CMD_PAUSE_EN        (1u << 4)
#define SPI_CMD_RX_DMA          (1u << 10)
#define SPI_CMD_TX_DMA          (1u << 11)
#define SPI_CMD_FINISH_IE       (1u << 16)
#define SPI_CMD_PAUSE_IE        (1u << 17)

/* FocalTech FT8057S touch event flags */
#define FTS_EVT_DOWN            0
#define FTS_EVT_UP              1
#define FTS_EVT_CONTACT         2

#define FTS_TOUCH_Q_SIZE        64

typedef struct {
    uint8_t  flag; /* FTS_EVT_DOWN / UP / CONTACT */
    uint16_t x;
    uint16_t y;
} FtsTouchEvent;

typedef struct {
    /* EINT state (7 banks = 224 lines) */
    uint32_t eint_stat[7];
    uint32_t eint_mask[7];
    uint32_t eint_sens[7];
    uint32_t eint_soft[7];
    uint32_t eint_pol[7];
    uint32_t eint_dom_en[7];
    uint32_t eint_dbnc[64];
    qemu_irq irq_eint;

    /* SPI2 state */
    uint32_t spi_regs[0x20];
    uint32_t spi_status0;
    uint8_t  spi_tx_fifo[64];
    uint32_t spi_tx_len;
    uint8_t  spi_rx_fifo[64];
    uint32_t spi_rx_len;
    uint32_t spi_rx_pos;
    qemu_irq irq_spi2;

    /* FocalTech FT8057S slave state */
    uint8_t  fts_ram[128 * 1024]; /* 128 KiB PRAM/DRAM buffer for host-download ECC */
    uint32_t fts_dl_addr;
    uint16_t fts_last_ecc;
    uint8_t  fts_flow_cnt;
    bool     fts_fw_running;

    /* Streaming SPI transaction buffer (handles multi-burst PAUSE/RESUME splits) */
    bool     fts_xfer_active;
    bool     fts_xfer_is_read;
    uint8_t  fts_xfer_reg;
    uint32_t fts_xfer_datalen;
    uint32_t fts_xfer_pos;
    uint8_t  fts_rx_buf[4096];
    uint32_t fts_rx_total;

    /* Queued touch events + live pointer tracking */
    FtsTouchEvent touch_q[FTS_TOUCH_Q_SIZE];
    uint32_t q_head;
    uint32_t q_tail;
    FtsTouchEvent cur_touch;
    bool     btn_down;
    uint16_t ptr_x;
    uint16_t ptr_y;
    int64_t  last_move_ns;
    QEMUTimer *touch_timer;

    /* MTK Keypad state */
    uint16_t kpd_mem[5];
    uint32_t kpd_regs[0x20];
    qemu_irq irq_kpd;
} MtkInputState;

static MtkInputState *g_mtk_input;

/* =========================================================================
 * 1. MediaTek EINT Controller (0x1000b000, GIC SPI 0xba)
 * ========================================================================= */
static void eint_update_irq(MtkInputState *s)
{
    bool pending = false;
    for (int w = 0; w < 7; w++) {
        if (s->eint_stat[w] & ~s->eint_mask[w] & s->eint_dom_en[w]) {
            pending = true;
            break;
        }
    }
    qemu_set_irq(s->irq_eint, pending ? 1 : 0);
}

static void eint_raise(MtkInputState *s, unsigned num)
{
    if (num >= 224) {
        return;
    }
    unsigned w = num >> 5;
    uint32_t bit = 1u << (num & 31);
    s->eint_stat[w] |= bit;
    eint_update_irq(s);
}

static uint64_t mtk_eint_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkInputState *s = opaque;
    if (addr < 0x1c) { /* EINT_STA */
        unsigned w = addr >> 2;
        return s->eint_stat[w] & ~s->eint_mask[w] & s->eint_dom_en[w];
    }
    if (addr >= 0x80 && addr < 0x9c) { /* EINT_MASK */
        return s->eint_mask[(addr - 0x80) >> 2];
    }
    if (addr >= 0x140 && addr < 0x15c) { /* SENS */
        return s->eint_sens[(addr - 0x140) >> 2];
    }
    if (addr >= 0x200 && addr < 0x21c) { /* SOFT */
        return s->eint_soft[(addr - 0x200) >> 2];
    }
    if (addr >= 0x300 && addr < 0x31c) { /* POL */
        return s->eint_pol[(addr - 0x300) >> 2];
    }
    if (addr >= 0x400 && addr < 0x41c) { /* D0EN */
        return s->eint_dom_en[(addr - 0x400) >> 2];
    }
    if (addr >= 0x500 && addr < 0x600) {
        return s->eint_dbnc[(addr - 0x500) >> 2];
    }
    return 0;
}

static void mtk_eint_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    MtkInputState *s = opaque;
    uint32_t v = (uint32_t)val;

    if (addr >= 0x40 && addr < 0x5c) { /* EINT_ACK (W1C) */
        s->eint_stat[(addr - 0x40) >> 2] &= ~v;
        eint_update_irq(s);
    } else if (addr >= 0xc0 && addr < 0xdc) { /* MASK_SET */
        s->eint_mask[(addr - 0xc0) >> 2] |= v;
        eint_update_irq(s);
    } else if (addr >= 0x100 && addr < 0x11c) { /* MASK_CLR */
        s->eint_mask[(addr - 0x100) >> 2] &= ~v;
        eint_update_irq(s);
    } else if (addr >= 0x180 && addr < 0x19c) { /* SENS_SET */
        s->eint_sens[(addr - 0x180) >> 2] |= v;
    } else if (addr >= 0x1c0 && addr < 0x1dc) { /* SENS_CLR */
        s->eint_sens[(addr - 0x1c0) >> 2] &= ~v;
    } else if (addr >= 0x240 && addr < 0x25c) { /* SOFT_SET */
        unsigned w = (addr - 0x240) >> 2;
        s->eint_soft[w] |= v;
        s->eint_stat[w] |= v;
        eint_update_irq(s);
    } else if (addr >= 0x280 && addr < 0x29c) { /* SOFT_CLR */
        s->eint_soft[(addr - 0x280) >> 2] &= ~v;
    } else if (addr >= 0x340 && addr < 0x35c) { /* POL_SET */
        s->eint_pol[(addr - 0x340) >> 2] |= v;
    } else if (addr >= 0x380 && addr < 0x39c) { /* POL_CLR */
        s->eint_pol[(addr - 0x380) >> 2] &= ~v;
    } else if (addr >= 0x400 && addr < 0x41c) { /* D0EN */
        s->eint_dom_en[(addr - 0x400) >> 2] = v;
        eint_update_irq(s);
    } else if (addr >= 0x500 && addr < 0x600) {
        s->eint_dbnc[(addr - 0x500) >> 2] = v;
    }
}

static const MemoryRegionOps mtk_eint_ops = {
    .read = mtk_eint_read,
    .write = mtk_eint_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * 2. FocalTech FT8057S SPI v2 Touchscreen Slave
 * ========================================================================= */
static uint16_t fts_crc_kermit(const uint8_t *buf, uint32_t len)
{
    uint16_t crc = 0xFFFF;
    for (uint32_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int j = 0; j < 8; j++) {
            crc = (crc & 1) ? ((crc >> 1) ^ 0x8408) : (crc >> 1);
        }
    }
    return crc;
}

static uint16_t fts_ecc_calc(const uint8_t *buf, uint32_t len)
{
    uint16_t ecc = 0;
    for (uint32_t i = 0; i + 1 < len; i += 2) {
        ecc ^= ((uint16_t)buf[i] << 8) | buf[i + 1];
        for (int j = 0; j < 16; j++) {
            ecc = (ecc & 1) ? ((ecc >> 1) ^ 0x8408) : (ecc >> 1);
        }
    }
    return ecc;
}

static void fts_touch_timer_cb(void *opaque)
{
    MtkInputState *s = opaque;
    if (s->q_head != s->q_tail) {
        eint_raise(s, 0);
    }
}

static void fts_enqueue_touch(MtkInputState *s, uint8_t flag,
                              uint16_t x, uint16_t y)
{
    uint32_t next = (s->q_tail + 1) % FTS_TOUCH_Q_SIZE;
    if (next == s->q_head) {
        /* Drop oldest intermediate CONTACT event if queue is full */
        s->q_head = (s->q_head + 1) % FTS_TOUCH_Q_SIZE;
    }
    s->touch_q[s->q_tail].flag = flag;
    s->touch_q[s->q_tail].x = x;
    s->touch_q[s->q_tail].y = y;
    s->q_tail = next;

    if (s->fts_fw_running) {
        eint_raise(s, 0);
    }
}

static void fts_prepare_read(MtkInputState *s, uint8_t reg, uint32_t datalen)
{
    uint32_t total = 7 + datalen + 2;
    if (total > sizeof(s->fts_rx_buf)) {
        total = sizeof(s->fts_rx_buf);
    }
    memset(s->fts_rx_buf, 0, total);
    s->fts_rx_total = total;
    if (7 + datalen > total) {
        return;
    }

    uint8_t *out = &s->fts_rx_buf[7];
    switch (reg) {
    case 0x90: /* Boot / ROM ID */
        if (datalen >= 2) {
            out[0] = 0x80;
            out[1] = 0x57;
        }
        break;
    case 0xCE: /* ECC status OK */
        if (datalen >= 1) {
            out[0] = 0xA5;
        }
        break;
    case 0xCD: /* ECC result (big-endian u16) */
        if (datalen >= 2) {
            out[0] = (uint8_t)(s->fts_last_ecc >> 8);
            out[1] = (uint8_t)(s->fts_last_ecc & 0xFF);
        }
        break;
    case 0x00: /* Work mode (0x00 = normal) */
        if (datalen >= 1) {
            out[0] = 0x00;
        }
        break;
    case 0xA3: /* Chip ID high */
        if (datalen >= 1) {
            out[0] = 0x80;
        }
        break;
    case 0x9F: /* Chip ID low */
        if (datalen >= 1) {
            out[0] = 0x57;
        }
        break;
    case 0xA6: /* Firmware version */
        if (datalen >= 1) {
            out[0] = 0x01;
        }
        break;
    case 0xA8: /* Vendor ID */
        if (datalen >= 1) {
            out[0] = 0x00;
        }
        break;
    case 0x91: /* ESD flow work counter (must increment on each read) */
        if (datalen >= 1) {
            out[0] = ++s->fts_flow_cnt;
        }
        break;
    case 0x01: /* Touch data packet (62 bytes) */
        if (datalen >= 8) {
            if (s->q_head != s->q_tail) {
                s->cur_touch = s->touch_q[s->q_head];
                s->q_head = (s->q_head + 1) % FTS_TOUCH_Q_SIZE;
            }
            /* TOUCH_EVENT_NUM mode (0x2 << 4 | 1 event) */
            out[0] = 0x00;
            out[1] = (0x2u << 4) | 1u;
            out[2] = (uint8_t)(((s->cur_touch.flag & 0x3u) << 6) |
                               ((s->cur_touch.x >> 8) & 0x0Fu));
            out[3] = (uint8_t)(s->cur_touch.x & 0xFFu);
            out[4] = (uint8_t)((0u << 4) | ((s->cur_touch.y >> 8) & 0x0Fu));
            out[5] = (uint8_t)(s->cur_touch.y & 0xFFu);
            out[6] = 0x3F; /* pressure */
            out[7] = 0x09; /* area */
            static uint32_t g_rd_log;
            if (g_rd_log < 12) {
                g_rd_log++;
                qemu_log_mask(LOG_UNIMP, "mtk-fts: read 0x01 -> flag=%u (%u,%u) qrem=%u\n",
                              s->cur_touch.flag, s->cur_touch.x, s->cur_touch.y,
                              (s->q_tail - s->q_head) & (FTS_TOUCH_Q_SIZE - 1));
            }

            /* If more events remain queued, fire next EINT0 in 6ms */
            if (s->q_head != s->q_tail) {
                timer_mod(s->touch_timer,
                          qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + 6000000LL);
            }
        }
        break;
    default:
        break;
    }

    if (7 + datalen + 2 <= total) {
        uint16_t crc = fts_crc_kermit(out, datalen);
        s->fts_rx_buf[7 + datalen]     = (uint8_t)(crc & 0xFF);
        s->fts_rx_buf[7 + datalen + 1] = (uint8_t)(crc >> 8);
    }
}

static void fts_spi_xfer(MtkInputState *s, const uint8_t *tx, uint8_t *rx,
                         uint32_t len, bool is_new_xfer)
{
    memset(rx, 0, len);
    if (is_new_xfer) {
        s->fts_xfer_active = false;
        s->fts_xfer_pos = 0;
        if (len < 4) {
            return;
        }
        s->fts_xfer_active = true;
        s->fts_xfer_reg = tx[0];
        s->fts_xfer_is_read = (tx[1] & 0x80) != 0;
        s->fts_xfer_datalen = ((uint32_t)tx[2] << 8) | tx[3];

        if (s->fts_xfer_is_read) {
            fts_prepare_read(s, s->fts_xfer_reg, s->fts_xfer_datalen);
        } else {
            /* Immediate write commands that fit in the first burst */
            const uint8_t *payload = (len >= 7) ? &tx[7] : NULL;
            uint32_t avail = (len > 7) ? (len - 7) : 0;
            uint32_t n = MIN(s->fts_xfer_datalen, avail);

            switch (s->fts_xfer_reg) {
            case 0x55: /* Enter ROM boot */
                s->fts_dl_addr = 0;
                break;
            case 0xA5: /* Power mode write (0x03 = sleep) -> flush stale touch queue */
                s->q_head = s->q_tail = 0;
                s->btn_down = false;
                break;
            case 0xAD: /* Set PRAM/DRAM download address */
                if (payload && n >= 3) {
                    s->fts_dl_addr = ((uint32_t)payload[0] << 16) |
                                     ((uint32_t)payload[1] << 8) |
                                     payload[2];
                }
                break;
            case 0xAE: /* Write firmware chunk to PRAM/DRAM */
                if (payload && n > 0) {
                    uint32_t off = s->fts_dl_addr & (sizeof(s->fts_ram) - 1);
                    uint32_t copy = MIN(n, (uint32_t)sizeof(s->fts_ram) - off);
                    memcpy(s->fts_ram + off, payload, copy);
                    s->fts_dl_addr += n;
                }
                break;
            case 0xCC: /* Compute ECC over downloaded PRAM/DRAM range */
                if (payload && n >= 6) {
                    uint32_t saddr = ((uint32_t)payload[0] << 16) |
                                     ((uint32_t)payload[1] << 8) |
                                     payload[2];
                    uint32_t elen = ((uint32_t)payload[3] << 16) |
                                    ((uint32_t)payload[4] << 8) |
                                    payload[5];
                    uint32_t off = saddr & (sizeof(s->fts_ram) - 1);
                    uint32_t clamped = MIN(elen, (uint32_t)sizeof(s->fts_ram) - off);
                    s->fts_last_ecc = fts_ecc_calc(s->fts_ram + off, clamped);
                }
                break;
            case 0x08: /* Start normal application firmware */
                s->fts_fw_running = true;
                qemu_log_mask(LOG_UNIMP, "mtk-fts: FT8057S firmware running (touch ready!)\n");
                break;
            default:
                break;
            }
        }
    } else if (s->fts_xfer_active && !s->fts_xfer_is_read && s->fts_xfer_reg == 0xAE) {
        /* Continuation burst of a multi-packet 0xAE PRAM/DRAM download */
        uint32_t payload_written = (s->fts_xfer_pos > 7) ? (s->fts_xfer_pos - 7) : 0;
        uint32_t skip = (s->fts_xfer_pos < 7) ? (7 - s->fts_xfer_pos) : 0;
        if (skip < len && payload_written < s->fts_xfer_datalen) {
            uint32_t n = MIN(len - skip, s->fts_xfer_datalen - payload_written);
            uint32_t off = s->fts_dl_addr & (sizeof(s->fts_ram) - 1);
            uint32_t copy = MIN(n, (uint32_t)sizeof(s->fts_ram) - off);
            memcpy(s->fts_ram + off, tx + skip, copy);
            s->fts_dl_addr += n;
        }
    }

    if (s->fts_xfer_active && s->fts_xfer_is_read) {
        if (s->fts_xfer_pos < s->fts_rx_total) {
            uint32_t copy = MIN(len, s->fts_rx_total - s->fts_xfer_pos);
            memcpy(rx, s->fts_rx_buf + s->fts_xfer_pos, copy);
        }
    }
    s->fts_xfer_pos += len;
}

/* =========================================================================
 * 3. MediaTek MT6765/MT6768 SPI2 Master (0x11012000, GIC SPI 0x91)
 * ========================================================================= */
static void mtk_spi2_execute(MtkInputState *s, uint32_t cmd)
{
    uint32_t cfg1 = s->spi_regs[SPI_CFG1_REG >> 2];
    uint32_t pkt_len = ((cfg1 >> 16) & 0x3ffu) + 1u;
    uint32_t pkt_loop = ((cfg1 >> 8) & 0xffu) + 1u;
    uint32_t total = pkt_len * pkt_loop;
    if (total == 0 || total > 65536) {
        return;
    }

    uint8_t *tx = g_malloc0(total);
    uint8_t *rx = g_malloc0(total);

    if (cmd & SPI_CMD_TX_DMA) {
        uint64_t tx_pa = ((uint64_t)(s->spi_regs[SPI_TX_SRC_REG_64 >> 2] & 0xfu) << 32) |
                         s->spi_regs[SPI_TX_SRC_REG >> 2];
        dma_memory_read(&address_space_memory, tx_pa, tx, total,
                        MEMTXATTRS_UNSPECIFIED);
    } else {
        uint32_t n = MIN(total, s->spi_tx_len);
        memcpy(tx, s->spi_tx_fifo, n);
    }

    fts_spi_xfer(s, tx, rx, total, (cmd & SPI_CMD_ACT) != 0);

    if (cmd & SPI_CMD_RX_DMA) {
        uint64_t rx_pa = ((uint64_t)(s->spi_regs[SPI_RX_DST_REG_64 >> 2] & 0xfu) << 32) |
                         s->spi_regs[SPI_RX_DST_REG >> 2];
        dma_memory_write(&address_space_memory, rx_pa, rx, total,
                         MEMTXATTRS_UNSPECIFIED);
    } else {
        uint32_t n = MIN(total, (uint32_t)sizeof(s->spi_rx_fifo));
        memcpy(s->spi_rx_fifo, rx, n);
        s->spi_rx_len = n;
        s->spi_rx_pos = 0;
    }

    s->spi_tx_len = 0;
    g_free(tx);
    g_free(rx);

    s->spi_status0 = (cmd & SPI_CMD_PAUSE_EN) ? 0x2u : 0x1u;
    if (cmd & (SPI_CMD_FINISH_IE | SPI_CMD_PAUSE_IE)) {
        qemu_set_irq(s->irq_spi2, 1);
    }
}

static uint64_t mtk_spi2_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkInputState *s = opaque;
    switch (addr) {
    case SPI_RX_DATA_REG: {
        uint32_t v = 0;
        for (int i = 0; i < 4 && s->spi_rx_pos < s->spi_rx_len; i++) {
            v |= ((uint32_t)s->spi_rx_fifo[s->spi_rx_pos++]) << (i * 8);
        }
        return v;
    }
    case SPI_STATUS0_REG: {
        uint32_t st = s->spi_status0;
        s->spi_status0 = 0;
        qemu_set_irq(s->irq_spi2, 0);
        return st;
    }
    case SPI_STATUS1_REG:
        return 1; /* Idle */
    default:
        if (addr < sizeof(s->spi_regs)) {
            return s->spi_regs[addr >> 2];
        }
        return 0;
    }
}

static void mtk_spi2_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    MtkInputState *s = opaque;
    uint32_t v = (uint32_t)val;

    if (addr == SPI_TX_DATA_REG) {
        for (int i = 0; i < 4 && s->spi_tx_len < sizeof(s->spi_tx_fifo); i++) {
            s->spi_tx_fifo[s->spi_tx_len++] = (uint8_t)((v >> (i * 8)) & 0xffu);
        }
        return;
    }
    if (addr == SPI_CMD_REG) {
        if (v & SPI_CMD_RST) {
            s->spi_tx_len = 0;
            s->spi_rx_len = 0;
            s->spi_rx_pos = 0;
            s->spi_status0 = 0;
            qemu_set_irq(s->irq_spi2, 0);
        }
        s->spi_regs[SPI_CMD_REG >> 2] = v & ~(SPI_CMD_ACT | SPI_CMD_RESUME);
        if (v & (SPI_CMD_ACT | SPI_CMD_RESUME)) {
            mtk_spi2_execute(s, v);
        }
        return;
    }
    if (addr < sizeof(s->spi_regs)) {
        s->spi_regs[addr >> 2] = v;
    }
}

static const MemoryRegionOps mtk_spi2_ops = {
    .read = mtk_spi2_read,
    .write = mtk_spi2_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * 4. MediaTek Keypad (kp@10010000, GIC SPI 0x49)
 * ========================================================================= */
static void kpd_set_key(MtkInputState *s, unsigned hw_bit, bool pressed)
{
    unsigned reg = hw_bit >> 4;
    uint16_t mask = (uint16_t)(1u << (hw_bit & 15));
    if (reg >= 5) {
        return;
    }
    uint16_t old = s->kpd_mem[reg];
    if (pressed) {
        s->kpd_mem[reg] &= ~mask; /* active-low */
    } else {
        s->kpd_mem[reg] |= mask;
    }
    if (s->kpd_mem[reg] != old) {
        qemu_log_mask(LOG_UNIMP, "mtk-kpd: key hw=%u pressed=%d\n",
                      hw_bit, pressed ? 1 : 0);
        qemu_irq_pulse(s->irq_kpd);
    }
}

static uint64_t mtk_kpd_read(void *opaque, hwaddr addr, unsigned size)
{
    MtkInputState *s = opaque;
    if (addr >= 0x04 && addr <= 0x14) {
        return s->kpd_mem[(addr - 0x04) >> 2];
    }
    if (addr < sizeof(s->kpd_regs)) {
        return s->kpd_regs[addr >> 2];
    }
    return 0;
}

static void mtk_kpd_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
    MtkInputState *s = opaque;
    if (addr < sizeof(s->kpd_regs)) {
        s->kpd_regs[addr >> 2] = (uint32_t)val;
    }
}

static const MemoryRegionOps mtk_kpd_ops = {
    .read = mtk_kpd_read,
    .write = mtk_kpd_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
};

/* =========================================================================
 * 5. QEMU Cocoa Pointer & Keyboard Input Handler
 * ========================================================================= */
static void mt6768_input_event(DeviceState *dev, QemuConsole *src,
                               InputEvent *evt)
{
    MtkInputState *s = g_mtk_input;
    if (!s) {
        return;
    }

    switch (evt->type) {
    case INPUT_EVENT_KIND_ABS: {
        InputMoveEvent *mv = evt->u.abs.data;
        uint32_t v = (uint32_t)CLAMP(mv->value, 0, INPUT_EVENT_ABS_MAX);
        if (mv->axis == INPUT_AXIS_X) {
            s->ptr_x = (uint16_t)((v * (MT6768_DISP_WIDTH - 1)) / INPUT_EVENT_ABS_MAX);
        } else if (mv->axis == INPUT_AXIS_Y) {
            s->ptr_y = (uint16_t)((v * (MT6768_DISP_HEIGHT - 1)) / INPUT_EVENT_ABS_MAX);
        }
        break;
    }
    case INPUT_EVENT_KIND_BTN: {
        InputBtnEvent *btn = evt->u.btn.data;
        if (btn->button == INPUT_BUTTON_LEFT) {
            if (btn->down && !s->btn_down) {
                s->btn_down = true;
                fts_enqueue_touch(s, FTS_EVT_DOWN, s->ptr_x, s->ptr_y);
            } else if (!btn->down && s->btn_down) {
                s->btn_down = false;
                fts_enqueue_touch(s, FTS_EVT_UP, s->ptr_x, s->ptr_y);
            }
        }
        break;
    }
    case INPUT_EVENT_KIND_KEY: {
        InputKeyEvent *key = evt->u.key.data;
        QKeyCode qcode = qemu_input_key_value_to_qcode(key->key);
        switch (qcode) {
        case Q_KEY_CODE_ESC:   kpd_set_key(s, 4, key->down); break; /* BACK */
        case Q_KEY_CODE_HOME:
        case Q_KEY_CODE_F1:    kpd_set_key(s, 5, key->down); break; /* HOME */
        case Q_KEY_CODE_F2:    kpd_set_key(s, 6, key->down); break; /* MENU */
        case Q_KEY_CODE_PGUP:
        case Q_KEY_CODE_F3:    kpd_set_key(s, 1, key->down); break; /* VOL+ */
        case Q_KEY_CODE_PGDN:
        case Q_KEY_CODE_F4:    kpd_set_key(s, 2, key->down); break; /* VOL- */
        case Q_KEY_CODE_F5:    kpd_set_key(s, 7, key->down); break; /* KEEP-AWAKE (KEY_LEFTCTRL) */
        case Q_KEY_CODE_F12:   kpd_set_key(s, 3, key->down); break; /* POWER */
        default: break;
        }
        break;
    }
    default:
        break;
    }
}

static void mt6768_input_sync(DeviceState *dev)
{
    MtkInputState *s = g_mtk_input;
    if (!s || !s->btn_down) {
        return;
    }
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    if (now - s->last_move_ns >= 16000000LL) {
        s->last_move_ns = now;
        fts_enqueue_touch(s, FTS_EVT_CONTACT, s->ptr_x, s->ptr_y);
    }
}

static const QemuInputHandler mt6768_input_handler = {
    .name  = "MT6768 Galaxy A05 Touchscreen & Keypad",
    .mask  = INPUT_EVENT_MASK_BTN | INPUT_EVENT_MASK_ABS | INPUT_EVENT_MASK_KEY,
    .event = mt6768_input_event,
    .sync  = mt6768_input_sync,
};

/* =========================================================================
 * 6. DTB Injection (FocalTech FT8057S on SPI2 + Pinctrl + MTK Keypad)
 * ========================================================================= */
void mt6768_input_inject_dtb(void *fdt)
{
    int off;

    /* 1. Add pinctrl reset states under /pinctrl (fresh phandles 0x200 / 0x201) */
    off = fdt_path_offset(fdt, "/pinctrl");
    if (off >= 0) {
        int n0 = fdt_add_subnode(fdt, off, "rstoutput0");
        if (n0 >= 0) {
            fdt_setprop_u32(fdt, n0, "phandle", 0x200);
            int p0 = fdt_add_subnode(fdt, n0, "pins_cmd_dat");
            if (p0 >= 0) {
                fdt_setprop_u32(fdt, p0, "pinmux", 0x1700);
                fdt_setprop_u32(fdt, p0, "slew-rate", 1);
                fdt_setprop(fdt, p0, "output-low", NULL, 0);
            }
        }
        /* Re-fetch /pinctrl offset after mutation */
        off = fdt_path_offset(fdt, "/pinctrl");
        int n1 = fdt_add_subnode(fdt, off, "rstoutput1");
        if (n1 >= 0) {
            fdt_setprop_u32(fdt, n1, "phandle", 0x201);
            int p1 = fdt_add_subnode(fdt, n1, "pins_cmd_dat");
            if (p1 >= 0) {
                fdt_setprop_u32(fdt, p1, "pinmux", 0x1700);
                fdt_setprop_u32(fdt, p1, "slew-rate", 1);
                fdt_setprop(fdt, p1, "output-high", NULL, 0);
            }
        }
    }

    /* 2. Enable /spi2@11012000 and attach focaltech@0 (FT8057S) */
    off = fdt_path_offset(fdt, "/spi2@11012000");
    if (off >= 0) {
        fdt_setprop_string(fdt, off, "status", "okay");
        fdt_setprop_u32(fdt, off, "#address-cells", 1);
        fdt_setprop_u32(fdt, off, "#size-cells", 0);

        int ts = fdt_add_subnode(fdt, off, "focaltech@0");
        if (ts >= 0) {
            fdt_setprop_string(fdt, ts, "compatible", "focaltech,fts");
            fdt_setprop_u32(fdt, ts, "reg", 0);
            fdt_setprop_string(fdt, ts, "status", "okay");
            fdt_setprop_u32(fdt, ts, "spi-max-frequency", 6000000);
            uint32_t rst_gpio[3] = { cpu_to_be32(0x20), cpu_to_be32(0x17), cpu_to_be32(1) };
            uint32_t irq_gpio[3] = { cpu_to_be32(0x20), cpu_to_be32(0x00), cpu_to_be32(2) };
            uint32_t coords[4] = {
                cpu_to_be32(0), cpu_to_be32(0),
                cpu_to_be32(MT6768_DISP_WIDTH), cpu_to_be32(MT6768_DISP_HEIGHT)
            };
            fdt_setprop(fdt, ts, "focaltech,reset-gpio", rst_gpio, sizeof(rst_gpio));
            fdt_setprop(fdt, ts, "focaltech,irq-gpio", irq_gpio, sizeof(irq_gpio));
            fdt_setprop_u32(fdt, ts, "focaltech,max-touch-number", 10);
            fdt_setprop(fdt, ts, "focaltech,display-coords", coords, sizeof(coords));
            static const char pnames[] = "state_rst_output0\0state_rst_output1";
            fdt_setprop(fdt, ts, "pinctrl-names", pnames, sizeof(pnames));
            fdt_setprop_u32(fdt, ts, "pinctrl-0", 0x200);
            fdt_setprop_u32(fdt, ts, "pinctrl-1", 0x201);
        }
    }

    /* 3. Enable /kp@10010000 keypad with Back / Home / Menu / Vol / Power */
    off = fdt_path_offset(fdt, "/kp@10010000");
    if (off >= 0) {
        /* GICv3 needs rising-edge (1) instead of MTK sysirq-inverted falling-edge (2) */
        uint32_t kp_irq[3] = { cpu_to_be32(0), cpu_to_be32(MT6768_IRQ_KPD), cpu_to_be32(1) };
        fdt_setprop(fdt, off, "interrupts", kp_irq, sizeof(kp_irq));
        fdt_setprop_string(fdt, off, "status", "okay");
        fdt_setprop_u32(fdt, off, "mediatek,kpd-key-debounce", 0x400);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-sw-pwrkey", 116);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-hw-pwrkey", 8);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-sw-rstkey", 114);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-hw-rstkey", 17);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-use-extend-type", 0);
        fdt_setprop_u32(fdt, off, "mediatek,kpd-hw-map-num", 72);
        uint32_t keymap[72] = { 0 };
        keymap[1] = cpu_to_be32(115); /* KEY_VOLUMEUP */
        keymap[2] = cpu_to_be32(114); /* KEY_VOLUMEDOWN */
        keymap[3] = cpu_to_be32(116); /* KEY_POWER */
        keymap[4] = cpu_to_be32(158); /* KEY_BACK */
        keymap[5] = cpu_to_be32(172); /* KEY_HOMEPAGE */
        keymap[6] = cpu_to_be32(139); /* KEY_MENU */
        keymap[7] = cpu_to_be32(29);  /* KEY_LEFTCTRL (silent keep-awake pulse) */
        fdt_setprop(fdt, off, "mediatek,kpd-hw-init-map", keymap, sizeof(keymap));
    }
}

static const VMStateDescription vmstate_mtk_input = {
    .name = "mtk-input",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(eint_stat, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_mask, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_sens, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_soft, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_pol, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_dom_en, MtkInputState, 7),
        VMSTATE_UINT32_ARRAY(eint_dbnc, MtkInputState, 64),
        VMSTATE_UINT32_ARRAY(spi_regs, MtkInputState, 0x20),
        VMSTATE_UINT32(spi_status0, MtkInputState),
        VMSTATE_UINT32(fts_dl_addr, MtkInputState),
        VMSTATE_UINT16(fts_last_ecc, MtkInputState),
        VMSTATE_UINT8(fts_flow_cnt, MtkInputState),
        VMSTATE_BOOL(fts_fw_running, MtkInputState),
        VMSTATE_UINT16_ARRAY(kpd_mem, MtkInputState, 5),
        VMSTATE_UINT32_ARRAY(kpd_regs, MtkInputState, 0x20),
        VMSTATE_TIMER_PTR(touch_timer, MtkInputState),
        VMSTATE_END_OF_LIST()
    }
};

void mt6768_input_init(MemoryRegion *sysmem, DeviceState *gic)
{
    MtkInputState *s = g_new0(MtkInputState, 1);
    g_mtk_input = s;

    for (int w = 0; w < 7; w++) {
        s->eint_mask[w] = 0xffffffffu;
    }
    s->kpd_mem[0] = 0xffff;
    s->kpd_mem[1] = 0xffff;
    s->kpd_mem[2] = 0xffff;
    s->kpd_mem[3] = 0xffff;
    s->kpd_mem[4] = 0x00ff;

    s->irq_eint = qdev_get_gpio_in(gic, MT6768_IRQ_EINT);
    s->irq_spi2 = qdev_get_gpio_in(gic, MT6768_IRQ_SPI2);
    s->irq_kpd  = qdev_get_gpio_in(gic, MT6768_IRQ_KPD);

    s->touch_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, fts_touch_timer_cb, s);

    MemoryRegion *mr_eint = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_eint, NULL, &mtk_eint_ops, s, "mtk-eint",
                          MT6768_EINT_SIZE);
    memory_region_add_subregion(sysmem, MT6768_EINT_BASE, mr_eint);

    MemoryRegion *mr_spi2 = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_spi2, NULL, &mtk_spi2_ops, s, "mtk-spi2-fts",
                          MT6768_SPI2_SIZE);
    memory_region_add_subregion(sysmem, MT6768_SPI2_BASE, mr_spi2);

    MemoryRegion *mr_kpd = g_new0(MemoryRegion, 1);
    memory_region_init_io(mr_kpd, NULL, &mtk_kpd_ops, s, "mtk-keypad",
                          MT6768_KPD_SIZE);
    memory_region_add_subregion(sysmem, MT6768_KPD_BASE, mr_kpd);

    qemu_input_handler_register(NULL, &mt6768_input_handler);
    vmstate_register_any(NULL, &vmstate_mtk_input, s);
}
