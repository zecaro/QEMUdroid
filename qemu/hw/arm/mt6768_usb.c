/*
 * MediaTek MT6768 MUSB HDRC USB 2.0 Host Controller + TPHY v1
 *
 * Implements the MediaTek MT6768 variant of the Mentor Graphics MUSB HDRC
 * (W1C interrupt status registers, L1INT aggregation @ 0xA0/0xA4, multipoint
 * BUSCTL @ 0x480+ep*8, 36-bit HSDMA @ 0x200..0x27F, RXPKTCOUNT @ 0x300)
 * wired to a standard QEMU USBBus.
 *
 * Copyright (c) 2026 QEMUdroid Contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qapi/error.h"
#include "hw/irq.h"
#include "hw/sysbus.h"
#include "hw/usb.h"
#include "system/dma.h"
#include "migration/vmstate.h"
#include "qemu/log.h"
#include "qemu/main-loop.h"
#include "qemu/timer.h"
#include "qemu/module.h"
#include "mt6768_usb.h"

/* Common MUSB registers */
#define MUSB_FADDR          0x00
#define MUSB_POWER          0x01
#define MUSB_INTRTX         0x02
#define MUSB_INTRRX         0x04
#define MUSB_INTRTXE        0x06
#define MUSB_INTRRXE        0x08
#define MUSB_INTRUSB        0x0A
#define MUSB_INTRUSBE       0x0B
#define MUSB_FRAME          0x0C
#define MUSB_INDEX          0x0E
#define MUSB_TESTMODE       0x0F

/* Additional control registers */
#define MUSB_DEVCTL         0x60
#define MUSB_TXFIFOSZ       0x62
#define MUSB_RXFIFOSZ       0x63
#define MUSB_TXFIFOADD      0x64
#define MUSB_RXFIFOADD      0x66
#define MUSB_HWVERS         0x6C
#define MUSB_EPINFO         0x78
#define MUSB_RAMINFO        0x79
#define MUSB_LINKINFO       0x7A
#define MUSB_VPLEN          0x7B
#define MUSB_HS_EOF1        0x7C
#define MUSB_FS_EOF1        0x7D
#define MUSB_LS_EOF1        0x7E
#define MUSB_SOFT_RST       0x7F

/* MediaTek L1 interrupt aggregation registers */
#define MTK_USB_L1INTS      0xA0
#define MTK_USB_L1INTM      0xA4
#define MTK_USB_L1INTP      0xA8

#define L1INT_TX            (1U << 0)
#define L1INT_RX            (1U << 1)
#define L1INT_USBCOM        (1U << 2)
#define L1INT_DMA           (1U << 3)
#define L1INT_QMU           (1U << 5)

/* POWER bits */
#define MUSB_POWER_ISOUPDATE 0x80
#define MUSB_POWER_SOFTCONN  0x40
#define MUSB_POWER_HSENAB    0x20
#define MUSB_POWER_HSMODE    0x10
#define MUSB_POWER_RESET     0x08
#define MUSB_POWER_RESUME    0x04
#define MUSB_POWER_SUSPENDM  0x02
#define MUSB_POWER_ENSUSPEND 0x01

/* INTRUSB bits */
#define MUSB_INTR_SUSPEND   0x01
#define MUSB_INTR_RESUME    0x02
#define MUSB_INTR_RESET     0x04
#define MUSB_INTR_SOF       0x08
#define MUSB_INTR_CONNECT   0x10
#define MUSB_INTR_DISCON    0x20
#define MUSB_INTR_SESSREQ   0x40
#define MUSB_INTR_VBUSERROR 0x80

/* DEVCTL bits */
#define MUSB_DEVCTL_BDEVICE 0x80
#define MUSB_DEVCTL_FSDEV   0x40
#define MUSB_DEVCTL_LSDEV   0x20
#define MUSB_DEVCTL_VBUS    0x18
#define MUSB_DEVCTL_HM      0x04
#define MUSB_DEVCTL_HR      0x02
#define MUSB_DEVCTL_SESSION 0x01

/* CSR0 bits (Host mode) */
#define MUSB_CSR0_RXPKTRDY      0x0001
#define MUSB_CSR0_TXPKTRDY      0x0002
#define MUSB_CSR0_H_RXSTALL     0x0004
#define MUSB_CSR0_H_SETUPPKT    0x0008
#define MUSB_CSR0_H_ERROR       0x0010
#define MUSB_CSR0_H_REQPKT      0x0020
#define MUSB_CSR0_H_STATUSPKT   0x0040
#define MUSB_CSR0_H_NAKTIMEOUT  0x0080
#define MUSB_CSR0_FLUSHFIFO     0x0100
#define MUSB_CSR0_H_DATATOGGLE  0x0200
#define MUSB_CSR0_H_WR_DATATOGGLE 0x0400
#define MUSB_CSR0_H_DIS_PING    0x0800

/* TXCSR bits (Host mode) */
#define MUSB_TXCSR_TXPKTRDY     0x0001
#define MUSB_TXCSR_FIFONOTEMPTY 0x0002
#define MUSB_TXCSR_H_ERROR      0x0004
#define MUSB_TXCSR_FLUSHFIFO    0x0008
#define MUSB_TXCSR_H_RXSTALL    0x0020
#define MUSB_TXCSR_CLRDATATOG   0x0040
#define MUSB_TXCSR_H_NAKTIMEOUT 0x0080
#define MUSB_TXCSR_DMAMODE      0x0400
#define MUSB_TXCSR_FRCDATATOG   0x0800
#define MUSB_TXCSR_DMAENAB      0x1000
#define MUSB_TXCSR_MODE         0x2000
#define MUSB_TXCSR_AUTOSET      0x8000

/* RXCSR bits (Host mode) */
#define MUSB_RXCSR_RXPKTRDY     0x0001
#define MUSB_RXCSR_FIFOFULL     0x0002
#define MUSB_RXCSR_H_ERROR      0x0004
#define MUSB_RXCSR_H_NAKTIMEOUT 0x0008
#define MUSB_RXCSR_FLUSHFIFO    0x0010
#define MUSB_RXCSR_H_REQPKT     0x0020
#define MUSB_RXCSR_H_RXSTALL    0x0040
#define MUSB_RXCSR_CLRDATATOG   0x0080
#define MUSB_RXCSR_DMAMODE      0x0800
#define MUSB_RXCSR_DISNYET      0x1000
#define MUSB_RXCSR_DMAENAB      0x2000
#define MUSB_RXCSR_AUTOREQ      0x4000
#define MUSB_RXCSR_AUTOCLEAR    0x8000

/* WZC (Write-Zero-to-Clear) status masks in Host mode */
#define MUSB_CSR0_H_WZC_BITS    (MUSB_CSR0_H_NAKTIMEOUT | MUSB_CSR0_H_RXSTALL | \
                                 MUSB_CSR0_H_ERROR | MUSB_CSR0_RXPKTRDY)
#define MUSB_TXCSR_H_WZC_BITS   (MUSB_TXCSR_H_NAKTIMEOUT | MUSB_TXCSR_H_RXSTALL | \
                                 MUSB_TXCSR_H_ERROR | MUSB_TXCSR_FIFONOTEMPTY)
#define MUSB_RXCSR_H_WZC_BITS   (MUSB_RXCSR_H_RXSTALL | MUSB_RXCSR_H_ERROR | \
                                 MUSB_RXCSR_H_NAKTIMEOUT | MUSB_RXCSR_RXPKTRDY)
/* HSDMA control bits */
#define HSDMA_CNTL_ENABLE       (1U << 0)
#define HSDMA_CNTL_TRANSMIT     (1U << 1)
#define HSDMA_CNTL_MODE1        (1U << 2)
#define HSDMA_CNTL_IRQENABLE    (1U << 3)
#define HSDMA_CNTL_EP_SHIFT     4
#define HSDMA_CNTL_EP_MASK      0x00F0
#define HSDMA_CNTL_BUSERROR     (1U << 8)

#define MUSB_NUM_EPS            16
#define MUSB_NUM_DMA_CH         8
#define MUSB_FIFO_MAX           4096

typedef struct Mt6768MusbEp {
    uint16_t txmaxp;
    uint16_t txcsr; /* Also CSR0 for ep 0 */
    uint16_t rxmaxp;
    uint16_t rxcsr;
    uint8_t  txtype; /* Also TYPE0 for ep 0 */
    uint8_t  txinterval; /* Also NAKLIMIT0 for ep 0 */
    uint8_t  rxtype;
    uint8_t  rxinterval;
    uint8_t  txfifosz;
    uint8_t  rxfifosz;
    uint16_t txfifoadd;
    uint16_t rxfifoadd;
    uint8_t  txfuncaddr;
    uint8_t  txhubaddr;
    uint8_t  txhubport;
    uint8_t  rxfuncaddr;
    uint8_t  rxhubaddr;
    uint8_t  rxhubport;
    uint16_t rxpktcount;

    uint8_t  tx_fifo[MUSB_FIFO_MAX];
    uint32_t tx_len;

    uint8_t  rx_fifo[MUSB_FIFO_MAX];
    uint32_t rx_len;
    uint32_t rx_pos;
    int64_t  next_rx_ns; /* Rate-limit for periodic Interrupt IN endpoints */
} Mt6768MusbEp;

typedef struct Mt6768MusbDmaCh {
    uint16_t cntl;
    uint32_t addr;
    uint32_t count; /* [23:0] = byte count, [31:24] = PA[39:32] */
} Mt6768MusbDmaCh;

struct Mt6768UsbState {
    SysBusDevice parent_obj;

    MemoryRegion iomem;
    MemoryRegion phy_iomem;
    qemu_irq irq;

    USBBus bus;
    USBPort port;
    QEMUBH *xfer_bh;
    QEMUTimer *poll_timer;
    QEMUTimer *connect_timer;
    bool in_xfer;

    uint8_t  faddr;
    uint8_t  power;
    uint16_t intrtx;
    uint16_t intrrx;
    uint16_t intrtxe;
    uint16_t intrrxe;
    uint8_t  intrusb;
    uint8_t  intrusbe;
    uint8_t  index;
    uint8_t  testmode;
    uint8_t  devctl;
    uint8_t  linkinfo;
    uint8_t  vplen;
    uint8_t  hs_eof1;
    uint8_t  fs_eof1;
    uint8_t  ls_eof1;
    uint8_t  soft_rst;

    uint32_t l1intm;
    uint32_t l1intp;
    uint32_t qisar;
    uint32_t qimr;
    uint8_t  dma_intr;

    Mt6768MusbEp ep[MUSB_NUM_EPS];
    Mt6768MusbDmaCh dma[MUSB_NUM_DMA_CH];

    /* General backing store for misc MTK MAC/QMU/PHY regs */
    uint32_t misc_regs[0x400]; /* 0x0000..0x0FFF */
    uint32_t phy_regs[0x400];  /* 0x11cc0000..0x11cc0FFF */
};

OBJECT_DECLARE_SIMPLE_TYPE(Mt6768UsbState, MT6768_USB)

static uint32_t mt6768_usb_l1ints(Mt6768UsbState *s)
{
    uint32_t l1 = 0;
    if (s->intrtx & s->intrtxe) {
        l1 |= L1INT_TX;
    }
    if (s->intrrx & s->intrrxe) {
        l1 |= L1INT_RX;
    }
    if (s->intrusb & s->intrusbe) {
        l1 |= L1INT_USBCOM;
    }
    if (s->dma_intr) {
        l1 |= L1INT_DMA;
    }
    if (s->qisar & ~s->qimr) {
        l1 |= L1INT_QMU;
    }
    return l1;
}

static void mt6768_usb_update_irq(Mt6768UsbState *s)
{
    uint32_t l1 = mt6768_usb_l1ints(s);
    qemu_set_irq(s->irq, (l1 & s->l1intm) ? 1 : 0);
}

static USBDevice *mt6768_usb_find_dev(Mt6768UsbState *s, uint8_t addr)
{
    USBDevice *dev = s->port.dev;
    if (!dev || !dev->attached) {
        return NULL;
    }
    if (dev->addr == addr) {
        return dev;
    }
    return usb_find_device(&s->port, addr);
}

static void mt6768_usb_schedule_poll_at(Mt6768UsbState *s, int64_t target)
{
    if (!timer_pending(s->poll_timer) || timer_expire_time_ns(s->poll_timer) > target) {
        timer_mod(s->poll_timer, target);
    }
}

static void mt6768_usb_schedule_poll(Mt6768UsbState *s)
{
    /* Gentle 250ms fallback; real bulk RX wakes instantly via wakeup_endpoint() */
    mt6768_usb_schedule_poll_at(s, qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + 250000000ULL);
}

static bool mt6768_usb_intr_rx_ready(Mt6768UsbState *s, Mt6768MusbEp *ep, bool consume)
{
    if ((ep->rxtype & 0x30) != 0x30) {
        return true;
    }
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    if (now < ep->next_rx_ns) {
        mt6768_usb_schedule_poll_at(s, ep->next_rx_ns);
        return false;
    }
    if (consume) {
        ep->next_rx_ns = now + 500000000ULL; /* 2 Hz CDC-ECM link status poll */
    }
    return true;
}

static void mt6768_usb_schedule_fast(Mt6768UsbState *s)
{
    qemu_bh_schedule(s->xfer_bh);
}

/* =========================================================================
 * USB Transaction Helpers (Host Mode -> QEMU USBBus)
 * ========================================================================= */

static int mt6768_usb_xfer(Mt6768UsbState *s, uint8_t dev_addr, int pid,
                           int target_ep, uint8_t *buf, int len)
{
    USBDevice *dev = mt6768_usb_find_dev(s, dev_addr);
    if (!dev) {
        return USB_RET_NODEV;
    }
    USBEndpoint *uep = usb_ep_get(dev, pid, target_ep);
    if (!uep) {
        return USB_RET_STALL;
    }

    USBPacket p;
    usb_packet_init(&p);
    usb_packet_setup(&p, pid, uep, 0, 0, false, true);
    if (len > 0 && buf) {
        usb_packet_addbuf(&p, buf, len);
    }
    s->in_xfer = true;
    usb_handle_packet(dev, &p);
    s->in_xfer = false;

    int ret;
    if (p.status == USB_RET_SUCCESS) {
        ret = p.actual_length;
    } else if (p.status == USB_RET_ASYNC) {
        /* Should not occur for synchronous usb-net/hid, treat as NAK */
        usb_cancel_packet(&p);
        ret = USB_RET_NAK;
    } else {
        ret = p.status;
    }
    usb_packet_cleanup(&p);
    return ret;
}

static void mt6768_usb_ep0_kick(Mt6768UsbState *s)
{
    Mt6768MusbEp *ep = &s->ep[0];
    uint16_t csr = ep->txcsr;
    uint8_t addr = ep->txfuncaddr;

    if ((csr & MUSB_CSR0_H_SETUPPKT) && (csr & MUSB_CSR0_TXPKTRDY)) {
        int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_SETUP, 0,
                                  ep->tx_fifo, (int)ep->tx_len);
        ep->tx_len = 0;
        ep->txcsr &= ~(MUSB_CSR0_H_SETUPPKT | MUSB_CSR0_TXPKTRDY);
        if (ret == USB_RET_STALL) {
            ep->txcsr |= MUSB_CSR0_H_RXSTALL;
        } else if (ret < 0) {
            ep->txcsr |= MUSB_CSR0_H_ERROR;
        }
        s->intrtx |= (1U << 0);
        mt6768_usb_update_irq(s);
        return;
    }

    if (csr & MUSB_CSR0_H_REQPKT) {
        int maxp = (csr & MUSB_CSR0_H_STATUSPKT) ? 0 : 64;
        int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_IN, 0,
                                  ep->rx_fifo, maxp);
        if (ret == USB_RET_NAK) {
            mt6768_usb_schedule_poll(s);
            return;
        }
        ep->txcsr &= ~(MUSB_CSR0_H_REQPKT | MUSB_CSR0_H_STATUSPKT);
        if (ret >= 0) {
            ep->rx_len = (uint32_t)ret;
            ep->rx_pos = 0;
            ep->txcsr |= MUSB_CSR0_RXPKTRDY;
        } else if (ret == USB_RET_STALL) {
            ep->txcsr |= MUSB_CSR0_H_RXSTALL;
        } else {
            ep->txcsr |= MUSB_CSR0_H_ERROR;
        }
        s->intrtx |= (1U << 0);
        mt6768_usb_update_irq(s);
        return;
    }

    if (csr & MUSB_CSR0_TXPKTRDY) {
        int len = (csr & MUSB_CSR0_H_STATUSPKT) ? 0 : (int)ep->tx_len;
        int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_OUT, 0,
                                  ep->tx_fifo, len);
        ep->tx_len = 0;
        ep->txcsr &= ~(MUSB_CSR0_TXPKTRDY | MUSB_CSR0_H_STATUSPKT);
        if (ret == USB_RET_STALL) {
            ep->txcsr |= MUSB_CSR0_H_RXSTALL;
        } else if (ret < 0) {
            ep->txcsr |= MUSB_CSR0_H_ERROR;
        }
        s->intrtx |= (1U << 0);
        mt6768_usb_update_irq(s);
    }
}

static void mt6768_usb_ep_tx_kick(Mt6768UsbState *s, int epnum)
{
    Mt6768MusbEp *ep = &s->ep[epnum];
    if (!(ep->txcsr & MUSB_TXCSR_TXPKTRDY)) {
        return;
    }
    uint8_t addr = ep->txfuncaddr;
    int target_ep = ep->txtype & 0x0f;
    int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_OUT, target_ep,
                              ep->tx_fifo, (int)ep->tx_len);
    if (ret == USB_RET_NAK) {
        mt6768_usb_schedule_poll(s);
        return;
    }
    ep->tx_len = 0;
    ep->txcsr &= ~(MUSB_TXCSR_TXPKTRDY | MUSB_TXCSR_FIFONOTEMPTY);
    if (ret == USB_RET_STALL) {
        ep->txcsr |= MUSB_TXCSR_H_RXSTALL;
    } else if (ret < 0) {
        ep->txcsr |= MUSB_TXCSR_H_ERROR;
    }
    s->intrtx |= (1U << epnum);
    mt6768_usb_update_irq(s);
}

static bool mt6768_usb_try_dma_rx(Mt6768UsbState *s, int epnum);

static void mt6768_usb_ep_rx_kick(Mt6768UsbState *s, int epnum)
{
    Mt6768MusbEp *ep = &s->ep[epnum];
    if (!(ep->rxcsr & MUSB_RXCSR_H_REQPKT) || (ep->rxcsr & MUSB_RXCSR_RXPKTRDY)) {
        return;
    }

    /* If a Mode-1 RX DMA channel is active for this EP, let DMA pull packets
     * (with the same Interrupt IN rate-limit inside mt6768_usb_try_dma_rx). */
    if (mt6768_usb_try_dma_rx(s, epnum)) {
        return;
    }

    /* Respect bInterval for PIO Interrupt IN endpoints too */
    if (!mt6768_usb_intr_rx_ready(s, ep, true)) {
        return;
    }

    uint8_t addr = ep->rxfuncaddr;
    int target_ep = ep->rxtype & 0x0f;
    int maxp = ep->rxmaxp & 0x07ff;
    if (maxp <= 0 || maxp > MUSB_FIFO_MAX) {
        maxp = 64;
    }

    int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_IN, target_ep,
                              ep->rx_fifo, maxp);
    if (ret == USB_RET_NAK) {
        mt6768_usb_schedule_poll(s);
        return;
    }
    ep->rxcsr &= ~MUSB_RXCSR_H_REQPKT;
    if (ret >= 0) {
        ep->rx_len = (uint32_t)ret;
        ep->rx_pos = 0;
        ep->rxcsr |= MUSB_RXCSR_RXPKTRDY;
    } else if (ret == USB_RET_STALL) {
        ep->rxcsr |= MUSB_RXCSR_H_RXSTALL;
    } else {
        ep->rxcsr |= MUSB_RXCSR_H_ERROR;
    }
    s->intrrx |= (1U << epnum);
    mt6768_usb_update_irq(s);
}

/* =========================================================================
 * MediaTek 36-bit HSDMA Engine (0x200 .. 0x27F)
 * ========================================================================= */

static void mt6768_usb_dma_finish(Mt6768UsbState *s, int ch_idx,
                                  uint64_t end_pa, uint32_t rem)
{
    Mt6768MusbDmaCh *ch = &s->dma[ch_idx];
    ch->addr = (uint32_t)end_pa;
    ch->count = ((uint32_t)((end_pa >> 32) & 0xff) << 24) | (rem & 0x00ffffffU);
    ch->cntl &= ~HSDMA_CNTL_ENABLE;
    if (ch->cntl & HSDMA_CNTL_IRQENABLE) {
        s->dma_intr |= (uint8_t)(1U << ch_idx);
        mt6768_usb_update_irq(s);
    }
}

static bool mt6768_usb_try_dma_rx(Mt6768UsbState *s, int epnum)
{
    for (int i = 0; i < MUSB_NUM_DMA_CH; i++) {
        Mt6768MusbDmaCh *ch = &s->dma[i];
        if (!(ch->cntl & HSDMA_CNTL_ENABLE)) {
            continue;
        }
        if (ch->cntl & HSDMA_CNTL_TRANSMIT) {
            continue;
        }
        int ch_ep = (ch->cntl & HSDMA_CNTL_EP_MASK) >> HSDMA_CNTL_EP_SHIFT;
        if (ch_ep != epnum || epnum <= 0 || epnum >= MUSB_NUM_EPS) {
            continue;
        }

        Mt6768MusbEp *ep = &s->ep[epnum];
        uint64_t pa = ((uint64_t)(ch->count >> 24) << 32) | ch->addr;
        uint32_t rem = ch->count & 0x00ffffffU;
        uint32_t maxp = ep->rxmaxp & 0x07ff;
        if (maxp == 0 || maxp > MUSB_FIFO_MAX) {
            maxp = 64;
        }

        if (!(ch->cntl & HSDMA_CNTL_MODE1)) {
            /* Mode 0: drain already-buffered RX FIFO into guest RAM */
            if (!(ep->rxcsr & MUSB_RXCSR_RXPKTRDY)) {
                return false;
            }
            uint32_t avail = (ep->rx_len > ep->rx_pos) ? (ep->rx_len - ep->rx_pos) : 0;
            uint32_t n = MIN(rem, avail);
            if (n > 0) {
                dma_memory_write(&address_space_memory, pa,
                                 ep->rx_fifo + ep->rx_pos, n,
                                 MEMTXATTRS_UNSPECIFIED);
                ep->rx_pos += n;
                pa += n;
                rem -= n;
            }
            if (ep->rx_pos >= ep->rx_len) {
                ep->rx_len = 0;
                ep->rx_pos = 0;
                ep->rxcsr &= ~MUSB_RXCSR_RXPKTRDY;
            }
            mt6768_usb_dma_finish(s, i, pa, rem);
            return true;
        } else {
            /* Mode 1: pull packets until rem==0 or short packet */
            if (!(ep->rxcsr & MUSB_RXCSR_RXPKTRDY) &&
                !mt6768_usb_intr_rx_ready(s, ep, true)) {
                return true;
            }
            uint8_t addr = ep->rxfuncaddr;
            int target_ep = ep->rxtype & 0x0f;
            bool got_any = false;
            bool short_pkt = false;

            /* First drain any packet already in rx_fifo */
            if (ep->rxcsr & MUSB_RXCSR_RXPKTRDY) {
                uint32_t avail = (ep->rx_len > ep->rx_pos) ? (ep->rx_len - ep->rx_pos) : 0;
                uint32_t n = MIN(rem, avail);
                if (n > 0) {
                    dma_memory_write(&address_space_memory, pa,
                                     ep->rx_fifo + ep->rx_pos, n,
                                     MEMTXATTRS_UNSPECIFIED);
                    ep->rx_pos += n;
                    pa += n;
                    rem -= n;
                    got_any = true;
                }
                if (avail < maxp) {
                    short_pkt = true;
                }
                if (ep->rx_pos >= ep->rx_len) {
                    ep->rx_len = 0;
                    ep->rx_pos = 0;
                    ep->rxcsr &= ~MUSB_RXCSR_RXPKTRDY;
                }
            }

            while (rem > 0 && !short_pkt) {
                uint32_t req = MIN(rem, maxp);
                int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_IN, target_ep,
                                          ep->rx_fifo, (int)req);
                if (ret == USB_RET_NAK) {
                    if (!got_any) {
                        /* Save progress & wait for wakeup/poll */
                        ch->addr = (uint32_t)pa;
                        ch->count = ((uint32_t)((pa >> 32) & 0xff) << 24) |
                                    (rem & 0x00ffffffU);
                        mt6768_usb_schedule_poll(s);
                        return true;
                    }
                    break;
                }
                if (ret < 0) {
                    ep->rxcsr &= ~MUSB_RXCSR_H_REQPKT;
                    if (ret == USB_RET_STALL) {
                        ep->rxcsr |= MUSB_RXCSR_H_RXSTALL;
                    } else {
                        ep->rxcsr |= MUSB_RXCSR_H_ERROR;
                    }
                    mt6768_usb_dma_finish(s, i, pa, rem);
                    s->intrrx |= (1U << epnum);
                    mt6768_usb_update_irq(s);
                    return true;
                }
                if (ret > 0) {
                    dma_memory_write(&address_space_memory, pa,
                                     ep->rx_fifo, (uint32_t)ret,
                                     MEMTXATTRS_UNSPECIFIED);
                    pa += (uint32_t)ret;
                    rem -= (uint32_t)ret;
                }
                got_any = true;
                if ((uint32_t)ret < maxp) {
                    /* Leave short packet handled & stop requesting */
                    short_pkt = true;
                    ep->rxcsr &= ~MUSB_RXCSR_H_REQPKT;
                    /* Notify RX IRQ on short packet just like real Mentor DMA */
                    ep->rx_len = 0;
                    ep->rx_pos = 0;
                    s->intrrx |= (1U << epnum);
                    break;
                }
            }

            if (rem == 0 || short_pkt) {
                ep->rxcsr &= ~MUSB_RXCSR_H_REQPKT;
                mt6768_usb_dma_finish(s, i, pa, rem);
            } else {
                ch->addr = (uint32_t)pa;
                ch->count = ((uint32_t)((pa >> 32) & 0xff) << 24) |
                            (rem & 0x00ffffffU);
                mt6768_usb_schedule_poll(s);
            }
            return true;
        }
    }
    return false;
}

static void mt6768_usb_dma_run(Mt6768UsbState *s, int ch_idx)
{
    Mt6768MusbDmaCh *ch = &s->dma[ch_idx];
    if (!(ch->cntl & HSDMA_CNTL_ENABLE)) {
        return;
    }

    int epnum = (ch->cntl & HSDMA_CNTL_EP_MASK) >> HSDMA_CNTL_EP_SHIFT;
    if (epnum <= 0 || epnum >= MUSB_NUM_EPS) {
        ch->cntl |= HSDMA_CNTL_BUSERROR;
        mt6768_usb_dma_finish(s, ch_idx, ch->addr, ch->count & 0x00ffffffU);
        return;
    }

    Mt6768MusbEp *ep = &s->ep[epnum];
    uint64_t pa = ((uint64_t)(ch->count >> 24) << 32) | ch->addr;
    uint32_t rem = ch->count & 0x00ffffffU;

    if (ch->cntl & HSDMA_CNTL_TRANSMIT) {
        /* Host TX DMA: RAM -> USB device */
        uint32_t maxp = ep->txmaxp & 0x07ff;
        if (maxp == 0 || maxp > MUSB_FIFO_MAX) {
            maxp = 64;
        }
        uint8_t addr = ep->txfuncaddr;
        int target_ep = ep->txtype & 0x0f;
        bool mode1 = !!(ch->cntl & HSDMA_CNTL_MODE1);

        while (rem > 0) {
            uint32_t chunk = MIN(rem, maxp);
            dma_memory_read(&address_space_memory, pa, ep->tx_fifo, chunk,
                            MEMTXATTRS_UNSPECIFIED);
            ep->tx_len = chunk;
            pa += chunk;
            rem -= chunk;

            if (mode1 && chunk < maxp) {
                /*
                 * In Mode 1 TX DMA, the final short packet stays in TX FIFO
                 * until dma_controller_irq sets TXCSR_TXPKTRDY!
                 * (See dma_controller_irq @ 0xffffff8008af3f00)
                 */
                ep->txcsr |= MUSB_TXCSR_FIFONOTEMPTY;
                break;
            }
            if (!mode1 && !(ep->txcsr & MUSB_TXCSR_AUTOSET)) {
                /* Mode 0 without AUTOSET: dma_controller_irq sets TXPKTRDY */
                ep->txcsr |= MUSB_TXCSR_FIFONOTEMPTY;
                break;
            }

            /* Send full packet immediately */
            int ret = mt6768_usb_xfer(s, addr, USB_TOKEN_OUT, target_ep,
                                      ep->tx_fifo, (int)chunk);
            ep->tx_len = 0;
            if (ret == USB_RET_STALL) {
                ep->txcsr |= MUSB_TXCSR_H_RXSTALL;
                break;
            } else if (ret < 0) {
                ep->txcsr |= MUSB_TXCSR_H_ERROR;
                break;
            }
        }
        mt6768_usb_dma_finish(s, ch_idx, pa, rem);
    } else {
        /* Host RX DMA: USB device / RX FIFO -> RAM */
        if (!mt6768_usb_try_dma_rx(s, epnum)) {
            mt6768_usb_schedule_poll(s);
        }
    }
}

static void mt6768_usb_poll_pending(Mt6768UsbState *s)
{
    if (!(s->devctl & MUSB_DEVCTL_HM)) {
        return;
    }
    if (s->ep[0].txcsr & (MUSB_CSR0_H_SETUPPKT | MUSB_CSR0_H_REQPKT | MUSB_CSR0_TXPKTRDY)) {
        mt6768_usb_ep0_kick(s);
    }
    for (int ch = 0; ch < MUSB_NUM_DMA_CH; ch++) {
        if (s->dma[ch].cntl & HSDMA_CNTL_ENABLE) {
            mt6768_usb_dma_run(s, ch);
        }
    }
    for (int i = 1; i < MUSB_NUM_EPS; i++) {
        if (s->ep[i].txcsr & MUSB_TXCSR_TXPKTRDY) {
            mt6768_usb_ep_tx_kick(s, i);
        }
        if ((s->ep[i].rxcsr & MUSB_RXCSR_H_REQPKT) &&
            !(s->ep[i].rxcsr & MUSB_RXCSR_RXPKTRDY)) {
            mt6768_usb_ep_rx_kick(s, i);
        }
    }
}

static void mt6768_usb_poll_cb(void *opaque)
{
    Mt6768UsbState *s = opaque;
    mt6768_usb_poll_pending(s);
}

/* =========================================================================
 * USBPortOps (attach / detach / wakeup from QEMU usb-net)
 * ========================================================================= */

static void mt6768_usb_connect_device(Mt6768UsbState *s)
{
    USBDevice *dev = s->port.dev;
    if (!dev || !dev->attached) {
        return;
    }
    if (!(s->devctl & MUSB_DEVCTL_SESSION)) {
        return;
    }

    s->devctl &= ~(MUSB_DEVCTL_BDEVICE | MUSB_DEVCTL_FSDEV | MUSB_DEVCTL_LSDEV);
    s->devctl |= MUSB_DEVCTL_HM | MUSB_DEVCTL_VBUS;
    if (dev->speed == USB_SPEED_LOW) {
        s->devctl |= MUSB_DEVCTL_LSDEV;
        s->power &= ~MUSB_POWER_HSMODE;
    } else {
        s->devctl |= MUSB_DEVCTL_FSDEV;
        if (dev->speed == USB_SPEED_HIGH && (s->power & MUSB_POWER_HSENAB)) {
            s->power |= MUSB_POWER_HSMODE;
        } else {
            s->power &= ~MUSB_POWER_HSMODE;
        }
    }
    s->intrusb |= MUSB_INTR_CONNECT;
    mt6768_usb_update_irq(s);
}

static void mt6768_usb_connect_cb(void *opaque)
{
    Mt6768UsbState *s = opaque;
    mt6768_usb_connect_device(s);
}

static void mt6768_usb_attach(USBPort *port)
{
    Mt6768UsbState *s = port->opaque;
    if (s->devctl & MUSB_DEVCTL_SESSION) {
        timer_mod(s->connect_timer,
                  qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + 20000000ULL);
    }
}

static void mt6768_usb_detach(USBPort *port)
{
    Mt6768UsbState *s = port->opaque;
    s->devctl &= ~(MUSB_DEVCTL_FSDEV | MUSB_DEVCTL_LSDEV);
    s->power &= ~MUSB_POWER_HSMODE;
    s->intrusb |= MUSB_INTR_DISCON;
    mt6768_usb_update_irq(s);
}

static void mt6768_usb_child_detach(USBPort *port, USBDevice *child)
{
}

static void mt6768_usb_wakeup(USBPort *port)
{
    Mt6768UsbState *s = port->opaque;
    qemu_bh_schedule(s->xfer_bh);
}

static void mt6768_usb_complete(USBPort *port, USBPacket *p)
{
}

static USBPortOps mt6768_usb_port_ops = {
    .attach       = mt6768_usb_attach,
    .detach       = mt6768_usb_detach,
    .child_detach = mt6768_usb_child_detach,
    .wakeup       = mt6768_usb_wakeup,
    .complete     = mt6768_usb_complete,
};

static void mt6768_usb_wakeup_endpoint(USBBus *bus, USBEndpoint *ep,
                                       unsigned int stream)
{
    Mt6768UsbState *s = container_of(bus, Mt6768UsbState, bus);
    qemu_bh_schedule(s->xfer_bh);
}

static USBBusOps mt6768_usb_bus_ops = {
    .wakeup_endpoint = mt6768_usb_wakeup_endpoint,
};

/* =========================================================================
 * Endpoint Register Read/Write (Indexed 0x10..0x1F and Flat 0x100..0x1FF)
 * ========================================================================= */

static uint64_t mt6768_usb_ep_read(Mt6768UsbState *s, int epnum,
                                   hwaddr reg, unsigned size)
{
    Mt6768MusbEp *ep = &s->ep[epnum];

    if (epnum == 0) {
        switch (reg) {
        case 0x02: /* CSR0 */
            return ep->txcsr;
        case 0x08: /* COUNT0 */
            return ep->rx_len - ep->rx_pos;
        case 0x0A: /* TYPE0 */
            return ep->txtype;
        case 0x0B: /* NAKLIMIT0 */
            return ep->txinterval;
        case 0x0F: /* CONFIGDATA: HBRXE|HBTXE|DYNFIFO|SOFTCONE|MPRXE|MPTXE */
            return 0x1F;
        default:
            return 0;
        }
    }

    switch (reg) {
    case 0x00: return ep->txmaxp;
    case 0x02: return ep->txcsr;
    case 0x03: return ep->txcsr >> 8;
    case 0x04: return ep->rxmaxp;
    case 0x06: return ep->rxcsr;
    case 0x07: return ep->rxcsr >> 8;
    case 0x08: return ep->rx_len - ep->rx_pos;
    case 0x0A: return ep->txtype;
    case 0x0B: return ep->txinterval;
    case 0x0C: return ep->rxtype;
    case 0x0D: return ep->rxinterval;
    case 0x0F: return 0xAA; /* FIFOSIZE: 1024B TX / 1024B RX */
    default:   return 0;
    }
}

static void mt6768_usb_ep_write(Mt6768UsbState *s, int epnum,
                                hwaddr reg, uint64_t val, unsigned size)
{
    Mt6768MusbEp *ep = &s->ep[epnum];

    if (epnum == 0) {
        switch (reg) {
        case 0x02: { /* CSR0 */
            uint16_t raw = (size == 1) ? ((ep->txcsr & 0xff00) | (val & 0xff))
                                       : (uint16_t)val;
            /* WZC bits can only be cleared (0) or preserved (1), never set by SW */
            uint16_t v = (raw & ~MUSB_CSR0_H_WZC_BITS) |
                         (ep->txcsr & raw & MUSB_CSR0_H_WZC_BITS);
            if (v & MUSB_CSR0_FLUSHFIFO) {
                ep->tx_len = 0;
                ep->rx_len = 0;
                ep->rx_pos = 0;
                v &= ~(MUSB_CSR0_FLUSHFIFO | MUSB_CSR0_RXPKTRDY | MUSB_CSR0_TXPKTRDY);
            }
            if (!(v & MUSB_CSR0_RXPKTRDY)) {
                ep->rx_len = 0;
                ep->rx_pos = 0;
            }
            ep->txcsr = v;
            if (v & (MUSB_CSR0_H_SETUPPKT | MUSB_CSR0_H_REQPKT | MUSB_CSR0_TXPKTRDY)) {
                mt6768_usb_schedule_fast(s);
            }
            break;
        }
        case 0x03: { /* CSR0 high byte */
            uint16_t v = (ep->txcsr & 0x00ff) | ((uint16_t)(val & 0xff) << 8);
            if (v & MUSB_CSR0_FLUSHFIFO) {
                ep->tx_len = 0;
                ep->rx_len = 0;
                ep->rx_pos = 0;
                v &= ~(MUSB_CSR0_FLUSHFIFO | MUSB_CSR0_RXPKTRDY | MUSB_CSR0_TXPKTRDY);
            }
            ep->txcsr = v;
            break;
        }
        case 0x0A: ep->txtype = val & 0xff; break;
        case 0x0B: ep->txinterval = val & 0xff; break;
        default: break;
        }
        return;
    }

    switch (reg) {
    case 0x00:
        ep->txmaxp = val & 0xffff;
        break;
    case 0x02: {
        uint16_t raw = (size == 1) ? ((ep->txcsr & 0xff00) | (val & 0xff))
                                   : (uint16_t)val;
        uint16_t v = (raw & ~MUSB_TXCSR_H_WZC_BITS) |
                     (ep->txcsr & raw & MUSB_TXCSR_H_WZC_BITS);
        if (v & MUSB_TXCSR_FLUSHFIFO) {
            ep->tx_len = 0;
            v &= ~(MUSB_TXCSR_FLUSHFIFO | MUSB_TXCSR_TXPKTRDY | MUSB_TXCSR_FIFONOTEMPTY);
        }
        if (v & MUSB_TXCSR_CLRDATATOG) {
            v &= ~MUSB_TXCSR_CLRDATATOG;
        }
        ep->txcsr = v;
        if (ep->txcsr & MUSB_TXCSR_TXPKTRDY) {
            mt6768_usb_schedule_fast(s);
        }
        break;
    }
    case 0x03:
        ep->txcsr = (ep->txcsr & 0x00ff) | ((uint16_t)(val & 0xff) << 8);
        break;
    case 0x04:
        ep->rxmaxp = val & 0xffff;
        break;
    case 0x06: {
        uint16_t raw = (size == 1) ? ((ep->rxcsr & 0xff00) | (val & 0xff))
                                   : (uint16_t)val;
        uint16_t v = (raw & ~MUSB_RXCSR_H_WZC_BITS) |
                     (ep->rxcsr & raw & MUSB_RXCSR_H_WZC_BITS);
        if (v & MUSB_RXCSR_FLUSHFIFO) {
            ep->rx_len = 0;
            ep->rx_pos = 0;
            v &= ~(MUSB_RXCSR_FLUSHFIFO | MUSB_RXCSR_RXPKTRDY | MUSB_RXCSR_FIFOFULL);
        }
        if (v & MUSB_RXCSR_CLRDATATOG) {
            v &= ~MUSB_RXCSR_CLRDATATOG;
        }
        if (!(v & MUSB_RXCSR_RXPKTRDY)) {
            ep->rx_len = 0;
            ep->rx_pos = 0;
        }
        ep->rxcsr = v;
        if ((ep->rxcsr & MUSB_RXCSR_H_REQPKT) && !(ep->rxcsr & MUSB_RXCSR_RXPKTRDY)) {
            if (mt6768_usb_intr_rx_ready(s, ep, false)) {
                mt6768_usb_schedule_fast(s);
            }
        }
        break;
    }
    case 0x07:
        ep->rxcsr = (ep->rxcsr & 0x00ff) | ((uint16_t)(val & 0xff) << 8);
        break;
    case 0x0A: ep->txtype = val & 0xff; break;
    case 0x0B: ep->txinterval = val & 0xff; break;
    case 0x0C: ep->rxtype = val & 0xff; break;
    case 0x0D: ep->rxinterval = val & 0xff; break;
    default: break;
    }
}

/* =========================================================================
 * MUSB MMIO Read / Write (0x11200000, size 0x10000)
 * ========================================================================= */

static uint64_t mt6768_usb_read(void *opaque, hwaddr offset, unsigned size)
{
    Mt6768UsbState *s = opaque;

    /* Common registers 0x00..0x0F */
    if (offset < 0x10) {
        switch (offset) {
        case MUSB_FADDR:    return s->faddr;
        case MUSB_POWER:    return s->power;
        case MUSB_INTRTX:   return s->intrtx;
        case MUSB_INTRRX:   return s->intrrx;
        case MUSB_INTRTXE:  return s->intrtxe;
        case MUSB_INTRRXE:  return s->intrrxe;
        case MUSB_INTRUSB:  return s->intrusb;
        case MUSB_INTRUSBE: return s->intrusbe;
        case MUSB_FRAME:
            return (uint16_t)((qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) / 1000000ULL) & 0x7ff);
        case MUSB_INDEX:    return s->index;
        case MUSB_TESTMODE: return s->testmode;
        default:            return 0;
        }
    }

    /* Indexed EP registers 0x10..0x1F */
    if (offset >= 0x10 && offset < 0x20) {
        return mt6768_usb_ep_read(s, s->index & 0xf, offset - 0x10, size);
    }

    /* FIFOs 0x20..0x5F (4 bytes stride per EP) */
    if (offset >= 0x20 && offset < 0x60) {
        int epnum = (offset - 0x20) >> 2;
        Mt6768MusbEp *ep = &s->ep[epnum];
        uint64_t val = 0;
        for (unsigned i = 0; i < size; i++) {
            uint8_t b = 0;
            if (ep->rx_pos < ep->rx_len) {
                b = ep->rx_fifo[ep->rx_pos++];
            }
            val |= ((uint64_t)b) << (i * 8);
        }
        return val;
    }

    /* Additional control 0x60..0x7F */
    if (offset >= 0x60 && offset < 0x80) {
        Mt6768MusbEp *ep = &s->ep[s->index & 0xf];
        switch (offset) {
        case MUSB_DEVCTL:    return s->devctl;
        case MUSB_TXFIFOSZ:  return ep->txfifosz;
        case MUSB_RXFIFOSZ:  return ep->rxfifosz;
        case MUSB_TXFIFOADD: return ep->txfifoadd;
        case MUSB_RXFIFOADD: return ep->rxfifoadd;
        case MUSB_HWVERS:    return 0x1900; /* MUSB HDRC v1.9 */
        case MUSB_EPINFO:    return 0xFF;   /* 15 TX + 15 RX endpoints */
        case MUSB_RAMINFO:   return 0x8D;   /* 8 DMA channels, 8KB RAM */
        case MUSB_LINKINFO:  return s->linkinfo;
        case MUSB_VPLEN:     return s->vplen;
        case MUSB_HS_EOF1:   return s->hs_eof1;
        case MUSB_FS_EOF1:   return s->fs_eof1;
        case MUSB_LS_EOF1:   return s->ls_eof1;
        case MUSB_SOFT_RST:  return s->soft_rst;
        default:             return 0;
        }
    }

    /* MediaTek L1 interrupt registers 0xA0..0xAF */
    if (offset == MTK_USB_L1INTS) {
        return mt6768_usb_l1ints(s);
    }
    if (offset == MTK_USB_L1INTM) {
        return s->l1intm;
    }
    if (offset == MTK_USB_L1INTP) {
        return s->l1intp;
    }

    /* Flat EP registers 0x100..0x1FF */
    if (offset >= 0x100 && offset < 0x200) {
        int epnum = (offset - 0x100) >> 4;
        return mt6768_usb_ep_read(s, epnum, offset & 0xf, size);
    }

    /* HSDMA 0x200..0x27F */
    if (offset == 0x200) {
        return s->dma_intr;
    }
    if (offset >= 0x204 && offset < 0x284) {
        int ch = (offset - 0x204) >> 4;
        int reg = (offset - 0x204) & 0xf;
        if (ch < MUSB_NUM_DMA_CH) {
            switch (reg) {
            case 0x00: return s->dma[ch].cntl;
            case 0x04: return s->dma[ch].addr;
            case 0x08: return s->dma[ch].count;
            default:   return 0;
            }
        }
    }

    /* RXPKTCOUNT 0x300..0x33F */
    if (offset >= 0x300 && offset < 0x340) {
        int epnum = (offset - 0x300) >> 2;
        return s->ep[epnum].rxpktcount;
    }

    /* MediaTek Multipoint BUSCTL 0x480..0x4FF (stride 8 per EP) */
    if (offset >= 0x480 && offset < 0x500) {
        int epnum = (offset - 0x480) >> 3;
        int reg = (offset - 0x480) & 7;
        Mt6768MusbEp *ep = &s->ep[epnum];
        switch (reg) {
        case 0: return ep->txfuncaddr;
        case 2: return ep->txhubaddr;
        case 3: return ep->txhubport;
        case 4: return ep->rxfuncaddr;
        case 6: return ep->rxhubaddr;
        case 7: return ep->rxhubport;
        default: return 0;
        }
    }

    /* QMU interrupt status/mask 0xC00/0xC04 */
    if (offset == 0xC00) {
        return s->qisar;
    }
    if (offset == 0xC04) {
        return s->qimr;
    }

    /* Misc MTK MAC/OPSTATE regs (0x620 must NOT read 0x21 when connected) */
    if (offset == 0x620) {
        return 0x00;
    }
    if (offset < 0x1000) {
        uint32_t w = s->misc_regs[offset >> 2];
        return (w >> ((offset & 3) * 8)) & ((size >= 4) ? 0xffffffffULL : ((1ULL << (size * 8)) - 1));
    }

    return 0;
}

static void mt6768_usb_write(void *opaque, hwaddr offset,
                             uint64_t val, unsigned size)
{
    Mt6768UsbState *s = opaque;

    /* Common registers 0x00..0x0F */
    if (offset < 0x10) {
        switch (offset) {
        case MUSB_FADDR:
            s->faddr = val & 0x7f;
            break;
        case MUSB_POWER: {
            uint8_t prev = s->power;
            uint8_t next = (val & 0xef) | (s->power & MUSB_POWER_HSMODE);
            s->power = next;
            /* Port Reset falling edge: reset attached USB device & negotiate speed */
            if ((prev & MUSB_POWER_RESET) && !(next & MUSB_POWER_RESET)) {
                USBDevice *dev = s->port.dev;
                if (dev && dev->attached) {
                    usb_device_reset(dev);
                    if (dev->speed == USB_SPEED_HIGH && (next & MUSB_POWER_HSENAB)) {
                        s->power |= MUSB_POWER_HSMODE;
                    } else {
                        s->power &= ~MUSB_POWER_HSMODE;
                    }
                }
            }
            break;
        }
        case MUSB_INTRTX:
            /* MediaTek MUSB uses W1C for INTRTX */
            s->intrtx &= ~(uint16_t)val;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INTRRX:
            /* MediaTek MUSB uses W1C for INTRRX */
            s->intrrx &= ~(uint16_t)val;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INTRTXE:
            s->intrtxe = val & 0xffff;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INTRRXE:
            s->intrrxe = val & 0xffff;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INTRUSB:
            /* MediaTek MUSB uses W1C for INTRUSB */
            s->intrusb &= ~(uint8_t)val;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INTRUSBE:
            s->intrusbe = val & 0xff;
            mt6768_usb_update_irq(s);
            break;
        case MUSB_INDEX:
            s->index = val & 0x0f;
            break;
        case MUSB_TESTMODE:
            s->testmode = val & 0xff;
            break;
        default:
            break;
        }
        return;
    }

    /* Indexed EP registers 0x10..0x1F */
    if (offset >= 0x10 && offset < 0x20) {
        mt6768_usb_ep_write(s, s->index & 0xf, offset - 0x10, val, size);
        return;
    }

    /* FIFOs 0x20..0x5F */
    if (offset >= 0x20 && offset < 0x60) {
        int epnum = (offset - 0x20) >> 2;
        Mt6768MusbEp *ep = &s->ep[epnum];
        for (unsigned i = 0; i < size; i++) {
            if (ep->tx_len < MUSB_FIFO_MAX) {
                ep->tx_fifo[ep->tx_len++] = (uint8_t)((val >> (i * 8)) & 0xff);
            }
        }
        return;
    }

    /* Additional control 0x60..0x7F */
    if (offset >= 0x60 && offset < 0x80) {
        Mt6768MusbEp *ep = &s->ep[s->index & 0xf];
        switch (offset) {
        case MUSB_DEVCTL: {
            uint8_t prev = s->devctl;
            s->devctl = (s->devctl & ~0x03) | (val & 0x03);
            if (!(prev & MUSB_DEVCTL_SESSION) && (val & MUSB_DEVCTL_SESSION)) {
                /* Starting a Host session — defer CONNECT IRQ by 20ms so musb_start completes */
                s->devctl |= MUSB_DEVCTL_HM | MUSB_DEVCTL_VBUS;
                timer_mod(s->connect_timer,
                          qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + 20000000ULL);
            } else if ((prev & MUSB_DEVCTL_SESSION) && !(val & MUSB_DEVCTL_SESSION)) {
                timer_del(s->connect_timer);
                s->devctl &= ~(MUSB_DEVCTL_HM | MUSB_DEVCTL_VBUS |
                               MUSB_DEVCTL_FSDEV | MUSB_DEVCTL_LSDEV);
            }
            break;
        }
        case MUSB_TXFIFOSZ:  ep->txfifosz = val & 0xff; break;
        case MUSB_RXFIFOSZ:  ep->rxfifosz = val & 0xff; break;
        case MUSB_TXFIFOADD: ep->txfifoadd = val & 0xffff; break;
        case MUSB_RXFIFOADD: ep->rxfifoadd = val & 0xffff; break;
        case MUSB_LINKINFO:  s->linkinfo = val & 0xff; break;
        case MUSB_VPLEN:     s->vplen = val & 0xff; break;
        case MUSB_HS_EOF1:   s->hs_eof1 = val & 0xff; break;
        case MUSB_FS_EOF1:   s->fs_eof1 = val & 0xff; break;
        case MUSB_LS_EOF1:   s->ls_eof1 = val & 0xff; break;
        case MUSB_SOFT_RST:  s->soft_rst = val & 0xff; break;
        default: break;
        }
        return;
    }

    /* MediaTek L1 interrupt masks 0xA0..0xAF */
    if (offset == MTK_USB_L1INTM) {
        s->l1intm = (uint32_t)val;
        mt6768_usb_update_irq(s);
        return;
    }
    if (offset == MTK_USB_L1INTP) {
        s->l1intp = (uint32_t)val;
        return;
    }

    /* Flat EP registers 0x100..0x1FF */
    if (offset >= 0x100 && offset < 0x200) {
        int epnum = (offset - 0x100) >> 4;
        mt6768_usb_ep_write(s, epnum, offset & 0xf, val, size);
        return;
    }

    /* HSDMA 0x200..0x27F */
    if (offset == 0x200) {
        s->dma_intr &= ~(uint8_t)val;
        mt6768_usb_update_irq(s);
        return;
    }
    if (offset >= 0x204 && offset < 0x284) {
        int ch = (offset - 0x204) >> 4;
        int reg = (offset - 0x204) & 0xf;
        if (ch < MUSB_NUM_DMA_CH) {
            switch (reg) {
            case 0x00:
                s->dma[ch].cntl = val & 0xffff;
                if (s->dma[ch].cntl & HSDMA_CNTL_ENABLE) {
                    int dma_ep = (s->dma[ch].cntl & HSDMA_CNTL_EP_MASK) >> HSDMA_CNTL_EP_SHIFT;
                    bool is_rx = !(s->dma[ch].cntl & HSDMA_CNTL_TRANSMIT);
                    if (is_rx && dma_ep > 0 && dma_ep < MUSB_NUM_EPS &&
                        !mt6768_usb_intr_rx_ready(s, &s->ep[dma_ep], false)) {
                        /* Interrupt IN DMA deferred until next_rx_ns */
                    } else {
                        mt6768_usb_schedule_fast(s);
                    }
                }
                break;
            case 0x04:
                s->dma[ch].addr = (uint32_t)val;
                break;
            case 0x08:
                s->dma[ch].count = (uint32_t)val;
                break;
            default:
                break;
            }
        }
        return;
    }

    /* RXPKTCOUNT 0x300..0x33F */
    if (offset >= 0x300 && offset < 0x340) {
        int epnum = (offset - 0x300) >> 2;
        s->ep[epnum].rxpktcount = val & 0xffff;
        return;
    }

    /* MediaTek Multipoint BUSCTL 0x480..0x4FF */
    if (offset >= 0x480 && offset < 0x500) {
        int epnum = (offset - 0x480) >> 3;
        int reg = (offset - 0x480) & 7;
        Mt6768MusbEp *ep = &s->ep[epnum];
        switch (reg) {
        case 0: ep->txfuncaddr = val & 0x7f; break;
        case 2: ep->txhubaddr  = val & 0xff; break;
        case 3: ep->txhubport  = val & 0xff; break;
        case 4: ep->rxfuncaddr = val & 0x7f; break;
        case 6: ep->rxhubaddr  = val & 0xff; break;
        case 7: ep->rxhubport  = val & 0xff; break;
        default: break;
        }
        return;
    }

    /* QMU interrupt status/mask */
    if (offset == 0xC00) {
        s->qisar &= ~(uint32_t)val;
        mt6768_usb_update_irq(s);
        return;
    }
    if (offset == 0xC04) {
        s->qimr = (uint32_t)val;
        mt6768_usb_update_irq(s);
        return;
    }
    if (offset == 0xC08) { /* QIESR: set mask */
        s->qimr |= (uint32_t)val;
        mt6768_usb_update_irq(s);
        return;
    }
    if (offset == 0xC0C) { /* QIECR: clear mask */
        s->qimr &= ~(uint32_t)val;
        mt6768_usb_update_irq(s);
        return;
    }

    if (offset < 0x1000) {
        uint32_t shift = (offset & 3) * 8;
        uint32_t mask = (size >= 4) ? 0xffffffffU : ((1U << (size * 8)) - 1);
        s->misc_regs[offset >> 2] = (s->misc_regs[offset >> 2] & ~(mask << shift)) |
                                    (((uint32_t)val & mask) << shift);
    }
}

static const MemoryRegionOps mt6768_usb_ops = {
    .read = mt6768_usb_read,
    .write = mt6768_usb_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .impl = { .min_access_size = 1, .max_access_size = 4 },
};

/* =========================================================================
 * MediaTek Generic TPHY v1 (0x11cc0000, size 0x10000)
 * ========================================================================= */

static uint64_t mt6768_usb_phy_read(void *opaque, hwaddr offset, unsigned size)
{
    Mt6768UsbState *s = opaque;
    if (offset < 0x1000) {
        return s->phy_regs[offset >> 2];
    }
    return 0;
}

static void mt6768_usb_phy_write(void *opaque, hwaddr offset,
                                 uint64_t val, unsigned size)
{
    Mt6768UsbState *s = opaque;
    if (offset < 0x1000) {
        s->phy_regs[offset >> 2] = (uint32_t)val;
    }
}

static const MemoryRegionOps mt6768_usb_phy_ops = {
    .read = mt6768_usb_phy_read,
    .write = mt6768_usb_phy_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .impl = { .min_access_size = 1, .max_access_size = 4 },
};

/* =========================================================================
 * Device Lifecycle & Reset
 * ========================================================================= */

static void mt6768_usb_reset(DeviceState *dev)
{
    Mt6768UsbState *s = MT6768_USB(dev);

    qemu_bh_cancel(s->xfer_bh);
    timer_del(s->poll_timer);
    timer_del(s->connect_timer);
    s->faddr = 0;
    s->power = MUSB_POWER_HSENAB;
    s->intrtx = 0;
    s->intrrx = 0;
    s->intrtxe = 0xffff;
    s->intrrxe = 0xfffe;
    s->intrusb = 0;
    s->intrusbe = 0x06;
    s->index = 0;
    s->testmode = 0;
    s->devctl = 0;
    s->l1intm = 0;
    s->l1intp = 0;
    s->qisar = 0;
    s->qimr = 0xffffffffU;
    s->dma_intr = 0;
    memset(s->ep, 0, sizeof(s->ep));
    memset(s->dma, 0, sizeof(s->dma));
    memset(s->misc_regs, 0, sizeof(s->misc_regs));
    mt6768_usb_update_irq(s);
}

static void mt6768_usb_realize(DeviceState *dev, Error **errp)
{
    Mt6768UsbState *s = MT6768_USB(dev);
    SysBusDevice *sbd = SYS_BUS_DEVICE(dev);

    memory_region_init_io(&s->iomem, OBJECT(dev), &mt6768_usb_ops, s,
                          "mt6768-usb", MT6768_USB_SIZE);
    sysbus_init_mmio(sbd, &s->iomem);

    memory_region_init_io(&s->phy_iomem, OBJECT(dev), &mt6768_usb_phy_ops, s,
                          "mt6768-usb-phy", MT6768_USB_PHY_SIZE);
    sysbus_init_mmio(sbd, &s->phy_iomem);

    sysbus_init_irq(sbd, &s->irq);

    usb_bus_new(&s->bus, sizeof(s->bus), &mt6768_usb_bus_ops, dev);
    usb_register_port(&s->bus, &s->port, s, 0, &mt6768_usb_port_ops,
                      USB_SPEED_MASK_LOW | USB_SPEED_MASK_FULL | USB_SPEED_MASK_HIGH);

    s->xfer_bh = qemu_bh_new(mt6768_usb_poll_cb, s);
    s->poll_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, mt6768_usb_poll_cb, s);
    s->connect_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, mt6768_usb_connect_cb, s);
}

static void mt6768_usb_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    dc->realize = mt6768_usb_realize;
    device_class_set_legacy_reset(dc, mt6768_usb_reset);
    set_bit(DEVICE_CATEGORY_USB, dc->categories);
}

static const TypeInfo mt6768_usb_info = {
    .name          = TYPE_MT6768_USB,
    .parent        = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(Mt6768UsbState),
    .class_init    = mt6768_usb_class_init,
};

static void mt6768_usb_register_types(void)
{
    type_register_static(&mt6768_usb_info);
}

type_init(mt6768_usb_register_types)

DeviceState *mt6768_usb_create(MemoryRegion *sysmem, qemu_irq irq)
{
    DeviceState *dev = qdev_new(TYPE_MT6768_USB);
    SysBusDevice *sbd = SYS_BUS_DEVICE(dev);

    sysbus_realize_and_unref(sbd, &error_fatal);
    memory_region_add_subregion(sysmem, MT6768_USB_BASE,
                                sysbus_mmio_get_region(sbd, 0));
    memory_region_add_subregion(sysmem, MT6768_USB_PHY_BASE,
                                sysbus_mmio_get_region(sbd, 1));
    sysbus_connect_irq(sbd, 0, irq);
    return dev;
}
