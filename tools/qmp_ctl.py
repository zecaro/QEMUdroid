#!/usr/bin/env python3
"""Lightweight QMP controller for QEMUdroid (screendump, touch tap/swipe, keys)."""
import json
import socket
import sys
import time


SOCK_PATH = "/tmp/qemudroid.qmp"
DISP_W = 720
DISP_H = 1600


class QmpClient:
    def __init__(self, path: str = SOCK_PATH, timeout: float = 10.0):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(path)
        self.buf = b""
        self._recv_msg()  # greeting
        self.cmd("qmp_capabilities")

    def _recv_msg(self):
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("QMP closed")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def cmd(self, execute: str, arguments=None):
        req = {"execute": execute}
        if arguments is not None:
            req["arguments"] = arguments
        self.sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
        while True:
            msg = self._recv_msg()
            if "return" in msg or "error" in msg:
                return msg

    def close(self):
        self.sock.close()


def to_abs(val: int, max_dim: int) -> int:
    val = max(0, min(val, max_dim - 1))
    return int(round(val * 32767 / (max_dim - 1)))


def send_touch(q: QmpClient, x: int, y: int, down: bool):
    q.cmd("input-send-event", {
        "events": [
            {"type": "abs", "data": {"axis": "x", "value": to_abs(x, DISP_W)}},
            {"type": "abs", "data": {"axis": "y", "value": to_abs(y, DISP_H)}},
            {"type": "btn", "data": {"down": down, "button": "left"}},
        ]
    })


def main():
    if len(sys.argv) < 2:
        print("Usage: qmp_ctl.py status | shot OUT.png | tap X Y | swipe X1 Y1 X2 Y2 | key QCODE | savevm NAME | loadvm NAME | snapshots | quit")
        sys.exit(1)

    action = sys.argv[1]
    timeout = 90.0 if action in ("savevm", "loadvm") else 10.0
    q = QmpClient(timeout=timeout)
    try:
        if action == "status":
            print(json.dumps(q.cmd("query-status")))
        elif action == "shot":
            out_png = sys.argv[2]
            ppm = out_png + ".ppm"
            res = q.cmd("screendump", {"filename": ppm})
            print(json.dumps(res))
            from PIL import Image
            Image.open(ppm).save(out_png)
            print(f"Saved {out_png}")
        elif action == "tap":
            x, y = int(sys.argv[2]), int(sys.argv[3])
            send_touch(q, x, y, True)
            time.sleep(0.12)
            send_touch(q, x, y, False)
            print(f"Tapped ({x}, {y})")
        elif action == "swipe":
            x1, y1, x2, y2 = map(int, sys.argv[2:6])
            steps = int(sys.argv[6]) if len(sys.argv) > 6 else 10
            send_touch(q, x1, y1, True)
            for i in range(1, steps + 1):
                time.sleep(0.035)
                cx = int(x1 + (x2 - x1) * i / steps)
                cy = int(y1 + (y2 - y1) * i / steps)
                q.cmd("input-send-event", {
                    "events": [
                        {"type": "abs", "data": {"axis": "x", "value": to_abs(cx, DISP_W)}},
                        {"type": "abs", "data": {"axis": "y", "value": to_abs(cy, DISP_H)}},
                    ]
                })
            time.sleep(0.05)
            send_touch(q, x2, y2, False)
            print(f"Swiped ({x1},{y1}) -> ({x2},{y2})")
        elif action == "key":
            qcode = sys.argv[2]
            q.cmd("send-key", {"keys": [{"type": "qcode", "data": qcode}], "hold-time": 120})
            print(f"Sent key {qcode}")
        elif action == "savevm":
            name = sys.argv[2]
            res = q.cmd("human-monitor-command", {"command-line": f"savevm {name}"})
            print(json.dumps(res))
        elif action == "loadvm":
            name = sys.argv[2]
            res = q.cmd("human-monitor-command", {"command-line": f"loadvm {name}"})
            print(json.dumps(res))
        elif action == "snapshots":
            res = q.cmd("human-monitor-command", {"command-line": "info snapshots"})
            print(res.get("return", res))
        elif action == "quit":
            q.cmd("quit")
            print("Sent clean QMP quit")
        else:
            print(f"Unknown action: {action}", file=sys.stderr)
            sys.exit(2)
    finally:
        q.close()


if __name__ == "__main__":
    main()
