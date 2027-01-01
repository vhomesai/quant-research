#!/usr/bin/env python3
"""
Zero-dependency OKX v5 Live L2 Order Book + Trade Feed Recorder.

Connects to OKX public WebSocket v5 (Global: wss://ws.okx.com:8443/ws/v5/public
or OKX US: wss://wsus.okx.com:8443/ws/v5/public), fetches live instrument specs
via REST (/api/v5/public/instruments), subscribes to `books` (full incremental L2)
and `trades`, and records normalized JSONL files directly consumable by
`str006-hft-engine --okx-jsonl <file>`.

Usage:
    python3 scripts/okx_recorder.py --instruments BTC-USDT,DOGE-USDT,DOGS-USDT --duration 35 --out-dir recordings
"""

import argparse
import base64
import json
import os
import select
import socket
import ssl
import struct
import sys
import time
import urllib.parse
import urllib.request


class MinimalTlsWebSocket:
    """Minimal RFC 6455 TLS WebSocket client using only Python stdlib."""

    def __init__(self, url: str, timeout: float = 10.0):
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "wss":
            raise ValueError(f"Expected wss:// URL, got {url}")
        host = parsed.hostname
        port = parsed.port or 443
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        raw_sock = socket.create_connection((host, port), timeout=timeout)
        ctx = ssl.create_default_context()
        self.sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"User-Agent: str006-hft-engine/0.1\r\n"
            f"\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed unexpectedly")
            buf += chunk
        header_bytes, self._buf = buf.split(b"\r\n\r\n", 1)
        status_line = header_bytes.split(b"\r\n", 1)[0].decode("ascii", "replace")
        if "101" not in status_line:
            raise ConnectionError(f"WebSocket handshake failed: {status_line}")

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("WebSocket closed by peer")
            self._buf += chunk
        out = self._buf[:n]
        self._buf = self._buf[n:]
        return out

    def send_frame(self, payload: bytes, opcode: int = 0x1):
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text: str):
        self.send_frame(text.encode("utf-8"), opcode=0x1)

    def recv_text(self, timeout: float = 1.0):
        """Receive next complete text frame, or None on timeout."""
        if not self._buf:
            r, _, _ = select.select([self.sock], [], [], timeout)
            if not r:
                return None

        fragments = []
        while True:
            hdr = self._read_exact(2)
            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))

            if opcode == 0x8:  # Close
                raise ConnectionError("WebSocket close frame received")
            elif opcode == 0x9:  # Ping -> reply Pong
                self.send_frame(data, opcode=0xA)
                if not fragments:
                    return None
                continue
            elif opcode == 0xA:  # Pong
                if not fragments:
                    return None
                continue
            elif opcode in (0x0, 0x1, 0x2):
                fragments.append(data)
                if fin:
                    return b"".join(fragments).decode("utf-8", "replace")

    def close(self):
        try:
            self.send_frame(b"", opcode=0x8)
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


def fetch_instrument_spec(rest_base: str, inst_id: str) -> dict:
    url = f"{rest_base.rstrip('/')}/api/v5/public/instruments?instType=SPOT&instId={inst_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "str006-hft-engine/0.1"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read().decode("utf-8"))
    rows = data.get("data") or []
    if not rows:
        raise RuntimeError(f"Instrument {inst_id} not found at {rest_base}: {data}")
    x = rows[0]
    return {
        "type": "instrument",
        "instId": x["instId"],
        "tickSz": x["tickSz"],
        "lotSz": x["lotSz"],
        "minSz": x["minSz"],
        "recorded_at_ns": time.time_ns(),
    }


def record_okx(instruments: list, duration_sec: float, out_dir: str, ws_url: str, rest_base: str):
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    counts = {inst: {"books": 0, "trades": 0} for inst in instruments}

    try:
        for inst in instruments:
            meta = fetch_instrument_spec(rest_base, inst)
            path = os.path.join(out_dir, f"{inst}.jsonl")
            fh = open(path, "w", encoding="utf-8")
            fh.write(json.dumps(meta, separators=(",", ":")) + "\n")
            fh.flush()
            files[inst] = (path, fh)
            print(
                f"[okx-recorder] {inst}: tickSz={meta['tickSz']} lotSz={meta['lotSz']} minSz={meta['minSz']} -> {path}"
            )

        print(f"[okx-recorder] Connecting to {ws_url} for {duration_sec:.0f}s ...")
        ws = MinimalTlsWebSocket(ws_url, timeout=10.0)
        args = []
        for inst in instruments:
            args.append({"channel": "books", "instId": inst})
            args.append({"channel": "trades", "instId": inst})
        ws.send_text(json.dumps({"op": "subscribe", "args": args}))

        start = time.monotonic()
        last_ping = start
        end = start + duration_sec

        while time.monotonic() < end:
            now = time.monotonic()
            if now - last_ping >= 15.0:
                ws.send_text("ping")
                last_ping = now

            raw = ws.recv_text(timeout=0.5)
            if not raw or raw == "pong":
                continue

            recv_ns = time.time_ns()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if "event" in msg:
                if msg["event"] == "error":
                    print(f"[okx-recorder] WS error: {msg}", file=sys.stderr)
                continue

            arg = msg.get("arg") or {}
            ch = arg.get("channel")
            inst = arg.get("instId")
            if inst not in files:
                continue
            _, fh = files[inst]

            if ch == "books":
                action = msg.get("action", "update")
                for row in msg.get("data") or []:
                    rec = {
                        "type": "books",
                        "action": action,
                        "instId": inst,
                        "ts_ms": int(row.get("ts", 0)),
                        "recv_ns": recv_ns,
                        "seq": int(row.get("seqId", 0)),
                        "prev_seq": int(row.get("prevSeqId", -1)),
                        "bids": [[lv[0], lv[1]] for lv in (row.get("bids") or [])],
                        "asks": [[lv[0], lv[1]] for lv in (row.get("asks") or [])],
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    counts[inst]["books"] += 1
            elif ch == "trades":
                for row in msg.get("data") or []:
                    rec = {
                        "type": "trade",
                        "instId": inst,
                        "ts_ms": int(row.get("ts", 0)),
                        "recv_ns": recv_ns,
                        "px": row.get("px", "0"),
                        "sz": row.get("sz", "0"),
                        "side": row.get("side", "buy"),
                    }
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    counts[inst]["trades"] += 1

        ws.close()
    finally:
        for inst, (path, fh) in files.items():
            fh.flush()
            fh.close()
            c = counts[inst]
            print(
                f"[okx-recorder] Saved {path}: {c['books']} book updates, {c['trades']} trade prints"
            )


def main():
    p = argparse.ArgumentParser(description="Record live OKX v5 L2 order books & trades to JSONL.")
    p.add_argument(
        "--instruments",
        default="BTC-USDT,DOGE-USDT,DOGS-USDT",
        help="Comma-separated OKX spot instIds (e.g. BTC-USDT,DOGE-USDT,DOGS-USDT)",
    )
    p.add_argument("--duration", type=float, default=35.0, help="Recording duration in seconds")
    p.add_argument("--out-dir", default="recordings", help="Output directory for .jsonl recordings")
    p.add_argument(
        "--ws-url",
        default="wss://ws.okx.com:8443/ws/v5/public",
        help="OKX public WS URL (use wss://wsus.okx.com:8443/ws/v5/public for OKX US)",
    )
    p.add_argument(
        "--rest-base",
        default="https://www.okx.com",
        help="OKX REST base URL",
    )
    args = p.parse_args()
    insts = [s.strip() for s in args.instruments.split(",") if s.strip()]
    record_okx(insts, args.duration, args.out_dir, args.ws_url, args.rest_base)


if __name__ == "__main__":
    main()
