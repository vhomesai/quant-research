#!/usr/bin/env python3
"""
Zero-dependency Cross-Exchange Lead-Lag Recorder (Binance Vision -> OKX v5).

Simultaneously connects to:
  - Leading Venue: Binance Vision (`wss://data-stream.binance.vision/stream?...`) `@bookTicker`
  - Target Venue:  OKX Public WS v5 (`wss://ws.okx.com:8443/ws/v5/public`) `books` + `trades`

Multiplexes both TLS WebSockets with `select.select` and writes unified JSONL files
(`recordings/leadlag_<INST>.jsonl`) containing `instrument`, `lead`, `books`, and `trade`
records directly consumable by `str006-hft-engine --okx-jsonl ...` to measure real
cross-venue Lead-Lag IC and empirical Alpha Decay curves (STR-006 Ch. 3 & §5.5).

Usage:
    python3 scripts/cross_venue_recorder.py --instruments BTC-USDT,SOL-USDT,DOGE-USDT --duration 35
"""

import argparse
import json
import os
import select
import sys
import time

# Reuse MinimalTlsWebSocket and OKX REST fetcher from okx_recorder.py in the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from okx_recorder import MinimalTlsWebSocket, fetch_instrument_spec


def okx_to_binance_symbol(inst_id: str) -> str:
    return inst_id.replace("-", "").lower()


def record_cross_venue(instruments: list, duration_sec: float, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    counts = {inst: {"lead": 0, "books": 0, "trades": 0} for inst in instruments}
    bin_to_okx = {okx_to_binance_symbol(inst).upper(): inst for inst in instruments}

    try:
        for inst in instruments:
            meta = fetch_instrument_spec("https://www.okx.com", inst)
            path = os.path.join(out_dir, f"leadlag_{inst}.jsonl")
            fh = open(path, "w", encoding="utf-8")
            fh.write(json.dumps(meta, separators=(",", ":")) + "\n")
            fh.flush()
            files[inst] = (path, fh)
            print(f"[cross-venue] {inst} -> {path}")

        streams = "/".join(f"{okx_to_binance_symbol(i)}@bookTicker" for i in instruments)
        binance_url = f"wss://data-stream.binance.vision/stream?streams={streams}"
        okx_url = "wss://ws.okx.com:8443/ws/v5/public"

        print(f"[cross-venue] Connecting Binance Vision + OKX WS for {duration_sec:.0f}s ...")
        ws_bin = MinimalTlsWebSocket(binance_url, timeout=10.0)
        ws_okx = MinimalTlsWebSocket(okx_url, timeout=10.0)

        okx_args = []
        for inst in instruments:
            okx_args.append({"channel": "books", "instId": inst})
            okx_args.append({"channel": "trades", "instId": inst})
        ws_okx.send_text(json.dumps({"op": "subscribe", "args": okx_args}))

        start = time.monotonic()
        end = start + duration_sec
        last_ping = start

        while time.monotonic() < end:
            now = time.monotonic()
            if now - last_ping >= 15.0:
                ws_okx.send_text("ping")
                last_ping = now

            # Check buffered sockets first, otherwise select on both TLS sockets
            ready_bin = bool(ws_bin._buf)
            ready_okx = bool(ws_okx._buf)
            if not ready_bin and not ready_okx:
                rlist, _, _ = select.select([ws_bin.sock, ws_okx.sock], [], [], 0.25)
                ready_bin = ws_bin.sock in rlist
                ready_okx = ws_okx.sock in rlist

            if ready_bin:
                raw = ws_bin.recv_text(timeout=0.05)
                if raw:
                    recv_ns = time.time_ns()
                    try:
                        wrapper = json.loads(raw)
                        d = wrapper.get("data") or wrapper
                        sym = str(d.get("s", "")).upper()
                        inst = bin_to_okx.get(sym)
                        if inst in files:
                            bid = float(d.get("b", 0))
                            ask = float(d.get("a", 0))
                            if bid > 0 and ask > 0:
                                rec = {
                                    "type": "lead",
                                    "venue": "binance",
                                    "instId": inst,
                                    "ts_ms": recv_ns // 1_000_000,
                                    "recv_ns": recv_ns,
                                    "bid": d.get("b"),
                                    "ask": d.get("a"),
                                    "mid": f"{0.5 * (bid + ask):.8f}",
                                }
                                files[inst][1].write(json.dumps(rec, separators=(",", ":")) + "\n")
                                counts[inst]["lead"] += 1
                    except Exception:
                        pass

            if ready_okx:
                raw = ws_okx.recv_text(timeout=0.05)
                if raw and raw != "pong":
                    recv_ns = time.time_ns()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if "event" in msg:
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

        ws_bin.close()
        ws_okx.close()
    finally:
        for inst, (path, fh) in files.items():
            fh.flush()
            fh.close()
            c = counts[inst]
            print(
                f"[cross-venue] Saved {path}: {c['lead']} Binance lead ticks, "
                f"{c['books']} OKX book updates, {c['trades']} OKX trades"
            )


def main():
    p = argparse.ArgumentParser(description="Record synchronized Binance -> OKX Lead-Lag streams.")
    p.add_argument("--instruments", default="BTC-USDT,SOL-USDT,DOGE-USDT")
    p.add_argument("--duration", type=float, default=35.0)
    p.add_argument("--out-dir", default="recordings")
    args = p.parse_args()
    insts = [s.strip() for s in args.instruments.split(",") if s.strip()]
    record_cross_venue(insts, args.duration, args.out_dir)


if __name__ == "__main__":
    main()
