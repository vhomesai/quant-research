#!/usr/bin/env python3
"""
STR-001 Live OKX Adaptive Trend-Quality Rotation Scanner & Paper Portfolio Tracker.

Zero external dependencies (Python 3 stdlib only). Connects to OKX public v5 REST API,
scores the top liquid OKX spot USDT universe using STR-001 Trend Quality:
    QualityScore = (Return_LB * KaufmanEfficiency_LB) / RealizedVol_LB
    Filter: Price > SMA(LB) and QualityScore > 0
Allocates inverse-volatility weights to the Top-K leaders (default K=4, LB=30d) and holds
USDT cash for any unfilled slot. Persists paper-trading positions, computes mark-to-market
P&L, and prints actionable drift-rebalance alerts & OKX minSz checks.

Usage:
    python3 scripts/str001_okx_scanner.py --capital 1000 --top-k 4 --lookback 30
    python3 scripts/str001_okx_scanner.py --capital 1000 --rebalance
"""

import argparse
import datetime
import json
import math
import os
import time
import urllib.request

STABLE_ONLY = {
    "USDC", "USDG", "USDE", "DAI", "FDUSD", "TUSD", "PYUSD", "USDP",
    "EURT", "USDT", "EUR", "USD1", "RLUSD", "AEUR",
}
HEADERS = {"User-Agent": "str001-okx-scanner/0.1"}


def http_get_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.3 * (attempt + 1))
    return {}


def fetch_liquid_universe(universe_size: int = 35):
    tickers = http_get_json("https://www.okx.com/api/v5/market/tickers?instType=SPOT").get("data", [])
    insts_raw = http_get_json("https://www.okx.com/api/v5/public/instruments?instType=SPOT").get("data", [])
    meta_map = {
        x["instId"]: {
            "tickSz": float(x.get("tickSz") or 0),
            "lotSz": float(x.get("lotSz") or 0),
            "minSz": float(x.get("minSz") or 0),
        }
        for x in insts_raw
        if x.get("state") == "live"
    }

    rows = []
    for x in tickers:
        inst = x.get("instId", "")
        if not inst.endswith("-USDT") or inst not in meta_map:
            continue
        base = inst.split("-")[0]
        if base in STABLE_ONLY:
            continue
        bid = float(x.get("bidPx") or 0)
        ask = float(x.get("askPx") or 0)
        vol = float(x.get("volCcy24h") or 0)
        if bid <= 0 or ask <= 0:
            continue
        mid = 0.5 * (bid + ask)
        rows.append({
            "instId": inst,
            "base": base,
            "mid": mid,
            "spread_bp": (ask - bid) / mid * 1e4,
            "vol24h_usd": vol,
            "minSz": meta_map[inst]["minSz"],
            "min_notional_usd": meta_map[inst]["minSz"] * mid,
        })

    rows.sort(key=lambda r: r["vol24h_usd"], reverse=True)
    selected = rows[:universe_size]
    # Also ensure major anchors are checked
    seen = {r["instId"] for r in selected}
    for extra in ["BTC-USDT", "ETH-USDT", "SOL-USDT", "TRX-USDT", "OKB-USDT", "DOGE-USDT", "DOGS-USDT"]:
        if extra not in seen:
            for r in rows:
                if r["instId"] == extra:
                    selected.append(r)
                    seen.add(extra)
                    break
    return selected


def fetch_recent_daily_closes(inst_id: str, bars: int = 45) -> list:
    url = f"https://www.okx.com/api/v5/market/candles?instId={inst_id}&bar=1Dutc&limit={bars}"
    data = http_get_json(url).get("data") or []
    # OKX returns newest first; reverse to chronological order
    pts = [(int(row[0]), float(row[4])) for row in data if float(row[4]) > 0]
    pts.sort(key=lambda t: t[0])
    return pts


def score_universe(universe: list, lookback: int = 30) -> list:
    scored = []
    for item in universe:
        inst = item["instId"]
        try:
            pts = fetch_recent_daily_closes(inst, bars=lookback + 10)
            time.sleep(0.05)
        except Exception:
            continue
        if len(pts) < lookback + 1:
            continue

        closes = [p[1] for p in pts]
        p_now = closes[-1]
        p_prev = closes[-(lookback + 1)]
        window = closes[-lookback:]
        sma = sum(window) / lookback

        net_ret = (p_now / p_prev) - 1.0
        path_len = sum(abs(closes[i] - closes[i - 1]) for i in range(len(closes) - lookback, len(closes)))
        efficiency = abs(p_now - p_prev) / path_len if path_len > 1e-12 else 0.0

        daily_rets = [(closes[i] / closes[i - 1]) - 1.0 for i in range(len(closes) - lookback, len(closes))]
        mean_r = sum(daily_rets) / len(daily_rets)
        vol = math.sqrt(sum((r - mean_r) ** 2 for r in daily_rets) / max(1, len(daily_rets) - 1))
        if vol < 1e-6:
            continue

        # Short 7d momentum for context
        ret_7d = ((p_now / closes[-8]) - 1.0) if len(closes) >= 8 else 0.0
        quality_score = (net_ret * efficiency) / vol
        above_sma = p_now > sma
        qualified = above_sma and quality_score > 0.0

        scored.append({
            "instId": inst,
            "base": item["base"],
            "price": p_now,
            "vol24h_usd": item["vol24h_usd"],
            "spread_bp": item["spread_bp"],
            "min_notional_usd": item["min_notional_usd"],
            "ret_lb_pct": net_ret * 100.0,
            "ret_7d_pct": ret_7d * 100.0,
            "sma_dist_pct": ((p_now / sma) - 1.0) * 100.0,
            "efficiency": efficiency,
            "ann_vol_pct": vol * math.sqrt(365.0) * 100.0,
            "daily_vol": vol,
            "quality_score": quality_score,
            "above_sma": above_sma,
            "qualified": qualified,
        })

    scored.sort(key=lambda r: r["quality_score"], reverse=True)
    return scored


def compute_target_weights(scored: list, top_k: int = 4) -> dict:
    qualified = [r for r in scored if r["qualified"]][:top_k]
    if not qualified:
        return {"USDT": 1.0}

    inv_vols = [1.0 / r["daily_vol"] for r in qualified]
    s_iv = sum(inv_vols)
    invested_cap = min(1.0, len(qualified) / float(top_k))

    weights = {}
    for r, iv in zip(qualified, inv_vols):
        weights[r["instId"]] = round(invested_cap * (iv / s_iv), 6)
    cash = max(0.0, 1.0 - sum(weights.values()))
    if cash > 1e-4:
        weights["USDT"] = round(cash, 6)
    return weights


def update_paper_portfolio(
    state_path: str,
    target_weights: dict,
    price_map: dict,
    initial_capital: float,
    rebalance: bool,
    drift_threshold: float,
    fee_bps: float = 12.0,
):
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fee_rate = fee_bps * 1e-4

    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
    else:
        state = {
            "created_at": now_iso,
            "initial_capital_usd": initial_capital,
            "holdings": {"USDT": initial_capital},
            "total_fees_usd": 0.0,
            "history": [],
        }
        rebalance = True  # Initialize positions on first run

    # Mark-to-market current holdings
    cur_vals = {}
    total_equity = 0.0
    for asset, qty in state["holdings"].items():
        px = 1.0 if asset == "USDT" else price_map.get(asset, 0.0)
        v = qty * px
        cur_vals[asset] = v
        total_equity += v

    cur_weights = {a: (v / total_equity if total_equity > 0 else 0.0) for a, v in cur_vals.items()}
    all_keys = sorted(set(cur_weights.keys()) | set(target_weights.keys()))

    diffs = []
    max_drift = 0.0
    for k in all_keys:
        cw = cur_weights.get(k, 0.0)
        tw = target_weights.get(k, 0.0)
        d = tw - cw
        max_drift = max(max_drift, abs(d))
        diffs.append((k, cw, tw, d, d * total_equity))

    needs_rebal = rebalance or (max_drift >= drift_threshold)
    traded_usd = 0.0
    fee_paid = 0.0

    if needs_rebal and total_equity > 0:
        for k, _, _, _, delta_usd in diffs:
            if k != "USDT":
                traded_usd += abs(delta_usd)
        fee_paid = traded_usd * fee_rate
        total_equity = max(0.0, total_equity - fee_paid)
        state["total_fees_usd"] = state.get("total_fees_usd", 0.0) + fee_paid

        new_holdings = {}
        for k, tw in target_weights.items():
            px = 1.0 if k == "USDT" else price_map[k]
            new_holdings[k] = (total_equity * tw) / px
        state["holdings"] = new_holdings
        state["last_rebalanced_at"] = now_iso

    state["last_checked_at"] = now_iso
    state["current_equity_usd"] = total_equity
    state["pnl_usd"] = total_equity - state["initial_capital_usd"]
    state["pnl_pct"] = (state["pnl_usd"] / state["initial_capital_usd"] * 100.0) if state["initial_capital_usd"] > 0 else 0.0
    state["history"].append({
        "ts": now_iso,
        "equity_usd": round(total_equity, 4),
        "rebalanced": needs_rebal,
        "traded_usd": round(traded_usd, 4),
        "fee_usd": round(fee_paid, 4),
        "target_weights": target_weights,
    })

    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)

    return state, diffs, max_drift, needs_rebal, traded_usd, fee_paid


def main():
    p = argparse.ArgumentParser(description="STR-001 Live OKX Trend-Quality Scanner & Paper Trader")
    p.add_argument("--universe", type=int, default=35, help="Number of top liquid OKX pairs to scan")
    p.add_argument("--lookback", type=int, default=30, help="Trend quality lookback in days (default: 30)")
    p.add_argument("--top-k", type=int, default=4, help="Max concurrent leader slots (default: 4)")
    p.add_argument("--capital", type=float, default=1000.0, help="Paper portfolio starting capital in USD")
    p.add_argument("--drift", type=float, default=0.05, help="Drift rebalance alert threshold (default: 0.05 = 5%)")
    p.add_argument("--rebalance", action="store_true", help="Force paper portfolio rebalance to current targets")
    p.add_argument("--paper-state", default="results/str001_paper_portfolio.json", help="Path to persistent paper portfolio JSON")
    p.add_argument("--out-json", default="results/str001_live_signals.json", help="Path to export live signals JSON")
    args = p.parse_args()

    print("================================================================================")
    print(f"  STR-001 Live OKX Trend-Quality Scanner (Top-{args.top_k}, {args.lookback}d Lookback)")
    print("================================================================================")

    universe = fetch_liquid_universe(args.universe)
    print(f"[1] Scanning {len(universe)} live liquid OKX USDT spot pairs...")
    scored = score_universe(universe, lookback=args.lookback)
    price_map = {r["instId"]: r["price"] for r in scored}
    meta_map = {r["instId"]: r for r in scored}

    target_weights = compute_target_weights(scored, top_k=args.top_k)
    qualified_cnt = sum(1 for r in scored if r["qualified"])

    print(f"[2] Live Trend-Quality Leaderboard ({qualified_cnt}/{len(scored)} coins pass Price > SMA{args.lookback} & Score > 0):")
    print(
        f"    {'Rank':<4} {'Pair':<12} | {'Price':>11} | {'30d Ret':>8} | {'7d Ret':>8} | "
        f"{'vsSMA':>7} | {'Eff':>5} | {'AnnVol':>6} | {'Score':>7} | {'Status':<8}"
    )
    print("    " + "-" * 100)
    for idx, r in enumerate(scored[:14], 1):
        status = "TARGET" if r["instId"] in target_weights else ("PASS" if r["qualified"] else "CASH/OUT")
        px_str = f"${r['price']:.5f}" if r["price"] < 1.0 else f"${r['price']:,.2f}"
        print(
            f"    #{idx:<3} {r['instId']:<12} | {px_str:>11} | {r['ret_lb_pct']:>+7.1f}% | "
            f"{r['ret_7d_pct']:>+7.1f}% | {r['sma_dist_pct']:>+6.1f}% | {r['efficiency']:>5.2f} | "
            f"{r['ann_vol_pct']:>5.0f}% | {r['quality_score']:>+7.2f} | {status:<8}"
        )

    # Also show BTC, ETH, DOGE, DOGS explicitly if outside Top 14
    top14 = {r["instId"] for r in scored[:14]}
    extras = [r for r in scored if r["instId"] in ("BTC-USDT", "ETH-USDT", "DOGE-USDT", "DOGS-USDT") and r["instId"] not in top14]
    if extras:
        print("    --- Reference Pairs ---")
        for r in extras:
            px_str = f"${r['price']:.6f}" if r["price"] < 0.01 else (f"${r['price']:.5f}" if r["price"] < 1.0 else f"${r['price']:,.2f}")
            print(
                f"    REF  {r['instId']:<12} | {px_str:>11} | {r['ret_lb_pct']:>+7.1f}% | "
                f"{r['ret_7d_pct']:>+7.1f}% | {r['sma_dist_pct']:>+6.1f}% | {r['efficiency']:>5.2f} | "
                f"{r['ann_vol_pct']:>5.0f}% | {r['quality_score']:>+7.2f} | {'CASH/OUT':<8}"
            )

    print(f"\n[3] Current STR-001 Target Allocation (Inverse-Volatility Weighted, Capital=${args.capital:,.2f}):")
    for asset, w in sorted(target_weights.items(), key=lambda kv: kv[1], reverse=True):
        usd = w * args.capital
        if asset == "USDT":
            print(f"    {asset:<12} : {w*100:5.1f}%  (${usd:>8.2f})  [Cash Defense Buffer]")
        else:
            m = meta_map[asset]
            qty = usd / m["price"]
            ok_min = "OK" if usd >= m["min_notional_usd"] else f"BELOW minSz (${m['min_notional_usd']:.2f})"
            print(
                f"    {asset:<12} : {w*100:5.1f}%  (${usd:>8.2f} ≈ {qty:.4f} {m['base']})  "
                f"Score={m['quality_score']:+.2f} | OKX minSz: {ok_min}"
            )

    state, diffs, max_drift, did_rebal, traded_usd, fee_paid = update_paper_portfolio(
        args.paper_state,
        target_weights,
        price_map,
        args.capital,
        args.rebalance,
        args.drift,
    )

    print(
        f"\n[4] Paper Portfolio Status ({args.paper_state}):\n"
        f"    Equity: ${state['current_equity_usd']:,.2f} | PnL: {state['pnl_usd']:+.2f} ({state['pnl_pct']:+.2f}%) | "
        f"Max Drift: {max_drift*100:.1f}% | Rebalanced: {did_rebal} (Traded: ${traded_usd:,.2f}, VIP0 Fee: ${fee_paid:.2f})"
    )

    export = {
        "generated_at": state["last_checked_at"],
        "params": {"lookback_days": args.lookback, "top_k": args.top_k, "universe_scanned": len(scored)},
        "qualified_count": qualified_cnt,
        "target_weights": target_weights,
        "leaderboard": scored,
        "paper_portfolio": state,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(export, fh, indent=2)
    print(f"[5] Exported live signal snapshot to {args.out_json}")


if __name__ == "__main__":
    main()
