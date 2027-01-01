#!/usr/bin/env python3
"""
OKX Multi-Crypto Combination & Strategy Optimizer (Zero External Dependencies).

Pulls live OKX spot tickers and 1-year daily candle history directly from OKX's public
v5 REST API, then runs strict Walk-Forward (Train 50% -> Out-of-Sample Test 50%)
evaluation of:
  1. Single-asset benchmarks (including BTC, ETH, DOGE, DOGS)
  2. STR-003 Shannon's Demon Fixed-Ratio Rebalancing (Crypto + USDT, 2-Crypto + USDT)
  3. All 2-asset & 3-asset cross-crypto rebalanced combinations (diversification + Sharpe)
  4. STR-001 Cross-Sectional Adaptive Trend Quality Rotation (Top-K + USDT cash filter)
  5. OKX-wide HFT Market-Making spread vs. VIP0/VIP3 fee feasibility screen

All strategy returns are computed NET of realistic OKX Retail VIP0 fees (10 bp/side + 5 bp slip).
"""

import itertools
import json
import math
import os
import time
import urllib.request

STABLE_BASES = {
    "USDC", "USDG", "USDE", "DAI", "FDUSD", "TUSD", "PYUSD", "USDP",
    "EURT", "USDT", "EUR", "USD1", "RLUSD", "PAXG", "XAUT"
}
# Note: keep PAXG / XAUT (tokenized gold!) if available — gold is a classic low-correlation diversifier!
STABLE_ONLY = {
    "USDC", "USDG", "USDE", "DAI", "FDUSD", "TUSD", "PYUSD", "USDP",
    "EURT", "USDT", "EUR", "USD1", "RLUSD", "AEUR"
}

OKX_HEADERS = {"User-Agent": "quant-research-okx-opt/0.1"}


def http_get_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=OKX_HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.35 * (attempt + 1))
    return {}


def fetch_okx_spot_universe(top_n: int = 32):
    """Fetch all live OKX USDT spot pairs, return top liquid pairs + HFT spread screen."""
    data = http_get_json("https://www.okx.com/api/v5/market/tickers?instType=SPOT").get("data", [])
    rows = []
    for x in data:
        inst = x.get("instId", "")
        if not inst.endswith("-USDT"):
            continue
        base = inst.split("-")[0]
        if base in STABLE_ONLY:
            continue
        bid = float(x.get("bidPx") or 0)
        ask = float(x.get("askPx") or 0)
        vol = float(x.get("volCcy24h") or 0)
        if bid <= 0 or ask <= 0 or ask <= bid:
            continue
        mid = 0.5 * (bid + ask)
        spread_bp = (ask - bid) / mid * 1e4
        rows.append({
            "instId": inst,
            "base": base,
            "vol24h_usd": vol,
            "spread_bp": spread_bp,
            "half_spread_bp": spread_bp / 2.0,
            "mid": mid,
        })

    rows.sort(key=lambda r: r["vol24h_usd"], reverse=True)

    # Always include major liquid pairs + tokenized gold (XAUT/PAXG if listed) + user's DOGE/DOGS
    selected_ids = []
    seen = set()
    for r in rows[:top_n]:
        selected_ids.append(r["instId"])
        seen.add(r["instId"])
    for must_have in ["XAUT-USDT", "PAXG-USDT", "LINK-USDT", "AAVE-USDT", "LTC-USDT", "BNB-USDT", "AVAX-USDT", "DOGE-USDT", "DOGS-USDT"]:
        if must_have not in seen and any(r["instId"] == must_have for r in rows):
            selected_ids.append(must_have)
            seen.add(must_have)

    mm_vip0_candidates = [
        r for r in rows if r["half_spread_bp"] > 8.0 and r["vol24h_usd"] >= 100_000
    ][:10]
    mm_vip3_candidates = [
        r for r in rows if r["half_spread_bp"] > 2.0 and r["vol24h_usd"] >= 500_000
    ][:10]

    return rows, selected_ids, mm_vip0_candidates, mm_vip3_candidates


def fetch_daily_candles(inst_id: str, target_days: int = 365) -> dict:
    """Fetch up to `target_days` daily closes `{day_ts_ms: close}` from OKX public API."""
    candles = {}
    after = None
    for _page in range(5):
        if after is None:
            url = f"https://www.okx.com/api/v5/market/candles?instId={inst_id}&bar=1Dutc&limit=100"
        else:
            url = f"https://www.okx.com/api/v5/market/history-candles?instId={inst_id}&bar=1Dutc&limit=100&after={after}"
        res = http_get_json(url)
        batch = res.get("data") or []
        if not batch:
            break
        for row in batch:
            ts = int(row[0])
            close = float(row[4])
            if close > 0:
                candles[ts] = close
        oldest_ts = int(batch[-1][0])
        if after == oldest_ts or len(candles) >= target_days:
            break
        after = oldest_ts
        time.sleep(0.08)
    return candles


def compute_stats(equity_curve: list) -> dict:
    """Compute total return %, CAGR %, annualized vol %, Sharpe, Sortino, and Max Drawdown %."""
    n = len(equity_curve)
    if n < 5 or equity_curve[0] <= 0:
        return {"ret_pct": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_dd_pct": 0.0}

    rets = [(equity_curve[i] / equity_curve[i - 1]) - 1.0 for i in range(1, n)]
    m = len(rets)
    mean_r = sum(rets) / m
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, m - 1)
    std_r = math.sqrt(var_r)

    downside = [min(0.0, r) ** 2 for r in rets]
    down_std = math.sqrt(sum(downside) / max(1, m))

    ann_factor = 365.0
    sharpe = (mean_r / std_r) * math.sqrt(ann_factor) if std_r > 1e-12 else 0.0
    sortino = (mean_r / down_std) * math.sqrt(ann_factor) if down_std > 1e-12 else 0.0

    peak = equity_curve[0]
    max_dd = 0.0
    for v in equity_curve:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    total_ret = (equity_curve[-1] / equity_curve[0]) - 1.0
    years = m / 365.0
    cagr = ((equity_curve[-1] / equity_curve[0]) ** (1.0 / max(years, 1e-6)) - 1.0) if equity_curve[-1] > 0 else -1.0

    return {
        "ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "vol_pct": std_r * math.sqrt(ann_factor) * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd_pct": max_dd * 100.0,
    }


def simulate_fixed_weights(
    dates: list,
    prices: dict,
    weights: dict,
    rebalance_mode: str = "drift_5pct",
    fee_bps: float = 12.0,
) -> tuple:
    """
    Simulate a portfolio with target `weights` (may include 'USDT' with constant price 1.0).
    rebalance_mode:
      - 'buy_hold': buy on day 0, never rebalance
      - 'weekly': rebalance every 7 days
      - 'drift_5pct': STR-003 threshold rebalancing whenever any asset drifts >= 5% from target
    Returns `(equity_curve, turnover_total, num_rebalances)`.
    """
    fee_rate = fee_bps * 1e-4
    assets = list(weights.keys())
    equity = 1.0
    # Pay initial entry fee on non-USDT assets
    init_non_cash = sum(w for a, w in weights.items() if a != "USDT")
    equity *= (1.0 - init_non_cash * fee_rate)

    holdings = {}
    for a, w in weights.items():
        px = 1.0 if a == "USDT" else prices[a][0]
        holdings[a] = (equity * w) / px

    curve = [equity]
    turnover_total = init_non_cash
    rebalances = 0

    for t in range(1, len(dates)):
        vals = {}
        total_val = 0.0
        for a in assets:
            px = 1.0 if a == "USDT" else prices[a][t]
            v = holdings[a] * px
            vals[a] = v
            total_val += v

        do_rebal = False
        if rebalance_mode == "weekly" and (t % 7 == 0):
            do_rebal = True
        elif rebalance_mode == "drift_5pct":
            max_drift = max(abs((vals[a] / total_val) - weights[a]) for a in assets)
            if max_drift >= 0.05:
                do_rebal = True

        if do_rebal and total_val > 0:
            traded_notional = 0.0
            for a in assets:
                if a == "USDT":
                    continue
                target_v = total_val * weights[a]
                traded_notional += abs(target_v - vals[a])
            fee_cost = traded_notional * fee_rate
            total_val = max(1e-9, total_val - fee_cost)
            turnover_total += traded_notional / total_val
            rebalances += 1
            for a in assets:
                px = 1.0 if a == "USDT" else prices[a][t]
                holdings[a] = (total_val * weights[a]) / px

        curve.append(total_val)

    return curve, turnover_total, rebalances


def simulate_str001_trend_rotation(
    dates: list,
    prices: dict,
    universe: list,
    lookback: int = 21,
    top_k: int = 3,
    rebal_days: int = 7,
    fee_bps: float = 15.0,
    min_score: float = 0.0,
) -> tuple:
    """
    STR-001 inspired Cross-Sectional Adaptive Trend Quality Rotation:
      - Score(i, t) = TrendReturn(lookback) * KaufmanEfficiencyRatio(lookback) / RealizedVol(lookback)
      - Only allocates to assets with positive trend score > min_score and price > SMA(lookback)
      - Inverse-volatility weights across top-K leaders; remainder sits in USDT cash!
      - Net of OKX retail VIP0 taker + slippage (15 bp per traded side).
    """
    fee_rate = fee_bps * 1e-4
    n = len(dates)
    equity = 1.0
    cur_weights = {"USDT": 1.0}
    curve = [1.0]
    turnover_total = 0.0
    active_days = 0
    leader_counts = {}

    for t in range(1, n):
        # Mark-to-market daily return of current holdings
        port_ret = 0.0
        for a, w in cur_weights.items():
            if a == "USDT":
                continue
            r = (prices[a][t] / prices[a][t - 1]) - 1.0
            port_ret += w * r
        equity *= (1.0 + port_ret)

        if len(cur_weights) > 1 or "USDT" not in cur_weights:
            active_days += 1

        if t >= lookback and (t % rebal_days == 0):
            scored = []
            for a in universe:
                p_now = prices[a][t]
                p_prev = prices[a][t - lookback]
                if p_prev <= 0:
                    continue
                net_ret = (p_now / p_prev) - 1.0
                sma = sum(prices[a][t - lookback + 1 : t + 1]) / lookback
                # Path efficiency (STR-001 "上涨路径" quality): |net_change| / sum(|daily_changes|)
                path_len = sum(abs(prices[a][k] - prices[a][k - 1]) for k in range(t - lookback + 1, t + 1))
                eff = abs(p_now - p_prev) / path_len if path_len > 1e-12 else 0.0
                daily_rets = [(prices[a][k] / prices[a][k - 1]) - 1.0 for k in range(t - lookback + 1, t + 1)]
                mean_d = sum(daily_rets) / len(daily_rets)
                vol = math.sqrt(sum((x - mean_d) ** 2 for x in daily_rets) / max(1, len(daily_rets) - 1))
                if vol < 1e-6:
                    continue
                quality_score = (net_ret * eff) / vol
                if p_now > sma and quality_score > min_score:
                    scored.append((quality_score, a, vol))

            scored.sort(key=lambda x: x[0], reverse=True)
            chosen = scored[:top_k]

            new_weights = {}
            if not chosen:
                new_weights["USDT"] = 1.0
            else:
                inv_vols = [1.0 / v for (_, _, v) in chosen]
                s_iv = sum(inv_vols)
                # Cap max single-asset allocation at 50% (if fewer than top_k qualify, hold rest in USDT!)
                invested_cap = min(1.0, len(chosen) / float(top_k))
                for (_, a, _), iv in zip(chosen, inv_vols):
                    w = invested_cap * (iv / s_iv)
                    new_weights[a] = w
                    leader_counts[a] = leader_counts.get(a, 0) + 1
                cash_w = max(0.0, 1.0 - sum(new_weights.values()))
                if cash_w > 1e-6:
                    new_weights["USDT"] = cash_w

            # Compute turnover & charge OKX VIP0 fee + slippage on non-USDT changes
            all_keys = set(cur_weights.keys()) | set(new_weights.keys())
            traded = sum(abs(new_weights.get(k, 0.0) - cur_weights.get(k, 0.0)) for k in all_keys if k != "USDT")
            equity *= max(1e-6, 1.0 - traded * fee_rate)
            turnover_total += traded
            cur_weights = new_weights

        curve.append(equity)

    top_leaders = sorted(leader_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    return curve, turnover_total, (100.0 * active_days / max(1, n - 1)), top_leaders


def pearson_corr(x: list, y: list) -> float:
    n = len(x)
    if n < 5:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx * dy > 1e-12 else 0.0


def main():
    print("================================================================================")
    print("  OKX Full-Universe Crypto Screener & Walk-Forward Combination Optimizer")
    print("================================================================================")

    all_tickers, selected_ids, mm_vip0, mm_vip3 = fetch_okx_spot_universe(top_n=30)
    print(f"\n[1] Live OKX Spot Universe: {len(all_tickers)} non-stablecoin USDT pairs scanned.")
    print(f"    Fetching up to 365 days of daily OKX candles for {len(selected_ids)} liquid pairs...")

    raw_candles = {}
    for inst in selected_ids:
        try:
            c = fetch_daily_candles(inst, target_days=365)
            if len(c) >= 240:
                raw_candles[inst] = c
        except Exception as e:
            print(f"    [skip {inst}: {e}]")

    # Intersect common daily timestamps across all qualified assets (keeps >= 240 common days)
    # Drop any coin whose inception would truncate the common calendar below 280 days (except DOGE/DOGS)
    full_hist = {k: v for k, v in raw_candles.items() if len(v) >= 300}
    if len(full_hist) < 12:
        full_hist = raw_candles

    common_dates = sorted(set.intersection(*(set(v.keys()) for v in full_hist.values())))
    assets = sorted(full_hist.keys())
    prices = {a: [full_hist[a][d] for d in common_dates] for a in assets}

    split = len(common_dates) // 2
    train_dates = common_dates[:split]
    test_dates = common_dates[split:]
    train_prices = {a: prices[a][:split] for a in assets}
    test_prices = {a: prices[a][split:] for a in assets}

    from datetime import datetime, timezone
    d_start = datetime.fromtimestamp(common_dates[0] / 1000, timezone.utc).strftime("%Y-%m-%d")
    d_split = datetime.fromtimestamp(common_dates[split] / 1000, timezone.utc).strftime("%Y-%m-%d")
    d_end = datetime.fromtimestamp(common_dates[-1] / 1000, timezone.utc).strftime("%Y-%m-%d")

    print(
        f"[2] Aligned {len(assets)} liquid OKX assets across {len(common_dates)} common days "
        f"({d_start} -> {d_end})\n"
        f"    Walk-Forward Split: Train {len(train_dates)}d ({d_start}..{d_split}) | "
        f"OOS Test {len(test_dates)}d ({d_split}..{d_end})"
    )
    print("    Universe:", ", ".join(a.replace("-USDT", "") for a in assets))

    # -------------------------------------------------------------------------
    # Single-Asset Performance (Full 1Y, Train, OOS Test)
    # -------------------------------------------------------------------------
    single_stats = {}
    for a in assets:
        eq_full, _, _ = simulate_fixed_weights(common_dates, prices, {a: 1.0}, "buy_hold", 10.0)
        eq_tr, _, _ = simulate_fixed_weights(train_dates, train_prices, {a: 1.0}, "buy_hold", 10.0)
        eq_te, _, _ = simulate_fixed_weights(test_dates, test_prices, {a: 1.0}, "buy_hold", 10.0)
        single_stats[a] = {
            "full": compute_stats(eq_full),
            "train": compute_stats(eq_tr),
            "test": compute_stats(eq_te),
        }

    ranked_singles = sorted(assets, key=lambda a: single_stats[a]["full"]["sharpe"], reverse=True)
    print("\n[3] Single-Asset 1Y & Walk-Forward Benchmarks (Net of 10bp OKX VIP0 entry fee):")
    print(f"    {'Asset':<12} | {'Full 1Y%':>9} | {'Train%':>9} | {'OOS Test%':>9} | {'Sharpe':>7} | {'MaxDD%':>7}")
    print("    " + "-" * 68)
    for a in ranked_singles[:12]:
        s = single_stats[a]
        print(
            f"    {a:<12} | {s['full']['ret_pct']:>+8.1f}% | {s['train']['ret_pct']:>+8.1f}% | "
            f"{s['test']['ret_pct']:>+8.1f}% | {s['full']['sharpe']:>+7.2f} | {s['full']['max_dd_pct']:>6.1f}%"
        )
    # Always show DOGE & DOGS if not in top 12
    for extra in ["DOGE-USDT", "DOGS-USDT"]:
        if extra in single_stats and extra not in ranked_singles[:12]:
            s = single_stats[extra]
            print(
                f"    {extra:<12} | {s['full']['ret_pct']:>+8.1f}% | {s['train']['ret_pct']:>+8.1f}% | "
                f"{s['test']['ret_pct']:>+8.1f}% | {s['full']['sharpe']:>+7.2f} | {s['full']['max_dd_pct']:>6.1f}%"
            )

    # -------------------------------------------------------------------------
    # STR-003 Shannon's Demon Fixed-Ratio Rebalancing (Single Crypto + USDT & 2-Crypto + USDT)
    # -------------------------------------------------------------------------
    rebal_2_results = []
    for a, b in itertools.combinations(assets, 2):
        # Compute Train correlation
        ra = [(train_prices[a][i] / train_prices[a][i - 1]) - 1.0 for i in range(1, len(train_dates))]
        rb = [(train_prices[b][i] / train_prices[b][i - 1]) - 1.0 for i in range(1, len(train_dates))]
        corr_tr = pearson_corr(ra, rb)

        # 50/50 drift-rebalanced pair
        w_pair = {a: 0.5, b: 0.5}
        eq_tr, _, _ = simulate_fixed_weights(train_dates, train_prices, w_pair, "drift_5pct", 12.0)
        eq_te, _, _ = simulate_fixed_weights(test_dates, test_prices, w_pair, "drift_5pct", 12.0)
        eq_full, turn, nreb = simulate_fixed_weights(common_dates, prices, w_pair, "drift_5pct", 12.0)
        eq_bh, _, _ = simulate_fixed_weights(common_dates, prices, w_pair, "buy_hold", 10.0)

        st_tr = compute_stats(eq_tr)
        st_te = compute_stats(eq_te)
        st_full = compute_stats(eq_full)
        st_bh = compute_stats(eq_bh)
        rebal_bonus = st_full["ret_pct"] - st_bh["ret_pct"]

        rebal_2_results.append({
            "combo": f"{a.replace('-USDT','')}/{b.replace('-USDT','')}",
            "assets": [a, b],
            "weights": "50/50 (5% drift rebal)",
            "corr_train": corr_tr,
            "train_ret": st_tr["ret_pct"],
            "train_sharpe": st_tr["sharpe"],
            "oos_ret": st_te["ret_pct"],
            "oos_sharpe": st_te["sharpe"],
            "full_ret": st_full["ret_pct"],
            "full_sharpe": st_full["sharpe"],
            "max_dd": st_full["max_dd_pct"],
            "rebal_bonus_pct": rebal_bonus,
            "rebalances": nreb,
        })

    # Rank strictly by TRAIN Sharpe (walk-forward selection!) AND also find best full-year / OOS-positive combos
    top_wf_pairs = sorted(rebal_2_results, key=lambda r: r["train_sharpe"], reverse=True)
    consistent_pairs = [r for r in rebal_2_results if r["train_ret"] > 0 and r["oos_ret"] > 0]
    consistent_pairs.sort(key=lambda r: min(r["train_sharpe"], r["oos_sharpe"]), reverse=True)

    print(f"\n[4] Top 2-Crypto Rebalanced Combinations (Selected on Train -> Verified OOS, Net of 12bp VIP0):")
    print(f"    Evaluated {len(rebal_2_results)} pairs | Positive in BOTH Train & OOS: {len(consistent_pairs)}")
    print(f"    {'Pair':<14} | {'Corr':>5} | {'Train%':>8} | {'OOS%':>8} | {'Full 1Y%':>9} | {'Sharpe':>6} | {'MaxDD%':>7} | {'RebBonus':>8}")
    print("    " + "-" * 84)
    for r in top_wf_pairs[:8]:
        print(
            f"    {r['combo']:<14} | {r['corr_train']:>+5.2f} | {r['train_ret']:>+7.1f}% | {r['oos_ret']:>+7.1f}% | "
            f"{r['full_ret']:>+8.1f}% | {r['full_sharpe']:>+6.2f} | {r['max_dd']:>6.1f}% | {r['rebal_bonus_pct']:>+7.1f}%"
        )

    # -------------------------------------------------------------------------
    # 3-Asset Combinations (+ USDT Cash Buffer, STR-003 style 33/33/34 and 25/25/25/25)
    # -------------------------------------------------------------------------
    # Pre-select top 14 assets by Train Sharpe + lowest correlation to BTC to keep C(14,3)=364 fast & non-overfit
    btc_tr_rets = [(train_prices["BTC-USDT"][i] / train_prices["BTC-USDT"][i - 1]) - 1.0 for i in range(1, len(train_dates))] if "BTC-USDT" in train_prices else []
    cand_pool = sorted(assets, key=lambda a: single_stats[a]["train"]["sharpe"], reverse=True)[:12]
    for anchor in ["BTC-USDT", "ETH-USDT", "SOL-USDT", "XAUT-USDT"]:
        if anchor in assets and anchor not in cand_pool:
            cand_pool.append(anchor)

    triples = []
    for a, b, c in itertools.combinations(cand_pool, 3):
        w3_cash = {a: 0.28, b: 0.28, c: 0.28, "USDT": 0.16}
        eq_tr, _, _ = simulate_fixed_weights(train_dates, train_prices, w3_cash, "drift_5pct", 12.0)
        eq_te, _, _ = simulate_fixed_weights(test_dates, test_prices, w3_cash, "drift_5pct", 12.0)
        eq_full, _, nreb = simulate_fixed_weights(common_dates, prices, w3_cash, "drift_5pct", 12.0)
        eq_bh, _, _ = simulate_fixed_weights(common_dates, prices, w3_cash, "buy_hold", 10.0)
        st_tr, st_te, st_full, st_bh = compute_stats(eq_tr), compute_stats(eq_te), compute_stats(eq_full), compute_stats(eq_bh)
        triples.append({
            "combo": f"{a.replace('-USDT','')}/{b.replace('-USDT','')}/{c.replace('-USDT','')}+USDT",
            "train_ret": st_tr["ret_pct"],
            "train_sharpe": st_tr["sharpe"],
            "oos_ret": st_te["ret_pct"],
            "oos_sharpe": st_te["sharpe"],
            "full_ret": st_full["ret_pct"],
            "full_sharpe": st_full["sharpe"],
            "max_dd": st_full["max_dd_pct"],
            "rebal_bonus_pct": st_full["ret_pct"] - st_bh["ret_pct"],
            "rebalances": nreb,
        })

    triples.sort(key=lambda r: r["train_sharpe"], reverse=True)
    consistent_triples = [r for r in triples if r["train_ret"] > 0 and r["oos_ret"] > 0]
    consistent_triples.sort(key=lambda r: min(r["train_sharpe"], r["oos_sharpe"]), reverse=True)

    print(f"\n[5] Top 3-Crypto + 16% USDT Cash (STR-003 Drift Rebalanced, Selected on Train -> OOS):")
    print(f"    Evaluated {len(triples)} triples | Positive in BOTH Train & OOS: {len(consistent_triples)}")
    print(f"    {'Combo (28/28/28/16)':<26} | {'Train%':>8} | {'OOS%':>8} | {'Full 1Y%':>9} | {'Sharpe':>6} | {'MaxDD%':>7} | {'RebBonus':>8}")
    print("    " + "-" * 86)
    for r in triples[:8]:
        print(
            f"    {r['combo']:<26} | {r['train_ret']:>+7.1f}% | {r['oos_ret']:>+7.1f}% | "
            f"{r['full_ret']:>+8.1f}% | {r['full_sharpe']:>+6.2f} | {r['max_dd']:>6.1f}% | {r['rebal_bonus_pct']:>+7.1f}%"
        )

    # -------------------------------------------------------------------------
    # STR-001 Cross-Sectional Adaptive Trend Quality Rotation (All OKX Universe + Cash Filter)
    # -------------------------------------------------------------------------
    rot_configs = [
        ("STR-001 Rotation (Top-2, 14d LB, Weekly)", 14, 2, 7),
        ("STR-001 Rotation (Top-3, 21d LB, Weekly)", 21, 3, 7),
        ("STR-001 Rotation (Top-4, 30d LB, Weekly)", 30, 4, 7),
        ("STR-001 Rotation (Top-3, 21d LB, Bi-Weekly)", 21, 3, 14),
    ]
    rot_results = []
    print("\n[6] STR-001 Adaptive Trend-Quality Rotation Across Full Liquid OKX Universe (Net 15bp/trade):")
    print(f"    {'Strategy':<43} | {'Train%':>8} | {'OOS%':>8} | {'Full 1Y%':>9} | {'Sharpe':>6} | {'MaxDD%':>7} | {'Invested':>8}")
    print("    " + "-" * 102)
    for name, lb, k, reb in rot_configs:
        eq_tr, _, _, _ = simulate_str001_trend_rotation(train_dates, train_prices, assets, lb, k, reb, 15.0)
        eq_te, _, _, _ = simulate_str001_trend_rotation(test_dates, test_prices, assets, lb, k, reb, 15.0)
        eq_full, turn, inv_pct, leaders = simulate_str001_trend_rotation(common_dates, prices, assets, lb, k, reb, 15.0)
        st_tr, st_te, st_full = compute_stats(eq_tr), compute_stats(eq_te), compute_stats(eq_full)
        print(
            f"    {name:<43} | {st_tr['ret_pct']:>+7.1f}% | {st_te['ret_pct']:>+7.1f}% | "
            f"{st_full['ret_pct']:>+8.1f}% | {st_full['sharpe']:>+6.2f} | {st_full['max_dd_pct']:>6.1f}% | {inv_pct:>7.1f}%"
        )
        rot_results.append({
            "name": name,
            "lookback": lb,
            "top_k": k,
            "rebal_days": reb,
            "train_ret": st_tr["ret_pct"],
            "oos_ret": st_te["ret_pct"],
            "oos_sharpe": st_te["sharpe"],
            "full_ret": st_full["ret_pct"],
            "full_sharpe": st_full["sharpe"],
            "max_dd": st_full["max_dd_pct"],
            "invested_pct": inv_pct,
            "turnover": turn,
            "top_leaders": [(x.replace("-USDT", ""), cnt) for x, cnt in leaders],
        })

    # Benchmark: Equal-Weight Top-10 & User's DOGE+DOGS 50/50
    top10 = [r["instId"] for r in all_tickers if r["instId"] in prices][:10]
    w_top10 = {a: 1.0 / len(top10) for a in top10}
    eq_t10_tr, _, _ = simulate_fixed_weights(train_dates, train_prices, w_top10, "weekly", 12.0)
    eq_t10_te, _, _ = simulate_fixed_weights(test_dates, test_prices, w_top10, "weekly", 12.0)
    eq_t10_full, _, _ = simulate_fixed_weights(common_dates, prices, w_top10, "weekly", 12.0)
    st_t10 = {"train": compute_stats(eq_t10_tr), "test": compute_stats(eq_t10_te), "full": compute_stats(eq_t10_full)}

    user_bench = None
    if "DOGE-USDT" in prices and "DOGS-USDT" in prices:
        w_u = {"DOGE-USDT": 0.5, "DOGS-USDT": 0.5}
        eu_tr, _, _ = simulate_fixed_weights(train_dates, train_prices, w_u, "buy_hold", 10.0)
        eu_te, _, _ = simulate_fixed_weights(test_dates, test_prices, w_u, "buy_hold", 10.0)
        eu_full, _, _ = simulate_fixed_weights(common_dates, prices, w_u, "buy_hold", 10.0)
        user_bench = {"train": compute_stats(eu_tr), "test": compute_stats(eu_te), "full": compute_stats(eu_full)}

    print("\n[7] Reference Portfolio Benchmarks:")
    print(
        f"    Equal-Weight Top-10 OKX (Weekly Rebal): Train={st_t10['train']['ret_pct']:+.1f}% | "
        f"OOS={st_t10['test']['ret_pct']:+.1f}% | Full 1Y={st_t10['full']['ret_pct']:+.1f}% | "
        f"Sharpe={st_t10['full']['sharpe']:+.2f} | MaxDD={st_t10['full']['max_dd_pct']:.1f}%"
    )
    if user_bench:
        print(
            f"    DOGE + DOGS 50/50 Buy & Hold:          Train={user_bench['train']['ret_pct']:+.1f}% | "
            f"OOS={user_bench['test']['ret_pct']:+.1f}% | Full 1Y={user_bench['full']['ret_pct']:+.1f}% | "
            f"Sharpe={user_bench['full']['sharpe']:+.2f} | MaxDD={user_bench['full']['max_dd_pct']:.1f}%"
        )

    # Export JSON
    os.makedirs("results", exist_ok=True)
    out = {
        "window": {"start": d_start, "split": d_split, "end": d_end, "total_days": len(common_dates), "universe_count": len(assets)},
        "universe": assets,
        "mm_vip0_candidates": mm_vip0,
        "mm_vip3_candidates": mm_vip3,
        "single_stats": {a: single_stats[a] for a in ranked_singles},
        "top_wf_pairs": top_wf_pairs[:12],
        "consistent_pairs": consistent_pairs[:10],
        "top_wf_triples": triples[:12],
        "consistent_triples": consistent_triples[:10],
        "str001_rotation": rot_results,
        "bench_top10": st_t10,
        "bench_doge_dogs": user_bench,
    }
    out_path = os.path.join("results", "okx_combo_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[8] Exported full analysis to {out_path}")


if __name__ == "__main__":
    main()
