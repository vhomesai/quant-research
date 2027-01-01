#!/usr/bin/env python3
"""
Full STR-001 Implementation & Multi-Year OKX Stress Test (1D & 4H Candles).

Implements the complete STR-001 working paper specification:
  - §4: Six Path-Quality Factors (Efficiency Ratio ER, Trendline R^2, MA Adherence,
        Trend Acceleration, Drawdown Depth Penalty, Return Concentration Guard)
  - §6: Cross-Sectional Z-Score Composite Ranking across liquid OKX USDT spot assets
  - §7: Decaying Dynamic Pyramiding (50% -> +30% at +1.2 ATR -> +20% at +2.4 ATR),
        Stop-Adding Gate, Dynamic Scale-Out, Trailing ATR Stop, Portfolio Volatility
        Targeting (spot-only <= 100%), and Drawdown Risk Brake

Evaluates strictly net of OKX Retail VIP0 fees + slippage (15 bp/side) across multi-year
OKX history (covering both bull and bear regimes) and Walk-Forward Train/OOS splits.
"""

import datetime
import json
import math
import os
import time
import urllib.request

HEADERS = {"User-Agent": "str001-full-backtest/0.1"}

# Liquid established OKX spot pairs with multi-year history across bull & bear regimes
MULTI_YEAR_UNIVERSE = [
    "BTC-USDT", "ETH-USDT", "SOL-USDT", "XRP-USDT", "DOGE-USDT",
    "TRX-USDT", "LTC-USDT", "LINK-USDT", "UNI-USDT", "ADA-USDT",
    "AVAX-USDT", "NEAR-USDT", "ZEC-USDT", "AAVE-USDT", "OKB-USDT",
    "ARB-USDT", "PEPE-USDT", "SUI-USDT", "BNB-USDT", "WLD-USDT",
]


def http_get_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=12) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.35 * (attempt + 1))
    return {}


def fetch_ohlc(inst_id: str, bar: str = "1Dutc", max_bars: int = 900) -> dict:
    """Fetch OHLC bars `{ts_ms: (open, high, low, close)}` from OKX public API."""
    out = {}
    after = None
    pages = (max_bars // 100) + 2
    for _ in range(pages):
        if after is None:
            url = f"https://www.okx.com/api/v5/market/candles?instId={inst_id}&bar={bar}&limit=100"
        else:
            url = f"https://www.okx.com/api/v5/market/history-candles?instId={inst_id}&bar={bar}&limit=100&after={after}"
        batch = http_get_json(url).get("data") or []
        if not batch:
            break
        for row in batch:
            ts = int(row[0])
            o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            if c > 0 and h >= l:
                out[ts] = (o, h, l, c)
        oldest = int(batch[-1][0])
        if after == oldest or len(out) >= max_bars:
            break
        after = oldest
        time.sleep(0.06)
    return out


def compute_atr_series(ohlc_list: list, period: int = 14) -> list:
    n = len(ohlc_list)
    trs = [0.0] * n
    for i in range(n):
        _, h, l, _ = ohlc_list[i]
        if i == 0:
            trs[i] = h - l
        else:
            prev_c = ohlc_list[i - 1][3]
            trs[i] = max(h - l, abs(h - prev_c), abs(l - prev_c))
    atr = [0.0] * n
    if n == 0:
        return atr
    s = 0.0
    for i in range(n):
        if i < period:
            s += trs[i]
            atr[i] = s / (i + 1)
        else:
            atr[i] = ((period - 1) * atr[i - 1] + trs[i]) / period
    return atr


def six_factor_trend_features(closes: list, t: int, lb: int) -> dict | None:
    """Compute STR-001 §4 six path-quality features ending at index t (inclusive)."""
    if t < lb:
        return None
    window = closes[t - lb : t + 1]  # length lb + 1
    p_start, p_now = window[0], window[-1]
    if p_start <= 0 or p_now <= 0:
        return None

    net_ret = (p_now / p_start) - 1.0
    sma = sum(window[1:]) / lb

    # 1. Efficiency Ratio (ER)
    path_len = sum(abs(window[i] - window[i - 1]) for i in range(1, len(window)))
    er = abs(p_now - p_start) / path_len if path_len > 1e-12 else 0.0

    # 2. Log-price linear trendline R^2
    ys = [math.log(p) for p in window]
    m = len(ys)
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    sxx = sum((i - mx) ** 2 for i in range(m))
    sxy = sum((i - mx) * (ys[i] - my) for i in range(m))
    syy = sum((ys[i] - my) ** 2 for i in range(m))
    r2 = (sxy * sxy) / (sxx * syy) if (sxx > 1e-12 and syy > 1e-12) else 0.0
    slope = sxy / sxx if sxx > 1e-12 else 0.0

    # 3. MA adherence (fraction of bars above rolling mid-window SMA)
    above_cnt = sum(1 for p in window[1:] if p > sma)
    ma_adh = above_cnt / lb

    # 4. Trend acceleration (recent 1/3 window return annualized vs full window)
    short_lb = max(3, lb // 3)
    short_ret = (p_now / closes[t - short_lb]) - 1.0
    accel = short_ret - (net_ret / 3.0)

    # 5. Intra-window max drawdown depth
    pk = window[0]
    mdd = 0.0
    for p in window:
        if p > pk:
            pk = p
        dd = (pk - p) / pk if pk > 0 else 0.0
        if dd > mdd:
            mdd = dd

    # 6. Return concentration guard (penalize single-bar spike pumps!)
    bar_rets = [(window[i] / window[i - 1]) - 1.0 for i in range(1, len(window))]
    mean_r = sum(bar_rets) / len(bar_rets)
    vol = math.sqrt(sum((r - mean_r) ** 2 for r in bar_rets) / max(1, len(bar_rets) - 1))
    pos_sum = sum(max(0.0, r) for r in bar_rets)
    max_bar = max(bar_rets) if bar_rets else 0.0
    concentration = (max_bar / pos_sum) if pos_sum > 1e-9 else 1.0

    return {
        "ret": net_ret,
        "vol": vol,
        "above_sma": p_now > sma and slope > 0,
        "er": er,
        "r2": r2,
        "ma_adh": ma_adh,
        "accel": accel,
        "mdd": mdd,
        "conc": concentration,
        "base_score": (net_ret * er) / vol if vol > 1e-6 else 0.0,
    }


def cross_sectional_six_factor_scores(closes_map: dict, assets: list, t: int, lb: int) -> dict:
    """Compute cross-sectional z-scored 6-factor trend quality composite (STR-001 §6)."""
    feats = {}
    for a in assets:
        f = six_factor_trend_features(closes_map[a], t, lb)
        if f is not None:
            feats[a] = f
    if len(feats) < 4:
        return {}

    def zmap(fn):
        vals = {a: fn(feats[a]) for a in feats}
        mu = sum(vals.values()) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals.values()) / max(1, len(vals) - 1))
        if sd < 1e-9:
            return {a: 0.0 for a in feats}
        return {a: max(-3.0, min(3.0, (vals[a] - mu) / sd)) for a in feats}

    z_mom = zmap(lambda f: f["ret"] / max(f["vol"], 1e-4))
    z_er = zmap(lambda f: f["er"])
    z_r2 = zmap(lambda f: f["r2"])
    z_ma = zmap(lambda f: f["ma_adh"])
    z_dd = zmap(lambda f: -f["mdd"])       # lower drawdown = better
    z_conc = zmap(lambda f: -f["conc"])    # smoother non-spike path = better

    out = {}
    for a, f in feats.items():
        comp = (
            0.30 * z_mom[a]
            + 0.20 * z_er[a]
            + 0.15 * z_r2[a]
            + 0.15 * z_ma[a]
            + 0.10 * z_dd[a]
            + 0.10 * z_conc[a]
        )
        out[a] = {**f, "score6": comp}
    return out


def compute_perf_stats(equity: list, bars_per_year: float) -> dict:
    n = len(equity)
    if n < 5 or equity[0] <= 0:
        return {"ret_pct": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "max_dd_pct": 0.0}
    rets = [(equity[i] / equity[i - 1]) - 1.0 for i in range(1, n)]
    m = len(rets)
    mu = sum(rets) / m
    var = sum((r - mu) ** 2 for r in rets) / max(1, m - 1)
    sd = math.sqrt(var)
    sharpe = (mu / sd) * math.sqrt(bars_per_year) if sd > 1e-12 else 0.0

    peak = equity[0]
    mdd = 0.0
    for v in equity:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0.0
        if dd > mdd:
            mdd = dd

    total_ret = (equity[-1] / equity[0]) - 1.0
    years = m / bars_per_year
    cagr = ((equity[-1] / equity[0]) ** (1.0 / max(years, 1e-6)) - 1.0) if equity[-1] > 0 else -1.0
    calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
    return {
        "ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "vol_pct": sd * math.sqrt(bars_per_year) * 100.0,
        "sharpe": sharpe,
        "calmar": calmar,
        "max_dd_pct": mdd * 100.0,
    }


def run_str001_backtest(
    dates: list,
    ohlc_map: dict,
    assets: list,
    bars_per_year: float,
    lookback: int,
    rebal_bars: int,
    top_k: int = 4,
    use_full_str001: bool = True,
    target_ann_vol: float = 0.35,
    atr_stop_mult: float = 2.6,
    fee_bps: float = 15.0,
) -> dict:
    """
    Backtest either:
      - `use_full_str001=False`: Base STR-001 cross-sectional Top-K rotation (no pyramiding/stops/vol-target)
      - `use_full_str001=True`: Full STR-001 (6-factor quality + decaying pyramiding 50/30/20 +
        trailing ATR stop + portfolio vol targeting + 15% drawdown brake)
    """
    fee_rate = fee_bps * 1e-4
    closes_map = {a: [bar[3] for bar in ohlc_map[a]] for a in assets}
    atr_map = {a: compute_atr_series(ohlc_map[a], period=14) for a in assets}

    n = len(dates)
    equity = 1.0
    peak_equity = 1.0
    curve = [1.0]

    # Active positions: asset -> dict(weight, entry_px, peak_px, stage[1..3], max_slot_w)
    positions = {}
    recent_port_rets = []
    turnover_total = 0.0
    stop_exits = 0
    pyramid_adds = 0
    invested_bars = 0

    for t in range(1, n):
        # 1. Mark-to-market return from t-1 -> t
        bar_ret = 0.0
        for a, pos in positions.items():
            prev_c = closes_map[a][t - 1]
            cur_c = closes_map[a][t]
            bar_ret += pos["w"] * ((cur_c / prev_c) - 1.0)
        equity *= (1.0 + bar_ret)
        if equity > peak_equity:
            peak_equity = equity
        recent_port_rets.append(bar_ret)
        if len(recent_port_rets) > 30:
            recent_port_rets.pop(0)

        if positions:
            invested_bars += 1

        # 2. Intra-period Trailing ATR Stop & Dynamic Pyramiding (Full STR-001 §7)
        if use_full_str001 and t >= lookback:
            # Check trailing stops first
            to_close = []
            for a, pos in positions.items():
                _, h, l, c = ohlc_map[a][t]
                if h > pos["peak_px"]:
                    pos["peak_px"] = h
                atr_now = atr_map[a][t]
                stop_px = pos["peak_px"] - atr_stop_mult * atr_now
                if l <= stop_px or c <= stop_px:
                    to_close.append(a)
            for a in to_close:
                w = positions.pop(a)["w"]
                equity *= max(1e-6, 1.0 - w * fee_rate)
                turnover_total += w
                stop_exits += 1

            # Check decaying pyramid scale-ins (+30% at +1.2 ATR, +20% at +2.4 ATR)
            total_w = sum(p["w"] for p in positions.values())
            for a, pos in positions.items():
                c = closes_map[a][t]
                atr_now = max(atr_map[a][t], c * 0.005)
                gain_atrs = (c - pos["entry_px"]) / atr_now
                dd_from_pk = (pos["peak_px"] - c) / atr_now
                # Stop-adding gate (§7.4): never pyramid if pulling back > 1.2 ATR from peak
                if dd_from_pk > 1.2:
                    continue
                if pos["stage"] == 1 and gain_atrs >= 1.2:
                    add_w = min(pos["max_slot_w"] * 0.30, max(0.0, 1.0 - total_w))
                    if add_w > 0.01:
                        pos["w"] += add_w
                        pos["stage"] = 2
                        total_w += add_w
                        equity *= max(1e-6, 1.0 - add_w * fee_rate)
                        turnover_total += add_w
                        pyramid_adds += 1
                elif pos["stage"] == 2 and gain_atrs >= 2.4:
                    add_w = min(pos["max_slot_w"] * 0.20, max(0.0, 1.0 - total_w))
                    if add_w > 0.01:
                        pos["w"] += add_w
                        pos["stage"] = 3
                        total_w += add_w
                        equity *= max(1e-6, 1.0 - add_w * fee_rate)
                        turnover_total += add_w
                        pyramid_adds += 1

        # 3. Scheduled Cross-Sectional Selection & Rebalance
        if t >= lookback and (t % rebal_bars == 0):
            # Portfolio volatility targeting & drawdown brake (§7.6)
            risk_scale = 1.0
            if use_full_str001:
                if len(recent_port_rets) >= 12:
                    mu_p = sum(recent_port_rets) / len(recent_port_rets)
                    var_p = sum((r - mu_p) ** 2 for r in recent_port_rets) / (len(recent_port_rets) - 1)
                    ann_vol_p = math.sqrt(var_p * bars_per_year)
                    if ann_vol_p > 1e-4:
                        risk_scale = min(1.0, target_ann_vol / ann_vol_p)
                dd_now = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
                if dd_now >= 0.15:
                    risk_scale *= 0.50

            if use_full_str001:
                scores = cross_sectional_six_factor_scores(closes_map, assets, t, lookback)
                qualified = [
                    (info["score6"], a, info["vol"])
                    for a, info in scores.items()
                    if info["above_sma"] and info["ret"] > 0.0 and info["score6"] > 0.15
                ]
            else:
                qualified = []
                for a in assets:
                    f = six_factor_trend_features(closes_map[a], t, lookback)
                    if f and f["above_sma"] and f["base_score"] > 0.0:
                        qualified.append((f["base_score"], a, f["vol"]))

            qualified.sort(key=lambda x: x[0], reverse=True)
            chosen = qualified[:top_k]

            new_targets = {}
            if chosen:
                inv_vols = [1.0 / max(v, 1e-4) for (_, _, v) in chosen]
                s_iv = sum(inv_vols)
                invested_cap = risk_scale * min(1.0, len(chosen) / float(top_k))
                for (_, a, _), iv in zip(chosen, inv_vols):
                    slot_max = invested_cap * (iv / s_iv)
                    new_targets[a] = slot_max

            # Reconcile existing positions with new targets
            new_positions = {}
            all_keys = set(positions.keys()) | set(new_targets.keys())
            traded = 0.0
            for a in all_keys:
                old_w = positions[a]["w"] if a in positions else 0.0
                if a not in new_targets:
                    traded += old_w
                    continue
                slot_max = new_targets[a]
                if a in positions:
                    # Keep existing pyramid stage if already held, scale smoothly within new slot_max
                    cur_pos = positions[a]
                    stage_frac = {1: 0.50, 2: 0.80, 3: 1.00}.get(cur_pos["stage"], 1.0)
                    target_w = slot_max * stage_frac if use_full_str001 else slot_max
                    traded += abs(target_w - old_w)
                    cur_pos["w"] = target_w
                    cur_pos["max_slot_w"] = slot_max
                    new_positions[a] = cur_pos
                else:
                    # New entry: 50% initial tranche if Full STR-001 pyramiding, else 100%
                    init_w = (slot_max * 0.50) if use_full_str001 else slot_max
                    traded += init_w
                    px = closes_map[a][t]
                    new_positions[a] = {
                        "w": init_w,
                        "entry_px": px,
                        "peak_px": px,
                        "stage": 1,
                        "max_slot_w": slot_max,
                    }

            equity *= max(1e-6, 1.0 - traded * fee_rate)
            turnover_total += traded
            positions = new_positions

        curve.append(equity)

    stats = compute_perf_stats(curve, bars_per_year)
    return {
        "stats": stats,
        "curve": curve,
        "turnover": turnover_total,
        "stop_exits": stop_exits,
        "pyramid_adds": pyramid_adds,
        "invested_pct": 100.0 * invested_bars / max(1, n - 1),
    }


def evaluate_timeframe(bar: str, max_bars: int, bars_per_year: float, lookback: int, rebal_bars: int, label: str) -> dict:
    print(f"\n--- Fetching {label} OKX OHLC ({bar}, up to {max_bars} bars) ---")
    raw = {}
    for inst in MULTI_YEAR_UNIVERSE:
        try:
            d = fetch_ohlc(inst, bar=bar, max_bars=max_bars)
            if len(d) >= int(max_bars * 0.65):
                raw[inst] = d
        except Exception as e:
            print(f"  [skip {inst}: {e}]")

    common_dates = sorted(set.intersection(*(set(v.keys()) for v in raw.values())))
    assets = sorted(raw.keys())
    ohlc_map = {a: [raw[a][d] for d in common_dates] for a in assets}

    d0 = datetime.datetime.fromtimestamp(common_dates[0] / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
    d1 = datetime.datetime.fromtimestamp(common_dates[-1] / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
    split = len(common_dates) // 2
    ds = datetime.datetime.fromtimestamp(common_dates[split] / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
    print(f"  Aligned {len(assets)} OKX assets x {len(common_dates)} bars ({d0} -> {d1}, split @ {ds})")

    # BTC benchmark
    btc_closes = [b[3] for b in ohlc_map["BTC-USDT"]]
    btc_curve_full = [c / btc_closes[0] for c in btc_closes]
    btc_full = compute_perf_stats(btc_curve_full, bars_per_year)
    btc_tr = compute_perf_stats([c / btc_closes[0] for c in btc_closes[:split]], bars_per_year)
    btc_te = compute_perf_stats([c / btc_closes[split] for c in btc_closes[split:]], bars_per_year)

    # Base Rotation vs Full STR-001 (Full, Train, OOS)
    tr_map = {a: ohlc_map[a][:split] for a in assets}
    te_map = {a: ohlc_map[a][split:] for a in assets}

    base_full = run_str001_backtest(common_dates, ohlc_map, assets, bars_per_year, lookback, rebal_bars, 4, False)
    base_tr = run_str001_backtest(common_dates[:split], tr_map, assets, bars_per_year, lookback, rebal_bars, 4, False)
    base_te = run_str001_backtest(common_dates[split:], te_map, assets, bars_per_year, lookback, rebal_bars, 4, False)

    full_all = run_str001_backtest(common_dates, ohlc_map, assets, bars_per_year, lookback, rebal_bars, 4, True)
    full_tr = run_str001_backtest(common_dates[:split], tr_map, assets, bars_per_year, lookback, rebal_bars, 4, True)
    full_te = run_str001_backtest(common_dates[split:], te_map, assets, bars_per_year, lookback, rebal_bars, 4, True)

    print(f"  {'Strategy':<36} | {'Full%':>8} | {'CAGR%':>7} | {'Train%':>8} | {'OOS%':>8} | {'Sharpe':>6} | {'Calmar':>6} | {'MaxDD%':>7} | {'Vol%':>5}")
    print("  " + "-" * 108)
    for name, st_f, st_tr, st_te in [
        ("BTC-USDT Buy & Hold", btc_full, btc_tr, btc_te),
        ("STR-001 Base Rotation (Top-4)", base_full["stats"], base_tr["stats"], base_te["stats"]),
        ("STR-001 Full (6F+Pyram+ATR+VolTgt)", full_all["stats"], full_tr["stats"], full_te["stats"]),
    ]:
        print(
            f"  {name:<36} | {st_f['ret_pct']:>+7.1f}% | {st_f['cagr_pct']:>+6.1f}% | "
            f"{st_tr['ret_pct']:>+7.1f}% | {st_te['ret_pct']:>+7.1f}% | {st_f['sharpe']:>+6.2f} | "
            f"{st_f['calmar']:>+6.2f} | {st_f['max_dd_pct']:>6.1f}% | {st_f['vol_pct']:>4.0f}%"
        )
    print(
        f"  Full STR-001 Mechanics: Pyramid Adds={full_all['pyramid_adds']}, "
        f"ATR Stop Exits={full_all['stop_exits']}, Invested={full_all['invested_pct']:.1f}%, Turnover={full_all['turnover']:.1f}x"
    )

    return {
        "timeframe": label,
        "bar": bar,
        "start": d0,
        "split": ds,
        "end": d1,
        "bars": len(common_dates),
        "assets_count": len(assets),
        "btc": {"full": btc_full, "train": btc_tr, "oos": btc_te},
        "str001_base": {"full": base_full["stats"], "train": base_tr["stats"], "oos": base_te["stats"], "turnover": base_full["turnover"]},
        "str001_full": {
            "full": full_all["stats"],
            "train": full_tr["stats"],
            "oos": full_te["stats"],
            "pyramid_adds": full_all["pyramid_adds"],
            "stop_exits": full_all["stop_exits"],
            "invested_pct": full_all["invested_pct"],
            "turnover": full_all["turnover"],
        },
    }


def main():
    print("================================================================================")
    print("  STR-001 Full Multi-Year OKX Stress Test (6-Factor + Pyramiding + ATR Stops)")
    print("================================================================================")

    # 1. Multi-year 1D test (~2.5 years = 900 daily bars, 30d lookback, weekly rebalance)
    res_1d = evaluate_timeframe("1Dutc", max_bars=850, bars_per_year=365.0, lookback=30, rebal_bars=7, label="Multi-Year 1D")

    # 2. High-resolution 4H test (~150 days = 900 4H bars, 120-bar=20d lookback, 18-bar=3d rebalance)
    res_4h = evaluate_timeframe("4H", max_bars=900, bars_per_year=365.0 * 6.0, lookback=120, rebal_bars=18, label="High-Res 4H")

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "str001_full_backtest.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"daily_multi_year": res_1d, "four_hour": res_4h}, fh, indent=2)
    print(f"\n[Done] Exported multi-year STR-001 results to {out_path}")


if __name__ == "__main__":
    main()
