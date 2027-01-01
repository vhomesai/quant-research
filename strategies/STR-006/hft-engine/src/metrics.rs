//! Markout Decomposition, Latency Percentiles, P&L Attribution, Alpha Decay & N_eff
//! (STR-006 Chapters 3, 6, 8, and 12).
//!
//! Implements the exact 3-way Markout decomposition proposed in STR-006 Section 8.2:
//! - `SpreadCapture = Side * (M_t - P_fill)`
//! - `PriceMove(τ)  = Side * (M_{t+τ} - M_t)`
//! - `Markout(τ)    = SpreadCapture + PriceMove(τ)`
//! - `NetMarkout(τ) = Markout(τ) + Rebate - Fee`
//! across multi-scale horizons `[1ms, 5ms, 10ms, 20ms, 50ms, 100ms, 200ms, 500ms, 1s, 2s, 5s]`.

use crate::types::{InstrumentSpec, PriceTicks, QtyLots, Side, TimestampNs, VolRegime};

/// Multi-horizon Markout windows in milliseconds (STR-006 Section 8.3).
pub const MARKOUT_HORIZONS_MS: [u64; 11] = [1, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000];

#[derive(Debug, Clone)]
pub struct FillRecord {
    pub exchange_ts: TimestampNs,
    pub side: Side,
    pub fill_price: PriceTicks,
    pub qty: QtyLots,
    pub is_maker: bool,
    pub was_cancel_in_flight: bool,
    /// Mid price at the instant of fill (in ticks).
    pub mid_at_fill_ticks: f64,
    /// Spread at fill (in ticks).
    pub spread_at_fill_ticks: f64,
    /// Initial queue ahead when the order entered the book.
    pub initial_queue_ahead: QtyLots,
    /// Volatility regime at fill.
    pub regime: VolRegime,
    /// Fee in ticks per unit (negative = rebate).
    pub fee_ticks_per_unit: f64,
    /// Realized future mid prices `M_{t+τ}` in ticks (filled offline/streaming from mid tape).
    pub future_mids_ticks: [Option<f64>; 11],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HorizonMarkoutStats {
    pub horizon_ms: u64,
    pub sample_count: u64,
    pub spread_capture_bps: f64,
    pub price_move_bps: f64,
    pub gross_markout_bps: f64,
    pub net_markout_bps: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LatencyPercentilesUs {
    pub count: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
}

/// Summary of a complete simulation or live session (Section 12.1–12.4).
#[derive(Debug, Clone)]
pub struct PerformanceReport {
    pub label: String,
    pub total_fills: u64,
    pub maker_fills: u64,
    pub taker_fills: u64,
    pub orders_submitted: u64,
    pub orders_acked: u64,
    pub orders_rejected: u64,
    pub cancels_requested: u64,
    pub cancel_in_flight_fills: u64,
    pub fill_rate_pct: f64,
    pub cancel_in_flight_rate_pct: f64,

    pub volume_usd: f64,
    pub net_pnl_usd: f64,
    pub fees_usd: f64,
    pub max_drawdown_usd: f64,
    pub final_inventory_lots: QtyLots,
    pub max_abs_inventory_lots: QtyLots,
    pub pnl_per_million_usd: f64,
    pub avg_spread_capture_bps: f64,
    pub avg_adverse_100ms_bps: f64,
    pub avg_adverse_1s_bps: f64,
    pub avg_net_markout_100ms_bps: f64,
    pub avg_net_markout_1s_bps: f64,

    /// Multi-horizon Markout curve.
    pub markout_curve: Vec<HorizonMarkoutStats>,
    /// Stratified 1s Net Markout (bps) by VolRegime `[Low, Normal, High, Extreme]`.
    pub markout_1s_by_regime_bps: [(VolRegime, u64, f64); 4],

    /// Effective independent trade count `N_eff = N / (1 + (N-1) * rho)` (Section 6.2).
    pub trade_autocorr_rho: f64,
    pub effective_trades_neff: f64,
    pub sharpe_proxy: f64,
    pub win_rate_1s_pct: f64,

    /// Latency percentiles (microseconds).
    pub feed_latency: LatencyPercentilesUs,
    pub tick_to_trade_latency: LatencyPercentilesUs,
    pub order_ack_latency: LatencyPercentilesUs,
    pub cancel_ack_latency: LatencyPercentilesUs,
}

/// Compute exact latency percentiles in microseconds from nanosecond samples.
pub fn compute_latency_percentiles(samples_ns: &[u64]) -> LatencyPercentilesUs {
    if samples_ns.is_empty() {
        return LatencyPercentilesUs::default();
    }
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();
    let pct = |p: f64| -> f64 {
        let idx = ((p * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx] as f64 / 1_000.0
    };
    LatencyPercentilesUs {
        count: sorted.len(),
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        p999_us: pct(0.999),
    }
}

/// Populate `future_mids_ticks` for each recorded fill using binary search over `(ts, mid_ticks)`.
pub fn resolve_fill_markouts(fills: &mut [FillRecord], mid_tape: &[(TimestampNs, f64)]) {
    if mid_tape.is_empty() {
        return;
    }
    for fill in fills.iter_mut() {
        for (idx, &h_ms) in MARKOUT_HORIZONS_MS.iter().enumerate() {
            let target_ts = fill.exchange_ts.saturating_add(h_ms * 1_000_000);
            let pos = mid_tape.partition_point(|&(t, _)| t < target_ts);
            if pos < mid_tape.len() {
                fill.future_mids_ticks[idx] = Some(mid_tape[pos].1);
            } else if let Some(&(_, last_mid)) = mid_tape.last() {
                // Only use final mid if within 10% of horizon tail; otherwise leave None.
                if let Some(&(last_ts, _)) = mid_tape.last() {
                    if target_ts.saturating_sub(last_ts) <= (h_ms * 100_000).max(5_000_000) {
                        fill.future_mids_ticks[idx] = Some(last_mid);
                    }
                }
            }
        }
    }
}

/// Compute multi-horizon decomposed Markout statistics (volume-weighted, in bps).
pub fn compute_markout_curve(fills: &[FillRecord]) -> Vec<HorizonMarkoutStats> {
    let mut curve = Vec::with_capacity(MARKOUT_HORIZONS_MS.len());

    for (idx, &h_ms) in MARKOUT_HORIZONS_MS.iter().enumerate() {
        let mut count = 0u64;
        let mut w_sum = 0.0;
        let mut sc_sum = 0.0;
        let mut pm_sum = 0.0;
        let mut net_sum = 0.0;

        for f in fills {
            let Some(future_mid) = f.future_mids_ticks[idx] else {
                continue;
            };
            if f.mid_at_fill_ticks <= 0.0 {
                continue;
            }
            let w = f.qty as f64;
            let side = f.side.sign();
            let bps_scale = 10_000.0 / f.mid_at_fill_ticks;

            // Exact STR-006 Section 8.2 decomposition:
            let spread_capture_bps = side * (f.mid_at_fill_ticks - f.fill_price as f64) * bps_scale;
            let price_move_bps = side * (future_mid - f.mid_at_fill_ticks) * bps_scale;
            let gross_markout_bps = spread_capture_bps + price_move_bps;
            let fee_bps = f.fee_ticks_per_unit * bps_scale;
            let net_markout_bps = gross_markout_bps - fee_bps;

            count += 1;
            w_sum += w;
            sc_sum += w * spread_capture_bps;
            pm_sum += w * price_move_bps;
            net_sum += w * net_markout_bps;
        }

        if w_sum > 0.0 {
            let sc = sc_sum / w_sum;
            let pm = pm_sum / w_sum;
            curve.push(HorizonMarkoutStats {
                horizon_ms: h_ms,
                sample_count: count,
                spread_capture_bps: sc,
                price_move_bps: pm,
                gross_markout_bps: sc + pm,
                net_markout_bps: net_sum / w_sum,
            });
        } else {
            curve.push(HorizonMarkoutStats {
                horizon_ms: h_ms,
                ..Default::default()
            });
        }
    }
    curve
}

/// Stratified 1s Net Markout (bps) across the four volatility regimes (Section 8.3).
pub fn compute_markout_by_regime(fills: &[FillRecord]) -> [(VolRegime, u64, f64); 4] {
    let idx_1s = 8; // 1_000 ms in MARKOUT_HORIZONS_MS
    let regimes = [
        VolRegime::Low,
        VolRegime::Normal,
        VolRegime::High,
        VolRegime::Extreme,
    ];
    let mut counts = [0u64; 4];
    let mut w_sums = [0.0f64; 4];
    let mut val_sums = [0.0f64; 4];

    for f in fills {
        let Some(future_mid) = f.future_mids_ticks[idx_1s] else {
            continue;
        };
        if f.mid_at_fill_ticks <= 0.0 {
            continue;
        }
        let r = f.regime.index();
        let bps_scale = 10_000.0 / f.mid_at_fill_ticks;
        let net_bps = (f.side.sign() * (future_mid - f.fill_price as f64) - f.fee_ticks_per_unit) * bps_scale;
        let w = f.qty as f64;
        counts[r] += 1;
        w_sums[r] += w;
        val_sums[r] += w * net_bps;
    }

    let mut out = [(VolRegime::Low, 0, 0.0); 4];
    for i in 0..4 {
        let avg = if w_sums[i] > 0.0 {
            val_sums[i] / w_sums[i]
        } else {
            0.0
        };
        out[i] = (regimes[i], counts[i], avg);
    }
    out
}

/// Compute lag-1 autocorrelation `rho` and effective independent sample size `N_eff`
/// (STR-006 Section 6.2) on per-fill 1s net markouts.
pub fn compute_effective_sample_size(fills: &[FillRecord]) -> (f64, f64, f64, f64) {
    let idx_1s = 8;
    let mut rets = Vec::with_capacity(fills.len());
    let mut wins = 0usize;
    for f in fills {
        if let Some(future_mid) = f.future_mids_ticks[idx_1s] {
            if f.mid_at_fill_ticks > 0.0 {
                let bps_scale = 10_000.0 / f.mid_at_fill_ticks;
                let net_bps =
                    (f.side.sign() * (future_mid - f.fill_price as f64) - f.fee_ticks_per_unit)
                        * bps_scale;
                if net_bps > 0.0 {
                    wins += 1;
                }
                rets.push(net_bps);
            }
        }
    }
    let n = rets.len();
    if n < 3 {
        return (0.0, n as f64, 0.0, 0.0);
    }

    let mean = rets.iter().sum::<f64>() / n as f64;
    let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n as f64;
    let std = var.sqrt();
    let sharpe_proxy = if std > 1e-9 {
        (mean / std) * (n as f64).sqrt()
    } else {
        0.0
    };

    let mut cov = 0.0;
    for i in 1..n {
        cov += (rets[i] - mean) * (rets[i - 1] - mean);
    }
    cov /= (n - 1) as f64;

    // Positive clustering correlation reduces effective independent sample count.
    let rho = if var > 1e-9 {
        (cov / var).clamp(0.0, 0.99)
    } else {
        0.0
    };

    // Estimate average pairwise correlation across short clusters:
    // Using AR(1) long-run variance factor (1 - rho) / (1 + rho) capped conservatively
    // alongside STR-006's equicorrelated N / (1 + (N-1)*rho_eff).
    let neff = if rho > 1e-9 {
        let ar1_neff = (n as f64) * (1.0 - rho) / (1.0 + rho);
        ar1_neff.clamp(1.0, n as f64)
    } else {
        n as f64
    };

    let win_rate = 100.0 * wins as f64 / n as f64;
    (rho, neff, sharpe_proxy, win_rate)
}

/// STR-006 Chapter 3 Alpha Decay formula:
/// `α(t) = α_0 * exp(-λ * t)` and maximum acceptable latency `t_max = ln(α_0 / C) / λ`.
pub fn alpha_decay_remaining(alpha_0_bps: f64, half_life_ms: f64, latency_ms: f64) -> f64 {
    let lambda = std::f64::consts::LN_2 / half_life_ms.max(1e-6);
    alpha_0_bps * (-lambda * latency_ms).exp()
}

pub fn max_acceptable_latency_ms(alpha_0_bps: f64, cost_bps: f64, half_life_ms: f64) -> f64 {
    if alpha_0_bps <= cost_bps || cost_bps <= 0.0 {
        return 0.0;
    }
    let lambda = std::f64::consts::LN_2 / half_life_ms.max(1e-6);
    (alpha_0_bps / cost_bps).ln() / lambda
}

/// Build a full `PerformanceReport` from completed run telemetry.
#[allow(clippy::too_many_arguments)]
pub fn build_performance_report(
    label: String,
    spec: InstrumentSpec,
    fills: &[FillRecord],
    orders_submitted: u64,
    orders_acked: u64,
    orders_rejected: u64,
    cancels_requested: u64,
    cancel_in_flight_fills: u64,
    net_pnl_tick_lots: f64,
    fees_tick_lots: f64,
    max_drawdown_tick_lots: f64,
    final_inventory_lots: QtyLots,
    max_abs_inventory_lots: QtyLots,
    feed_latencies_ns: &[u64],
    tick_to_trade_ns: &[u64],
    order_ack_ns: &[u64],
    cancel_ack_ns: &[u64],
) -> PerformanceReport {
    let unit_usd = spec.tick_size * spec.lot_size;
    let total_fills = fills.len() as u64;
    let maker_fills = fills.iter().filter(|f| f.is_maker).count() as u64;
    let taker_fills = total_fills - maker_fills;

    let volume_usd: f64 = fills
        .iter()
        .map(|f| spec.ticks_to_price(f.fill_price) * spec.lots_to_qty(f.qty))
        .sum();

    let net_pnl_usd = net_pnl_tick_lots * unit_usd;
    let fees_usd = fees_tick_lots * unit_usd;
    let max_drawdown_usd = max_drawdown_tick_lots * unit_usd;
    let pnl_per_million_usd = if volume_usd > 1.0 {
        net_pnl_usd / (volume_usd / 1_000_000.0)
    } else {
        0.0
    };

    let fill_rate_pct = if orders_acked > 0 {
        100.0 * (maker_fills as f64 / orders_acked as f64).min(1.0)
    } else {
        0.0
    };
    let cancel_in_flight_rate_pct = if cancels_requested > 0 {
        100.0 * cancel_in_flight_fills as f64 / cancels_requested as f64
    } else {
        0.0
    };

    let markout_curve = compute_markout_curve(fills);
    let markout_1s_by_regime_bps = compute_markout_by_regime(fills);
    let (rho, neff, sharpe_proxy, win_rate_1s_pct) = compute_effective_sample_size(fills);

    let m_100 = markout_curve.get(5).copied().unwrap_or_default();
    let m_1s = markout_curve.get(8).copied().unwrap_or_default();

    PerformanceReport {
        label,
        total_fills,
        maker_fills,
        taker_fills,
        orders_submitted,
        orders_acked,
        orders_rejected,
        cancels_requested,
        cancel_in_flight_fills,
        fill_rate_pct,
        cancel_in_flight_rate_pct,
        volume_usd,
        net_pnl_usd,
        fees_usd,
        max_drawdown_usd,
        final_inventory_lots,
        max_abs_inventory_lots,
        pnl_per_million_usd,
        avg_spread_capture_bps: m_100.spread_capture_bps,
        avg_adverse_100ms_bps: m_100.price_move_bps,
        avg_adverse_1s_bps: m_1s.price_move_bps,
        avg_net_markout_100ms_bps: m_100.net_markout_bps,
        avg_net_markout_1s_bps: m_1s.net_markout_bps,
        markout_curve,
        markout_1s_by_regime_bps,
        trade_autocorr_rho: rho,
        effective_trades_neff: neff,
        sharpe_proxy,
        win_rate_1s_pct,
        feed_latency: compute_latency_percentiles(feed_latencies_ns),
        tick_to_trade_latency: compute_latency_percentiles(tick_to_trade_ns),
        order_ack_latency: compute_latency_percentiles(order_ack_ns),
        cancel_ack_latency: compute_latency_percentiles(cancel_ack_ns),
    }
}
