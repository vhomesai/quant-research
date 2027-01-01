//! STR-007: High-Frequency Market-Making Microstructure — Equal-Weight vs. Size-Weighted Markout,
//! Thin-Queue Toxicity Escape Signal, and Pre-Emptive Cancel Net Utility.
//!
//! Implements the core empirical findings and models of STR-007 (Jan 2027):
//! 1. **Equal-Weight vs. Size-Weighted Markout Divergence (§3):**
//!    Shows how small uninformed fills can produce positive equal-weighted Markout while large
//!    toxic sweeps drag size-weighted (volume-weighted) Markout deeply negative.
//! 2. **Thin-Queue Adverse-Selection Signal (§4):**
//!    Monitors same-side BBO depth share `Q_same / (Q_bid + Q_ask) < threshold` (e.g. 20%) and
//!    measures empirical probability of an adverse outward quote move within `horizon_ms` (100ms).
//! 3. **Pre-Emptive Cancel vs. Keep Economic Decision (§6):**
//!    `EV_cancel_benefit = P(toxic_fill_avoided) * E[Loss_toxic] - P(cif) * E[Loss_cif]
//!                         - E[LostQueueValue] - DeltaInventoryCost`.

use crate::metrics::{FillRecord, MARKOUT_HORIZONS_MS};
use crate::orderbook::OrderBook;
use crate::simulator::MarketTape;
use crate::types::{MarketEventKind, Side};

#[derive(Debug, Clone, Copy, Default)]
pub struct MarkoutWeightingRow {
    pub horizon_ms: u64,
    pub sample_count: u64,
    pub equal_weight_net_bps: f64,
    pub size_weight_net_bps: f64,
    /// Size-weighted minus equal-weighted (negative = larger fills are systematically more toxic!).
    pub size_toxicity_skew_bps: f64,
}

/// Compare Equal-Weighted vs. Size-Weighted (Volume-Weighted) Net Markout across all 11 horizons
/// (STR-007 §3: exposes size-dependent adverse selection).
pub fn compare_equal_vs_size_weighted_markout(fills: &[FillRecord]) -> Vec<MarkoutWeightingRow> {
    let mut rows = Vec::with_capacity(MARKOUT_HORIZONS_MS.len());
    for (idx, &h_ms) in MARKOUT_HORIZONS_MS.iter().enumerate() {
        let mut cnt = 0u64;
        let mut eq_sum = 0.0;
        let mut w_sum = 0.0;
        let mut sz_sum = 0.0;

        for f in fills {
            let Some(fut_mid) = f.future_mids_ticks[idx] else {
                continue;
            };
            if f.mid_at_fill_ticks <= 0.0 || f.qty <= 0 {
                continue;
            }
            let bps_scale = 10_000.0 / f.mid_at_fill_ticks;
            let net_bps = (f.side.sign() * (fut_mid - f.fill_price as f64) - f.fee_ticks_per_unit)
                * bps_scale;
            let w = f.qty as f64;
            cnt += 1;
            eq_sum += net_bps;
            w_sum += w;
            sz_sum += w * net_bps;
        }

        if cnt > 0 && w_sum > 0.0 {
            let eq = eq_sum / cnt as f64;
            let sz = sz_sum / w_sum;
            rows.push(MarkoutWeightingRow {
                horizon_ms: h_ms,
                sample_count: cnt,
                equal_weight_net_bps: eq,
                size_weight_net_bps: sz,
                size_toxicity_skew_bps: sz - eq,
            });
        } else {
            rows.push(MarkoutWeightingRow {
                horizon_ms: h_ms,
                ..Default::default()
            });
        }
    }
    rows
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ThinQueueReport {
    pub depth_share_threshold: f64,
    pub horizon_ms: u64,
    pub thin_observations: u64,
    pub thin_outward_moves: u64,
    pub thin_outward_rate_pct: f64,
    pub thick_observations: u64,
    pub thick_outward_moves: u64,
    pub thick_outward_rate_pct: f64,
    /// Relative risk lift: `thin_outward_rate / thick_outward_rate`.
    pub lift_ratio: f64,
}

/// Measure STR-007 §4 Thin-Queue Adverse-Shift Signal on any recorded or simulated `MarketTape`:
/// Whenever same-side BBO depth share `Q_side / (Q_bid + Q_ask) < depth_share_threshold` (e.g. 0.20),
/// test whether the mid price moves outward (against that thin side) within `horizon_ms` (e.g. 100ms).
pub fn evaluate_thin_queue_signal(
    tape: &MarketTape,
    depth_share_threshold: f64,
    horizon_ms: u64,
) -> ThinQueueReport {
    let mut book = OrderBook::with_capacity(2048);
    for ev in &tape.initial_book_events {
        book.apply_event(ev);
    }

    let h_ns = horizon_ms * 1_000_000;
    let mut thin_obs = 0u64;
    let mut thin_moves = 0u64;
    let mut thick_obs = 0u64;
    let mut thick_moves = 0u64;

    for ev in &tape.events {
        if matches!(ev.kind, MarketEventKind::LeadingMarketTick { .. }) {
            continue;
        }
        book.apply_event(&ev.kind);
        let bbo = book.bbo();
        if !bbo.valid {
            continue;
        }
        let tot = (bbo.bid_qty + bbo.ask_qty) as f64;
        if tot <= 0.0 {
            continue;
        }
        let target_ts = ev.exchange_ts.saturating_add(h_ns);
        let pos = tape.mid_timeline.partition_point(|&(t, _)| t < target_ts);
        if pos >= tape.mid_timeline.len() {
            continue;
        }
        let cur_mid = bbo.mid_ticks();
        let fut_mid = tape.mid_timeline[pos].1;
        let bid_share = bbo.bid_qty as f64 / tot;
        let ask_share = bbo.ask_qty as f64 / tot;

        // Check Bid side (adverse outward shift = mid drops strictly)
        let bid_outward = fut_mid < cur_mid - 1e-9;
        if bid_share < depth_share_threshold {
            thin_obs += 1;
            if bid_outward {
                thin_moves += 1;
            }
        } else {
            thick_obs += 1;
            if bid_outward {
                thick_moves += 1;
            }
        }

        // Check Ask side (adverse outward shift = mid rises strictly)
        let ask_outward = fut_mid > cur_mid + 1e-9;
        if ask_share < depth_share_threshold {
            thin_obs += 1;
            if ask_outward {
                thin_moves += 1;
            }
        } else {
            thick_obs += 1;
            if ask_outward {
                thick_moves += 1;
            }
        }
    }

    let thin_rate = if thin_obs > 0 {
        100.0 * thin_moves as f64 / thin_obs as f64
    } else {
        0.0
    };
    let thick_rate = if thick_obs > 0 {
        100.0 * thick_moves as f64 / thick_obs as f64
    } else {
        0.0
    };
    let lift_ratio = if thick_rate > 1e-9 {
        thin_rate / thick_rate
    } else {
        0.0
    };

    ThinQueueReport {
        depth_share_threshold,
        horizon_ms,
        thin_observations: thin_obs,
        thin_outward_moves: thin_moves,
        thin_outward_rate_pct: thin_rate,
        thick_observations: thick_obs,
        thick_outward_moves: thick_moves,
        thick_outward_rate_pct: thick_rate,
        lift_ratio,
    }
}

/// STR-007 §6 Pre-Emptive Cancel vs. Keep Economic Decision Model.
#[derive(Debug, Clone, Copy)]
pub struct CancelDecisionInputs {
    /// Probability the resting order gets hit by an informed sweep if we keep it.
    pub p_toxic_fill: f64,
    /// Expected loss (bps) conditional on a toxic fill.
    pub expected_toxic_loss_bps: f64,
    /// Probability the order is filled *before* our cancel reaches the exchange (cancel-in-flight!).
    pub p_cancel_in_flight: f64,
    /// Probability of an uninformed profitable fill if we keep the quote.
    pub p_benign_fill: f64,
    /// Expected profit (bps) conditional on a benign fill (spread capture + rebate).
    pub expected_benign_edge_bps: f64,
    /// Queue-priority value forfeited if we cancel & later re-enter at the back (bps).
    pub lost_queue_value_bps: f64,
    /// Inventory risk relief (+) or penalty (-) from avoiding this fill (bps).
    pub inventory_relief_bps: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct CancelDecisionResult {
    pub ev_keep_bps: f64,
    pub ev_cancel_bps: f64,
    pub net_cancel_advantage_bps: f64,
    pub should_cancel: bool,
}

/// Evaluate whether pre-emptive cancel improves net expected value over keeping a resting quote.
pub fn evaluate_cancel_vs_keep(inp: &CancelDecisionInputs) -> CancelDecisionResult {
    // If we KEEP: we earn benign edge minus toxic loss
    let ev_keep = inp.p_benign_fill * inp.expected_benign_edge_bps
        - inp.p_toxic_fill * inp.expected_toxic_loss_bps;

    // If we CANCEL: we still suffer toxic loss with probability p_cancel_in_flight,
    // lose our queue priority value, and gain inventory relief.
    let ev_cancel = -(inp.p_toxic_fill * inp.p_cancel_in_flight * inp.expected_toxic_loss_bps)
        - inp.lost_queue_value_bps
        + inp.inventory_relief_bps;

    let net_adv = ev_cancel - ev_keep;
    CancelDecisionResult {
        ev_keep_bps: ev_keep,
        ev_cancel_bps: ev_cancel,
        net_cancel_advantage_bps: net_adv,
        should_cancel: net_adv > 0.0,
    }
}

/// Convenience helper for checking thin-queue toxicity directly on a live order book side.
#[inline]
pub fn is_side_thin_queue(book: &OrderBook, side: Side, threshold: f64) -> bool {
    let bbo = book.bbo();
    if !bbo.valid {
        return false;
    }
    let tot = (bbo.bid_qty + bbo.ask_qty) as f64;
    if tot <= 0.0 {
        return false;
    }
    let same_qty = match side {
        Side::Bid => bbo.bid_qty as f64,
        Side::Ask => bbo.ask_qty as f64,
    };
    (same_qty / tot) < threshold
}
