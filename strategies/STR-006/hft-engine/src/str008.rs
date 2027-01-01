//! STR-008: Deterministic Replay Parity, Cross-Exchange Executable-Depth Quote Bounds,
//! Dual-Venue Exact P&L / Basis / Margin Accounting & CRN Paired Latency Valuation.
//!
//! Faithfully implements every mathematical identity and control model in STR-008 V2.1 (Jan 2027):
//! - §2: Deterministic Replay Parity Verification (first-divergence action audit)
//! - §3.4 Eq. (4): Executable-depth inverse quote bounds `b_upper`, `a_lower` + tick rounding
//! - §3.5 Eq. (5): Partial-hedge state machine (`N`, `R`, unhedged exposure integral `∫|N|dt`),
//!   basis exposure (`q_L Δm_L + q_H Δm_H = N Δm_H + q_L Δβ`), and per-venue separate margin check
//! - §4.1–4.2 Eq. (6)–(8): Exact dual-venue accounting identity (reproducing `$0.80 -> $0.13954`
//!   and `+$0.02` exit shift -> `-$0.06054`, break-even `δ ≈ $0.01395/unit`)
//! - §6: Common Random Numbers (CRN) Paired Fast-vs-Slow Latency Valuation (net PnL/hr delta
//!   minus fixed speed infrastructure cost)

use crate::simulator::{run_simulation, LatencyProfile, MarketTape, SimulatorConfig};
use crate::strategy::HftStrategy;
use crate::types::OrderCommand;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Venue {
    /// Local / Liquidity-providing maker venue (`L`).
    LocalL,
    /// Hedging taker venue (`H`).
    HedgeH,
}

/// Depth level `(price_usd, available_qty)` on Hedge venue `H`.
#[derive(Debug, Clone, Copy)]
pub struct DepthLevel {
    pub price: f64,
    pub qty: f64,
}

/// Executable sweep VWAP `B(z)` (selling `z` into H bids) or `A(z)` (buying `z` from H asks).
pub fn executable_vwap(levels: &[DepthLevel], qty: f64) -> Option<f64> {
    if qty <= 0.0 {
        return None;
    }
    let mut rem = qty;
    let mut notional = 0.0;
    for lv in levels {
        let take = rem.min(lv.qty);
        notional += take * lv.price;
        rem -= take;
        if rem <= 1e-12 {
            break;
        }
    }
    if rem > 1e-9 {
        None // Insufficient executable depth on venue H!
    } else {
        Some(notional / qty)
    }
}

/// STR-008 §3.4 Eq. (4): Executable-depth inverse quote bounds on Venue L:
///   `b_upper = [B(z) * (1 - f_H) - g] / (1 + f_L)`
///   `a_lower = [A(z) * (1 + f_H) + g] / (1 - f_L)`
#[derive(Debug, Clone, Copy)]
pub struct CrossVenueQuoteBounds {
    pub h_sell_vwap_b: f64,
    pub h_buy_vwap_a: f64,
    pub bid_upper_raw: f64,
    pub ask_lower_raw: f64,
    pub final_bid: f64,
    pub final_ask: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_cross_venue_quotes(
    h_bids: &[DepthLevel],
    h_asks: &[DepthLevel],
    quote_size: f64,
    fee_l_rate: f64,
    fee_h_rate: f64,
    edge_buffer_g: f64,
    ref_center_c: f64,
    inv_half_spread_bid: f64,
    inv_half_spread_ask: f64,
    tick_size: f64,
) -> Option<CrossVenueQuoteBounds> {
    let b_vwap = executable_vwap(h_bids, quote_size)?;
    let a_vwap = executable_vwap(h_asks, quote_size)?;

    let b_upper = (b_vwap * (1.0 - fee_h_rate) - edge_buffer_g) / (1.0 + fee_l_rate);
    let a_lower = (a_vwap * (1.0 + fee_h_rate) + edge_buffer_g) / (1.0 - fee_l_rate);

    let cand_bid = (ref_center_c - inv_half_spread_bid).min(b_upper);
    let cand_ask = (ref_center_c + inv_half_spread_ask).max(a_lower);

    // Floor bid, ceil ask to exact tick grid (STR-008 §3.4)
    let final_bid = (cand_bid / tick_size).floor() * tick_size;
    let final_ask = (cand_ask / tick_size).ceil() * tick_size;

    Some(CrossVenueQuoteBounds {
        h_sell_vwap_b: b_vwap,
        h_buy_vwap_a: a_vwap,
        bid_upper_raw: b_upper,
        ask_lower_raw: a_lower,
        final_bid,
        final_ask,
    })
}

/// Signed fill record on either Venue L or Venue H (STR-008 §4.1).
#[derive(Debug, Clone, Copy)]
pub struct DualVenueFill {
    pub venue: Venue,
    /// Signed quantity (`+` buy, `-` sell).
    pub signed_qty: f64,
    pub price: f64,
    pub fee_rate: f64,
    /// Elapsed milliseconds since previous exposure state change (for `∫|N|dt`).
    pub dt_ms_before_fill: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct FundingSettlement {
    pub venue: Venue,
    pub index_price: f64,
    /// Hourly funding rate (decimal, e.g. 0.0001 = 1 bp). Positive = longs pay shorts.
    pub funding_rate: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct DualVenueLedgerSummary {
    pub q_local: f64,
    pub q_hedge: f64,
    pub net_pos: f64,
    pub gross_pnl_local: f64,
    pub gross_pnl_hedge: f64,
    pub total_gross_pnl: f64,
    pub total_fees_usd: f64,
    pub total_funding_usd: f64,
    pub net_pnl_usd: f64,
    /// Unhedged exposure integral `Σ |N_i| Δt_i` in unit·seconds (STR-008 §3.5 & §4.2).
    pub unhedged_exposure_unit_sec: f64,
    pub peak_abs_net_pos: f64,
}

/// Exact dual-venue ledger implementing STR-008 §4.1 Eq. (6)–(8).
#[derive(Debug, Default, Clone)]
pub struct DualVenueLedger {
    pub q_l: f64,
    pub q_h: f64,
    pub cash_l: f64,
    pub cash_h: f64,
    pub fees_usd: f64,
    pub funding_usd: f64,
    pub unhedged_unit_sec: f64,
    pub peak_abs_net: f64,
}

impl DualVenueLedger {
    pub fn record_fill(&mut self, fill: DualVenueFill) {
        let prev_net = self.q_l + self.q_h;
        self.unhedged_unit_sec += prev_net.abs() * (fill.dt_ms_before_fill * 1e-3);

        let notional = fill.signed_qty * fill.price;
        let fee = notional.abs() * fill.fee_rate;
        self.fees_usd += fee;

        match fill.venue {
            Venue::LocalL => {
                self.q_l += fill.signed_qty;
                self.cash_l -= notional;
            }
            Venue::HedgeH => {
                self.q_h += fill.signed_qty;
                self.cash_h -= notional;
            }
        }
        let new_net = (self.q_l + self.q_h).abs();
        if new_net > self.peak_abs_net {
            self.peak_abs_net = new_net;
        }
    }

    /// Settle perpetual funding: `F_vk = -q_vk * I_vk * r_vk` (STR-008 §4.1).
    pub fn record_funding(&mut self, s: FundingSettlement) {
        let q = match s.venue {
            Venue::LocalL => self.q_l,
            Venue::HedgeH => self.q_h,
        };
        let cf = -q * s.index_price * s.funding_rate;
        self.funding_usd += cf;
    }

    /// Mark-to-market exact accounting summary (Eq. 6–8).
    pub fn summary(&self, mark_l: f64, mark_h: f64) -> DualVenueLedgerSummary {
        let gross_l = self.cash_l + self.q_l * mark_l;
        let gross_h = self.cash_h + self.q_h * mark_h;
        let total_gross = gross_l + gross_h;
        let net_pnl = total_gross - self.fees_usd + self.funding_usd;
        DualVenueLedgerSummary {
            q_local: self.q_l,
            q_hedge: self.q_h,
            net_pos: self.q_l + self.q_h,
            gross_pnl_local: gross_l,
            gross_pnl_hedge: gross_h,
            total_gross_pnl: total_gross,
            total_fees_usd: self.fees_usd,
            total_funding_usd: self.funding_usd,
            net_pnl_usd: net_pnl,
            unhedged_exposure_unit_sec: self.unhedged_unit_sec,
            peak_abs_net_pos: self.peak_abs_net,
        }
    }
}

/// Per-venue independent margin check (STR-008 §3.5): surplus on H cannot cure margin shortfall on L!
#[derive(Debug, Clone, Copy)]
pub struct VenueMarginState {
    pub stressed_equity: f64,
    pub initial_margin: f64,
    pub maint_margin: f64,
    pub buffer_k: f64,
}

impl VenueMarginState {
    #[inline]
    pub fn can_open_new(&self) -> bool {
        self.stressed_equity >= self.initial_margin + self.buffer_k
    }

    #[inline]
    pub fn maint_headroom(&self) -> f64 {
        self.stressed_equity - (self.maint_margin + self.buffer_k)
    }
}

/// Reproduces STR-008 §4.2 exact worked example (`$0.80` opening edge -> `$0.13954` net,
/// and `+$0.02` hedge exit price move -> `-$0.06054`, break-even `δ ≈ $0.01395/unit`).
pub fn run_str008_worked_example() -> (CrossVenueQuoteBounds, DualVenueLedgerSummary, DualVenueLedgerSummary, f64) {
    let h_bids = [
        DepthLevel { price: 100.00, qty: 6.0 },
        DepthLevel { price: 99.95, qty: 4.0 },
    ];
    let h_asks = [
        DepthLevel { price: 100.02, qty: 6.0 },
        DepthLevel { price: 100.07, qty: 4.0 },
    ];
    let bounds = compute_cross_venue_quotes(
        &h_bids, &h_asks, 10.0, 1e-4, 4e-4, 0.05, 100.01, 0.04, 0.04, 0.01,
    )
    .expect("depth sufficient");

    let run_case = |hedge_exit_px: f64| -> DualVenueLedgerSummary {
        let mut ledger = DualVenueLedger::default();
        // 1. L passive buy 10 @ 99.88 (1 bp)
        ledger.record_fill(DualVenueFill {
            venue: Venue::LocalL,
            signed_qty: 10.0,
            price: 99.88,
            fee_rate: 1e-4,
            dt_ms_before_fill: 0.0,
        });
        // 2. H IOC sell 6 @ 100.00 after 8ms (4 bp)
        ledger.record_fill(DualVenueFill {
            venue: Venue::HedgeH,
            signed_qty: -6.0,
            price: 100.00,
            fee_rate: 4e-4,
            dt_ms_before_fill: 8.0,
        });
        // 3. H second IOC sell 4 @ 99.90 after 12ms (4 bp)
        ledger.record_fill(DualVenueFill {
            venue: Venue::HedgeH,
            signed_qty: -4.0,
            price: 99.90,
            fee_rate: 4e-4,
            dt_ms_before_fill: 12.0,
        });
        // Hourly funding settlement: L index 100 @ 1 bp, H oracle 100 @ 0.4 bp
        ledger.record_funding(FundingSettlement {
            venue: Venue::LocalL,
            index_price: 100.0,
            funding_rate: 1e-4,
        });
        ledger.record_funding(FundingSettlement {
            venue: Venue::HedgeH,
            index_price: 100.0,
            funding_rate: 0.4e-4,
        });
        // 4. L passive sell close 10 @ 100.18 (1 bp)
        ledger.record_fill(DualVenueFill {
            venue: Venue::LocalL,
            signed_qty: -10.0,
            price: 100.18,
            fee_rate: 1e-4,
            dt_ms_before_fill: 0.0,
        });
        // 5. H buy close 10 @ hedge_exit_px (4 bp)
        ledger.record_fill(DualVenueFill {
            venue: Venue::HedgeH,
            signed_qty: 10.0,
            price: hedge_exit_px,
            fee_rate: 4e-4,
            dt_ms_before_fill: 0.0,
        });
        ledger.summary(100.18, hedge_exit_px)
    };

    let base_case = run_case(100.14);
    let slip_case = run_case(100.16);
    let breakeven_delta = base_case.net_pnl_usd / (10.0 * (1.0 + 4e-4));
    (bounds, base_case, slip_case, breakeven_delta)
}

/// STR-008 §2 Deterministic Replay Parity Verifier: compares two recorded command streams
/// and returns `Ok(count)` if bit-for-bit identical, or `Err((first_divergence_idx, detail))`.
pub fn verify_replay_parity(
    live_cmds: &[OrderCommand],
    replay_cmds: &[OrderCommand],
) -> Result<usize, (usize, String)> {
    let min_len = live_cmds.len().min(replay_cmds.len());
    for i in 0..min_len {
        if live_cmds[i] != replay_cmds[i] {
            return Err((
                i,
                format!("divergence at action #{}: live={:?} vs replay={:?}", i, live_cmds[i], replay_cmds[i]),
            ));
        }
    }
    if live_cmds.len() != replay_cmds.len() {
        return Err((
            min_len,
            format!("length mismatch: live={} vs replay={}", live_cmds.len(), replay_cmds.len()),
        ));
    }
    Ok(min_len)
}

/// STR-008 §6 Common Random Numbers (CRN) Paired Fast-vs-Slow Latency Valuation.
#[derive(Debug, Clone)]
pub struct CrnLatencyValuation {
    pub fast_latency_ms: f64,
    pub slow_latency_ms: f64,
    pub tape_duration_hours: f64,
    pub fast_fills: u64,
    pub slow_fills: u64,
    pub fast_pnl_per_hour_usd: f64,
    pub slow_pnl_per_hour_usd: f64,
    pub gross_speed_value_per_hour_usd: f64,
    pub speed_infra_cost_per_hour_usd: f64,
    pub net_speed_roi_per_hour_usd: f64,
    pub fast_cif_rate_pct: f64,
    pub slow_cif_rate_pct: f64,
}

/// Evaluate exact marginal value of upgrading latency from `slow_ms` to `fast_ms` on the
/// identical market tape & PRNG seed (CRN), accounting for all endogenous quote/fill changes!
pub fn evaluate_crn_speed_value<F, S>(
    tape: &MarketTape,
    mut make_strategy: F,
    fast_ms: f64,
    slow_ms: f64,
    infra_cost_per_hour_usd: f64,
    seed: u64,
) -> CrnLatencyValuation
where
    F: FnMut() -> S,
    S: HftStrategy,
{
    let dur_ns = tape
        .events
        .last()
        .map(|e| e.exchange_ts)
        .unwrap_or(0)
        .saturating_sub(tape.events.first().map(|e| e.exchange_ts).unwrap_or(0));
    let hours = (dur_ns as f64 * 1e-9 / 3600.0).max(1e-6);

    let mut s_fast = make_strategy();
    let cfg_fast = SimulatorConfig {
        latency: LatencyProfile::scaled(fast_ms),
        ..SimulatorConfig::realistic(seed)
    };
    let r_fast = run_simulation(tape, &mut s_fast, cfg_fast, Some("CRN Fast")).report;

    let mut s_slow = make_strategy();
    let cfg_slow = SimulatorConfig {
        latency: LatencyProfile::scaled(slow_ms),
        ..SimulatorConfig::realistic(seed)
    };
    let r_slow = run_simulation(tape, &mut s_slow, cfg_slow, Some("CRN Slow")).report;

    let fast_hr = r_fast.net_pnl_usd / hours;
    let slow_hr = r_slow.net_pnl_usd / hours;
    let gross_val = fast_hr - slow_hr;

    CrnLatencyValuation {
        fast_latency_ms: fast_ms,
        slow_latency_ms: slow_ms,
        tape_duration_hours: hours,
        fast_fills: r_fast.total_fills,
        slow_fills: r_slow.total_fills,
        fast_pnl_per_hour_usd: fast_hr,
        slow_pnl_per_hour_usd: slow_hr,
        gross_speed_value_per_hour_usd: gross_val,
        speed_infra_cost_per_hour_usd: infra_cost_per_hour_usd,
        net_speed_roi_per_hour_usd: gross_val - infra_cost_per_hour_usd,
        fast_cif_rate_pct: r_fast.cancel_in_flight_rate_pct,
        slow_cif_rate_pct: r_slow.cancel_in_flight_rate_pct,
    }
}
