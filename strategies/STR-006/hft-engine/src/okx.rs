//! OKX v5 Live Recording Parser, L2-to-Tape Translator & Fee-Tier Break-Even Paper Trader.
//!
//! Reads JSONL files captured by `scripts/okx_recorder.py` (OKX public `books` + `trades` WS v5
//! channels plus `/api/v5/public/instruments` metadata) with zero external crate dependencies,
//! translates L2 book snapshots/deltas and trade prints into `MarketTape`, measures real OKX
//! microstructure stats, and runs paper-trading & OKX VIP fee-tier break-even sweeps.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::metrics::PerformanceReport;
use crate::optimizer::{calibrate_pricing_models, run_walk_forward_optimization};
use crate::pricing::{FairPriceEngine, MicropriceTable, MultiFactorWeights};
use crate::risk::RiskConfig;
use crate::simulator::{
    run_simulation, split_tape_walk_forward, LatencyProfile, MarketTape, SimulationMode,
    SimulatorConfig, TapeEvent,
};
use crate::strategy::{BaselineStrategy, OptimizedHftStrategy, OptimizedStrategyParams};
use crate::types::{
    InstrumentSpec, MarketEventKind, OrderId, PriceTicks, QtyLots, SeqNum, Side, TimestampNs,
    VolRegime,
};

/// OKX Spot fee-tier schedule (maker / taker in bps; negative = rebate).
#[derive(Debug, Clone, Copy)]
pub struct OkxFeeTier {
    pub name: &'static str,
    pub maker_fee_bps: f64,
    pub taker_fee_bps: f64,
}

pub const OKX_FEE_TIERS: [OkxFeeTier; 5] = [
    OkxFeeTier {
        name: "OKX Retail (VIP0)",
        maker_fee_bps: 8.0,
        taker_fee_bps: 10.0,
    },
    OkxFeeTier {
        name: "OKX VIP1",
        maker_fee_bps: 6.0,
        taker_fee_bps: 8.0,
    },
    OkxFeeTier {
        name: "OKX VIP3",
        maker_fee_bps: 2.0,
        taker_fee_bps: 5.0,
    },
    OkxFeeTier {
        name: "OKX VIP5",
        maker_fee_bps: 0.0,
        taker_fee_bps: 3.0,
    },
    OkxFeeTier {
        name: "OKX MM Rebate",
        maker_fee_bps: -0.5,
        taker_fee_bps: 1.5,
    },
];

/// Summary of a recorded live OKX market data file.
#[derive(Debug, Clone)]
pub struct OkxTapeSummary {
    pub inst_id: String,
    pub tick_size: f64,
    pub lot_size: f64,
    pub min_order_size: f64,
    pub duration_sec: f64,
    pub book_updates: u64,
    pub trade_prints: u64,
    pub lead_ticks: u64,
    pub total_events: usize,
    pub seq_gaps: u64,
    pub mean_mid_usd: f64,
    pub mean_spread_ticks: f64,
    pub mean_spread_bps: f64,
    pub p95_spread_bps: f64,
    pub trade_volume_usd: f64,
    pub feed_latency_p50_ms: f64,
    pub feed_latency_p99_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct LeadLagDecayPoint {
    pub horizon_ms: u64,
    pub ic: f64,
    pub sample_count: usize,
}

#[derive(Debug, Clone)]
pub struct OkxFeeTierOutcome {
    pub tier: OkxFeeTier,
    pub report: PerformanceReport,
}

#[derive(Debug, Clone)]
pub struct OkxPaperAnalysis {
    pub summary: OkxTapeSummary,
    pub baseline_zero_fee: PerformanceReport,
    pub optimized_zero_fee: PerformanceReport,
    pub fee_tier_sweep: Vec<OkxFeeTierOutcome>,
    /// Empirical break-even maker fee from OOS fills (gross 1s Markout bps).
    pub break_even_maker_fee_bps: f64,
    /// Hard theoretical ceiling (mean half-spread bps, assuming 0 adverse selection).
    pub half_spread_ceiling_bps: f64,
    /// Live empirical correlation corr(OBI_t, M_{t+1s} - M_t) on the recorded OKX book.
    pub live_obi_1s_ic: f64,
    /// Empirical cross-venue Lead-Lag IC curve across [50ms, 100ms, 250ms, 500ms, 1s, 2s, 5s].
    pub lead_lag_decay: Vec<LeadLagDecayPoint>,
    pub calibrated_weights: MultiFactorWeights,
    pub best_params: OptimizedStrategyParams,
}

/// Load a recorded OKX v5 JSONL file into a `MarketTape` + live microstructure summary.
///
/// Expected JSONL lines (produced by `scripts/okx_recorder.py`):
/// - `{"type":"instrument","instId":"DOGE-USDT","tickSz":"0.00001","lotSz":"0.000001","minSz":"10"}`
/// - `{"type":"books","action":"snapshot"|"update","instId":"...","ts_ms":123,"recv_ns":456,"seq":1,"prev_seq":0,"bids":[["px","sz"],...],"asks":[["px","sz"],...]}`
/// - `{"type":"trade","instId":"...","ts_ms":123,"recv_ns":456,"px":"0.04608","sz":"120","side":"buy"|"sell"}`
pub fn load_okx_jsonl<P: AsRef<Path>>(path: P) -> Result<(MarketTape, OkxTapeSummary), String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("failed to open {}: {}", path.as_ref().display(), e))?;
    let reader = BufReader::new(file);

    let mut inst_id = String::from("UNKNOWN");
    let mut tick_size = 0.00001_f64;
    let mut raw_lot_size = 1.0_f64;
    let mut min_order_size = 1.0_f64;
    let mut sim_lot_size = 1.0_f64;

    // Shadow L2 book mapping `(Side, PriceTicks) -> (OrderId, QtyLots)` so L2 level updates
    // map cleanly to Add / Cancel / Delete events in the L3 OrderBook engine.
    let mut shadow_levels: HashMap<(Side, PriceTicks), (OrderId, QtyLots)> = HashMap::new();
    let mut next_oid: OrderId = 1;
    let mut seq_out: SeqNum = 1;

    let mut initial_book_events: Vec<MarketEventKind> = Vec::new();
    let mut events: Vec<TapeEvent> = Vec::new();
    let mut mid_timeline: Vec<(TimestampNs, f64)> = Vec::new();

    let mut have_snapshot = false;
    let mut last_okx_seq: Option<i64> = None;
    let mut seq_gaps: u64 = 0;
    let mut book_updates: u64 = 0;
    let mut trade_prints: u64 = 0;
    let mut lead_ticks: u64 = 0;
    let mut trade_volume_usd: f64 = 0.0;
    let mut first_ts: Option<TimestampNs> = None;
    let mut last_ts: TimestampNs = 0;

    let mut spread_ticks_samples: Vec<f64> = Vec::new();
    let mut spread_bps_samples: Vec<f64> = Vec::new();
    let mut mid_usd_sum: f64 = 0.0;
    let mut mid_usd_cnt: u64 = 0;
    let mut feed_lat_ms: Vec<f64> = Vec::new();

    // Rolling volatility tracker to classify live regime (Low / Normal / High / Extreme)
    let mut prev_mid_ticks: Option<f64> = None;
    let mut ewma_abs_dmid: f64 = 0.25;

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read error at line {}: {}", line_no + 1, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let rec_type = extract_json_str(trimmed, "type").unwrap_or_default();
        match rec_type.as_str() {
            "instrument" => {
                if let Some(id) = extract_json_str(trimmed, "instId") {
                    inst_id = id;
                }
                if let Some(t) = extract_json_str(trimmed, "tickSz").and_then(|s| s.parse::<f64>().ok()) {
                    if t > 0.0 {
                        tick_size = t;
                    }
                }
                if let Some(l) = extract_json_str(trimmed, "lotSz").and_then(|s| s.parse::<f64>().ok()) {
                    if l > 0.0 {
                        raw_lot_size = l;
                    }
                }
                if let Some(m) = extract_json_str(trimmed, "minSz").and_then(|s| s.parse::<f64>().ok()) {
                    if m > 0.0 {
                        min_order_size = m;
                    }
                }
                // Choose a practical integer lot step (~min_order_size / 10, clamped) so `QtyLots`
                // stays well inside i64 without losing precision on DOGS (10,000+) or BTC (0.00001).
                sim_lot_size = (min_order_size * 0.1).max(raw_lot_size);
            }

            "books" => {
                let action = extract_json_str(trimmed, "action").unwrap_or_else(|| "update".into());
                let ts_ms = extract_json_u64(trimmed, "ts_ms").unwrap_or(0);
                let exch_ts = ts_ms.saturating_mul(1_000_000);
                if let Some(recv_ns) = extract_json_u64(trimmed, "recv_ns") {
                    if recv_ns >= exch_ts && exch_ts > 0 {
                        let lat_ms = (recv_ns - exch_ts) as f64 / 1_000_000.0;
                        if lat_ms < 10_000.0 {
                            feed_lat_ms.push(lat_ms);
                        }
                    }
                }
                if exch_ts > 0 {
                    if first_ts.is_none() {
                        first_ts = Some(exch_ts);
                    }
                    last_ts = last_ts.max(exch_ts);
                }

                // OKX sequence continuity check (`prevSeqId == last_seq`)
                if let (Some(okx_seq), Some(prev_seq)) = (
                    extract_json_i64(trimmed, "seq"),
                    extract_json_i64(trimmed, "prev_seq"),
                ) {
                    if action == "update" {
                        if let Some(prev) = last_okx_seq {
                            if prev_seq != prev && prev_seq != -1 && okx_seq != prev {
                                seq_gaps += 1;
                            }
                        }
                    }
                    last_okx_seq = Some(okx_seq);
                }

                let bids = extract_level_pairs(trimmed, "bids");
                let asks = extract_level_pairs(trimmed, "asks");
                let is_initial_snapshot = action == "snapshot" && !have_snapshot;
                if action == "snapshot" && !have_snapshot {
                    have_snapshot = true;
                }
                book_updates += 1;

                // Keep monotonic timestamps in case two WS messages share the same ms timestamp
                let base_ts = exch_ts.max(last_ts);
                let mut sub_ns = 0u64;

                let mut apply_side = |side: Side, levels: &[(f64, f64)]| {
                    for &(px_f, qty_f) in levels {
                        let px = (px_f / tick_size).round() as PriceTicks;
                        let qty = (qty_f / sim_lot_size).round().max(0.0) as QtyLots;
                        let key = (side, px);

                        if qty == 0 {
                            if let Some((oid, _old_q)) = shadow_levels.remove(&key) {
                                let ev = MarketEventKind::Delete { order_id: oid };
                                if is_initial_snapshot {
                                    initial_book_events.push(ev);
                                } else {
                                    sub_ns += 10;
                                    events.push(TapeEvent {
                                        seq: seq_out,
                                        exchange_ts: base_ts + sub_ns,
                                        kind: ev,
                                        regime: classify_regime(ewma_abs_dmid),
                                    });
                                    seq_out += 1;
                                }
                            }
                        } else if let Some(&(oid, old_q)) = shadow_levels.get(&key) {
                            if qty != old_q {
                                if qty > old_q {
                                    // Replace with updated level quantity
                                    let new_id = next_oid;
                                    next_oid += 1;
                                    shadow_levels.insert(key, (new_id, qty));
                                    let ev = MarketEventKind::Replace {
                                        old_order_id: oid,
                                        new_order_id: new_id,
                                        side,
                                        new_price: px,
                                        new_qty: qty,
                                    };
                                    if is_initial_snapshot {
                                        initial_book_events.push(ev);
                                    } else {
                                        sub_ns += 10;
                                        events.push(TapeEvent {
                                            seq: seq_out,
                                            exchange_ts: base_ts + sub_ns,
                                            kind: ev,
                                            regime: classify_regime(ewma_abs_dmid),
                                        });
                                        seq_out += 1;
                                    }
                                } else {
                                    // Quantity decreased -> Cancel delta
                                    shadow_levels.insert(key, (oid, qty));
                                    let ev = MarketEventKind::Cancel {
                                        order_id: oid,
                                        cancel_qty: old_q - qty,
                                    };
                                    if is_initial_snapshot {
                                        initial_book_events.push(ev);
                                    } else {
                                        sub_ns += 10;
                                        events.push(TapeEvent {
                                            seq: seq_out,
                                            exchange_ts: base_ts + sub_ns,
                                            kind: ev,
                                            regime: classify_regime(ewma_abs_dmid),
                                        });
                                        seq_out += 1;
                                    }
                                }
                            }
                        } else {
                            let oid = next_oid;
                            next_oid += 1;
                            shadow_levels.insert(key, (oid, qty));
                            let ev = MarketEventKind::Add {
                                order_id: oid,
                                side,
                                price: px,
                                qty,
                            };
                            if is_initial_snapshot {
                                initial_book_events.push(ev);
                            } else {
                                sub_ns += 10;
                                events.push(TapeEvent {
                                    seq: seq_out,
                                    exchange_ts: base_ts + sub_ns,
                                    kind: ev,
                                    regime: classify_regime(ewma_abs_dmid),
                                });
                                seq_out += 1;
                            }
                        }
                    }
                };

                apply_side(Side::Bid, &bids);
                apply_side(Side::Ask, &asks);

                // Recompute live BBO from shadow book
                let best_bid = shadow_levels
                    .keys()
                    .filter(|(s, _)| *s == Side::Bid)
                    .map(|(_, p)| *p)
                    .max();
                let best_ask = shadow_levels
                    .keys()
                    .filter(|(s, _)| *s == Side::Ask)
                    .map(|(_, p)| *p)
                    .min();

                if let (Some(bp), Some(ap)) = (best_bid, best_ask) {
                    if bp < ap {
                        let mid = 0.5 * (bp + ap) as f64;
                        let sp_ticks = (ap - bp) as f64;
                        let sp_bps = (sp_ticks / mid) * 10_000.0;
                        if let Some(pm) = prev_mid_ticks {
                            let d = (mid - pm).abs();
                            ewma_abs_dmid = 0.94 * ewma_abs_dmid + 0.06 * d;
                        }
                        prev_mid_ticks = Some(mid);
                        spread_ticks_samples.push(sp_ticks);
                        spread_bps_samples.push(sp_bps);
                        mid_usd_sum += mid * tick_size;
                        mid_usd_cnt += 1;
                        mid_timeline.push((base_ts + sub_ns, mid));
                    }
                }
            }

            "trade" => {
                if !have_snapshot {
                    continue;
                }
                let ts_ms = extract_json_u64(trimmed, "ts_ms").unwrap_or(0);
                let exch_ts = ts_ms.saturating_mul(1_000_000).max(last_ts + 1);
                last_ts = last_ts.max(exch_ts);
                let px_f = extract_json_str(trimmed, "px")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let sz_f = extract_json_str(trimmed, "sz")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let side_str = extract_json_str(trimmed, "side").unwrap_or_default();
                if px_f <= 0.0 || sz_f <= 0.0 {
                    continue;
                }
                let aggressor = if side_str == "buy" {
                    Side::Bid
                } else {
                    Side::Ask
                };
                let px = (px_f / tick_size).round() as PriceTicks;
                let qty = ((sz_f / sim_lot_size).round() as QtyLots).max(1);

                // Match against passive resting order ID if present, otherwise emit synthetic execute ID
                // (so FairPriceEngine TFI + realistic exchange queue matching still fire accurately!).
                let passive_side = aggressor.opposite();
                let target_oid = shadow_levels
                    .get(&(passive_side, px))
                    .map(|&(oid, _)| oid)
                    .unwrap_or(0);

                events.push(TapeEvent {
                    seq: seq_out,
                    exchange_ts: exch_ts,
                    kind: MarketEventKind::Execute {
                        order_id: target_oid,
                        aggressor,
                        price: px,
                        qty,
                    },
                    regime: classify_regime(ewma_abs_dmid),
                });
                seq_out += 1;
                trade_prints += 1;
                trade_volume_usd += px_f * sz_f;
            }

            "lead" => {
                if !have_snapshot {
                    continue;
                }
                let ts_ms = extract_json_u64(trimmed, "ts_ms").unwrap_or(0);
                let exch_ts = ts_ms.saturating_mul(1_000_000).max(last_ts + 1);
                last_ts = last_ts.max(exch_ts);
                let mid_f = extract_json_str(trimmed, "mid")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                if mid_f <= 0.0 {
                    continue;
                }
                let regime = classify_regime(ewma_abs_dmid);
                events.push(TapeEvent {
                    seq: seq_out,
                    exchange_ts: exch_ts,
                    kind: MarketEventKind::LeadingMarketTick {
                        lead_mid_price: mid_f,
                        regime,
                    },
                    regime,
                });
                seq_out += 1;
                lead_ticks += 1;
            }

            _ => {}
        }
    }

    if events.is_empty() {
        return Err(format!("no market events parsed from {}", path.as_ref().display()));
    }

    let duration_sec = match first_ts {
        Some(f) if last_ts > f => (last_ts - f) as f64 * 1e-9,
        _ => 0.0,
    };

    let mean_spread_ticks = if !spread_ticks_samples.is_empty() {
        spread_ticks_samples.iter().sum::<f64>() / spread_ticks_samples.len() as f64
    } else {
        1.0
    };
    let mean_spread_bps = if !spread_bps_samples.is_empty() {
        spread_bps_samples.iter().sum::<f64>() / spread_bps_samples.len() as f64
    } else {
        0.0
    };
    spread_bps_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_spread_bps = if !spread_bps_samples.is_empty() {
        let idx = ((0.95 * (spread_bps_samples.len() - 1) as f64).round() as usize)
            .min(spread_bps_samples.len() - 1);
        spread_bps_samples[idx]
    } else {
        0.0
    };

    feed_lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct_lat = |p: f64| -> f64 {
        if feed_lat_ms.is_empty() {
            0.0
        } else {
            let idx = ((p * (feed_lat_ms.len() - 1) as f64).round() as usize)
                .min(feed_lat_ms.len() - 1);
            feed_lat_ms[idx]
        }
    };

    let mean_mid_usd = if mid_usd_cnt > 0 {
        mid_usd_sum / mid_usd_cnt as f64
    } else {
        0.0
    };

    let spec = InstrumentSpec {
        tick_size,
        lot_size: sim_lot_size,
        maker_fee_bps: 8.0, // Default OKX retail VIP0
        taker_fee_bps: 10.0,
    };

    let summary = OkxTapeSummary {
        inst_id,
        tick_size,
        lot_size: sim_lot_size,
        min_order_size,
        duration_sec,
        book_updates,
        trade_prints,
        lead_ticks,
        total_events: events.len(),
        seq_gaps,
        mean_mid_usd,
        mean_spread_ticks,
        mean_spread_bps,
        p95_spread_bps,
        trade_volume_usd,
        feed_latency_p50_ms: pct_lat(0.50),
        feed_latency_p99_ms: pct_lat(0.99),
    };

    Ok((
        MarketTape {
            spec,
            initial_book_events,
            events,
            mid_timeline,
        },
        summary,
    ))
}

/// Run full paper-trading Markout analysis & OKX VIP fee-tier break-even sweep on a live OKX tape.
pub fn run_okx_paper_analysis(
    tape: &MarketTape,
    summary: OkxTapeSummary,
) -> OkxPaperAnalysis {
    // Evaluate gross microstructure edge first (0 bps fees) so we separate signal/execution quality
    // from OKX's fee schedule, then apply all 5 real OKX VIP fee tiers!
    let mut zero_fee_tape = tape.clone();
    zero_fee_tape.spec.maker_fee_bps = 0.0;
    zero_fee_tape.spec.taker_fee_bps = 0.0;

    let (train_tape, test_tape) = split_tape_walk_forward(&zero_fee_tape, 0.50);

    // Measure realistic OKX latency from the recording (or fall back to 15ms public internet WS).
    let one_way_ms = if summary.feed_latency_p50_ms >= 2.0 && summary.feed_latency_p50_ms <= 250.0 {
        summary.feed_latency_p50_ms
    } else {
        15.0
    };
    let sim_cfg = SimulatorConfig {
        mode: SimulationMode::Realistic,
        latency: LatencyProfile::scaled(one_way_ms),
        queue_cancel_ahead_ratio: 0.45,
        hidden_queue_factor: 1.0,
        seed: 2027,
    };

    // Calibrate Microprice & Ridge weights on Train half, run walk-forward optimization
    let (micro_table, weights) = calibrate_pricing_models(&train_tape, 500, 40.0);
    let opt = run_walk_forward_optimization(&train_tape, &test_tape, sim_cfg);

    // Baseline (0-fee gross) on OOS Test
    let mut base_strat = BaselineStrategy::new(
        test_tape.spec,
        FairPriceEngine::new(
            test_tape.spec,
            MicropriceTable::default(),
            MultiFactorWeights::default(),
        ),
    );
    // Size orders at ~10x sim_lot_size (= 1x OKX minSz)
    base_strat.order_qty_lots = 10;
    base_strat.min_make_edge_ticks = 0.05;
    let baseline_zero_fee = run_simulation(
        &test_tape,
        &mut base_strat,
        sim_cfg,
        Some("Baseline (0 bp Gross)"),
    )
    .report;

    // Optimized (0-fee gross) on OOS Test
    let mut opt_params = opt.best_params;
    opt_params.min_make_edge_ticks = opt_params.min_make_edge_ticks.min(0.15);
    let mut opt_zero_strat = OptimizedHftStrategy::new(
        FairPriceEngine::new(test_tape.spec, micro_table.clone(), weights),
        RiskConfig::default(),
        opt_params,
    );
    let optimized_zero_fee = run_simulation(
        &test_tape,
        &mut opt_zero_strat,
        sim_cfg,
        Some("Optimized (0 bp Gross)"),
    )
    .report;

    // Exact break-even maker fee = gross 1s markout in bps (if positive)
    let break_even_maker_fee_bps = optimized_zero_fee.avg_net_markout_1s_bps;

    // Sweep all 5 real OKX Spot fee tiers on the identical OOS Test tape!
    let mut fee_tier_sweep = Vec::with_capacity(OKX_FEE_TIERS.len());
    for tier in OKX_FEE_TIERS {
        let mut tier_tape = test_tape.clone();
        tier_tape.spec.maker_fee_bps = tier.maker_fee_bps;
        tier_tape.spec.taker_fee_bps = tier.taker_fee_bps;

        let mut strat = OptimizedHftStrategy::new(
            FairPriceEngine::new(tier_tape.spec, micro_table.clone(), weights),
            RiskConfig::default(),
            opt_params,
        );
        let rep = run_simulation(&tier_tape, &mut strat, sim_cfg, Some(tier.name)).report;
        fee_tier_sweep.push(OkxFeeTierOutcome { tier, report: rep });
    }

    let half_spread_ceiling_bps = 0.5 * summary.mean_spread_bps;
    let live_obi_1s_ic = compute_live_obi_ic(tape, 1_000);
    let lead_lag_decay = compute_lead_lag_decay(tape);

    OkxPaperAnalysis {
        summary,
        baseline_zero_fee,
        optimized_zero_fee,
        fee_tier_sweep,
        break_even_maker_fee_bps,
        half_spread_ceiling_bps,
        live_obi_1s_ic,
        lead_lag_decay,
        calibrated_weights: weights,
        best_params: opt_params,
    }
}

/// Compute cross-venue Lead-Lag IC: `corr(LeadMid_t - OkxMid_t, OkxMid_{t+τ} - OkxMid_t)`
/// across multiple horizons `[50ms, 100ms, 250ms, 500ms, 1s, 2s, 5s]` (STR-006 Ch. 3 & §5.5).
fn compute_lead_lag_decay(tape: &MarketTape) -> Vec<LeadLagDecayPoint> {
    let horizons_ms = [50u64, 100, 250, 500, 1_000, 2_000, 5_000];
    let mut book = crate::orderbook::OrderBook::with_capacity(1024);
    for ev in &tape.initial_book_events {
        book.apply_event(ev);
    }

    // Collect (ts, lead_minus_okx_ticks, okx_mid_ticks) whenever a LeadingMarketTick arrives
    let mut lead_obs: Vec<(TimestampNs, f64, f64)> = Vec::new();
    for ev in &tape.events {
        match ev.kind {
            MarketEventKind::LeadingMarketTick { lead_mid_price, .. } => {
                let bbo = book.bbo();
                if bbo.valid {
                    let lead_ticks = lead_mid_price / tape.spec.tick_size;
                    let okx_mid = bbo.mid_ticks();
                    let diff = lead_ticks - okx_mid;
                    if diff.abs() < 10_000.0 {
                        lead_obs.push((ev.exchange_ts, diff, okx_mid));
                    }
                }
            }
            _ => book.apply_event(&ev.kind),
        }
    }

    if lead_obs.len() < 10 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(horizons_ms.len());
    for &h_ms in &horizons_ms {
        let h_ns = h_ms * 1_000_000;
        let mut xs = Vec::with_capacity(lead_obs.len());
        let mut ys = Vec::with_capacity(lead_obs.len());
        for &(ts, diff, okx_mid) in &lead_obs {
            let target = ts.saturating_add(h_ns);
            let pos = tape.mid_timeline.partition_point(|&(t, _)| t < target);
            if pos < tape.mid_timeline.len() {
                xs.push(diff);
                ys.push(tape.mid_timeline[pos].1 - okx_mid);
            }
        }
        let n = xs.len();
        let ic = if n >= 10 {
            let mx = xs.iter().sum::<f64>() / n as f64;
            let my = ys.iter().sum::<f64>() / n as f64;
            let mut num = 0.0;
            let mut dx = 0.0;
            let mut dy = 0.0;
            for i in 0..n {
                let a = xs[i] - mx;
                let b = ys[i] - my;
                num += a * b;
                dx += a * a;
                dy += b * b;
            }
            let d = (dx * dy).sqrt();
            if d > 1e-12 {
                (num / d).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        out.push(LeadLagDecayPoint {
            horizon_ms: h_ms,
            ic,
            sample_count: n,
        });
    }
    out
}

/// Measure empirical Pearson correlation between top-of-book OBI and forward mid-price change
/// over `horizon_ms` directly on a live recorded `MarketTape`.
fn compute_live_obi_ic(tape: &MarketTape, horizon_ms: u64) -> f64 {
    let mut book = crate::orderbook::OrderBook::with_capacity(1024);
    for ev in &tape.initial_book_events {
        book.apply_event(ev);
    }
    let horizon_ns = horizon_ms * 1_000_000;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for ev in &tape.events {
        book.apply_event(&ev.kind);
        let bbo = book.bbo();
        if !bbo.valid {
            continue;
        }
        let target_ts = ev.exchange_ts.saturating_add(horizon_ns);
        let pos = tape.mid_timeline.partition_point(|&(t, _)| t < target_ts);
        if pos >= tape.mid_timeline.len() {
            continue;
        }
        let fut = tape.mid_timeline[pos].1;
        xs.push(bbo.obi());
        ys.push(fut - bbo.mid_ticks());
    }
    let n = xs.len();
    if n < 10 {
        return 0.0;
    }
    let mx = xs.iter().sum::<f64>() / n as f64;
    let my = ys.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for i in 0..n {
        let a = xs[i] - mx;
        let b = ys[i] - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    let denom = (dx * dy).sqrt();
    if denom > 1e-12 {
        (num / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn classify_regime(ewma_abs_dmid: f64) -> VolRegime {
    if ewma_abs_dmid < 0.15 {
        VolRegime::Low
    } else if ewma_abs_dmid < 0.50 {
        VolRegime::Normal
    } else if ewma_abs_dmid < 1.25 {
        VolRegime::High
    } else {
        VolRegime::Extreme
    }
}

// ============================================================================
// Minimal Zero-Dependency JSON Field Extractors (for OKX v5 JSONL)
// ============================================================================

fn find_key_value_start<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{}\":", key);
    let idx = json.find(&needle)?;
    Some(json[idx + needle.len()..].trim_start())
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let rest = find_key_value_start(json, key)?;
    if !rest.starts_with('"') {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find('"')?;
    Some(inner[..end].to_string())
}

fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let rest = find_key_value_start(json, key)?;
    let trimmed = rest.trim_start_matches('"');
    let end = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    trimmed[..end].parse::<u64>().ok()
}

fn extract_json_i64(json: &str, key: &str) -> Option<i64> {
    let rest = find_key_value_start(json, key)?;
    let trimmed = rest.trim_start_matches('"');
    let end = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(trimmed.len());
    trimmed[..end].parse::<i64>().ok()
}

/// Parse `"bids":[["0.04607","1250.5"],["0.04606","3000"]]` into `Vec<(price, qty)>`.
fn extract_level_pairs(json: &str, key: &str) -> Vec<(f64, f64)> {
    let Some(rest) = find_key_value_start(json, key) else {
        return Vec::new();
    };
    if !rest.starts_with('[') {
        return Vec::new();
    }
    // Find matching outer `]` (nested depth == 0)
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    let mut end_idx = bytes.len();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = i;
                    break;
                }
            }
            _ => {}
        }
    }
    let slice = &rest[1..end_idx];
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(open_rel) = slice[cursor..].find('[') {
        let start = cursor + open_rel + 1;
        let Some(close_rel) = slice[start..].find(']') else {
            break;
        };
        let entry = &slice[start..start + close_rel];
        let mut parts = entry.split(',');
        if let (Some(p_raw), Some(q_raw)) = (parts.next(), parts.next()) {
            let p_str = p_raw.trim().trim_matches('"');
            let q_str = q_raw.trim().trim_matches('"');
            if let (Ok(p), Ok(q)) = (p_str.parse::<f64>(), q_str.parse::<f64>()) {
                out.push((p, q));
            }
        }
        cursor = start + close_rel + 1;
    }
    out
}
