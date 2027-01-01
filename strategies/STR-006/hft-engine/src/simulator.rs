//! Full Event-Driven Exchange & Latency Simulator + Calibration Loop
//! (STR-006 Chapters 11 & 12).
//!
//! Features:
//! - Deterministic discrete-event priority queue (`BinaryHeap<Reverse<SimEvent>>`)
//! - 4-component realistic latency chain (`L_feed + L_processing + L_order + L_matching`, plus `L_report`)
//!   with heavy-tailed log-normal jitter
//! - Both `Naive` mode (zero latency, instant fill on touch, front-of-queue, instant cancel)
//!   and `Realistic` mode (FIFO `qty_ahead` consumption, partial fills, cancel-in-flight fills -> CancelReject!)
//! - Realistic synthetic microstructure tape generator with volatility regimes, external leading
//!   venue, uninformed noise trades, and toxic informed directional sweeps
//! - Section 12.4 Simulator Credibility Calibration (`RECORD -> SIMULATE -> MEASURE -> CALIBRATE`)

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use crate::feed::{ArbiterAction, DualFeedArbiter};
use crate::metrics::{
    build_performance_report, resolve_fill_markouts, FillRecord, PerformanceReport,
};
use crate::order_manager::OrderManager;
use crate::orderbook::OrderBook;
use crate::strategy::{HftStrategy, StrategyContext};
use crate::types::{
    ExecReport, ExecReportKind, FeedLine, InstrumentSpec, MarketEventKind, MarketPacket,
    OrderCommand, OrderId, OrderType, PriceTicks, QtyLots, Rng, SeqNum, Side, TimestampNs,
    VolRegime,
};

/// 4-component latency profile (STR-006 Section 11.3).
#[derive(Debug, Clone, Copy)]
pub struct LatencyProfile {
    pub feed_a_median_ns: f64,
    pub feed_b_median_ns: f64,
    pub processing_median_ns: f64,
    pub order_wire_median_ns: f64,
    pub matching_engine_median_ns: f64,
    pub report_wire_median_ns: f64,
    /// Log-normal tail sigma (0.0 = deterministic, 0.35 = realistic network jitter).
    pub jitter_sigma: f64,
    /// Probability that a single feed line drops a packet (dual-feed resilience test).
    pub feed_drop_prob: f64,
}

impl LatencyProfile {
    /// Naive zero-latency assumption (STR-006 Section 11 anti-pattern).
    pub fn zero() -> Self {
        Self {
            feed_a_median_ns: 0.0,
            feed_b_median_ns: 0.0,
            processing_median_ns: 0.0,
            order_wire_median_ns: 0.0,
            matching_engine_median_ns: 0.0,
            report_wire_median_ns: 0.0,
            jitter_sigma: 0.0,
            feed_drop_prob: 0.0,
        }
    }

    /// Realistic co-located / nearby crypto HFT profile (~3ms feed, 0.1ms proc, 2.8ms order, 0.1ms match).
    /// Matches the exact STR-006 Section 11.3 numerical example (6ms market-to-exchange, 9ms ack)!
    pub fn realistic_str006() -> Self {
        Self {
            feed_a_median_ns: 3_000_000.0,
            feed_b_median_ns: 3_300_000.0,
            processing_median_ns: 100_000.0,
            order_wire_median_ns: 2_800_000.0,
            matching_engine_median_ns: 100_000.0,
            report_wire_median_ns: 2_900_000.0,
            jitter_sigma: 0.25,
            feed_drop_prob: 0.0005,
        }
    }

    /// Scale all network latencies uniformly (for latency-sensitivity sweeps in Chapter 3 & 14).
    pub fn scaled(base_one_way_ms: f64) -> Self {
        let one_way_ns = base_one_way_ms * 1_000_000.0;
        Self {
            feed_a_median_ns: one_way_ns,
            feed_b_median_ns: one_way_ns * 1.12,
            processing_median_ns: (one_way_ns * 0.04).clamp(15_000.0, 200_000.0),
            order_wire_median_ns: one_way_ns * 0.95,
            matching_engine_median_ns: 80_000.0,
            report_wire_median_ns: one_way_ns,
            jitter_sigma: 0.22,
            feed_drop_prob: 0.0002,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulationMode {
    /// Naive backtest: zero latency, front-of-queue, instant fill on touch, instant cancel.
    Naive,
    /// Full event-driven realistic simulator: FIFO queue, partial fills, latency & cancel-in-flight races.
    Realistic,
}

#[derive(Debug, Clone, Copy)]
pub struct SimulatorConfig {
    pub mode: SimulationMode,
    pub latency: LatencyProfile,
    /// Fraction of cancellations at our level assumed to occur ahead of our queue position [0, 1].
    /// Tunable parameter in the Section 12.4 Calibration Loop!
    pub queue_cancel_ahead_ratio: f64,
    /// Additional adverse price slip probability on cancel-in-flight races / hidden liquidity.
    pub hidden_queue_factor: f64,
    pub seed: u64,
}

impl SimulatorConfig {
    pub fn realistic(seed: u64) -> Self {
        Self {
            mode: SimulationMode::Realistic,
            latency: LatencyProfile::realistic_str006(),
            queue_cancel_ahead_ratio: 0.45,
            hidden_queue_factor: 1.0,
            seed,
        }
    }

    pub fn naive(seed: u64) -> Self {
        Self {
            mode: SimulationMode::Naive,
            latency: LatencyProfile::zero(),
            queue_cancel_ahead_ratio: 1.0,
            hidden_queue_factor: 0.0,
            seed,
        }
    }
}

/// Recorded historical market event on exchange clock (input to replay).
#[derive(Debug, Clone, Copy)]
pub struct TapeEvent {
    pub seq: SeqNum,
    pub exchange_ts: TimestampNs,
    pub kind: MarketEventKind,
    pub regime: VolRegime,
}

/// Complete replayable market tape.
#[derive(Debug, Clone)]
pub struct MarketTape {
    pub spec: InstrumentSpec,
    pub initial_book_events: Vec<MarketEventKind>,
    pub events: Vec<TapeEvent>,
    /// True exchange mid-price timeline `(exchange_ts, mid_ticks)` for exact Markout evaluation.
    pub mid_timeline: Vec<(TimestampNs, f64)>,
}

/// Generate a rich, deterministic synthetic microstructure tape featuring:
/// - Latent efficient price with regime-switching volatility (Low / Normal / High / Extreme)
/// - Leading external market price that leads local order book by ~10–35ms (genuine lead-lag & adverse selection!)
/// - Uninformed noise market orders + toxic informed sweeps that hit stale quotes
/// - Multi-level L3 order book replenishment & cancellations
pub fn generate_synthetic_tape(
    spec: InstrumentSpec,
    num_events: usize,
    seed: u64,
) -> MarketTape {
    let mut rng = Rng::from_seed(seed);
    let mut next_oid: OrderId = 1;
    let mut book = OrderBook::with_capacity(4096);

    let mut efficient_price_ticks = 20_000.0_f64;
    let mut local_anchor_ticks = 20_000.0_f64;
    let mut ts: TimestampNs = 1_000_000_000; // Start at t = 1.0s

    // Populate initial 6-level deep L3 book with multiple orders per level.
    let mut initial_book_events = Vec::new();
    let mut active_orders: Vec<(OrderId, Side, PriceTicks, QtyLots)> = Vec::new();

    for lvl in 1..=6i64 {
        for _ in 0..3 {
            let b_px = 20_000 - lvl;
            let b_qty = 12 + (rng.next_u64() % 25) as QtyLots;
            let b_id = next_oid;
            next_oid += 1;
            let ev_b = MarketEventKind::Add {
                order_id: b_id,
                side: Side::Bid,
                price: b_px,
                qty: b_qty,
            };
            book.apply_event(&ev_b);
            initial_book_events.push(ev_b);
            active_orders.push((b_id, Side::Bid, b_px, b_qty));

            let a_px = 20_000 + lvl;
            let a_qty = 12 + (rng.next_u64() % 25) as QtyLots;
            let a_id = next_oid;
            next_oid += 1;
            let ev_a = MarketEventKind::Add {
                order_id: a_id,
                side: Side::Ask,
                price: a_px,
                qty: a_qty,
            };
            book.apply_event(&ev_a);
            initial_book_events.push(ev_a);
            active_orders.push((a_id, Side::Ask, a_px, a_qty));
        }
    }

    let mut events = Vec::with_capacity(num_events);
    let mut mid_timeline = Vec::with_capacity(num_events / 2 + 16);
    let mut seq: SeqNum = 1;
    let mut regime = VolRegime::Normal;
    let mut regime_remaining = 350usize;
    let mut informed_burst_dir: i64 = 0;
    let mut informed_burst_left: usize = 0;

    if book.bbo().valid {
        mid_timeline.push((ts, book.bbo().mid_ticks()));
    }

    for _step in 0..num_events {
        // Cycle stochastically through all 4 regimes (Low / Normal / High / Extreme)
        // so both Train and Out-of-Sample Test contain rich regime diversity.
        if regime_remaining == 0 {
            let u = rng.next_f64();
            regime = if u < 0.25 {
                VolRegime::Low
            } else if u < 0.60 {
                VolRegime::Normal
            } else if u < 0.85 {
                VolRegime::High
            } else {
                VolRegime::Extreme
            };
            regime_remaining = 300 + (rng.next_u64() % 450) as usize;
        }
        regime_remaining -= 1;

        let (vol_per_step, mean_dt_ms, burst_prob, target_half_spread) = match regime {
            VolRegime::Low => (0.09, 14.0, 0.008, 1i64),
            VolRegime::Normal => (0.18, 10.0, 0.018, 1i64),
            VolRegime::High => (0.42, 6.5, 0.040, 2i64),
            VolRegime::Extreme => (0.85, 4.0, 0.075, 3i64),
        };

        let dt_ns = (rng.next_exp(1.0 / mean_dt_ms).clamp(0.4, 55.0) * 1_000_000.0) as u64;
        ts += dt_ns;

        // Start or continue an informed directional shock (genuine adverse selection!).
        if informed_burst_left == 0 && rng.next_f64() < burst_prob {
            informed_burst_dir = if rng.next_f64() < 0.5 { 1 } else { -1 };
            informed_burst_left = 4 + (rng.next_u64() % 7) as usize;
        }

        let shock = if informed_burst_left > 0 {
            informed_burst_left -= 1;
            informed_burst_dir as f64 * vol_per_step * 1.55
        } else {
            rng.next_normal() * vol_per_step
        };

        efficient_price_ticks += shock;
        // Local anchor tracks efficient price with short market-maker adjustment lag.
        local_anchor_ticks += 0.28 * (efficient_price_ticks - local_anchor_ticks);

        let bbo = book.bbo();
        let need_replenish = !bbo.valid || active_orders.len() < 24;
        let roll = rng.next_f64();

        // 0. If BBO is stale/crossed relative to efficient price, informed takers sweep it immediately!
        if bbo.valid {
            let stale_bid = (bbo.bid_price as f64) > efficient_price_ticks + 0.6;
            let stale_ask = (bbo.ask_price as f64) < efficient_price_ticks - 0.6;
            if stale_bid || stale_ask {
                let (aggressor, target_side) = if stale_bid {
                    (Side::Ask, Side::Bid)
                } else {
                    (Side::Bid, Side::Ask)
                };
                if let Some(front) = book.best_front_order(target_side) {
                    let kind = MarketEventKind::Execute {
                        order_id: front.order_id,
                        aggressor,
                        price: front.price,
                        qty: front.qty,
                    };
                    book.apply_event(&kind);
                    events.push(TapeEvent {
                        seq,
                        exchange_ts: ts,
                        kind,
                        regime,
                    });
                    seq += 1;
                    if book.bbo().valid {
                        mid_timeline.push((ts, book.bbo().mid_ticks()));
                    }
                    continue;
                }
            }
        }

        // 1. Emit leading external market update (~15% of events)
        if !need_replenish && roll < 0.15 {
            let lead_px = (efficient_price_ticks + rng.next_normal() * 0.15) * spec.tick_size;
            let kind = MarketEventKind::LeadingMarketTick {
                lead_mid_price: lead_px,
                regime,
            };
            events.push(TapeEvent {
                seq,
                exchange_ts: ts,
                kind,
                regime,
            });
            seq += 1;
            continue;
        }

        // 2. Aggressive market execution (~33% of events): mix of noise takers & informed sweeps
        let mispricing = efficient_price_ticks
            - if bbo.valid {
                bbo.mid_ticks()
            } else {
                local_anchor_ticks
            };
        if !need_replenish && roll < 0.48 && bbo.valid {
            let is_informed = mispricing.abs() > 0.70 || informed_burst_left > 0;
            let aggressor = if is_informed {
                if mispricing >= 0.0 {
                    Side::Bid
                } else {
                    Side::Ask
                }
            } else if rng.next_f64() < 0.5 {
                Side::Bid
            } else {
                Side::Ask
            };

            let target_side = aggressor.opposite();
            if let Some(front) = book.best_front_order(target_side) {
                let desired_qty = if is_informed {
                    (22 + (rng.next_u64() % 42) as QtyLots).min(front.qty)
                } else {
                    (6 + (rng.next_u64() % 14) as QtyLots).min(front.qty)
                };
                let kind = MarketEventKind::Execute {
                    order_id: front.order_id,
                    aggressor,
                    price: front.price,
                    qty: desired_qty,
                };
                book.apply_event(&kind);
                events.push(TapeEvent {
                    seq,
                    exchange_ts: ts,
                    kind,
                    regime,
                });
                seq += 1;

                if book.bbo().valid {
                    mid_timeline.push((ts, book.bbo().mid_ticks()));
                }
                continue;
            }
        }

        // 3. Cancel stale resting orders (~18% of events)
        if !need_replenish && roll < 0.66 && active_orders.len() > 24 {
            let pick = (rng.next_u64() as usize) % active_orders.len();
            let (oid, side, px, qty_orig) = active_orders.swap_remove(pick);
            let stale = (px as f64 - efficient_price_ticks).abs() > 3.5
                || (side == Side::Bid && (px as f64) > efficient_price_ticks - 0.3)
                || (side == Side::Ask && (px as f64) < efficient_price_ticks + 0.3);
            if stale || rng.next_f64() < 0.55 {
                let kind = MarketEventKind::Delete { order_id: oid };
                book.apply_event(&kind);
                events.push(TapeEvent {
                    seq,
                    exchange_ts: ts,
                    kind,
                    regime,
                });
                seq += 1;
                if book.bbo().valid {
                    mid_timeline.push((ts, book.bbo().mid_ticks()));
                }
                continue;
            } else {
                active_orders.push((oid, side, px, qty_orig));
            }
        }

        // 4. Add fresh passive limit liquidity anchored around local_anchor_ticks (~34% + replenishment)
        let side = if !bbo.valid {
            if book.best_bid().is_none() {
                Side::Bid
            } else {
                Side::Ask
            }
        } else if bbo.bid_qty < 12 {
            Side::Bid
        } else if bbo.ask_qty < 12 {
            Side::Ask
        } else if rng.next_f64() < 0.5 {
            Side::Bid
        } else {
            Side::Ask
        };

        let level_offset = target_half_spread + (rng.next_u64() % 3) as PriceTicks;
        let anchor = local_anchor_ticks.round() as PriceTicks;
        let mut px = match side {
            Side::Bid => anchor - level_offset,
            Side::Ask => anchor + level_offset,
        };
        match side {
            Side::Bid => {
                if let Some((ap, _)) = book.best_ask() {
                    if bbo.valid && bbo.spread_ticks() > target_half_spread * 2 + 2 {
                        px = (bbo.bid_price + 1).min(ap - 1);
                    } else {
                        px = px.min(ap - 1);
                    }
                }
            }
            Side::Ask => {
                if let Some((bp, _)) = book.best_bid() {
                    if bbo.valid && bbo.spread_ticks() > target_half_spread * 2 + 2 {
                        px = (bbo.ask_price - 1).max(bp + 1);
                    } else {
                        px = px.max(bp + 1);
                    }
                }
            }
        }
        let qty = 10 + (rng.next_u64() % 24) as QtyLots;
        let oid = next_oid;
        next_oid += 1;
        let kind = MarketEventKind::Add {
            order_id: oid,
            side,
            price: px,
            qty,
        };
        book.apply_event(&kind);
        active_orders.push((oid, side, px, qty));
        if active_orders.len() > 600 {
            active_orders.swap_remove(0);
        }
        events.push(TapeEvent {
            seq,
            exchange_ts: ts,
            kind,
            regime,
        });
        seq += 1;
        if book.bbo().valid {
            mid_timeline.push((ts, book.bbo().mid_ticks()));
        }
    }

    MarketTape {
        spec,
        initial_book_events,
        events,
        mid_timeline,
    }
}

/// Slice a `MarketTape` into `[Train, Test]` segments for strict walk-forward validation.
pub fn split_tape_walk_forward(tape: &MarketTape, train_fraction: f64) -> (MarketTape, MarketTape) {
    let split_idx = ((tape.events.len() as f64) * train_fraction.clamp(0.2, 0.85)) as usize;
    let split_ts = tape
        .events
        .get(split_idx)
        .map(|e| e.exchange_ts)
        .unwrap_or(0);

    // Reconstruct exact L3 book state (preserving all real OrderIds and FIFO order!) at split_idx.
    let mut book = OrderBook::with_capacity(4096);
    for ev in &tape.initial_book_events {
        book.apply_event(ev);
    }
    for ev in &tape.events[..split_idx] {
        book.apply_event(&ev.kind);
    }
    let test_init = book.export_all_orders();

    let train_events = tape.events[..split_idx].to_vec();
    let mut test_events = tape.events[split_idx..].to_vec();
    for (i, ev) in test_events.iter_mut().enumerate() {
        ev.seq = (i + 1) as SeqNum;
    }

    let train_mids: Vec<_> = tape
        .mid_timeline
        .iter()
        .copied()
        .filter(|&(t, _)| t <= split_ts)
        .collect();
    let test_mids: Vec<_> = tape
        .mid_timeline
        .iter()
        .copied()
        .filter(|&(t, _)| t >= split_ts)
        .collect();

    (
        MarketTape {
            spec: tape.spec,
            initial_book_events: tape.initial_book_events.clone(),
            events: train_events,
            mid_timeline: train_mids,
        },
        MarketTape {
            spec: tape.spec,
            initial_book_events: test_init,
            events: test_events,
            mid_timeline: test_mids,
        },
    )
}

// ============================================================================
// Discrete-Event Simulator Core
// ============================================================================

#[derive(Debug, Clone)]
enum SimEventPayload {
    /// Exchange market event occurs on the exchange matching engine.
    ExchangeMarketEvent(TapeEvent),
    /// Market packet arrives at our local NIC (Feed A or Feed B).
    LocalMarketPacket(MarketPacket),
    /// Strategy submits a new order (arrives at exchange after `L_order + L_matching`).
    ExchangeOrderArrival {
        client_id: OrderId,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
        order_type: OrderType,
    },
    /// Strategy sends a cancel request (arrives at exchange after `L_order + L_matching`).
    ExchangeCancelArrival { client_id: OrderId },
    /// Execution report arrives back at our local gateway.
    LocalExecReport(ExecReport),
}

#[derive(Debug, Clone)]
struct SimEvent {
    ts: TimestampNs,
    tie_breaker: u64,
    payload: SimEventPayload,
}

impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.ts == other.ts && self.tie_breaker == other.tie_breaker
    }
}
impl Eq for SimEvent {}

impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ts
            .cmp(&other.ts)
            .then_with(|| self.tie_breaker.cmp(&other.tie_breaker))
    }
}

/// Strategy order currently resting on the simulated exchange matching engine.
#[derive(Debug, Clone, Copy)]
struct ExchangeStrategyOrder {
    side: Side,
    price: PriceTicks,
    remaining_qty: QtyLots,
    queue_ahead: QtyLots,
}

/// Complete simulation output including fills, report, and raw telemetry.
#[derive(Debug, Clone)]
pub struct SimulationOutput {
    pub report: PerformanceReport,
    pub fills: Vec<FillRecord>,
    pub wall_clock_ms: f64,
    pub events_processed: u64,
}

/// Run a full event-driven simulation of `strategy` on `tape` under `sim_cfg`.
pub fn run_simulation<S: HftStrategy>(
    tape: &MarketTape,
    strategy: &mut S,
    sim_cfg: SimulatorConfig,
    run_label: Option<&str>,
) -> SimulationOutput {
    let wall_start = Instant::now();
    let mut rng = Rng::from_seed(sim_cfg.seed);
    let mut queue: BinaryHeap<Reverse<SimEvent>> = BinaryHeap::with_capacity(tape.events.len() + 256);
    let mut tie_seq: u64 = 0;

    let mut push_ev = |q: &mut BinaryHeap<Reverse<SimEvent>>, ts: TimestampNs, payload: SimEventPayload| {
        tie_seq += 1;
        q.push(Reverse(SimEvent {
            ts,
            tie_breaker: tie_seq,
            payload,
        }));
    };

    // Exchange-side true order book & strategy-side local order book
    let mut exchange_book = OrderBook::with_capacity(4096);
    let mut local_book = OrderBook::with_capacity(4096);
    for ev in &tape.initial_book_events {
        exchange_book.apply_event(ev);
        local_book.apply_event(ev);
    }

    // Seed all tape events into the exchange event queue.
    for &tev in &tape.events {
        push_ev(&mut queue, tev.exchange_ts, SimEventPayload::ExchangeMarketEvent(tev));
    }

    let mut arbiter = DualFeedArbiter::new(1, 64);
    let mut om = OrderManager::new();
    let mut exchange_orders: HashMap<OrderId, ExchangeStrategyOrder> = HashMap::new();
    let mut fills: Vec<FillRecord> = Vec::new();
    let mut tick_to_trade_ns: Vec<u64> = Vec::new();
    let mut cmd_buf: Vec<OrderCommand> = Vec::with_capacity(8);

    let mut current_regime = VolRegime::Normal;
    let mut last_local_market_ts: TimestampNs = 0;
    let mut peak_pnl: f64 = 0.0;
    let mut max_drawdown: f64 = 0.0;
    let mut max_abs_inv: QtyLots = 0;
    let mut events_processed: u64 = 0;

    while let Some(Reverse(ev)) = queue.pop() {
        events_processed += 1;
        let now = ev.ts;

        match ev.payload {
            SimEventPayload::ExchangeMarketEvent(tev) => {
                current_regime = tev.regime;
                let prev_level_qty_info = match tev.kind {
                    MarketEventKind::Delete { .. } | MarketEventKind::Cancel { .. } => {
                        let bbo = exchange_book.bbo();
                        Some((bbo.bid_price, bbo.bid_qty, bbo.ask_price, bbo.ask_qty))
                    }
                    _ => None,
                };

                // 1. Update exchange true order book
                exchange_book.apply_event(&tev.kind);
                let ex_bbo = exchange_book.bbo();

                // 2. Match resting strategy orders on the exchange (FIFO queue & price-cross logic)
                let order_ids: Vec<OrderId> = exchange_orders.keys().copied().collect();
                for cid in order_ids {
                    let Some(mut exo) = exchange_orders.get(&cid).copied() else {
                        continue;
                    };

                    let mut fill_qty: QtyLots = 0;

                    match sim_cfg.mode {
                        SimulationMode::Naive => {
                            // Naive mode (Section 11 anti-pattern): instant fill on any price touch!
                            if ex_bbo.valid {
                                let touched = match exo.side {
                                    Side::Bid => ex_bbo.ask_price <= exo.price || ex_bbo.bid_price < exo.price,
                                    Side::Ask => ex_bbo.bid_price >= exo.price || ex_bbo.ask_price > exo.price,
                                };
                                if touched {
                                    fill_qty = exo.remaining_qty;
                                } else if let MarketEventKind::Execute { price, qty, aggressor, .. } = tev.kind {
                                    if aggressor == exo.side.opposite() && price == exo.price {
                                        fill_qty = qty.min(exo.remaining_qty);
                                    }
                                }
                            }
                        }
                        SimulationMode::Realistic => {
                            // Realistic FIFO queue & price-through matching:
                            // (a) If market trades through our level strictly, we are filled!
                            if ex_bbo.valid {
                                let traded_through = match exo.side {
                                    Side::Bid => ex_bbo.ask_price <= exo.price,
                                    Side::Ask => ex_bbo.bid_price >= exo.price,
                                };
                                if traded_through {
                                    exo.queue_ahead = 0;
                                    fill_qty = exo.remaining_qty;
                                }
                            }
                            // (b) Trade at our exact price level consumes `queue_ahead` first!
                            if fill_qty == 0 {
                                if let MarketEventKind::Execute {
                                    aggressor,
                                    price,
                                    qty,
                                    ..
                                } = tev.kind
                                {
                                    let hits_our_side = aggressor == exo.side.opposite();
                                    let price_hits = match exo.side {
                                        Side::Bid => price <= exo.price,
                                        Side::Ask => price >= exo.price,
                                    };
                                    if hits_our_side && price_hits {
                                        if price != exo.price {
                                            // Strictly through our price
                                            exo.queue_ahead = 0;
                                            fill_qty = qty.min(exo.remaining_qty);
                                        } else if qty > exo.queue_ahead {
                                            let spill = qty - exo.queue_ahead;
                                            exo.queue_ahead = 0;
                                            fill_qty = spill.min(exo.remaining_qty);
                                        } else {
                                            exo.queue_ahead -= qty;
                                        }
                                    }
                                }
                            }
                            // (c) Cancellations at our level probabilistically advance our queue position.
                            if fill_qty == 0 {
                                if let Some((bp, bq, ap, aq)) = prev_level_qty_info {
                                    if exo.side == Side::Bid && exo.price == bp {
                                        let new_q = exchange_book.level_qty(Side::Bid, bp);
                                        let drop = (bq - new_q).max(0);
                                        if drop > 0 {
                                            let ahead_drop = (drop as f64 * sim_cfg.queue_cancel_ahead_ratio).round() as QtyLots;
                                            exo.queue_ahead = (exo.queue_ahead - ahead_drop).max(0).min(new_q);
                                        }
                                    } else if exo.side == Side::Ask && exo.price == ap {
                                        let new_q = exchange_book.level_qty(Side::Ask, ap);
                                        let drop = (aq - new_q).max(0);
                                        if drop > 0 {
                                            let ahead_drop = (drop as f64 * sim_cfg.queue_cancel_ahead_ratio).round() as QtyLots;
                                            exo.queue_ahead = (exo.queue_ahead - ahead_drop).max(0).min(new_q);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if fill_qty > 0 {
                        exo.remaining_qty -= fill_qty;
                        let is_full = exo.remaining_qty <= 0;
                        let report_lat = if sim_cfg.mode == SimulationMode::Naive {
                            0
                        } else {
                            rng.next_lognormal_ns(
                                sim_cfg.latency.report_wire_median_ns,
                                sim_cfg.latency.jitter_sigma,
                            )
                        };
                        let kind = if is_full {
                            exchange_orders.remove(&cid);
                            ExecReportKind::FullFill {
                                fill_price: exo.price,
                                fill_qty,
                                is_maker: true,
                            }
                        } else {
                            exchange_orders.insert(cid, exo);
                            ExecReportKind::PartialFill {
                                fill_price: exo.price,
                                fill_qty,
                                remaining_qty: exo.remaining_qty,
                                is_maker: true,
                            }
                        };

                        push_ev(
                            &mut queue,
                            now + report_lat,
                            SimEventPayload::LocalExecReport(ExecReport {
                                client_id: cid,
                                exchange_ts: now,
                                local_recv_ts: now + report_lat,
                                kind,
                            }),
                        );
                    } else {
                        exchange_orders.insert(cid, exo);
                    }
                }

                // 3. Dispatch packet over Dual Feed A & Feed B (with jitter and rare drops)
                if sim_cfg.mode == SimulationMode::Naive {
                    push_ev(
                        &mut queue,
                        now,
                        SimEventPayload::LocalMarketPacket(MarketPacket {
                            seq: tev.seq,
                            feed: FeedLine::FeedA,
                            exchange_ts: now,
                            local_recv_ts: now,
                            kind: tev.kind,
                        }),
                    );
                } else {
                    if rng.next_f64() >= sim_cfg.latency.feed_drop_prob {
                        let lat_a = rng.next_lognormal_ns(
                            sim_cfg.latency.feed_a_median_ns,
                            sim_cfg.latency.jitter_sigma,
                        );
                        push_ev(
                            &mut queue,
                            now + lat_a,
                            SimEventPayload::LocalMarketPacket(MarketPacket {
                                seq: tev.seq,
                                feed: FeedLine::FeedA,
                                exchange_ts: now,
                                local_recv_ts: now + lat_a,
                                kind: tev.kind,
                            }),
                        );
                    }
                    if rng.next_f64() >= sim_cfg.latency.feed_drop_prob {
                        let lat_b = rng.next_lognormal_ns(
                            sim_cfg.latency.feed_b_median_ns,
                            sim_cfg.latency.jitter_sigma,
                        );
                        push_ev(
                            &mut queue,
                            now + lat_b,
                            SimEventPayload::LocalMarketPacket(MarketPacket {
                                seq: tev.seq,
                                feed: FeedLine::FeedB,
                                exchange_ts: now,
                                local_recv_ts: now + lat_b,
                                kind: tev.kind,
                            }),
                        );
                    }
                }
            }

            SimEventPayload::LocalMarketPacket(pkt) => {
                let action = arbiter.on_packet(pkt);
                match action {
                    ArbiterAction::Duplicate => {}
                    ArbiterAction::InvalidateBook { .. } => {
                        local_book.invalidate();
                        // Trigger strategy so it pulls resting quotes while book is invalid.
                        cmd_buf.clear();
                        let mut ctx = StrategyContext {
                            now_ts: now,
                            last_market_ts: last_local_market_ts,
                            spec: tape.spec,
                            book: &local_book,
                            order_manager: &mut om,
                        };
                        strategy.on_market_event(&mut ctx, &pkt.kind, &mut cmd_buf);
                        schedule_commands(
                            &cmd_buf,
                            now,
                            &sim_cfg,
                            &mut rng,
                            &mut queue,
                            &mut push_ev,
                        );
                    }
                    ArbiterAction::Apply(pkts) => {
                        local_book.valid = true;
                        for ready_pkt in pkts {
                            last_local_market_ts = now;
                            local_book.apply_event(&ready_pkt.kind);

                            let t0 = Instant::now();
                            cmd_buf.clear();
                            let mut ctx = StrategyContext {
                                now_ts: now,
                                last_market_ts: last_local_market_ts,
                                spec: tape.spec,
                                book: &local_book,
                                order_manager: &mut om,
                            };
                            strategy.on_market_event(&mut ctx, &ready_pkt.kind, &mut cmd_buf);
                            let proc_ns = t0.elapsed().as_nanos() as u64;
                            tick_to_trade_ns.push(proc_ns);

                            schedule_commands(
                                &cmd_buf,
                                now,
                                &sim_cfg,
                                &mut rng,
                                &mut queue,
                                &mut push_ev,
                            );
                        }
                    }
                }
            }

            SimEventPayload::ExchangeOrderArrival {
                client_id,
                side,
                price,
                qty,
                order_type,
            } => {
                let ex_bbo = exchange_book.bbo();
                let report_lat = if sim_cfg.mode == SimulationMode::Naive {
                    0
                } else {
                    rng.next_lognormal_ns(
                        sim_cfg.latency.report_wire_median_ns,
                        sim_cfg.latency.jitter_sigma,
                    )
                };

                if !ex_bbo.valid {
                    push_ev(
                        &mut queue,
                        now + report_lat,
                        SimEventPayload::LocalExecReport(ExecReport {
                            client_id,
                            exchange_ts: now,
                            local_recv_ts: now + report_lat,
                            kind: ExecReportKind::Reject { reason_code: 1 },
                        }),
                    );
                    continue;
                }

                match order_type {
                    OrderType::PostOnlyLimit => {
                        let crosses = match side {
                            Side::Bid => price >= ex_bbo.ask_price,
                            Side::Ask => price <= ex_bbo.bid_price,
                        };
                        if crosses {
                            // Post-Only reject when market moved across our limit price while order was in flight!
                            push_ev(
                                &mut queue,
                                now + report_lat,
                                SimEventPayload::LocalExecReport(ExecReport {
                                    client_id,
                                    exchange_ts: now,
                                    local_recv_ts: now + report_lat,
                                    kind: ExecReportKind::Reject { reason_code: 2 },
                                }),
                            );
                        } else {
                            let raw_ahead = exchange_book.level_qty(side, price);
                            let queue_ahead = if sim_cfg.mode == SimulationMode::Naive {
                                0
                            } else {
                                ((raw_ahead as f64) * sim_cfg.hidden_queue_factor).round() as QtyLots
                            };
                            exchange_orders.insert(
                                client_id,
                                ExchangeStrategyOrder {
                                    side,
                                    price,
                                    remaining_qty: qty,
                                    queue_ahead,
                                },
                            );
                            push_ev(
                                &mut queue,
                                now + report_lat,
                                SimEventPayload::LocalExecReport(ExecReport {
                                    client_id,
                                    exchange_ts: now,
                                    local_recv_ts: now + report_lat,
                                    kind: ExecReportKind::OrderAck {
                                        price,
                                        qty,
                                        initial_queue_ahead: queue_ahead,
                                    },
                                }),
                            );
                        }
                    }
                    OrderType::ImmediateOrCancel => {
                        let (filled, avg_px) = exchange_book.simulate_sweep(side, qty, price);
                        if filled > 0 {
                            let fill_px = avg_px.round() as PriceTicks;
                            let kind = if filled >= qty {
                                ExecReportKind::FullFill {
                                    fill_price: fill_px,
                                    fill_qty: filled,
                                    is_maker: false,
                                }
                            } else {
                                ExecReportKind::PartialFill {
                                    fill_price: fill_px,
                                    fill_qty: filled,
                                    remaining_qty: 0,
                                    is_maker: false,
                                }
                            };
                            push_ev(
                                &mut queue,
                                now + report_lat,
                                SimEventPayload::LocalExecReport(ExecReport {
                                    client_id,
                                    exchange_ts: now,
                                    local_recv_ts: now + report_lat,
                                    kind,
                                }),
                            );
                            // If partial IOC, cancel remainder immediately.
                            if filled < qty {
                                push_ev(
                                    &mut queue,
                                    now + report_lat + 1,
                                    SimEventPayload::LocalExecReport(ExecReport {
                                        client_id,
                                        exchange_ts: now,
                                        local_recv_ts: now + report_lat + 1,
                                        kind: ExecReportKind::CancelAck,
                                    }),
                                );
                            }
                        } else {
                            push_ev(
                                &mut queue,
                                now + report_lat,
                                SimEventPayload::LocalExecReport(ExecReport {
                                    client_id,
                                    exchange_ts: now,
                                    local_recv_ts: now + report_lat,
                                    kind: ExecReportKind::CancelAck,
                                }),
                            );
                        }
                    }
                }
            }

            SimEventPayload::ExchangeCancelArrival { client_id } => {
                let report_lat = if sim_cfg.mode == SimulationMode::Naive {
                    0
                } else {
                    rng.next_lognormal_ns(
                        sim_cfg.latency.report_wire_median_ns,
                        sim_cfg.latency.jitter_sigma,
                    )
                };

                if exchange_orders.remove(&client_id).is_some() {
                    push_ev(
                        &mut queue,
                        now + report_lat,
                        SimEventPayload::LocalExecReport(ExecReport {
                            client_id,
                            exchange_ts: now,
                            local_recv_ts: now + report_lat,
                            kind: ExecReportKind::CancelAck,
                        }),
                    );
                } else {
                    // Cancel arrived too late — order was already filled in flight! (STR-006 Section 11.4)
                    push_ev(
                        &mut queue,
                        now + report_lat,
                        SimEventPayload::LocalExecReport(ExecReport {
                            client_id,
                            exchange_ts: now,
                            local_recv_ts: now + report_lat,
                            kind: ExecReportKind::CancelReject { remaining_qty: 0 },
                        }),
                    );
                }
            }

            SimEventPayload::LocalExecReport(report) => {
                let fill_info = om.on_exec_report(
                    &report,
                    tape.spec.maker_fee_bps,
                    tape.spec.taker_fee_bps,
                );

                if let Some((fill_qty, fill_price, is_maker, side, was_cancel_in_flight)) = fill_info
                {
                    // Look up true exchange mid at `report.exchange_ts` for accurate Markout decomposition!
                    let pos = tape
                        .mid_timeline
                        .partition_point(|&(t, _)| t <= report.exchange_ts);
                    let mid_at_fill = if pos > 0 {
                        tape.mid_timeline[pos - 1].1
                    } else {
                        fill_price as f64
                    };
                    let fee_bps = if is_maker {
                        tape.spec.maker_fee_bps
                    } else {
                        tape.spec.taker_fee_bps
                    };
                    let fee_ticks_per_unit = fill_price as f64 * (fee_bps * 1e-4);
                    let initial_q = om
                        .active_order_on_side(side)
                        .map(|o| o.initial_queue_ahead)
                        .unwrap_or(0);

                    fills.push(FillRecord {
                        exchange_ts: report.exchange_ts,
                        side,
                        fill_price,
                        qty: fill_qty,
                        is_maker,
                        was_cancel_in_flight,
                        mid_at_fill_ticks: mid_at_fill,
                        spread_at_fill_ticks: local_book.bbo().spread_ticks().max(1) as f64,
                        initial_queue_ahead: initial_q,
                        regime: current_regime,
                        fee_ticks_per_unit,
                        future_mids_ticks: [None; 11],
                    });

                    max_abs_inv = max_abs_inv.max(om.net_position_lots.abs());
                    let mtm = om.mtm_pnl_tick_lots(mid_at_fill);
                    if mtm > peak_pnl {
                        peak_pnl = mtm;
                    }
                    let dd = peak_pnl - mtm;
                    if dd > max_drawdown {
                        max_drawdown = dd;
                    }
                }

                cmd_buf.clear();
                let mut ctx = StrategyContext {
                    now_ts: now,
                    last_market_ts: last_local_market_ts,
                    spec: tape.spec,
                    book: &local_book,
                    order_manager: &mut om,
                };
                strategy.on_exec_report(&mut ctx, &report, &mut cmd_buf);
                schedule_commands(&cmd_buf, now, &sim_cfg, &mut rng, &mut queue, &mut push_ev);
            }
        }
    }

    // Resolve all multi-horizon Markouts on the exact exchange mid timeline.
    resolve_fill_markouts(&mut fills, &tape.mid_timeline);

    let final_mid = tape
        .mid_timeline
        .last()
        .map(|&(_, m)| m)
        .unwrap_or(100_000.0);
    let final_pnl_tick_lots = om.mtm_pnl_tick_lots(final_mid);

    let label = run_label
        .map(|s| s.to_string())
        .unwrap_or_else(|| strategy.name().to_string());

    let report = build_performance_report(
        label,
        tape.spec,
        &fills,
        om.stats.orders_submitted,
        om.stats.orders_acked,
        om.stats.orders_rejected,
        om.stats.cancels_requested,
        om.stats.cancel_in_flight_fills,
        final_pnl_tick_lots,
        om.total_fees_ticks_lots,
        max_drawdown,
        om.net_position_lots,
        max_abs_inv,
        &arbiter.stats.feed_latencies_ns,
        &tick_to_trade_ns,
        &om.stats.order_ack_latencies_ns,
        &om.stats.cancel_ack_latencies_ns,
    );

    SimulationOutput {
        report,
        fills,
        wall_clock_ms: wall_start.elapsed().as_secs_f64() * 1_000.0,
        events_processed,
    }
}

fn schedule_commands<F>(
    cmds: &[OrderCommand],
    now: TimestampNs,
    sim_cfg: &SimulatorConfig,
    rng: &mut Rng,
    queue: &mut BinaryHeap<Reverse<SimEvent>>,
    push_ev: &mut F,
) where
    F: FnMut(&mut BinaryHeap<Reverse<SimEvent>>, TimestampNs, SimEventPayload),
{
    for &cmd in cmds {
        let total_lat = if sim_cfg.mode == SimulationMode::Naive {
            0
        } else {
            let l_proc = rng.next_lognormal_ns(
                sim_cfg.latency.processing_median_ns,
                sim_cfg.latency.jitter_sigma * 0.5,
            );
            let l_wire = rng.next_lognormal_ns(
                sim_cfg.latency.order_wire_median_ns,
                sim_cfg.latency.jitter_sigma,
            );
            let l_match = rng.next_lognormal_ns(
                sim_cfg.latency.matching_engine_median_ns,
                sim_cfg.latency.jitter_sigma * 0.5,
            );
            l_proc + l_wire + l_match
        };

        let payload = match cmd {
            OrderCommand::Submit {
                client_id,
                side,
                price,
                qty,
                order_type,
            } => SimEventPayload::ExchangeOrderArrival {
                client_id,
                side,
                price,
                qty,
                order_type,
            },
            OrderCommand::Cancel { client_id } => SimEventPayload::ExchangeCancelArrival { client_id },
        };
        push_ev(queue, now + total_lat, payload);
    }
}

// ============================================================================
// Section 12.4 Simulator Credibility & Calibration Loop
// ============================================================================

#[derive(Debug, Clone)]
pub struct CalibrationRow {
    pub metric: &'static str,
    pub live_value: f64,
    pub uncalibrated_sim: f64,
    pub calibrated_sim: f64,
    pub bias_before: f64,
    pub bias_after: f64,
}

#[derive(Debug, Clone)]
pub struct CalibrationResult {
    pub rows: Vec<CalibrationRow>,
    pub best_queue_cancel_ratio: f64,
    pub best_hidden_queue_factor: f64,
    pub error_before: f64,
    pub error_after: f64,
}

/// Calibrate simulator queue/hidden-liquidity parameters against recorded "live" execution telemetry
/// (implements STR-006 Section 12.4: `RECORD -> SIMULATE -> MEASURE -> CALIBRATE`).
pub fn calibrate_simulator<F, S>(
    tape: &MarketTape,
    live_reference: &PerformanceReport,
    mut make_strategy: F,
    seed: u64,
) -> CalibrationResult
where
    F: FnMut() -> S,
    S: HftStrategy,
{
    let loss_fn = |sim: &PerformanceReport| -> f64 {
        let dfill = (sim.fill_rate_pct - live_reference.fill_rate_pct) / 5.0;
        let dm100 = (sim.avg_net_markout_100ms_bps - live_reference.avg_net_markout_100ms_bps) / 0.25;
        let dm1s = (sim.avg_net_markout_1s_bps - live_reference.avg_net_markout_1s_bps) / 0.25;
        let dcif = (sim.cancel_in_flight_rate_pct - live_reference.cancel_in_flight_rate_pct) / 2.0;
        (dfill * dfill + dm100 * dm100 + dm1s * dm1s + dcif * dcif).sqrt()
    };

    // Uncalibrated optimistic default (Naive-like queue bias)
    let mut s0 = make_strategy();
    let uncal_cfg = SimulatorConfig {
        mode: SimulationMode::Realistic,
        latency: LatencyProfile::scaled(1.5),
        queue_cancel_ahead_ratio: 0.90,
        hidden_queue_factor: 0.45,
        seed,
    };
    let uncal = run_simulation(tape, &mut s0, uncal_cfg, Some("Uncalibrated Sim")).report;
    let err_before = loss_fn(&uncal);

    // Search over realistic queue_cancel_ahead_ratio x hidden_queue_factor x latency scale
    let mut best_err = f64::INFINITY;
    let mut best_qcr = 0.45;
    let mut best_hqf = 1.0;
    let mut best_report = uncal.clone();

    for &qcr in &[0.25, 0.45, 0.65] {
        for &hqf in &[0.85, 1.05, 1.25] {
            for &lat_ms in &[2.5, 3.2, 4.0] {
                let mut strat = make_strategy();
                let cfg = SimulatorConfig {
                    mode: SimulationMode::Realistic,
                    latency: LatencyProfile::scaled(lat_ms),
                    queue_cancel_ahead_ratio: qcr,
                    hidden_queue_factor: hqf,
                    seed,
                };
                let rep = run_simulation(tape, &mut strat, cfg, Some("Calibrated Sim")).report;
                let err = loss_fn(&rep);
                if err < best_err {
                    best_err = err;
                    best_qcr = qcr;
                    best_hqf = hqf;
                    best_report = rep;
                }
            }
        }
    }

    let rows = vec![
        CalibrationRow {
            metric: "Maker Fill Rate (%)",
            live_value: live_reference.fill_rate_pct,
            uncalibrated_sim: uncal.fill_rate_pct,
            calibrated_sim: best_report.fill_rate_pct,
            bias_before: uncal.fill_rate_pct - live_reference.fill_rate_pct,
            bias_after: best_report.fill_rate_pct - live_reference.fill_rate_pct,
        },
        CalibrationRow {
            metric: "100ms Net Markout (bps)",
            live_value: live_reference.avg_net_markout_100ms_bps,
            uncalibrated_sim: uncal.avg_net_markout_100ms_bps,
            calibrated_sim: best_report.avg_net_markout_100ms_bps,
            bias_before: uncal.avg_net_markout_100ms_bps - live_reference.avg_net_markout_100ms_bps,
            bias_after: best_report.avg_net_markout_100ms_bps - live_reference.avg_net_markout_100ms_bps,
        },
        CalibrationRow {
            metric: "1s Net Markout (bps)",
            live_value: live_reference.avg_net_markout_1s_bps,
            uncalibrated_sim: uncal.avg_net_markout_1s_bps,
            calibrated_sim: best_report.avg_net_markout_1s_bps,
            bias_before: uncal.avg_net_markout_1s_bps - live_reference.avg_net_markout_1s_bps,
            bias_after: best_report.avg_net_markout_1s_bps - live_reference.avg_net_markout_1s_bps,
        },
        CalibrationRow {
            metric: "Cancel-in-Flight Fill Rate (%)",
            live_value: live_reference.cancel_in_flight_rate_pct,
            uncalibrated_sim: uncal.cancel_in_flight_rate_pct,
            calibrated_sim: best_report.cancel_in_flight_rate_pct,
            bias_before: uncal.cancel_in_flight_rate_pct - live_reference.cancel_in_flight_rate_pct,
            bias_after: best_report.cancel_in_flight_rate_pct - live_reference.cancel_in_flight_rate_pct,
        },
        CalibrationRow {
            metric: "PnL / $1M Volume ($)",
            live_value: live_reference.pnl_per_million_usd,
            uncalibrated_sim: uncal.pnl_per_million_usd,
            calibrated_sim: best_report.pnl_per_million_usd,
            bias_before: uncal.pnl_per_million_usd - live_reference.pnl_per_million_usd,
            bias_after: best_report.pnl_per_million_usd - live_reference.pnl_per_million_usd,
        },
    ];

    CalibrationResult {
        rows,
        best_queue_cancel_ratio: best_qcr,
        best_hidden_queue_factor: best_hqf,
        error_before: err_before,
        error_after: best_err,
    }
}
