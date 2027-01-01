//! Unified Strategy Interface, Baseline STR-006 Quoter, and Optimized HFT Strategy
//! (STR-006 Chapters 9, 10, 11.2, 13 & Fig. 4).
//!
//! Both the simulator and any live execution adapter talk to the exact same `HftStrategy` trait,
//! guaranteeing zero logic divergence between research replay and production execution (Fig. 4).

use crate::order_manager::{OrderManager, OrderState};
use crate::orderbook::OrderBook;
use crate::pricing::{FairPriceEngine, MicrostructureSignals};
use crate::risk::{RiskConfig, RiskManager};
use crate::types::{
    ExecReport, InstrumentSpec, MarketEventKind, OrderCommand, OrderType, PriceTicks, QtyLots,
    Side, TimestampNs,
};

/// Context passed into a strategy on every tick or execution event.
pub struct StrategyContext<'a> {
    pub now_ts: TimestampNs,
    pub last_market_ts: TimestampNs,
    pub spec: InstrumentSpec,
    pub book: &'a OrderBook,
    pub order_manager: &'a mut OrderManager,
}

/// Unified strategy interface shared by historical simulator and live trading gateway (Fig. 4).
pub trait HftStrategy {
    fn name(&self) -> &str;

    fn on_market_event(
        &mut self,
        ctx: &mut StrategyContext<'_>,
        event: &MarketEventKind,
        out_cmds: &mut Vec<OrderCommand>,
    );

    fn on_exec_report(
        &mut self,
        _ctx: &mut StrategyContext<'_>,
        _report: &ExecReport,
        _out_cmds: &mut Vec<OrderCommand>,
    ) {
    }

    fn last_signals(&self) -> MicrostructureSignals;
}

// ============================================================================
// 1. Baseline STR-006 Chapter 10 Strategy (for clean A/B comparison)
// ============================================================================

/// Direct implementation of the simple Chapter 10 baseline:
/// - Uses L2 Weighted Mid as fair price
/// - Static adverse-selection & inventory estimates
/// - Naive requote whenever target quote price differs from resting order price
///   (loses queue priority on small fluctuations and lacks toxicity/Avellaneda–Stoikov control)
pub struct BaselineStrategy {
    pub pricing: FairPriceEngine,
    pub order_qty_lots: QtyLots,
    pub max_pos_lots: QtyLots,
    pub static_adverse_ticks: f64,
    pub static_inv_coeff: f64,
    pub min_make_edge_ticks: f64,
    pub min_requote_interval_ns: u64,
    last_action_ts: TimestampNs,
}

impl BaselineStrategy {
    pub fn new(spec: InstrumentSpec, pricing: FairPriceEngine) -> Self {
        let _ = spec;
        Self {
            pricing,
            order_qty_lots: 10,
            max_pos_lots: 80,
            static_adverse_ticks: 0.35,
            static_inv_coeff: 0.015,
            min_make_edge_ticks: 0.15,
            min_requote_interval_ns: 25_000_000, // 25ms throttle
            last_action_ts: 0,
        }
    }

    /// STR-006 Section 10.2 `make_edge`: `fair - bid + rebate - adverse - inventory`.
    #[inline]
    fn make_edge_ticks(
        &self,
        side: Side,
        fair_ticks: f64,
        quote_price: PriceTicks,
        rebate_ticks: f64,
        net_pos_lots: QtyLots,
    ) -> f64 {
        let raw = side.sign() * (fair_ticks - quote_price as f64);
        let inv = (net_pos_lots as f64 * side.sign()) * self.static_inv_coeff;
        raw + rebate_ticks - self.static_adverse_ticks - inv
    }
}

impl HftStrategy for BaselineStrategy {
    fn name(&self) -> &str {
        "Baseline STR-006 (WeightedMid + Static Edge)"
    }

    fn last_signals(&self) -> MicrostructureSignals {
        self.pricing.last_signals()
    }

    fn on_market_event(
        &mut self,
        ctx: &mut StrategyContext<'_>,
        event: &MarketEventKind,
        out_cmds: &mut Vec<OrderCommand>,
    ) {
        let sig = self.pricing.on_event(ctx.now_ts, event, ctx.book);
        if !ctx.book.valid {
            // Pull active quotes if book is invalid.
            for ord in ctx.order_manager.active_orders() {
                if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled) {
                    if ctx.order_manager.on_cancel_request(ord.client_id, ctx.now_ts) {
                        out_cmds.push(OrderCommand::Cancel {
                            client_id: ord.client_id,
                        });
                    }
                }
            }
            return;
        }
        let bbo = ctx.book.bbo();
        if !bbo.valid {
            return;
        }
        if ctx.now_ts.saturating_sub(self.last_action_ts) < self.min_requote_interval_ns {
            return;
        }

        let fair = sig.weighted_mid_ticks;
        let rebate_ticks = (-ctx.spec.maker_fee_bps * 1e-4) * sig.mid_ticks;

        // Candidate top-of-book passive quotes
        let target_bid = (fair - 0.8).floor() as PriceTicks;
        let target_bid = target_bid.min(bbo.ask_price - 1);
        let target_ask = (fair + 0.8).ceil() as PriceTicks;
        let target_ask = target_ask.max(bbo.bid_price + 1);

        let sides = [(Side::Bid, target_bid), (Side::Ask, target_ask)];
        let mut acted = false;

        for (side, target_px) in sides {
            let edge = self.make_edge_ticks(
                side,
                fair,
                target_px,
                rebate_ticks,
                ctx.order_manager.net_position_lots,
            );
            let existing = ctx.order_manager.active_order_on_side(side).copied();

            match existing {
                Some(ord) => {
                    if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled) {
                        // Baseline naively cancels whenever price shifts by >= 1 tick or edge turns negative.
                        let existing_edge = self.make_edge_ticks(
                            side,
                            fair,
                            ord.price,
                            rebate_ticks,
                            ctx.order_manager.net_position_lots,
                        );
                        if ord.price != target_px || existing_edge < 0.0 {
                            if ctx.order_manager.on_cancel_request(ord.client_id, ctx.now_ts) {
                                out_cmds.push(OrderCommand::Cancel {
                                    client_id: ord.client_id,
                                });
                                acted = true;
                            }
                        }
                    }
                }
                None => {
                    let (open_b, open_s) = ctx.order_manager.live_open_qty();
                    let next_pos = match side {
                        Side::Bid => ctx.order_manager.net_position_lots + open_b + self.order_qty_lots,
                        Side::Ask => ctx.order_manager.net_position_lots - open_s - self.order_qty_lots,
                    };
                    if edge >= self.min_make_edge_ticks && next_pos.abs() <= self.max_pos_lots {
                        let cid = ctx.order_manager.allocate_id();
                        ctx.order_manager.on_submit(
                            cid,
                            side,
                            target_px,
                            self.order_qty_lots,
                            OrderType::PostOnlyLimit,
                            ctx.now_ts,
                        );
                        out_cmds.push(OrderCommand::Submit {
                            client_id: cid,
                            side,
                            price: target_px,
                            qty: self.order_qty_lots,
                            order_type: OrderType::PostOnlyLimit,
                        });
                        acted = true;
                    }
                }
            }
        }

        if acted {
            self.last_action_ts = ctx.now_ts;
        }
    }
}

// ============================================================================
// 2. Optimized Institutional HFT Strategy (STR-006 Full Synthesis)
// ============================================================================

/// Tunable hyperparameters for the Optimized HFT Strategy (used by the walk-forward optimizer).
#[derive(Debug, Clone, Copy)]
pub struct OptimizedStrategyParams {
    /// Avellaneda–Stoikov risk aversion `γ`.
    pub risk_aversion_gamma: f64,
    /// Dynamic half-spread volatility multiplier.
    pub vol_spread_scale: f64,
    /// Base adverse-selection sensitivity coefficient multiplying `toxicity`.
    pub adverse_selection_scale: f64,
    /// Minimum required expected net make edge (in ticks) to post a new quote.
    pub min_make_edge_ticks: f64,
    /// Queue-preservation hysteresis (`V_cancel/requote > V_keep`):
    /// extra edge (in ticks) required to cancel an existing front-of-queue order.
    pub queue_keep_bonus_ticks: f64,
    /// Toxicity threshold above which the exposed side pulls its quote immediately.
    pub toxicity_pull_threshold: f64,
    /// Minimum net taker edge (in ticks) to fire an opportunistic IOC order (Section 10.1).
    pub take_edge_margin_ticks: f64,
    /// Whether opportunistic taker leg is enabled.
    pub enable_taker_leg: bool,
    /// Minimum interval between normal passive requotes (ns); emergency toxicity pulls bypass this!
    pub quote_cooldown_ns: u64,
}

impl Default for OptimizedStrategyParams {
    fn default() -> Self {
        Self {
            risk_aversion_gamma: 0.04,
            vol_spread_scale: 0.25,
            adverse_selection_scale: 0.55,
            min_make_edge_ticks: 0.25,
            queue_keep_bonus_ticks: 0.45,
            toxicity_pull_threshold: 1.35,
            take_edge_margin_ticks: 1.25,
            enable_taker_leg: false,
            quote_cooldown_ns: 15_000_000, // 15ms normal cadence
        }
    }
}

/// Optimized HFT Market-Making + Opportunistic Taker Strategy:
/// 1. Multi-Factor Fair Price + calibrated empirical Stoikov Microprice (Chapter 5)
/// 2. Avellaneda–Stoikov reservation price & volatility-adaptive optimal spread (Section 13.2)
/// 3. Toxicity & directional adverse-selection protection (Chapters 7 & 8)
/// 4. Queue-aware optimal cancel/requote `V_cancel/requote > V_keep` (Chapter 9)
/// 5. Unified utility decision across `{Buy, Sell, MakeBid, MakeAsk, Cancel, Wait}` (Section 10.2)
/// 6. Capacity-aware sizing `Q* = (α - C)/(2k)` & full pre-trade risk gate (Sections 13.4 & 13.5)
pub struct OptimizedHftStrategy {
    pub pricing: FairPriceEngine,
    pub risk: RiskManager,
    pub params: OptimizedStrategyParams,
    last_quote_ts: TimestampNs,
    last_take_ts: TimestampNs,
}

impl OptimizedHftStrategy {
    pub fn new(
        pricing: FairPriceEngine,
        mut risk_cfg: RiskConfig,
        params: OptimizedStrategyParams,
    ) -> Self {
        risk_cfg.risk_aversion_gamma = params.risk_aversion_gamma;
        Self {
            pricing,
            risk: RiskManager::new(risk_cfg),
            params,
            last_quote_ts: 0,
            last_take_ts: 0,
        }
    }

    /// Estimate directional adverse-selection cost (in ticks) for resting on `side`.
    /// When informed flow / lead-lag / volatility moves *against* our resting side, AS spikes sharply!
    #[inline]
    fn directional_adverse_selection_ticks(&self, side: Side, sig: &MicrostructureSignals) -> f64 {
        let adverse_lead = (-side.sign() * sig.lead_lag_ticks).max(0.0);
        let adverse_tfi = (-side.sign() * sig.tfi).max(0.0);
        let adverse_ofi = (-side.sign() * sig.ofi).max(0.0);
        let regime_mult = match sig.regime {
            crate::types::VolRegime::Low => 0.65,
            crate::types::VolRegime::Normal => 0.90,
            crate::types::VolRegime::High => 1.35,
            crate::types::VolRegime::Extreme => 2.25,
        };

        let base_as = 0.18 + 0.06 * sig.ewma_vol_ticks;
        let directional_as = 0.65 * adverse_lead + 0.95 * adverse_tfi + 0.55 * adverse_ofi;
        self.params.adverse_selection_scale * regime_mult * (base_as + directional_as)
    }

    /// Compute passive `Edge_make = Fair - Bid + Rebate - AS - Inventory` (or mirrored for Ask).
    #[inline]
    fn expected_make_edge(
        &self,
        side: Side,
        quote_price: PriceTicks,
        sig: &MicrostructureSignals,
        rebate_ticks: f64,
        net_pos_lots: QtyLots,
    ) -> f64 {
        let fair = sig.multi_factor_fair_ticks;
        let raw_capture = side.sign() * (fair - quote_price as f64);
        let as_cost = self.directional_adverse_selection_ticks(side, sig);
        let inv_cost = self
            .risk
            .marginal_inventory_cost_ticks(side, net_pos_lots, sig.ewma_vol_ticks);
        raw_capture + rebate_ticks - as_cost - inv_cost
    }

    /// Queue priority bonus in ticks (Chapter 9):
    /// Orders near the front of a deep level have lower adverse selection and higher fill rate
    /// against uninformed noise flow; canceling them throws away that priority.
    #[inline]
    fn queue_keep_value_ticks(&self, initial_queue_ahead: QtyLots, level_qty: QtyLots) -> f64 {
        if level_qty <= 0 {
            return 0.0;
        }
        let frac_ahead = (initial_queue_ahead as f64 / level_qty as f64).clamp(0.0, 1.0);
        self.params.queue_keep_bonus_ticks * (1.0 - frac_ahead)
    }

    /// Opportunistic aggressive taker edge (STR-006 Section 10.1):
    /// `Edge_take = Side * (Fair - CrossPrice) - Fee - Inventory - Margin`.
    #[inline]
    fn expected_take_edge(
        &self,
        side: Side,
        cross_price: PriceTicks,
        sig: &MicrostructureSignals,
        taker_fee_ticks: f64,
        net_pos_lots: QtyLots,
    ) -> f64 {
        let fair = sig.multi_factor_fair_ticks;
        let raw = side.sign() * (fair - cross_price as f64);
        let inv_cost = self
            .risk
            .marginal_inventory_cost_ticks(side, net_pos_lots, sig.ewma_vol_ticks);
        raw - taker_fee_ticks - inv_cost - self.params.take_edge_margin_ticks
    }
}

impl HftStrategy for OptimizedHftStrategy {
    fn name(&self) -> &str {
        "Optimized HFT (MultiFactor + A-S + Queue-Aware + Toxicity Guard)"
    }

    fn last_signals(&self) -> MicrostructureSignals {
        self.pricing.last_signals()
    }

    fn on_market_event(
        &mut self,
        ctx: &mut StrategyContext<'_>,
        event: &MarketEventKind,
        out_cmds: &mut Vec<OrderCommand>,
    ) {
        let sig = self.pricing.on_event(ctx.now_ts, event, ctx.book);
        let bbo = ctx.book.bbo();

        if bbo.valid {
            let mtm = ctx.order_manager.mtm_pnl_tick_lots(sig.mid_ticks);
            self.risk.update_equity(mtm);
        }

        // Emergency flatten/pull on invalid book or tripped kill-switch!
        if !ctx.book.valid || self.risk.kill_switch_active {
            for ord in ctx.order_manager.active_orders() {
                if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled) {
                    if ctx.order_manager.on_cancel_request(ord.client_id, ctx.now_ts) {
                        out_cmds.push(OrderCommand::Cancel {
                            client_id: ord.client_id,
                        });
                    }
                }
            }
            return;
        }
        if !bbo.valid {
            return;
        }

        let rebate_ticks = (-ctx.spec.maker_fee_bps * 1e-4) * sig.mid_ticks;
        let taker_fee_ticks = (ctx.spec.taker_fee_bps * 1e-4) * sig.mid_ticks;
        let net_pos = ctx.order_manager.net_position_lots;

        // ------------------------------------------------------------------
        // Step A: Immediate Stale-Quote / Adverse-Selection Protection
        // (Bypasses normal quote cooldown — fast cancel is critical in HFT!)
        // ------------------------------------------------------------------
        for side in [Side::Bid, Side::Ask] {
            if let Some(ord) = ctx.order_manager.active_order_on_side(side).copied() {
                if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled) {
                    let current_edge = self.expected_make_edge(
                        side,
                        ord.price,
                        &sig,
                        rebate_ticks,
                        net_pos,
                    );
                    let dir_as = self.directional_adverse_selection_ticks(side, &sig);
                    let level_qty = ctx.book.level_qty(side, ord.price);
                    let q_val = self.queue_keep_value_ticks(ord.initial_queue_ahead, level_qty);

                    // Pull immediately if directional adverse selection spikes beyond toxicity threshold,
                    // OR conditional expected edge turns negative even after queue-priority value!
                    let toxic_pull = dir_as >= self.params.toxicity_pull_threshold;
                    let stale_pull = current_edge + 0.35 * q_val < 0.0;

                    if toxic_pull || stale_pull {
                        if ctx.order_manager.on_cancel_request(ord.client_id, ctx.now_ts) {
                            out_cmds.push(OrderCommand::Cancel {
                                client_id: ord.client_id,
                            });
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Step B: Opportunistic Aggressive Taker Leg (Section 10.1)
        // ------------------------------------------------------------------
        if self.params.enable_taker_leg
            && ctx.now_ts.saturating_sub(self.last_take_ts) >= 40_000_000
        {
            let buy_take = self.expected_take_edge(
                Side::Bid,
                bbo.ask_price,
                &sig,
                taker_fee_ticks,
                net_pos,
            );
            let sell_take = self.expected_take_edge(
                Side::Ask,
                bbo.bid_price,
                &sig,
                taker_fee_ticks,
                net_pos,
            );

            let best_take = if buy_take > sell_take && buy_take > 0.0 {
                Some((Side::Bid, bbo.ask_price, buy_take))
            } else if sell_take > 0.0 {
                Some((Side::Ask, bbo.bid_price, sell_take))
            } else {
                None
            };

            if let Some((side, px, edge)) = best_take {
                let qty = self.risk.optimal_order_size_lots(edge, side, net_pos);
                if qty >= self.risk.cfg.min_order_lots {
                    if self
                        .risk
                        .check_new_order(
                            side,
                            px,
                            qty,
                            ctx.book.valid,
                            ctx.now_ts,
                            ctx.last_market_ts,
                            sig.ewma_vol_ticks,
                            ctx.order_manager,
                        )
                        .is_ok()
                    {
                        let cid = ctx.order_manager.allocate_id();
                        ctx.order_manager.on_submit(
                            cid,
                            side,
                            px,
                            qty,
                            OrderType::ImmediateOrCancel,
                            ctx.now_ts,
                        );
                        out_cmds.push(OrderCommand::Submit {
                            client_id: cid,
                            side,
                            price: px,
                            qty,
                            order_type: OrderType::ImmediateOrCancel,
                        });
                        self.last_take_ts = ctx.now_ts;
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Step C: Passive BBO-Anchored Avellaneda–Stoikov + Queue-Aware Quoting
        // Stay competitive near BBO in calm/favorable states to capture noise fills
        // & front-of-queue priority; step back or pause on toxic/extreme-vol side!
        // ------------------------------------------------------------------
        if ctx.now_ts.saturating_sub(self.last_quote_ts) < self.params.quote_cooldown_ns {
            return;
        }

        let reservation = self.risk.reservation_price_ticks(
            sig.multi_factor_fair_ticks,
            net_pos,
            sig.ewma_vol_ticks,
        );
        let half_spread = (0.55 + self.params.vol_spread_scale * sig.ewma_vol_ticks * 0.15)
            .clamp(0.5, 4.0);

        let raw_bid = (reservation - half_spread).floor() as PriceTicks;
        let raw_ask = (reservation + half_spread).ceil() as PriceTicks;

        // Anchor within [bbo - 2, bbo] unless A-S inventory skew or toxicity demands wider step-back
        let target_bid = raw_bid
            .clamp(bbo.bid_price - 2, bbo.ask_price - 1)
            .min(bbo.bid_price);
        let target_ask = raw_ask
            .clamp(bbo.bid_price + 1, bbo.ask_price + 2)
            .max(bbo.ask_price);

        let mut acted = false;
        for (side, target_px) in [(Side::Bid, target_bid), (Side::Ask, target_ask)] {
            let dir_as = self.directional_adverse_selection_ticks(side, &sig);
            let side_toxic = dir_as >= self.params.toxicity_pull_threshold;

            let new_edge =
                self.expected_make_edge(side, target_px, &sig, rebate_ticks, net_pos);
            let existing = ctx.order_manager.active_order_on_side(side).copied();

            match existing {
                Some(ord) => {
                    if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled)
                        && ord.price != target_px
                    {
                        // Queue-Aware Optimal Cancel/Requote (STR-006 Chapter 9):
                        // Only cancel & requote if V_cancel/requote > V_keep!
                        let keep_edge = self.expected_make_edge(
                            side,
                            ord.price,
                            &sig,
                            rebate_ticks,
                            net_pos,
                        );
                        let level_qty = ctx.book.level_qty(side, ord.price);
                        let v_keep =
                            keep_edge + self.queue_keep_value_ticks(ord.initial_queue_ahead, level_qty);
                        let v_requote = new_edge;

                        let too_far = (ord.price - target_px).abs() >= 3;
                        if (v_requote > v_keep && !side_toxic) || too_far {
                            if ctx.order_manager.on_cancel_request(ord.client_id, ctx.now_ts) {
                                out_cmds.push(OrderCommand::Cancel {
                                    client_id: ord.client_id,
                                });
                                acted = true;
                            }
                        }
                    }
                }
                None => {
                    // Do not post new passive liquidity into a toxic directional burst!
                    if !side_toxic && new_edge >= self.params.min_make_edge_ticks {
                        let qty = self.risk.optimal_order_size_lots(new_edge, side, net_pos);
                        if qty >= self.risk.cfg.min_order_lots {
                            if self
                                .risk
                                .check_new_order(
                                    side,
                                    target_px,
                                    qty,
                                    ctx.book.valid,
                                    ctx.now_ts,
                                    ctx.last_market_ts,
                                    sig.ewma_vol_ticks,
                                    ctx.order_manager,
                                )
                                .is_ok()
                            {
                                let cid = ctx.order_manager.allocate_id();
                                ctx.order_manager.on_submit(
                                    cid,
                                    side,
                                    target_px,
                                    qty,
                                    OrderType::PostOnlyLimit,
                                    ctx.now_ts,
                                );
                                out_cmds.push(OrderCommand::Submit {
                                    client_id: cid,
                                    side,
                                    price: target_px,
                                    qty,
                                    order_type: OrderType::PostOnlyLimit,
                                });
                                acted = true;
                            }
                        }
                    }
                }
            }
        }

        if acted {
            self.last_quote_ts = ctx.now_ts;
        }
    }
}
