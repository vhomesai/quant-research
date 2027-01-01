//! Production Risk Management, Avellaneda–Stoikov Inventory Control & Capacity Model
//! (STR-006 Sections 13.2, 13.4, 13.5).
//!
//! Directly addresses the institutional gaps highlighted in STR-006 Chapter 13:
//! 1. Avellaneda–Stoikov reservation price & optimal spread with rolling crypto horizon:
//!    `r_t = S_t - q_t * γ * σ² * τ`
//!    `δ* = 0.5 * γ * σ² * τ + (1/γ) * ln(1 + γ/κ)`
//! 2. Capacity & quadratic market-impact sizing (Section 13.5):
//!    `Π(Q) = Q(α - C) - k Q²` => `Q* = (α - C) / (2k)`
//! 3. Pre-trade risk limits & kill-switch (Section 13.4):
//!    - Worst-case net position (including PendingNew & PendingCancel!)
//!    - Gross open exposure cap
//!    - Max drawdown / stop-loss kill-switch
//!    - Feed validity & staleness gate
//!    - Extreme volatility / toxicity pause
//!    - Self-trade prevention (STP) check

use crate::order_manager::OrderManager;
use crate::types::{PriceTicks, QtyLots, Side, TimestampNs};

#[derive(Debug, Clone, Copy)]
pub struct RiskConfig {
    /// Maximum absolute net position in lots (including worst-case pending fills).
    pub max_net_pos_lots: QtyLots,
    /// Maximum total open resting + pending quantity across both sides.
    pub max_gross_open_lots: QtyLots,
    /// Maximum allowed drawdown from equity peak (in tick * lot units) before kill-switch trips.
    pub max_drawdown_tick_lots: f64,
    /// Maximum tolerated time without a market update (ns) before quoting pauses.
    pub max_feed_stale_ns: u64,
    /// Maximum volatility (ticks/sqrt(s)) above which passive quoting widens or halts.
    pub extreme_vol_halt_ticks: f64,
    /// Avellaneda–Stoikov risk aversion parameter `γ`.
    pub risk_aversion_gamma: f64,
    /// Avellaneda–Stoikov rolling inventory risk horizon `τ` (seconds).
    pub inventory_horizon_sec: f64,
    /// Order-book liquidity density parameter `κ` in Avellaneda–Stoikov.
    pub liquidity_kappa: f64,
    /// Quadratic market impact coefficient `k` (ticks per lot) for capacity model `Q* = (α - C)/(2k)`.
    pub impact_k_ticks_per_lot: f64,
    pub min_order_lots: QtyLots,
    pub max_order_lots: QtyLots,
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            max_net_pos_lots: 60,        // 0.60 BTC ($60k) max net inventory
            max_gross_open_lots: 40,     // 0.40 BTC max open orders
            max_drawdown_tick_lots: 12_000.0, // $600 hard kill-switch drawdown
            max_feed_stale_ns: 2_000_000_000, // 2 seconds
            extreme_vol_halt_ticks: 22.0,
            risk_aversion_gamma: 0.04,
            inventory_horizon_sec: 1.2,
            liquidity_kappa: 1.8,
            impact_k_ticks_per_lot: 0.035,
            min_order_lots: 5,
            max_order_lots: 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskRejectReason {
    KillSwitchTriggered,
    BookInvalid,
    FeedStale,
    ExtremeVolatility,
    MaxNetPosition,
    MaxGrossExposure,
    SelfTradeCrossing,
}

#[derive(Debug, Clone)]
pub struct RiskManager {
    pub cfg: RiskConfig,
    pub peak_pnl_tick_lots: f64,
    pub kill_switch_active: bool,
    pub blocks_by_reason: [u64; 7],
}

impl RiskManager {
    pub fn new(cfg: RiskConfig) -> Self {
        Self {
            cfg,
            peak_pnl_tick_lots: 0.0,
            kill_switch_active: false,
            blocks_by_reason: [0; 7],
        }
    }

    /// Update drawdown monitor and trigger kill-switch if loss threshold is breached.
    pub fn update_equity(&mut self, current_pnl_tick_lots: f64) {
        if current_pnl_tick_lots > self.peak_pnl_tick_lots {
            self.peak_pnl_tick_lots = current_pnl_tick_lots;
        }
        let drawdown = self.peak_pnl_tick_lots - current_pnl_tick_lots;
        if drawdown >= self.cfg.max_drawdown_tick_lots {
            self.kill_switch_active = true;
        }
    }

    /// Avellaneda–Stoikov reservation price in ticks (STR-006 Section 13.2):
    /// `r_t = S_t - q_t * γ * σ² * τ`
    /// where `q_t` is normalized inventory (`net_pos / max_net_pos` scaled to lots).
    #[inline]
    pub fn reservation_price_ticks(
        &self,
        fair_ticks: f64,
        net_pos_lots: QtyLots,
        vol_ticks_per_sqrt_sec: f64,
    ) -> f64 {
        let q_scaled = net_pos_lots as f64 / self.cfg.min_order_lots.max(1) as f64;
        let sigma2 = (vol_ticks_per_sqrt_sec * vol_ticks_per_sqrt_sec).min(400.0);
        let skew = q_scaled * self.cfg.risk_aversion_gamma * sigma2 * self.cfg.inventory_horizon_sec;
        // Clamp skew to prevent wild quotes during transient vol spikes.
        fair_ticks - skew.clamp(-12.0, 12.0)
    }

    /// Avellaneda–Stoikov optimal half-spread in ticks:
    /// `δ* = 0.5 * γ * σ² * τ + (1/γ) * ln(1 + γ/κ)` (scaled to tick units).
    #[inline]
    pub fn optimal_half_spread_ticks(&self, vol_ticks_per_sqrt_sec: f64) -> f64 {
        let g = self.cfg.risk_aversion_gamma.max(1e-4);
        let k = self.cfg.liquidity_kappa.max(1e-4);
        let sigma2 = (vol_ticks_per_sqrt_sec * vol_ticks_per_sqrt_sec).min(200.0);
        let inv_term = 0.5 * g * sigma2 * self.cfg.inventory_horizon_sec * 0.25;
        let liq_term = (1.0 / g) * (1.0 + g / k).ln() * 0.5;
        (inv_term + liq_term).clamp(0.5, 10.0)
    }

    /// Inventory cost penalty (in ticks) for adding `qty_lots` on `side`.
    #[inline]
    pub fn marginal_inventory_cost_ticks(
        &self,
        side: Side,
        net_pos_lots: QtyLots,
        vol_ticks_per_sqrt_sec: f64,
    ) -> f64 {
        let signed_pos = net_pos_lots as f64 * side.sign();
        // Positive when trade increases existing inventory risk, negative (bonus!) when reducing inventory.
        let unit_pos = signed_pos / self.cfg.min_order_lots.max(1) as f64;
        let sigma2 = (vol_ticks_per_sqrt_sec * vol_ticks_per_sqrt_sec).min(200.0);
        (unit_pos * self.cfg.risk_aversion_gamma * sigma2 * self.cfg.inventory_horizon_sec * 0.5)
            .clamp(-4.0, 8.0)
    }

    /// Capacity-optimal order size `Q* = (α - C) / (2k)` (STR-006 Section 13.5),
    /// reduced smoothly as inventory approaches `max_net_pos_lots`.
    #[inline]
    pub fn optimal_order_size_lots(
        &self,
        net_edge_ticks: f64,
        side: Side,
        net_pos_lots: QtyLots,
    ) -> QtyLots {
        if net_edge_ticks <= 0.0 {
            return 0;
        }
        let raw_q = net_edge_ticks / (2.0 * self.cfg.impact_k_ticks_per_lot.max(1e-5));
        let mut q = raw_q.round() as QtyLots;
        q = q.clamp(self.cfg.min_order_lots, self.cfg.max_order_lots);

        // Taper size if this order pushes inventory further in the same direction.
        let dir_pos = net_pos_lots * (side.sign() as i64);
        if dir_pos > 0 {
            let headroom = (self.cfg.max_net_pos_lots - dir_pos).max(0);
            let taper = headroom as f64 / self.cfg.max_net_pos_lots.max(1) as f64;
            q = ((q as f64 * taper).floor() as QtyLots).min(headroom);
        }
        q.max(0)
    }

    /// Pre-trade risk gate for every candidate order submission.
    pub fn check_new_order(
        &mut self,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
        book_valid: bool,
        now_ts: TimestampNs,
        last_market_ts: TimestampNs,
        vol_ticks: f64,
        om: &OrderManager,
    ) -> Result<(), RiskRejectReason> {
        if self.kill_switch_active {
            self.blocks_by_reason[0] += 1;
            return Err(RiskRejectReason::KillSwitchTriggered);
        }
        if !book_valid {
            self.blocks_by_reason[1] += 1;
            return Err(RiskRejectReason::BookInvalid);
        }
        if last_market_ts > 0 && now_ts.saturating_sub(last_market_ts) > self.cfg.max_feed_stale_ns {
            self.blocks_by_reason[2] += 1;
            return Err(RiskRejectReason::FeedStale);
        }
        if vol_ticks > self.cfg.extreme_vol_halt_ticks {
            self.blocks_by_reason[3] += 1;
            return Err(RiskRejectReason::ExtremeVolatility);
        }

        // Worst-case net position accounting for ALL open + PendingNew + PendingCancel orders!
        let (open_buy, open_sell) = om.live_open_qty();
        let worst_pos = match side {
            Side::Bid => om.net_position_lots + open_buy + qty,
            Side::Ask => om.net_position_lots - open_sell - qty,
        };
        if worst_pos.abs() > self.cfg.max_net_pos_lots {
            self.blocks_by_reason[4] += 1;
            return Err(RiskRejectReason::MaxNetPosition);
        }

        if open_buy + open_sell + qty > self.cfg.max_gross_open_lots {
            self.blocks_by_reason[5] += 1;
            return Err(RiskRejectReason::MaxGrossExposure);
        }

        // Self-trade prevention: do not cross our own live resting/pending opposite order.
        if let Some(opp) = om.active_order_on_side(side.opposite()) {
            let crosses = match side {
                Side::Bid => price >= opp.price,
                Side::Ask => price <= opp.price,
            };
            if crosses {
                self.blocks_by_reason[6] += 1;
                return Err(RiskRejectReason::SelfTradeCrossing);
            }
        }

        Ok(())
    }
}
