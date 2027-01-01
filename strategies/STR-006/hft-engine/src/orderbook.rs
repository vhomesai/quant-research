//! Layer 2: High-Performance Local L3/L2 Order Book (STR-006 Section 4.2).
//!
//! Combines:
//! - Preallocated slab storage for resting L3 orders (`Vec<OrderSlot>` with free-list recycling)
//!   plus an `OrderId -> slot` index, avoiding per-order heap allocations on the hot path.
//! - Price-sorted `BTreeMap<PriceTicks, PriceLevel>` with FIFO linked-list indices per level
//!   so queue position (`qty_ahead`, `qty_behind`) is maintained accurately.
//! - Cached Best Bid / Best Ask (`cached_bbo`) for O(1) top-of-book access.
//! - L2 probabilistic queue-position estimator for crypto venues lacking L3 feeds (Section 4.2).

use std::collections::{BTreeMap, HashMap};

use crate::types::{MarketEventKind, OrderId, PriceTicks, QtyLots, Side};

const NONE_IDX: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub struct RestingOrder {
    pub order_id: OrderId,
    pub side: Side,
    pub price: PriceTicks,
    pub qty: QtyLots,
    pub is_own: bool,
    pub prev: u32,
    pub next: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PriceLevel {
    pub total_qty: QtyLots,
    pub order_count: u32,
    pub head: u32,
    pub tail: u32,
}

impl PriceLevel {
    fn new() -> Self {
        Self {
            total_qty: 0,
            order_count: 0,
            head: NONE_IDX,
            tail: NONE_IDX,
        }
    }
}

/// Top-of-book snapshot with O(1) lookup.
#[derive(Debug, Clone, Copy, Default)]
pub struct BboSnapshot {
    pub bid_price: PriceTicks,
    pub bid_qty: QtyLots,
    pub ask_price: PriceTicks,
    pub ask_qty: QtyLots,
    pub valid: bool,
}

impl BboSnapshot {
    #[inline]
    pub fn mid_ticks(&self) -> f64 {
        0.5 * (self.bid_price + self.ask_price) as f64
    }

    #[inline]
    pub fn spread_ticks(&self) -> PriceTicks {
        self.ask_price - self.bid_price
    }

    /// Imbalance I_t = Q_b / (Q_b + Q_a) in [0, 1] (Section 5.2).
    #[inline]
    pub fn imbalance_01(&self) -> f64 {
        let denom = (self.bid_qty + self.ask_qty) as f64;
        if denom <= 0.0 {
            0.5
        } else {
            self.bid_qty as f64 / denom
        }
    }

    /// Centered Order Book Imbalance OBI_t = (Q_b - Q_a) / (Q_b + Q_a) in [-1, 1] (Section 5.2).
    #[inline]
    pub fn obi(&self) -> f64 {
        let denom = (self.bid_qty + self.ask_qty) as f64;
        if denom <= 0.0 {
            0.0
        } else {
            (self.bid_qty - self.ask_qty) as f64 / denom
        }
    }
}

/// Exact FIFO queue position for a resting order.
#[derive(Debug, Clone, Copy, Default)]
pub struct QueuePosition {
    pub qty_ahead: QtyLots,
    pub qty_behind: QtyLots,
    pub level_total_qty: QtyLots,
}

impl QueuePosition {
    /// Fractional queue depth in [0, 1] (0.0 = front of queue, 1.0 = very back).
    #[inline]
    pub fn fraction_ahead(&self) -> f64 {
        if self.level_total_qty <= 0 {
            0.0
        } else {
            (self.qty_ahead as f64 / self.level_total_qty as f64).clamp(0.0, 1.0)
        }
    }
}

/// Local L3 order book with preallocated order slab and cached BBO.
pub struct OrderBook {
    pub valid: bool,
    bids: BTreeMap<PriceTicks, PriceLevel>,
    asks: BTreeMap<PriceTicks, PriceLevel>,
    /// Preallocated slab of resting orders.
    slots: Vec<Option<RestingOrder>>,
    free_slots: Vec<u32>,
    id_to_slot: HashMap<OrderId, u32>,
    cached_bbo: BboSnapshot,
}

impl OrderBook {
    pub fn with_capacity(order_capacity: usize) -> Self {
        Self {
            valid: true,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            slots: Vec::with_capacity(order_capacity),
            free_slots: Vec::with_capacity(order_capacity / 4),
            id_to_slot: HashMap::with_capacity(order_capacity),
            cached_bbo: BboSnapshot::default(),
        }
    }

    pub fn clear(&mut self) {
        self.bids.clear();
        self.asks.clear();
        self.slots.clear();
        self.free_slots.clear();
        self.id_to_slot.clear();
        self.cached_bbo = BboSnapshot::default();
        self.valid = true;
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    #[inline]
    pub fn bbo(&self) -> BboSnapshot {
        self.cached_bbo
    }

    #[inline]
    pub fn best_bid(&self) -> Option<(PriceTicks, QtyLots)> {
        if self.cached_bbo.valid {
            Some((self.cached_bbo.bid_price, self.cached_bbo.bid_qty))
        } else {
            self.bids.iter().next_back().map(|(&p, l)| (p, l.total_qty))
        }
    }

    #[inline]
    pub fn best_ask(&self) -> Option<(PriceTicks, QtyLots)> {
        if self.cached_bbo.valid {
            Some((self.cached_bbo.ask_price, self.cached_bbo.ask_qty))
        } else {
            self.asks.iter().next().map(|(&p, l)| (p, l.total_qty))
        }
    }

    /// Apply an ITCH-style market event to the local order book.
    pub fn apply_event(&mut self, event: &MarketEventKind) {
        match *event {
            MarketEventKind::Add {
                order_id,
                side,
                price,
                qty,
            } => {
                if qty > 0 {
                    self.add_order(order_id, side, price, qty, false);
                }
            }
            MarketEventKind::Execute { order_id, qty, .. } => {
                self.reduce_order(order_id, qty);
            }
            MarketEventKind::Cancel {
                order_id,
                cancel_qty,
            } => {
                self.reduce_order(order_id, cancel_qty);
            }
            MarketEventKind::Delete { order_id } => {
                self.delete_order(order_id);
            }
            MarketEventKind::Replace {
                old_order_id,
                new_order_id,
                side,
                new_price,
                new_qty,
            } => {
                let is_own = self
                    .id_to_slot
                    .get(&old_order_id)
                    .and_then(|&idx| self.slots[idx as usize])
                    .map(|o| o.is_own)
                    .unwrap_or(false);
                self.delete_order(old_order_id);
                if new_qty > 0 {
                    self.add_order(new_order_id, side, new_price, new_qty, is_own);
                }
            }
            MarketEventKind::LeadingMarketTick { .. } => {}
        }
    }

    /// Insert a resting order at the back of the FIFO queue for its price level.
    pub fn add_order(
        &mut self,
        order_id: OrderId,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
        is_own: bool,
    ) {
        if qty <= 0 {
            return;
        }
        // If replacing an existing ID, remove old entry cleanly.
        if self.id_to_slot.contains_key(&order_id) {
            self.delete_order(order_id);
        }

        let slot_idx = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(None);
            idx
        };

        let book_side = match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        let level = book_side.entry(price).or_insert_with(PriceLevel::new);
        let prev_tail = level.tail;

        self.slots[slot_idx as usize] = Some(RestingOrder {
            order_id,
            side,
            price,
            qty,
            is_own,
            prev: prev_tail,
            next: NONE_IDX,
        });

        if prev_tail == NONE_IDX {
            level.head = slot_idx;
            level.tail = slot_idx;
        } else {
            if let Some(ref mut prev_ord) = self.slots[prev_tail as usize] {
                prev_ord.next = slot_idx;
            }
            level.tail = slot_idx;
        }
        level.total_qty += qty;
        level.order_count += 1;
        self.id_to_slot.insert(order_id, slot_idx);
        self.refresh_bbo();
    }

    /// Reduce an order's remaining quantity (partial fill or partial cancel); deletes if 0.
    pub fn reduce_order(&mut self, order_id: OrderId, delta_qty: QtyLots) -> QtyLots {
        if delta_qty <= 0 {
            return 0;
        }
        let Some(&slot_idx) = self.id_to_slot.get(&order_id) else {
            return 0;
        };
        let Some(ord) = self.slots[slot_idx as usize] else {
            return 0;
        };

        let actual = delta_qty.min(ord.qty);
        let remaining = ord.qty - actual;
        if remaining == 0 {
            self.delete_order(order_id);
        } else {
            if let Some(ref mut o) = self.slots[slot_idx as usize] {
                o.qty = remaining;
            }
            let book_side = match ord.side {
                Side::Bid => &mut self.bids,
                Side::Ask => &mut self.asks,
            };
            if let Some(level) = book_side.get_mut(&ord.price) {
                level.total_qty -= actual;
            }
            self.refresh_bbo();
        }
        actual
    }

    /// Completely remove a resting order in O(1) linked-list + O(log L) level lookup.
    pub fn delete_order(&mut self, order_id: OrderId) -> Option<RestingOrder> {
        let slot_idx = self.id_to_slot.remove(&order_id)?;
        let ord = self.slots[slot_idx as usize].take()?;
        self.free_slots.push(slot_idx);

        if ord.prev != NONE_IDX {
            if let Some(ref mut prev_ord) = self.slots[ord.prev as usize] {
                prev_ord.next = ord.next;
            }
        }
        if ord.next != NONE_IDX {
            if let Some(ref mut next_ord) = self.slots[ord.next as usize] {
                next_ord.prev = ord.prev;
            }
        }

        let book_side = match ord.side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        let mut remove_level = false;
        if let Some(level) = book_side.get_mut(&ord.price) {
            if level.head == slot_idx {
                level.head = ord.next;
            }
            if level.tail == slot_idx {
                level.tail = ord.prev;
            }
            level.total_qty -= ord.qty;
            level.order_count = level.order_count.saturating_sub(1);
            if level.order_count == 0 || level.total_qty <= 0 {
                remove_level = true;
            }
        }
        if remove_level {
            book_side.remove(&ord.price);
        }
        self.refresh_bbo();
        Some(ord)
    }

    /// Total resting quantity at a given price level.
    #[inline]
    pub fn level_qty(&self, side: Side, price: PriceTicks) -> QtyLots {
        let book_side = match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        };
        book_side.get(&price).map(|l| l.total_qty).unwrap_or(0)
    }

    /// Exact L3 FIFO queue position for a resting order.
    pub fn queue_position(&self, order_id: OrderId) -> Option<QueuePosition> {
        let &target_idx = self.id_to_slot.get(&order_id)?;
        let target = self.slots[target_idx as usize]?;
        let book_side = match target.side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        };
        let level = book_side.get(&target.price)?;

        let mut qty_ahead = 0;
        let mut cursor = level.head;
        while cursor != NONE_IDX && cursor != target_idx {
            if let Some(o) = self.slots[cursor as usize] {
                qty_ahead += o.qty;
                cursor = o.next;
            } else {
                break;
            }
        }
        let qty_behind = (level.total_qty - qty_ahead - target.qty).max(0);
        Some(QueuePosition {
            qty_ahead,
            qty_behind,
            level_total_qty: level.total_qty,
        })
    }

    /// Multi-level L2 depth imbalance across top `depth_levels` levels (weighted by 1/(1+level)).
    pub fn multi_level_obi(&self, depth_levels: usize) -> f64 {
        let mut w_bid = 0.0;
        for (i, (_, lvl)) in self.bids.iter().rev().take(depth_levels).enumerate() {
            w_bid += lvl.total_qty as f64 / (1.0 + i as f64);
        }
        let mut w_ask = 0.0;
        for (i, (_, lvl)) in self.asks.iter().take(depth_levels).enumerate() {
            w_ask += lvl.total_qty as f64 / (1.0 + i as f64);
        }
        let denom = w_bid + w_ask;
        if denom <= 0.0 {
            0.0
        } else {
            (w_bid - w_ask) / denom
        }
    }

    /// Sweep the opposite book up to `qty` lots and return volume-weighted average price in ticks
    /// and actual filled quantity (for aggressive IOC matching and impact estimation).
    pub fn simulate_sweep(&self, aggressor: Side, max_qty: QtyLots, limit_price: PriceTicks) -> (QtyLots, f64) {
        let mut remaining = max_qty;
        let mut filled = 0i64;
        let mut notional_ticks = 0.0;

        match aggressor {
            Side::Bid => {
                for (&px, lvl) in &self.asks {
                    if px > limit_price || remaining <= 0 {
                        break;
                    }
                    let take = remaining.min(lvl.total_qty);
                    filled += take;
                    notional_ticks += take as f64 * px as f64;
                    remaining -= take;
                }
            }
            Side::Ask => {
                for (&px, lvl) in self.bids.iter().rev() {
                    if px < limit_price || remaining <= 0 {
                        break;
                    }
                    let take = remaining.min(lvl.total_qty);
                    filled += take;
                    notional_ticks += take as f64 * px as f64;
                    remaining -= take;
                }
            }
        }

        if filled > 0 {
            (filled, notional_ticks / filled as f64)
        } else {
            (0, 0.0)
        }
    }

    /// Return the first resting order ID at the best price on `side` (useful for matching engine).
    pub fn best_front_order(&self, side: Side) -> Option<RestingOrder> {
        let level = match side {
            Side::Bid => self.bids.iter().next_back().map(|(_, l)| l),
            Side::Ask => self.asks.iter().next().map(|(_, l)| l),
        }?;
        if level.head == NONE_IDX {
            None
        } else {
            self.slots[level.head as usize]
        }
    }

    /// Collect all resting orders on `side` at `price` in strict FIFO order.
    pub fn level_orders_fifo(&self, side: Side, price: PriceTicks) -> Vec<RestingOrder> {
        let book_side = match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        };
        let mut out = Vec::new();
        if let Some(level) = book_side.get(&price) {
            let mut cursor = level.head;
            while cursor != NONE_IDX {
                if let Some(o) = self.slots[cursor as usize] {
                    out.push(o);
                    cursor = o.next;
                } else {
                    break;
                }
            }
        }
        out
    }

    /// Export all currently resting orders across both sides in FIFO order per level
    /// (preserves exact order IDs and queue ordering for snapshots / walk-forward splits).
    pub fn export_all_orders(&self) -> Vec<MarketEventKind> {
        let mut out = Vec::with_capacity(self.id_to_slot.len());
        for (&px, lvl) in &self.bids {
            let mut cursor = lvl.head;
            while cursor != NONE_IDX {
                if let Some(o) = self.slots[cursor as usize] {
                    out.push(MarketEventKind::Add {
                        order_id: o.order_id,
                        side: Side::Bid,
                        price: px,
                        qty: o.qty,
                    });
                    cursor = o.next;
                } else {
                    break;
                }
            }
        }
        for (&px, lvl) in &self.asks {
            let mut cursor = lvl.head;
            while cursor != NONE_IDX {
                if let Some(o) = self.slots[cursor as usize] {
                    out.push(MarketEventKind::Add {
                        order_id: o.order_id,
                        side: Side::Ask,
                        price: px,
                        qty: o.qty,
                    });
                    cursor = o.next;
                } else {
                    break;
                }
            }
        }
        out
    }

    /// L2 probabilistic queue estimator (Section 4.2):
    /// When only aggregate level quantity changes `prev_level_qty -> new_level_qty` are observable,
    /// estimates how much of a non-trade reduction occurred *ahead* of our order vs *behind* it.
    /// `ahead_cancel_prob` in [0, 1] is a calibrated parameter (e.g., proportional to `qty_ahead / prev_level_qty`).
    #[inline]
    pub fn update_l2_queue_estimate(
        qty_ahead: QtyLots,
        prev_level_qty: QtyLots,
        new_level_qty: QtyLots,
        executed_qty_at_level: QtyLots,
        cancel_ahead_bias: f64,
    ) -> QtyLots {
        // Trades at our level ALWAYS consume from the front of the FIFO queue.
        let mut updated = (qty_ahead - executed_qty_at_level).max(0);
        let non_trade_drop = (prev_level_qty - new_level_qty - executed_qty_at_level).max(0);
        if non_trade_drop > 0 && prev_level_qty > 0 {
            let frac_ahead = (updated as f64 / prev_level_qty as f64).clamp(0.0, 1.0);
            let prob_ahead = (frac_ahead * cancel_ahead_bias).clamp(0.0, 1.0);
            let cancels_ahead = (non_trade_drop as f64 * prob_ahead).round() as QtyLots;
            updated = (updated - cancels_ahead).max(0);
        }
        updated.min(new_level_qty.max(0))
    }

    #[inline]
    fn refresh_bbo(&mut self) {
        match (self.bids.iter().next_back(), self.asks.iter().next()) {
            (Some((&bp, bl)), Some((&ap, al))) if bp < ap => {
                self.cached_bbo = BboSnapshot {
                    bid_price: bp,
                    bid_qty: bl.total_qty,
                    ask_price: ap,
                    ask_qty: al.total_qty,
                    valid: true,
                };
            }
            _ => {
                self.cached_bbo.valid = false;
            }
        }
    }
}
