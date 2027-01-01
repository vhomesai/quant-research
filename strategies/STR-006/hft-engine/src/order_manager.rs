//! Layer 4: Asynchronous Order Lifecycle State Machine (STR-006 Section 11.4 & Fig. 5).
//!
//! Models the exact asynchronous lifecycle:
//!   PendingNew -> Open / PartiallyFilled / Filled / Rejected
//!   Open / PartiallyFilled -> PendingCancel -> Canceled / Filled / (CancelReject -> Open/PartiallyFilled)
//!
//! Critically, in-flight `PendingNew` and `PendingCancel` orders remain counted in worst-case
//! open exposure so risk limits are never violated during cancel-in-flight races.

use std::collections::HashMap;

use crate::types::{ExecReport, ExecReportKind, OrderId, OrderType, PriceTicks, QtyLots, Side, TimestampNs};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderState {
    PendingNew,
    Open,
    PartiallyFilled,
    PendingCancel,
    Filled,
    Canceled,
    Rejected,
}

impl OrderState {
    /// Whether this order still carries live or unconfirmed fill risk on the exchange.
    #[inline]
    pub fn has_live_risk(self) -> bool {
        matches!(
            self,
            OrderState::PendingNew
                | OrderState::Open
                | OrderState::PartiallyFilled
                | OrderState::PendingCancel
        )
    }

    #[inline]
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            OrderState::Filled | OrderState::Canceled | OrderState::Rejected
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ManagedOrder {
    pub client_id: OrderId,
    pub side: Side,
    pub price: PriceTicks,
    pub orig_qty: QtyLots,
    pub filled_qty: QtyLots,
    pub order_type: OrderType,
    pub state: OrderState,
    pub submit_ts: TimestampNs,
    pub ack_ts: Option<TimestampNs>,
    pub cancel_sent_ts: Option<TimestampNs>,
    pub terminal_ts: Option<TimestampNs>,
    pub initial_queue_ahead: QtyLots,
}

impl ManagedOrder {
    #[inline]
    pub fn remaining_qty(&self) -> QtyLots {
        (self.orig_qty - self.filled_qty).max(0)
    }
}

#[derive(Debug, Default, Clone)]
pub struct ExecutionStats {
    pub orders_submitted: u64,
    pub orders_acked: u64,
    pub orders_rejected: u64,
    pub partial_fills: u64,
    pub full_fills: u64,
    pub cancels_requested: u64,
    pub cancels_acked: u64,
    pub cancel_in_flight_fills: u64,
    pub cancel_rejects: u64,
    pub order_ack_latencies_ns: Vec<u64>,
    pub cancel_ack_latencies_ns: Vec<u64>,
    pub fill_report_latencies_ns: Vec<u64>,
    pub resting_lifetimes_ns: Vec<u64>,
}

/// Tracks all active & historical strategy orders and net/in-flight exposure.
pub struct OrderManager {
    next_client_id: OrderId,
    orders: HashMap<OrderId, ManagedOrder>,
    active_ids: Vec<OrderId>,
    /// Net realized inventory in lots (positive = long, negative = short).
    pub net_position_lots: QtyLots,
    /// Cash balance in price-ticks * lots (converted to USD via tick_size * lot_size).
    pub cash_tick_lots: f64,
    pub total_fees_ticks_lots: f64,
    pub stats: ExecutionStats,
}

impl OrderManager {
    pub fn new() -> Self {
        Self {
            next_client_id: 1_000_000,
            orders: HashMap::with_capacity(1024),
            active_ids: Vec::with_capacity(16),
            net_position_lots: 0,
            cash_tick_lots: 0.0,
            total_fees_ticks_lots: 0.0,
            stats: ExecutionStats::default(),
        }
    }

    pub fn allocate_id(&mut self) -> OrderId {
        let id = self.next_client_id;
        self.next_client_id += 1;
        id
    }

    /// Record local submission of a new order (`PendingNew`).
    pub fn on_submit(
        &mut self,
        client_id: OrderId,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
        order_type: OrderType,
        submit_ts: TimestampNs,
    ) {
        self.stats.orders_submitted += 1;
        let ord = ManagedOrder {
            client_id,
            side,
            price,
            orig_qty: qty,
            filled_qty: 0,
            order_type,
            state: OrderState::PendingNew,
            submit_ts,
            ack_ts: None,
            cancel_sent_ts: None,
            terminal_ts: None,
            initial_queue_ahead: 0,
        };
        self.orders.insert(client_id, ord);
        self.active_ids.push(client_id);
    }

    /// Record local issuance of a cancel request (`PendingCancel`).
    /// Returns true if the order was eligible to be canceled.
    pub fn on_cancel_request(&mut self, client_id: OrderId, ts: TimestampNs) -> bool {
        if let Some(ord) = self.orders.get_mut(&client_id) {
            if matches!(ord.state, OrderState::Open | OrderState::PartiallyFilled) {
                ord.state = OrderState::PendingCancel;
                ord.cancel_sent_ts = Some(ts);
                self.stats.cancels_requested += 1;
                return true;
            }
        }
        false
    }

    /// Apply an asynchronous execution report from the exchange / simulator.
    /// Returns `(filled_qty, fill_price, is_maker, side)` if a fill occurred.
    pub fn on_exec_report(
        &mut self,
        report: &ExecReport,
        maker_fee_bps: f64,
        taker_fee_bps: f64,
    ) -> Option<(QtyLots, PriceTicks, bool, Side, bool)> {
        let mut fill_info = None;
        let is_terminal = {
            let ord = self.orders.get_mut(&report.client_id)?;

            match report.kind {
                ExecReportKind::OrderAck {
                    initial_queue_ahead,
                    ..
                } => {
                    if ord.state == OrderState::PendingNew {
                        ord.state = OrderState::Open;
                        ord.ack_ts = Some(report.local_recv_ts);
                        ord.initial_queue_ahead = initial_queue_ahead;
                        self.stats.orders_acked += 1;
                        self.stats
                            .order_ack_latencies_ns
                            .push(report.local_recv_ts.saturating_sub(ord.submit_ts));
                    }
                }
                ExecReportKind::PartialFill {
                    fill_price,
                    fill_qty,
                    is_maker,
                    ..
                } => {
                    let was_pending_cancel = ord.state == OrderState::PendingCancel;
                    if was_pending_cancel {
                        self.stats.cancel_in_flight_fills += 1;
                    }
                    ord.filled_qty += fill_qty;
                    if !was_pending_cancel {
                        ord.state = OrderState::PartiallyFilled;
                    }
                    self.stats.partial_fills += 1;
                    self.stats
                        .fill_report_latencies_ns
                        .push(report.local_recv_ts.saturating_sub(report.exchange_ts));
                    fill_info = Some((fill_qty, fill_price, is_maker, ord.side, was_pending_cancel));
                }
                ExecReportKind::FullFill {
                    fill_price,
                    fill_qty,
                    is_maker,
                } => {
                    let was_pending_cancel = ord.state == OrderState::PendingCancel;
                    if was_pending_cancel {
                        self.stats.cancel_in_flight_fills += 1;
                    }
                    ord.filled_qty += fill_qty;
                    ord.state = OrderState::Filled;
                    ord.terminal_ts = Some(report.local_recv_ts);
                    self.stats.full_fills += 1;
                    self.stats
                        .fill_report_latencies_ns
                        .push(report.local_recv_ts.saturating_sub(report.exchange_ts));
                    if let Some(ack_ts) = ord.ack_ts {
                        self.stats
                            .resting_lifetimes_ns
                            .push(report.local_recv_ts.saturating_sub(ack_ts));
                    }
                    fill_info = Some((fill_qty, fill_price, is_maker, ord.side, was_pending_cancel));
                }
                ExecReportKind::CancelAck => {
                    if !ord.state.is_terminal() {
                        ord.state = OrderState::Canceled;
                        ord.terminal_ts = Some(report.local_recv_ts);
                        self.stats.cancels_acked += 1;
                        if let Some(cts) = ord.cancel_sent_ts {
                            self.stats
                                .cancel_ack_latencies_ns
                                .push(report.local_recv_ts.saturating_sub(cts));
                        }
                        if let Some(ack_ts) = ord.ack_ts {
                            self.stats
                                .resting_lifetimes_ns
                                .push(report.local_recv_ts.saturating_sub(ack_ts));
                        }
                    }
                }
                ExecReportKind::CancelReject { remaining_qty } => {
                    self.stats.cancel_rejects += 1;
                    if !ord.state.is_terminal() {
                        // Restore exact state based on remaining quantity on the exchange (Fig. 5).
                        if remaining_qty == 0 {
                            ord.state = OrderState::Filled;
                            ord.terminal_ts = Some(report.local_recv_ts);
                        } else if ord.filled_qty > 0 {
                            ord.state = OrderState::PartiallyFilled;
                        } else {
                            ord.state = OrderState::Open;
                        }
                    }
                }
                ExecReportKind::Reject { .. } => {
                    ord.state = OrderState::Rejected;
                    ord.terminal_ts = Some(report.local_recv_ts);
                    self.stats.orders_rejected += 1;
                }
            }
            ord.state.is_terminal()
        };

        if let Some((fill_qty, fill_price, is_maker, side, _)) = fill_info {
            self.record_fill_accounting(
                side,
                fill_price,
                fill_qty,
                is_maker,
                maker_fee_bps,
                taker_fee_bps,
            );
        }

        if is_terminal {
            let cid = report.client_id;
            self.active_ids.retain(|&id| id != cid);
        }

        fill_info
    }

    fn record_fill_accounting(
        &mut self,
        side: Side,
        fill_price: PriceTicks,
        fill_qty: QtyLots,
        is_maker: bool,
        maker_fee_bps: f64,
        taker_fee_bps: f64,
    ) {
        let notional = fill_price as f64 * fill_qty as f64;
        let fee_bps = if is_maker { maker_fee_bps } else { taker_fee_bps };
        let fee = notional * (fee_bps * 1e-4);
        match side {
            Side::Bid => {
                self.net_position_lots += fill_qty;
                self.cash_tick_lots -= notional + fee;
            }
            Side::Ask => {
                self.net_position_lots -= fill_qty;
                self.cash_tick_lots += notional - fee;
            }
        }
        self.total_fees_ticks_lots += fee;
    }

    /// Return currently active (non-terminal) order on `side`, if any.
    pub fn active_order_on_side(&self, side: Side) -> Option<&ManagedOrder> {
        for &id in &self.active_ids {
            if let Some(o) = self.orders.get(&id) {
                if o.side == side && o.state.has_live_risk() {
                    return Some(o);
                }
            }
        }
        None
    }

    /// Return all active orders (including PendingNew and PendingCancel).
    pub fn active_orders(&self) -> Vec<ManagedOrder> {
        self.active_ids
            .iter()
            .filter_map(|id| self.orders.get(id).copied())
            .filter(|o| o.state.has_live_risk())
            .collect()
    }

    /// Total remaining buy and sell quantities across ALL orders with live risk
    /// (including `PendingNew` and `PendingCancel` — Section 11.4).
    pub fn live_open_qty(&self) -> (QtyLots, QtyLots) {
        let mut buy_open = 0;
        let mut sell_open = 0;
        for &id in &self.active_ids {
            if let Some(o) = self.orders.get(&id) {
                if o.state.has_live_risk() {
                    match o.side {
                        Side::Bid => buy_open += o.remaining_qty(),
                        Side::Ask => sell_open += o.remaining_qty(),
                    }
                }
            }
        }
        (buy_open, sell_open)
    }

    /// Mark-to-market total equity in `ticks * lots`.
    #[inline]
    pub fn mtm_pnl_tick_lots(&self, mid_ticks: f64) -> f64 {
        self.cash_tick_lots + self.net_position_lots as f64 * mid_ticks
    }
}
