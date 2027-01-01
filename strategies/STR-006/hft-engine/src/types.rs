//! Core domain types for the STR-006 HFT engine.
//!
//! Prices and quantities use fixed-point integer representations (`PriceTicks` and `QtyLots`)
//! internally to avoid floating-point drift in order book matching and queue accounting.

use std::fmt;

/// Nanosecond timestamp (monotonic simulation or exchange clock).
pub type TimestampNs = u64;

/// Unique order identifier (exchange or internal client order ID).
pub type OrderId = u64;

/// Monotonic market-data sequence number.
pub type SeqNum = u64;

/// Price represented in integer ticks (e.g., 1 tick = $0.10 or $1.00).
pub type PriceTicks = i64;

/// Quantity represented in integer lots (e.g., 1 lot = 0.001 BTC).
pub type QtyLots = i64;

/// Instrument tick and lot scaling parameters.
#[derive(Debug, Clone, Copy)]
pub struct InstrumentSpec {
    pub tick_size: f64,
    pub lot_size: f64,
    /// Maker fee in bps (negative means rebate; e.g., -0.20 bps = 0.20 bps rebate).
    pub maker_fee_bps: f64,
    /// Taker fee in bps (positive cost; e.g., 2.0 bps).
    pub taker_fee_bps: f64,
}

impl Default for InstrumentSpec {
    fn default() -> Self {
        // BTC-style perpetual / spot microstructure matching STR-006 Section 2.1:
        // At $100,000 (20,000 ticks), 1 tick = $5.00 (0.50 bp), 2-tick spread = $10 (1.0 bp),
        // 1 lot = 0.01 BTC ($1,000 notional), maker rebate = -0.15 bp (0.30 ticks).
        Self {
            tick_size: 5.0,
            lot_size: 0.01,
            maker_fee_bps: -0.15, // 0.15 bp maker rebate
            taker_fee_bps: 1.50,  // 1.50 bp taker fee
        }
    }
}

impl InstrumentSpec {
    #[inline]
    pub fn ticks_to_price(&self, ticks: PriceTicks) -> f64 {
        ticks as f64 * self.tick_size
    }

    #[inline]
    pub fn price_to_ticks(&self, price: f64) -> PriceTicks {
        (price / self.tick_size).round() as PriceTicks
    }

    #[inline]
    pub fn lots_to_qty(&self, lots: QtyLots) -> f64 {
        lots as f64 * self.lot_size
    }

    #[inline]
    pub fn qty_to_lots(&self, qty: f64) -> QtyLots {
        (qty / self.lot_size).round() as QtyLots
    }
}

/// Order side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Bid,
    Ask,
}

impl Side {
    #[inline]
    pub fn sign(self) -> f64 {
        match self {
            Side::Bid => 1.0,
            Side::Ask => -1.0,
        }
    }

    #[inline]
    pub fn opposite(self) -> Self {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Side::Bid => write!(f, "BID"),
            Side::Ask => write!(f, "ASK"),
        }
    }
}

/// Dual market-data feed line identifier (Section 4.1, Fig. 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeedLine {
    FeedA,
    FeedB,
}

/// Market volatility regime (used for stratified Markout analysis in Section 8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VolRegime {
    Low,
    Normal,
    High,
    Extreme,
}

impl VolRegime {
    pub fn index(self) -> usize {
        match self {
            VolRegime::Low => 0,
            VolRegime::Normal => 1,
            VolRegime::High => 2,
            VolRegime::Extreme => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            VolRegime::Low => "Low",
            VolRegime::Normal => "Normal",
            VolRegime::High => "High",
            VolRegime::Extreme => "Extreme",
        }
    }
}

/// ITCH-style L3 order book event kinds (Section 4.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarketEventKind {
    /// Add a new resting limit order to the book.
    Add {
        order_id: OrderId,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
    },
    /// Execute against a resting limit order (also carries aggressor side).
    Execute {
        order_id: OrderId,
        aggressor: Side,
        price: PriceTicks,
        qty: QtyLots,
    },
    /// Partial cancellation reducing a resting order's quantity.
    Cancel {
        order_id: OrderId,
        cancel_qty: QtyLots,
    },
    /// Complete deletion of a resting order.
    Delete { order_id: OrderId },
    /// Replace an existing order with a new ID, price, and quantity (loses queue priority).
    Replace {
        old_order_id: OrderId,
        new_order_id: OrderId,
        side: Side,
        new_price: PriceTicks,
        new_qty: QtyLots,
    },
    /// External leading-venue fair-price tick (L4 Lead-Lag signal, Section 5.5).
    LeadingMarketTick {
        lead_mid_price: f64,
        regime: VolRegime,
    },
}

/// Market data packet delivered over a feed line.
#[derive(Debug, Clone, Copy)]
pub struct MarketPacket {
    pub seq: SeqNum,
    pub feed: FeedLine,
    /// Exchange matching-engine timestamp.
    pub exchange_ts: TimestampNs,
    /// Local NIC receive timestamp.
    pub local_recv_ts: TimestampNs,
    pub kind: MarketEventKind,
}

/// Time-in-force / execution style for strategy orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderType {
    /// Passive limit order resting in the book (Post-Only; rejects if immediately crossing).
    PostOnlyLimit,
    /// Aggressive Immediate-Or-Cancel order taking resting liquidity.
    ImmediateOrCancel,
}

/// Commands emitted by a Strategy toward the Execution Gateway (Fig. 4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrderCommand {
    Submit {
        client_id: OrderId,
        side: Side,
        price: PriceTicks,
        qty: QtyLots,
        order_type: OrderType,
    },
    Cancel {
        client_id: OrderId,
    },
}

/// Asynchronous execution reports returned by the exchange / simulator (Section 11.2, Fig. 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExecReportKind {
    OrderAck {
        price: PriceTicks,
        qty: QtyLots,
        /// Estimated queue ahead at the moment the order enters the exchange book.
        initial_queue_ahead: QtyLots,
    },
    PartialFill {
        fill_price: PriceTicks,
        fill_qty: QtyLots,
        remaining_qty: QtyLots,
        is_maker: bool,
    },
    FullFill {
        fill_price: PriceTicks,
        fill_qty: QtyLots,
        is_maker: bool,
    },
    CancelAck,
    CancelReject {
        /// Remaining live quantity on the exchange (0 if already fully filled).
        remaining_qty: QtyLots,
    },
    Reject {
        reason_code: u8,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct ExecReport {
    pub client_id: OrderId,
    pub exchange_ts: TimestampNs,
    pub local_recv_ts: TimestampNs,
    pub kind: ExecReportKind,
}

/// Compact deterministic PRNG (Xoshiro256** / SplitMix64) so simulations and benchmarks
/// are 100% reproducible with zero external dependencies.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next_sm = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform random float in (0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Standard normal N(0, 1) via Box-Muller.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Exponential random variable with rate `lambda`.
    #[inline]
    pub fn next_exp(&mut self, lambda: f64) -> f64 {
        -self.next_f64().ln() / lambda.max(1e-12)
    }

    /// Log-normal latency sample in nanoseconds with median `median_ns` and log-sigma `sigma`.
    #[inline]
    pub fn next_lognormal_ns(&mut self, median_ns: f64, sigma: f64) -> u64 {
        if median_ns <= 0.0 {
            return 0;
        }
        let val = median_ns * (sigma * self.next_normal()).exp();
        val.clamp(0.0, median_ns * 20.0) as u64
    }
}
