//! Layer 1: Dual-Feed Market Data Arbiter & Sequence Integrity Engine (STR-006 Section 4.1 & Fig. 3).
//!
//! Receives packets from Feed A and Feed B, deduplicates by sequence number so the earliest valid
//! arrival updates the local order book, detects gaps immediately, invalidates the book on missing
//! sequences, buffers future packets during recovery, and records feed quality telemetry.

use std::collections::BTreeMap;

use crate::types::{FeedLine, MarketPacket, SeqNum, TimestampNs};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedHealth {
    Healthy,
    /// A sequence gap was detected; trading on this book must halt until recovered.
    GapDetected { missing_from: SeqNum, highest_seen: SeqNum },
}

#[derive(Debug, Default, Clone)]
pub struct FeedQualityStats {
    pub total_packets_received: u64,
    pub accepted_from_a: u64,
    pub accepted_from_b: u64,
    pub duplicates_dropped: u64,
    pub out_of_order_packets: u64,
    pub gaps_detected: u64,
    pub book_rebuilds: u64,
    pub feed_latencies_ns: Vec<u64>,
    /// Arrival delta (Feed B - Feed A) for matched sequence numbers (signed ns).
    pub feed_ab_deltas_ns: Vec<i64>,
}

/// Outcome of feeding a raw `MarketPacket` into the dual-feed arbiter.
#[derive(Debug)]
pub enum ArbiterAction {
    /// Emit one or more contiguous in-sequence packets to update the local order book.
    Apply(Vec<MarketPacket>),
    /// Packet was already applied from the faster feed line.
    Duplicate,
    /// Sequence gap detected; local book must be marked invalid until snapshot/recovery completes.
    InvalidateBook { missing_seq: SeqNum, received_seq: SeqNum },
}

/// Dual-feed sequence arbiter with bounded reorder buffer and gap detection.
pub struct DualFeedArbiter {
    expected_seq: SeqNum,
    health: FeedHealth,
    max_reorder_buffer: usize,
    /// Pending out-of-order packets waiting for the missing sequence(s).
    reorder_buf: BTreeMap<SeqNum, MarketPacket>,
    /// First-arrival local timestamps by seq (bounded sliding map) to measure A-vs-B lead.
    first_arrival: BTreeMap<SeqNum, (FeedLine, TimestampNs)>,
    pub stats: FeedQualityStats,
}

impl DualFeedArbiter {
    pub fn new(initial_seq: SeqNum, max_reorder_buffer: usize) -> Self {
        Self {
            expected_seq: initial_seq,
            health: FeedHealth::Healthy,
            max_reorder_buffer: max_reorder_buffer.max(4),
            reorder_buf: BTreeMap::new(),
            first_arrival: BTreeMap::new(),
            stats: FeedQualityStats::default(),
        }
    }

    #[inline]
    pub fn health(&self) -> FeedHealth {
        self.health
    }

    #[inline]
    pub fn is_healthy(&self) -> bool {
        self.health == FeedHealth::Healthy
    }

    #[inline]
    pub fn expected_seq(&self) -> SeqNum {
        self.expected_seq
    }

    /// Process an incoming packet from either Feed A or Feed B.
    pub fn on_packet(&mut self, pkt: MarketPacket) -> ArbiterAction {
        self.stats.total_packets_received += 1;

        let latency = pkt.local_recv_ts.saturating_sub(pkt.exchange_ts);
        self.stats.feed_latencies_ns.push(latency);

        // Track A vs B arrival difference for duplicate sequence numbers.
        if let Some(&(first_line, first_ts)) = self.first_arrival.get(&pkt.seq) {
            if first_line != pkt.feed {
                let delta = match (first_line, pkt.feed) {
                    (FeedLine::FeedA, FeedLine::FeedB) => {
                        pkt.local_recv_ts as i64 - first_ts as i64
                    }
                    (FeedLine::FeedB, FeedLine::FeedA) => {
                        first_ts as i64 - pkt.local_recv_ts as i64
                    }
                    _ => 0,
                };
                self.stats.feed_ab_deltas_ns.push(delta);
            }
        } else {
            self.first_arrival
                .insert(pkt.seq, (pkt.feed, pkt.local_recv_ts));
            if self.first_arrival.len() > 2048 {
                if let Some(&oldest) = self.first_arrival.keys().next() {
                    self.first_arrival.remove(&oldest);
                }
            }
        }

        // Duplicate / stale packet already processed.
        if pkt.seq < self.expected_seq {
            self.stats.duplicates_dropped += 1;
            return ArbiterAction::Duplicate;
        }

        // Exact next expected sequence number!
        if pkt.seq == self.expected_seq {
            self.record_accepted_feed(pkt.feed);
            let mut ready = Vec::with_capacity(4);
            ready.push(pkt);
            self.expected_seq += 1;

            // Drain any contiguous buffered packets that can now be stitched seamlessly.
            while let Some(next_pkt) = self.reorder_buf.remove(&self.expected_seq) {
                self.record_accepted_feed(next_pkt.feed);
                ready.push(next_pkt);
                self.expected_seq += 1;
            }

            if self.reorder_buf.is_empty() {
                self.health = FeedHealth::Healthy;
            }
            return ArbiterAction::Apply(ready);
        }

        // Future packet (seq > expected_seq): check duplicate in buffer, else gap detected!
        if self.reorder_buf.contains_key(&pkt.seq) {
            self.stats.duplicates_dropped += 1;
            return ArbiterAction::Duplicate;
        }

        self.stats.out_of_order_packets += 1;
        let was_healthy = self.is_healthy();
        if was_healthy {
            self.stats.gaps_detected += 1;
        }

        let highest_seen = self
            .reorder_buf
            .keys()
            .next_back()
            .copied()
            .unwrap_or(pkt.seq)
            .max(pkt.seq);
        self.health = FeedHealth::GapDetected {
            missing_from: self.expected_seq,
            highest_seen,
        };

        if self.reorder_buf.len() < self.max_reorder_buffer {
            self.reorder_buf.insert(pkt.seq, pkt);
        }

        ArbiterAction::InvalidateBook {
            missing_seq: self.expected_seq,
            received_seq: pkt.seq,
        }
    }

    /// Complete snapshot recovery up to `snapshot_seq` (inclusive), stitching any buffered
    /// incremental messages with `seq > snapshot_seq`.
    pub fn recover_from_snapshot(&mut self, snapshot_seq: SeqNum) -> Vec<MarketPacket> {
        self.stats.book_rebuilds += 1;
        self.expected_seq = snapshot_seq + 1;

        // Drop buffered packets already covered by the snapshot.
        let mut stale_keys = Vec::new();
        for &k in self.reorder_buf.keys() {
            if k <= snapshot_seq {
                stale_keys.push(k);
            } else {
                break;
            }
        }
        for k in stale_keys {
            self.reorder_buf.remove(&k);
        }

        // Stitch contiguous buffered packets after the snapshot.
        let mut stitched = Vec::new();
        while let Some(pkt) = self.reorder_buf.remove(&self.expected_seq) {
            self.record_accepted_feed(pkt.feed);
            stitched.push(pkt);
            self.expected_seq += 1;
        }

        if self.reorder_buf.is_empty() {
            self.health = FeedHealth::Healthy;
        }
        stitched
    }

    #[inline]
    fn record_accepted_feed(&mut self, feed: FeedLine) {
        match feed {
            FeedLine::FeedA => self.stats.accepted_from_a += 1,
            FeedLine::FeedB => self.stats.accepted_from_b += 1,
        }
    }
}
