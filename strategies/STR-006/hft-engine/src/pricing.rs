//! Layer 3: Five-Tier Fair Price, Empirical Stoikov Microprice & Multi-Factor Alpha Engine
//! (STR-006 Chapter 5 & Section 14 Topic 1).
//!
//! Implements:
//! - L1 Mid Price: `M_t = (Ask + Bid) / 2`
//! - L2 Weighted Mid: `P_w = (Q_b P_a + Q_a P_b) / (Q_b + Q_a) = M_t + (Spread/2) * OBI_t`
//! - L3 Empirical Stoikov Microprice: `\hat{P}_{t+\tau} = M_t + E[M_{t+\tau} - M_t | I_t, S_t]`
//!   calibrated across `(OBI_bin, Spread_bin)` buckets with empirical-Bayes shrinkage
//! - L4/L5 Multi-Factor Fair Price:
//!   `FairPrice_t = M_t + β_1*OBI_t + β_2*OFI_t + β_3*TFI_t + β_4*LeadLag_t + β_5*Momentum_t`
//!   plus Ridge-regularized OLS calibration from out-of-sample training data.

use crate::orderbook::{BboSnapshot, OrderBook};
use crate::types::{InstrumentSpec, MarketEventKind, TimestampNs, VolRegime};

/// Number of OBI bins in [-1, 1] (10 bins matching STR-006 Section 5.4 table).
pub const OBI_BINS: usize = 10;
/// Number of spread buckets (1 tick, 2 ticks, 3-4 ticks, 5+ ticks).
pub const SPREAD_BINS: usize = 4;

/// Empirical Stoikov Microprice calibration table: `E[ΔM_τ | OBI_bin, Spread_bin]` in ticks.
#[derive(Debug, Clone)]
pub struct MicropriceTable {
    pub expected_delta_ticks: [[f64; SPREAD_BINS]; OBI_BINS],
    pub counts: [[u64; SPREAD_BINS]; OBI_BINS],
    pub sum_delta: [[f64; SPREAD_BINS]; OBI_BINS],
    /// Empirical-Bayes prior strength (pseudo-observations shrunk toward linear OBI prior).
    pub prior_weight: f64,
}

impl Default for MicropriceTable {
    fn default() -> Self {
        // Initialize from the STR-006 Section 5.4 prior table (P_up from 22% to 78%).
        let p_up_prior = [0.22, 0.31, 0.38, 0.44, 0.48, 0.52, 0.56, 0.62, 0.69, 0.78];
        let mut expected = [[0.0; SPREAD_BINS]; OBI_BINS];
        for (i, &p) in p_up_prior.iter().enumerate() {
            let base = 2.0 * p - 1.0; // E[ΔP] = (2 P_up - 1) * Tick
            for s in 0..SPREAD_BINS {
                // Slightly scale with spread bucket while keeping bounded.
                let scale = 1.0 + 0.15 * s as f64;
                expected[i][s] = base * scale;
            }
        }
        Self {
            expected_delta_ticks: expected,
            counts: [[0; SPREAD_BINS]; OBI_BINS],
            sum_delta: [[0.0; SPREAD_BINS]; OBI_BINS],
            prior_weight: 30.0,
        }
    }
}

impl MicropriceTable {
    #[inline]
    pub fn obi_bin(obi: f64) -> usize {
        let clamped = obi.clamp(-1.0, 0.999999);
        (((clamped + 1.0) * 0.5) * OBI_BINS as f64) as usize
    }

    #[inline]
    pub fn spread_bin(spread_ticks: i64) -> usize {
        match spread_ticks {
            i64::MIN..=1 => 0,
            2 => 1,
            3..=4 => 2,
            _ => 3,
        }
    }

    /// Record a realized mid-price change `delta_mid_ticks = M_{t+τ} - M_t` during training.
    pub fn observe(&mut self, obi: f64, spread_ticks: i64, delta_mid_ticks: f64) {
        let bi = Self::obi_bin(obi);
        let si = Self::spread_bin(spread_ticks);
        self.counts[bi][si] += 1;
        self.sum_delta[bi][si] += delta_mid_ticks;
    }

    /// Finalize table with empirical-Bayes shrinkage toward the zero-centered symmetric prior.
    pub fn finalize(&mut self) {
        let default = Self::default();
        for i in 0..OBI_BINS {
            for s in 0..SPREAD_BINS {
                let n = self.counts[i][s] as f64;
                if n > 0.0 {
                    let prior = default.expected_delta_ticks[i][s] * 0.35;
                    self.expected_delta_ticks[i][s] =
                        (self.sum_delta[i][s] + self.prior_weight * prior) / (n + self.prior_weight);
                }
            }
        }
    }

    /// Query `E[M_{t+τ} - M_t | OBI, Spread]` in ticks.
    #[inline]
    pub fn predict_delta_ticks(&self, obi: f64, spread_ticks: i64) -> f64 {
        let bi = Self::obi_bin(obi);
        let si = Self::spread_bin(spread_ticks);
        self.expected_delta_ticks[bi][si]
    }
}

/// Multi-factor linear Fair Price coefficients (STR-006 Section 5.5).
/// Predicts `FairPrice_ticks - Mid_ticks = β1*OBI + β2*OFI + β3*TFI + β4*LeadLag + β5*Momentum`.
#[derive(Debug, Clone, Copy)]
pub struct MultiFactorWeights {
    pub beta_obi: f64,
    pub beta_ofi: f64,
    pub beta_tfi: f64,
    pub beta_lead_lag: f64,
    pub beta_momentum: f64,
    /// Blend weight between empirical Microprice adjustment and linear multi-factor adjustment.
    pub microprice_blend: f64,
}

impl Default for MultiFactorWeights {
    fn default() -> Self {
        Self {
            beta_obi: 0.35,
            beta_ofi: 0.25,
            beta_tfi: 0.30,
            beta_lead_lag: 0.65,
            beta_momentum: 0.15,
            microprice_blend: 0.35,
        }
    }
}

/// Real-time microstructure feature vector at timestamp `t`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MicrostructureSignals {
    pub mid_ticks: f64,
    pub spread_ticks: f64,
    pub weighted_mid_ticks: f64,
    pub microprice_ticks: f64,
    pub multi_factor_fair_ticks: f64,
    /// Centered top-of-book + multi-level OBI in [-1, 1].
    pub obi: f64,
    /// Normalized Order Flow Imbalance (Cont–Kukanov–Stoikov EWMA) in [-1, 1].
    pub ofi: f64,
    /// Normalized Trade Flow Imbalance (signed aggressive volume EWMA) in [-1, 1].
    pub tfi: f64,
    /// Lead-Lag divergence (`lead_mid_ticks - local_mid_ticks`) in ticks.
    pub lead_lag_ticks: f64,
    /// Ultra-short-term mid-price momentum in ticks.
    pub momentum_ticks: f64,
    /// Estimated short-horizon volatility (ticks / sqrt(sec)).
    pub ewma_vol_ticks: f64,
    /// Composite adverse-selection toxicity score >= 0 (higher = more toxic informed flow).
    pub toxicity: f64,
    pub regime: VolRegime,
}

impl Default for VolRegime {
    fn default() -> Self {
        VolRegime::Normal
    }
}

/// Stateful online signal & fair-price engine.
pub struct FairPriceEngine {
    pub spec: InstrumentSpec,
    pub microprice_table: MicropriceTable,
    pub weights: MultiFactorWeights,

    // Previous BBO for Cont–Kukanov–Stoikov OFI calculation
    prev_bbo: BboSnapshot,
    prev_ts: TimestampNs,

    // EWMA accumulators
    ofi_num: f64,
    ofi_den: f64,
    tfi_num: f64,
    tfi_den: f64,
    ewma_mid: f64,
    ewma_var_ticks_per_sec: f64,
    lead_mid_ticks: Option<f64>,
    current_regime: VolRegime,
    last_signals: MicrostructureSignals,
}

impl FairPriceEngine {
    pub fn new(
        spec: InstrumentSpec,
        microprice_table: MicropriceTable,
        weights: MultiFactorWeights,
    ) -> Self {
        Self {
            spec,
            microprice_table,
            weights,
            prev_bbo: BboSnapshot::default(),
            prev_ts: 0,
            ofi_num: 0.0,
            ofi_den: 1e-6,
            tfi_num: 0.0,
            tfi_den: 1e-6,
            ewma_mid: 0.0,
            ewma_var_ticks_per_sec: 4.0,
            lead_mid_ticks: None,
            current_regime: VolRegime::Normal,
            last_signals: MicrostructureSignals::default(),
        }
    }

    pub fn last_signals(&self) -> MicrostructureSignals {
        self.last_signals
    }

    /// Update microstructure features from the latest event and current order book state.
    pub fn on_event(
        &mut self,
        ts: TimestampNs,
        event: &MarketEventKind,
        book: &OrderBook,
    ) -> MicrostructureSignals {
        let dt_sec = if self.prev_ts > 0 && ts > self.prev_ts {
            (ts - self.prev_ts) as f64 * 1e-9
        } else {
            1e-3
        };
        let dt_clamped = dt_sec.clamp(1e-5, 1.0);

        // Exponential decay factors tuned for HFT horizons (~250ms for OFI/TFI, ~500ms for momentum, ~2s for vol)
        let decay_flow = (-dt_clamped / 0.25).exp();
        let decay_mom = (-dt_clamped / 0.40).exp();
        let decay_vol = (-dt_clamped / 2.00).exp();

        self.ofi_num *= decay_flow;
        self.ofi_den = (self.ofi_den * decay_flow).max(1.0);
        self.tfi_num *= decay_flow;
        self.tfi_den = (self.tfi_den * decay_flow).max(1.0);

        match *event {
            MarketEventKind::Execute {
                aggressor, qty, ..
            } => {
                let q = qty as f64;
                self.tfi_num += aggressor.sign() * q;
                self.tfi_den += q;
            }
            MarketEventKind::LeadingMarketTick {
                lead_mid_price,
                regime,
            } => {
                self.lead_mid_ticks = Some(lead_mid_price / self.spec.tick_size);
                self.current_regime = regime;
            }
            _ => {}
        }

        let bbo = book.bbo();
        if !bbo.valid {
            self.prev_ts = ts;
            return self.last_signals;
        }

        let mid = bbo.mid_ticks();
        let spread = bbo.spread_ticks().max(1) as f64;

        // Cont–Kukanov–Stoikov Order Flow Imbalance (OFI):
        // e_n = I(P_b >= P_b_prev) Q_b - I(P_b <= P_b_prev) Q_b_prev
        //     - I(P_a <= P_a_prev) Q_a + I(P_a >= P_a_prev) Q_a_prev
        if self.prev_bbo.valid {
            let mut ofi_delta = 0.0;
            if bbo.bid_price >= self.prev_bbo.bid_price {
                ofi_delta += bbo.bid_qty as f64;
            }
            if bbo.bid_price <= self.prev_bbo.bid_price {
                ofi_delta -= self.prev_bbo.bid_qty as f64;
            }
            if bbo.ask_price <= self.prev_bbo.ask_price {
                ofi_delta -= bbo.ask_qty as f64;
            }
            if bbo.ask_price >= self.prev_bbo.ask_price {
                ofi_delta += self.prev_bbo.ask_qty as f64;
            }
            self.ofi_num += ofi_delta;
            self.ofi_den += ofi_delta.abs();

            // Update realized short-horizon variance (ticks^2 / sec).
            let dmid = mid - self.prev_bbo.mid_ticks();
            if dmid.abs() > 0.0 {
                let inst_var = (dmid * dmid) / dt_clamped.max(1e-3);
                self.ewma_var_ticks_per_sec =
                    decay_vol * self.ewma_var_ticks_per_sec + (1.0 - decay_vol) * inst_var.min(2500.0);
            } else {
                self.ewma_var_ticks_per_sec =
                    (decay_vol * self.ewma_var_ticks_per_sec).max(0.25);
            }
        } else {
            self.ewma_mid = mid;
        }

        // Ultra-short momentum = current mid - fast EWMA mid.
        self.ewma_mid = decay_mom * self.ewma_mid + (1.0 - decay_mom) * mid;
        let momentum = (mid - self.ewma_mid).clamp(-10.0, 10.0);

        // Combine top-of-book OBI (70%) and top-3 multi-level OBI (30%).
        let top_obi = bbo.obi();
        let multi_obi = book.multi_level_obi(3);
        let obi = 0.7 * top_obi + 0.3 * multi_obi;

        let ofi = (self.ofi_num / self.ofi_den).clamp(-1.0, 1.0);
        let tfi = (self.tfi_num / self.tfi_den).clamp(-1.0, 1.0);
        let lead_lag = self
            .lead_mid_ticks
            .map(|lm| (lm - mid).clamp(-15.0, 15.0))
            .unwrap_or(0.0);

        // L2 Weighted Mid (exact STR-006 Section 5.3 formula): M_t + (Spread/2) * OBI_top
        let weighted_mid = mid + 0.5 * spread * top_obi;

        // L3 Empirical Stoikov Microprice (Section 5.4)
        let micro_delta = self
            .microprice_table
            .predict_delta_ticks(top_obi, bbo.spread_ticks());
        let microprice = mid + micro_delta;

        // L4/L5 Multi-Factor Fair Price (Section 5.5)
        let w = &self.weights;
        let linear_adj = w.beta_obi * obi
            + w.beta_ofi * ofi
            + w.beta_tfi * tfi
            + w.beta_lead_lag * lead_lag
            + w.beta_momentum * momentum;

        let multi_factor_fair =
            mid + (1.0 - w.microprice_blend) * linear_adj + w.microprice_blend * micro_delta;

        let ewma_vol = self.ewma_var_ticks_per_sec.sqrt();

        // Adverse-selection toxicity score: spikes when lead-lag, TFI, OFI, or vol surge together.
        let toxicity = 0.55 * lead_lag.abs() + 1.2 * tfi.abs() + 0.8 * ofi.abs() + 0.12 * ewma_vol;

        self.prev_bbo = bbo;
        self.prev_ts = ts;

        self.last_signals = MicrostructureSignals {
            mid_ticks: mid,
            spread_ticks: spread,
            weighted_mid_ticks: weighted_mid,
            microprice_ticks: microprice,
            multi_factor_fair_ticks: multi_factor_fair,
            obi,
            ofi,
            tfi,
            lead_lag_ticks: lead_lag,
            momentum_ticks: momentum,
            ewma_vol_ticks: ewma_vol,
            toxicity,
            regime: self.current_regime,
        };
        self.last_signals
    }
}

/// Calibrate multi-factor weights `[β1, β2, β3, β4, β5]` via Ridge-regularized OLS (`(X^T X + λI)β = X^T y`)
/// using a 5x5 Gaussian elimination solver (zero external dependencies).
pub fn fit_multi_factor_ridge(
    samples: &[([f64; 5], f64)],
    ridge_lambda: f64,
    microprice_blend: f64,
) -> MultiFactorWeights {
    if samples.len() < 25 {
        return MultiFactorWeights::default();
    }

    let mut xtx = [[0.0f64; 5]; 5];
    let mut xty = [0.0f64; 5];

    for (x, y) in samples {
        for i in 0..5 {
            xty[i] += x[i] * y;
            for j in 0..5 {
                xtx[i][j] += x[i] * x[j];
            }
        }
    }
    for i in 0..5 {
        xtx[i][i] += ridge_lambda;
    }

    let beta = solve_5x5(xtx, xty).unwrap_or([0.35, 0.25, 0.30, 0.65, 0.15]);

    MultiFactorWeights {
        beta_obi: beta[0].clamp(-2.0, 2.0),
        beta_ofi: beta[1].clamp(-2.0, 2.0),
        beta_tfi: beta[2].clamp(-2.0, 2.0),
        beta_lead_lag: beta[3].clamp(0.0, 1.5),
        beta_momentum: beta[4].clamp(-1.0, 1.0),
        microprice_blend,
    }
}

fn solve_5x5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        // Partial pivoting
        let mut pivot = col;
        for row in (col + 1)..5 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);

        let diag = a[col][col];
        for row in (col + 1)..5 {
            let factor = a[row][col] / diag;
            for k in col..5 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 5];
    for row in (0..5).rev() {
        let mut sum = b[row];
        for k in (row + 1)..5 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}
