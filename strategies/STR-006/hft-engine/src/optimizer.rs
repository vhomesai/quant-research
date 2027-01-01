//! Walk-Forward Signal Calibration & Strategy Hyperparameter Optimizer
//! (STR-006 Chapters 5.4, 5.5, 12, and 14).
//!
//! Strictly avoids look-ahead / overfitting bias:
//! 1. Fits Empirical Stoikov Microprice table `E[M_{t+τ} - M_t | OBI, Spread]` ONLY on Train tape.
//! 2. Fits Multi-Factor Fair Price weights `[β1..β5]` via Ridge OLS ONLY on Train tape.
//! 3. Runs multi-stage coordinate optimization of quoting & risk parameters on Train tape using
//!    a drawdown- and inventory-penalized risk-adjusted objective.
//! 4. Evaluates final parameters strictly on unseen Out-of-Sample Test tape, alongside a latency
//!    sensitivity sweep (Chapter 3).

use crate::metrics::PerformanceReport;
use crate::orderbook::OrderBook;
use crate::pricing::{
    fit_multi_factor_ridge, FairPriceEngine, MicropriceTable, MultiFactorWeights,
};
use crate::risk::RiskConfig;
use crate::simulator::{run_simulation, LatencyProfile, MarketTape, SimulatorConfig};
use crate::strategy::{OptimizedHftStrategy, OptimizedStrategyParams};

/// Calibrate both the Empirical Stoikov Microprice table and the Ridge Multi-Factor Fair Price
/// weights on `train_tape` predicting `ΔM_τ` at horizon `horizon_ms`.
pub fn calibrate_pricing_models(
    train_tape: &MarketTape,
    horizon_ms: u64,
    ridge_lambda: f64,
) -> (MicropriceTable, MultiFactorWeights) {
    let mut book = OrderBook::with_capacity(4096);
    for ev in &train_tape.initial_book_events {
        book.apply_event(ev);
    }

    let mut engine = FairPriceEngine::new(
        train_tape.spec,
        MicropriceTable::default(),
        MultiFactorWeights::default(),
    );
    let mut micro_table = MicropriceTable::default();
    let mut regression_samples: Vec<([f64; 5], f64)> = Vec::with_capacity(train_tape.events.len() / 2);

    let horizon_ns = horizon_ms * 1_000_000;
    let mids = &train_tape.mid_timeline;

    for (idx, tev) in train_tape.events.iter().enumerate() {
        book.apply_event(&tev.kind);
        let sig = engine.on_event(tev.exchange_ts, &tev.kind, &book);
        let bbo = book.bbo();
        if !bbo.valid || idx % 2 != 0 {
            continue;
        }

        let target_ts = tev.exchange_ts.saturating_add(horizon_ns);
        let pos = mids.partition_point(|&(t, _)| t < target_ts);
        if pos >= mids.len() {
            continue;
        }
        let future_mid = mids[pos].1;
        let delta_mid = (future_mid - sig.mid_ticks).clamp(-12.0, 12.0);

        micro_table.observe(bbo.obi(), bbo.spread_ticks(), delta_mid);
        regression_samples.push((
            [
                sig.obi,
                sig.ofi,
                sig.tfi,
                sig.lead_lag_ticks,
                sig.momentum_ticks,
            ],
            delta_mid,
        ));
    }

    micro_table.finalize();
    let weights = fit_multi_factor_ridge(&regression_samples, ridge_lambda, 0.30);
    (micro_table, weights)
}

/// Risk-adjusted objective function for walk-forward optimization:
/// Rewards net PnL and positive 1s Markout, penalizes max drawdown, excessive inventory,
/// and degenerate zero-trade solutions.
pub fn risk_adjusted_score(rep: &PerformanceReport) -> f64 {
    if rep.total_fills < 25 {
        return -10_000.0;
    }
    let pnl = rep.net_pnl_usd;
    let dd_penalty = 0.65 * rep.max_drawdown_usd;
    let inv_penalty = 0.12 * (rep.final_inventory_lots.abs() as f64);
    let markout_bonus = 18.0 * rep.avg_net_markout_1s_bps;
    pnl - dd_penalty - inv_penalty + markout_bonus
}

#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub calibrated_weights: MultiFactorWeights,
    pub best_params: OptimizedStrategyParams,
    pub best_train_score: f64,
    pub train_trials: usize,
    pub train_report: PerformanceReport,
    pub oos_test_report: PerformanceReport,
}

/// Run walk-forward calibration + coordinate search optimization on `train_tape`,
/// then evaluate the winning configuration strictly out-of-sample on `test_tape`.
pub fn run_walk_forward_optimization(
    train_tape: &MarketTape,
    test_tape: &MarketTape,
    base_sim_cfg: SimulatorConfig,
) -> OptimizationResult {
    // Stage 1: Fit Stoikov Microprice + Ridge Multi-Factor Fair Price strictly on Train tape.
    let (micro_table, weights) = calibrate_pricing_models(train_tape, 200, 35.0);

    let eval_train = |params: OptimizedStrategyParams| -> (f64, PerformanceReport) {
        let pricing = FairPriceEngine::new(train_tape.spec, micro_table.clone(), weights);
        let mut strat = OptimizedHftStrategy::new(pricing, RiskConfig::default(), params);
        let out = run_simulation(train_tape, &mut strat, base_sim_cfg, Some("Opt Trial"));
        (risk_adjusted_score(&out.report), out.report)
    };

    let mut best_params = OptimizedStrategyParams::default();
    let (mut best_score, mut best_train_report) = eval_train(best_params);
    let mut trials = 1usize;

    // Stage 2: Coarse grid over the two highest-impact levers (adverse selection & vol spread)
    for &as_scale in &[0.35, 0.55, 0.78] {
        for &vol_scale in &[0.25, 0.45, 0.70] {
            let mut cand = best_params;
            cand.adverse_selection_scale = as_scale;
            cand.vol_spread_scale = vol_scale;
            let (sc, rep) = eval_train(cand);
            trials += 1;
            if sc > best_score {
                best_score = sc;
                best_params = cand;
                best_train_report = rep;
            }
        }
    }

    // Stage 3: Coordinate refinement over Avellaneda-Stoikov gamma, queue bonus, toxicity pull, and min edge
    for &gamma in &[0.025, 0.055, 0.095, 0.14] {
        let mut cand = best_params;
        cand.risk_aversion_gamma = gamma;
        let (sc, rep) = eval_train(cand);
        trials += 1;
        if sc > best_score {
            best_score = sc;
            best_params = cand;
            best_train_report = rep;
        }
    }

    for &q_bonus in &[0.15, 0.45, 0.80] {
        let mut cand = best_params;
        cand.queue_keep_bonus_ticks = q_bonus;
        let (sc, rep) = eval_train(cand);
        trials += 1;
        if sc > best_score {
            best_score = sc;
            best_params = cand;
            best_train_report = rep;
        }
    }

    for &tox_thresh in &[1.4, 2.0, 2.8] {
        let mut cand = best_params;
        cand.toxicity_pull_threshold = tox_thresh;
        let (sc, rep) = eval_train(cand);
        trials += 1;
        if sc > best_score {
            best_score = sc;
            best_params = cand;
            best_train_report = rep;
        }
    }

    for &min_edge in &[0.20, 0.40, 0.65] {
        let mut cand = best_params;
        cand.min_make_edge_ticks = min_edge;
        let (sc, rep) = eval_train(cand);
        trials += 1;
        if sc > best_score {
            best_score = sc;
            best_params = cand;
            best_train_report = rep;
        }
    }

    for &enable_taker in &[false, true] {
        let mut cand = best_params;
        cand.enable_taker_leg = enable_taker;
        let (sc, rep) = eval_train(cand);
        trials += 1;
        if sc > best_score {
            best_score = sc;
            best_params = cand;
            best_train_report = rep;
        }
    }

    // Stage 4: Strict Out-of-Sample evaluation on unseen Test tape!
    let test_pricing = FairPriceEngine::new(test_tape.spec, micro_table, weights);
    let mut test_strat = OptimizedHftStrategy::new(test_pricing, RiskConfig::default(), best_params);
    let oos_out = run_simulation(
        test_tape,
        &mut test_strat,
        base_sim_cfg,
        Some("Optimized HFT (Out-of-Sample Test)"),
    );

    OptimizationResult {
        calibrated_weights: weights,
        best_params,
        best_train_score: best_score,
        train_trials: trials,
        train_report: best_train_report,
        oos_test_report: oos_out.report,
    }
}

/// Run a latency sensitivity sweep across one-way latencies (STR-006 Chapter 3 & Section 14).
pub fn run_latency_sweep(
    test_tape: &MarketTape,
    micro_table: &MicropriceTable,
    weights: MultiFactorWeights,
    params: OptimizedStrategyParams,
    latencies_ms: &[f64],
    seed: u64,
) -> Vec<(f64, PerformanceReport)> {
    let mut out = Vec::with_capacity(latencies_ms.len());
    for &lat_ms in latencies_ms {
        let pricing = FairPriceEngine::new(test_tape.spec, micro_table.clone(), weights);
        let mut strat = OptimizedHftStrategy::new(pricing, RiskConfig::default(), params);
        let cfg = SimulatorConfig {
            latency: LatencyProfile::scaled(lat_ms),
            ..SimulatorConfig::realistic(seed)
        };
        let label = format!("Latency {:.1}ms", lat_ms);
        let rep = run_simulation(test_tape, &mut strat, cfg, Some(&label)).report;
        out.push((lat_ms, rep));
    }
    out
}
