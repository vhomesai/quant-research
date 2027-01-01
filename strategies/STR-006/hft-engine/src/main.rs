//! STR-006 HFT Engine CLI Runner:
//! Executes:
//! 1. Hot-path throughput & nanosecond tick-to-trade benchmark
//! 2. Naive vs. Realistic Simulator comparison (Chapter 11 backtest illusion)
//! 3. Walk-Forward Calibration & Optimization (Baseline vs. Optimized Out-of-Sample)
//! 4. Multi-Horizon Markout Decomposition & Volatility-Regime Matrix (Chapter 8)
//! 5. Latency Sensitivity Sweep & Alpha Decay Analysis (Chapter 3)
//! 6. Simulator Credibility Calibration Loop (Section 12.4)
//! 7. Exports structured JSON results to `results/str006_results.json`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use str006_hft_engine::math002::{
    risk_constrained_kelly, run_math002_monte_carlo, solve_misclassification_breakeven,
};
use str006_hft_engine::metrics::{
    alpha_decay_remaining, max_acceptable_latency_ms, PerformanceReport,
};
use str006_hft_engine::okx::{load_okx_jsonl, run_okx_paper_analysis, OkxPaperAnalysis};
use str006_hft_engine::optimizer::{
    calibrate_pricing_models, run_latency_sweep, run_walk_forward_optimization,
};
use str006_hft_engine::orderbook::OrderBook;
use str006_hft_engine::pricing::{FairPriceEngine, MicropriceTable, MultiFactorWeights};
use str006_hft_engine::risk::RiskConfig;
use str006_hft_engine::simulator::{
    calibrate_simulator, generate_synthetic_tape, run_simulation, split_tape_walk_forward,
    LatencyProfile, SimulationMode, SimulatorConfig,
};
use str006_hft_engine::str007::{
    compare_equal_vs_size_weighted_markout, evaluate_cancel_vs_keep, evaluate_thin_queue_signal,
    CancelDecisionInputs,
};
use str006_hft_engine::str008::{evaluate_crn_speed_value, run_str008_worked_example};
use str006_hft_engine::strategy::{BaselineStrategy, OptimizedHftStrategy, OptimizedStrategyParams};
use str006_hft_engine::types::{InstrumentSpec, MarketEventKind, Rng, Side};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // STR-007 + STR-008 + MATH-002 Unified Research Suite Mode:
    if args.iter().any(|a| a == "--research-suite") {
        run_research_suite_cli();
        return;
    }

    // OKX Live Recording Replay & Paper-Trading Mode:
    //   cargo run --release -- --okx-jsonl recordings/DOGE-USDT.jsonl [recordings/BTC-USDT.jsonl ...]
    if let Some(pos) = args.iter().position(|a| a == "--okx-jsonl") {
        let paths: Vec<&String> = args[pos + 1..]
            .iter()
            .take_while(|a| !a.starts_with("--"))
            .collect();
        if paths.is_empty() {
            eprintln!("Usage: str006-hft-engine --okx-jsonl <file1.jsonl> [file2.jsonl ...]");
            std::process::exit(1);
        }
        run_okx_cli(&paths);
        return;
    }

    let num_events: usize = args
        .iter()
        .position(|a| a == "--events")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(28_000);

    println!("==============================================================================");
    println!("  STR-006 HFT Engine — Executable Research, Simulator & Walk-Forward Optimizer");
    println!("==============================================================================\n");

    // -------------------------------------------------------------------------
    // 1. Hot-Path OrderBook + FairPrice Throughput Benchmark
    // -------------------------------------------------------------------------
    let (bench_ops_per_sec, bench_ns_per_op) = run_hot_path_benchmark(200_000);
    println!(
        "[1] Hot-Path OrderBook + FairPrice Benchmark (200,000 L3 events):\n    Throughput: {:.2} M events/sec | Mean latency: {:.0} ns/event\n",
        bench_ops_per_sec / 1e6,
        bench_ns_per_op
    );

    // -------------------------------------------------------------------------
    // 2. Generate Synthetic Microstructure Tape & Split Train (60%) / OOS Test (40%)
    // -------------------------------------------------------------------------
    let spec = InstrumentSpec::default();
    let tape = generate_synthetic_tape(spec, num_events, 2026_1231);
    let (train_tape, test_tape) = split_tape_walk_forward(&tape, 0.60);
    println!(
        "[2] Microstructure Tape Generated: {} total events -> Train: {} | Out-of-Sample Test: {}\n",
        tape.events.len(),
        train_tape.events.len(),
        test_tape.events.len()
    );

    // -------------------------------------------------------------------------
    // 3. Backtest Illusion: Naive vs. Realistic Simulator on Baseline Strategy (OOS Test)
    // -------------------------------------------------------------------------
    let mut base_naive_strat = BaselineStrategy::new(
        spec,
        FairPriceEngine::new(spec, MicropriceTable::default(), MultiFactorWeights::default()),
    );
    let base_naive = run_simulation(
        &test_tape,
        &mut base_naive_strat,
        SimulatorConfig::naive(42),
        Some("Baseline (Naive 0ms Backtest)"),
    );

    let realistic_cfg = SimulatorConfig::realistic(42);
    let mut base_real_strat = BaselineStrategy::new(
        spec,
        FairPriceEngine::new(spec, MicropriceTable::default(), MultiFactorWeights::default()),
    );
    let base_real = run_simulation(
        &test_tape,
        &mut base_real_strat,
        realistic_cfg,
        Some("Baseline (Realistic Event Sim)"),
    );

    // -------------------------------------------------------------------------
    // 4. Walk-Forward Signal Calibration & Strategy Optimization (Train -> OOS Test)
    // -------------------------------------------------------------------------
    let opt = run_walk_forward_optimization(&train_tape, &test_tape, realistic_cfg);

    println!("[3] Calibrated Ridge Multi-Factor Fair Price Weights (fitted strictly on Train):");
    println!(
        "    beta_OBI={:+.3}, beta_OFI={:+.3}, beta_TFI={:+.3}, beta_LeadLag={:+.3}, beta_Mom={:+.3}, microprice_blend={:.2}",
        opt.calibrated_weights.beta_obi,
        opt.calibrated_weights.beta_ofi,
        opt.calibrated_weights.beta_tfi,
        opt.calibrated_weights.beta_lead_lag,
        opt.calibrated_weights.beta_momentum,
        opt.calibrated_weights.microprice_blend
    );
    println!("[4] Walk-Forward Optimized Hyperparameters ({} train trials):", opt.train_trials);
    println!(
        "    gamma={:.3}, vol_spread={:.2}, as_scale={:.2}, queue_bonus={:.2}, tox_pull={:.2}, min_edge={:.2}, taker={}\n",
        opt.best_params.risk_aversion_gamma,
        opt.best_params.vol_spread_scale,
        opt.best_params.adverse_selection_scale,
        opt.best_params.queue_keep_bonus_ticks,
        opt.best_params.toxicity_pull_threshold,
        opt.best_params.min_make_edge_ticks,
        opt.best_params.enable_taker_leg
    );

    // Print Strategy Comparison Table (All on identical Out-of-Sample Test Tape!)
    println!("[5] Out-of-Sample Performance Comparison (Test Tape):");
    print_comparison_table(&[&base_naive.report, &base_real.report, &opt.oos_test_report]);

    // -------------------------------------------------------------------------
    // 5. Multi-Horizon Markout Decomposition (Chapter 8.2 & 8.3)
    // -------------------------------------------------------------------------
    println!("\n[6] Decomposed Markout Curve — Baseline Realistic vs. Optimized OOS (bps):");
    print_markout_comparison(&base_real.report, &opt.oos_test_report);

    println!("\n[7] Stratified 1s Net Markout by Volatility Regime (Section 8.3):");
    println!(
        "    {:<10} | {:>16} | {:>16}",
        "Regime", "Baseline (bps)", "Optimized (bps)"
    );
    println!("    {:-<10}-+-{:-<16}-+-{:-<16}", "", "", "");
    for i in 0..4 {
        let (reg, cb, vb) = base_real.report.markout_1s_by_regime_bps[i];
        let (_, co, vo) = opt.oos_test_report.markout_1s_by_regime_bps[i];
        println!(
            "    {:<10} | {:>+8.2} ({:>4}) | {:>+8.2} ({:>4})",
            reg.name(),
            vb,
            cb,
            vo,
            co
        );
    }

    // -------------------------------------------------------------------------
    // 6. Latency Sensitivity Sweep & Alpha Decay (Chapter 3)
    // -------------------------------------------------------------------------
    let (micro_table, weights) = calibrate_pricing_models(&train_tape, 200, 35.0);
    let latencies = [0.5, 1.5, 3.0, 6.0, 12.0, 25.0];
    let sweep = run_latency_sweep(
        &test_tape,
        &micro_table,
        weights,
        opt.best_params,
        &latencies,
        42,
    );
    println!("\n[8] Latency Sensitivity Sweep (Optimized Strategy on OOS Test):");
    println!(
        "    {:>9} | {:>7} | {:>10} | {:>11} | {:>11} | {:>11}",
        "1-Way ms", "Fills", "Net PnL $", "100ms Mkt", "1s Mkt", "CIF Fill%"
    );
    println!(
        "    {:-<9}-+-{:-<7}-+-{:-<10}-+-{:-<11}-+-{:-<11}-+-{:-<11}",
        "", "", "", "", "", ""
    );
    for (lat, rep) in &sweep {
        println!(
            "    {:>7.1}ms | {:>7} | {:>+10.2} | {:>+8.2} bp | {:>+8.2} bp | {:>9.2}%",
            lat,
            rep.total_fills,
            rep.net_pnl_usd,
            rep.avg_net_markout_100ms_bps,
            rep.avg_net_markout_1s_bps,
            rep.cancel_in_flight_rate_pct
        );
    }
    let tmax = max_acceptable_latency_ms(3.0, 1.0, 10.0);
    println!(
        "    STR-006 Ch.3 Reference Check (alpha0=3bp, C=1bp, half-life=10ms): t_max = {:.2} ms (at 5ms: {:.3} bp)",
        tmax,
        alpha_decay_remaining(3.0, 10.0, 5.0)
    );

    // -------------------------------------------------------------------------
    // 7. Section 12.4 Simulator Credibility Calibration Loop
    // -------------------------------------------------------------------------
    // Simulate a "live ground truth" run with slightly heavier hidden queue & 3.4ms latency,
    // then run the automated calibration loop to align an optimistic simulator with live!
    let live_truth_cfg = SimulatorConfig {
        mode: SimulationMode::Realistic,
        latency: LatencyProfile::scaled(3.4),
        queue_cancel_ahead_ratio: 0.40,
        hidden_queue_factor: 1.10,
        seed: 99,
    };
    let mut live_strat = OptimizedHftStrategy::new(
        FairPriceEngine::new(test_tape.spec, micro_table.clone(), weights),
        RiskConfig::default(),
        opt.best_params,
    );
    let live_ref = run_simulation(&test_tape, &mut live_strat, live_truth_cfg, Some("Live Reference")).report;

    let cal = calibrate_simulator(
        &test_tape,
        &live_ref,
        || {
            OptimizedHftStrategy::new(
                FairPriceEngine::new(test_tape.spec, micro_table.clone(), weights),
                RiskConfig::default(),
                opt.best_params,
            )
        },
        42,
    );

    println!("\n[9] Section 12.4 Simulator Credibility Calibration (Live vs. Uncalibrated vs. Calibrated):");
    println!(
        "    {:<30} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Metric", "Live Ref", "Uncal Sim", "Bias Bef", "Cal Sim", "Bias Aft"
    );
    println!(
        "    {:-<30}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<10}",
        "", "", "", "", "", ""
    );
    for row in &cal.rows {
        println!(
            "    {:<30} | {:>+10.2} | {:>+10.2} | {:>+10.2} | {:>+10.2} | {:>+10.2}",
            row.metric,
            row.live_value,
            row.uncalibrated_sim,
            row.bias_before,
            row.calibrated_sim,
            row.bias_after
        );
    }
    println!(
        "    Calibration L2 Error reduced: {:.3} -> {:.3} (best queue_cancel_ratio={:.2}, hidden_queue_factor={:.2})",
        cal.error_before, cal.error_after, cal.best_queue_cancel_ratio, cal.best_hidden_queue_factor
    );

    // -------------------------------------------------------------------------
    // 8. Export JSON Telemetry for Visualization / Further Research
    // -------------------------------------------------------------------------
    let out_dir = Path::new("results");
    if fs::create_dir_all(out_dir).is_ok() {
        let json = serialize_results_json(
            bench_ops_per_sec,
            bench_ns_per_op,
            &base_naive.report,
            &base_real.report,
            &opt.oos_test_report,
            &sweep,
            &cal.rows,
            cal.error_before,
            cal.error_after,
            &opt,
        );
        let out_path = out_dir.join("str006_results.json");
        if fs::write(&out_path, json).is_ok() {
            println!("\n[10] Exported structured results to {}", out_path.display());
        }
    }
}

fn run_hot_path_benchmark(iterations: usize) -> (f64, f64) {
    let spec = InstrumentSpec::default();
    let mut book = OrderBook::with_capacity(8192);
    let mut pricing = FairPriceEngine::new(
        spec,
        MicropriceTable::default(),
        MultiFactorWeights::default(),
    );
    let mut rng = Rng::from_seed(777);

    // Seed initial depth
    for i in 1..=20i64 {
        book.add_order(i as u64, Side::Bid, 100_000 - i, 50, false);
        book.add_order((100 + i) as u64, Side::Ask, 100_000 + i, 50, false);
    }

    let mut events = Vec::with_capacity(iterations);
    let mut oid = 1000u64;
    for i in 0..iterations {
        let side = if i % 2 == 0 { Side::Bid } else { Side::Ask };
        let px = if side == Side::Bid {
            99_999 - (rng.next_u64() % 5) as i64
        } else {
            100_001 + (rng.next_u64() % 5) as i64
        };
        if i % 3 == 0 {
            oid += 1;
            events.push(MarketEventKind::Add {
                order_id: oid,
                side,
                price: px,
                qty: 15,
            });
        } else if i % 3 == 1 {
            events.push(MarketEventKind::Execute {
                order_id: oid,
                aggressor: side.opposite(),
                price: px,
                qty: 5,
            });
        } else {
            events.push(MarketEventKind::Delete { order_id: oid });
        }
    }

    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for (idx, ev) in events.iter().enumerate() {
        book.apply_event(ev);
        let sig = pricing.on_event((idx as u64 + 1) * 100_000, ev, &book);
        acc += sig.multi_factor_fair_ticks;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    std::hint::black_box(acc);
    let ops_per_sec = iterations as f64 / elapsed.max(1e-9);
    let ns_per_op = (elapsed * 1e9) / iterations as f64;
    (ops_per_sec, ns_per_op)
}

fn print_comparison_table(reports: &[&PerformanceReport]) {
    println!(
        "    {:<34} | {:>6} | {:>9} | {:>8} | {:>9} | {:>9} | {:>8} | {:>6} | {:>6}",
        "Strategy / Mode",
        "Fills",
        "Net PnL$",
        "MaxDD$",
        "$/1M Vol",
        "1s Mkt bp",
        "Win% 1s",
        "N_eff",
        "CIF%"
    );
    println!(
        "    {:-<34}-+-{:-<6}-+-{:-<9}-+-{:-<8}-+-{:-<9}-+-{:-<9}-+-{:-<8}-+-{:-<6}-+-{:-<6}",
        "", "", "", "", "", "", "", "", ""
    );
    for r in reports {
        println!(
            "    {:<34} | {:>6} | {:>+9.2} | {:>8.2} | {:>+9.1} | {:>+9.2} | {:>7.1}% | {:>6.0} | {:>5.1}%",
            r.label,
            r.total_fills,
            r.net_pnl_usd,
            r.max_drawdown_usd,
            r.pnl_per_million_usd,
            r.avg_net_markout_1s_bps,
            r.win_rate_1s_pct,
            r.effective_trades_neff,
            r.cancel_in_flight_rate_pct
        );
    }
}

fn print_markout_comparison(base: &PerformanceReport, opt: &PerformanceReport) {
    println!(
        "    {:>8} | {:>9} {:>9} {:>9} | {:>9} {:>9} {:>9}",
        "Horizon",
        "Base SC",
        "Base Move",
        "Base Net",
        "Opt SC",
        "Opt Move",
        "Opt Net"
    );
    println!(
        "    {:-<8}-+-{:-<29}-+-{:-<29}",
        "", "", ""
    );
    for (b, o) in base.markout_curve.iter().zip(opt.markout_curve.iter()) {
        println!(
            "    {:>6}ms | {:>+9.2} {:>+9.2} {:>+9.2} | {:>+9.2} {:>+9.2} {:>+9.2}",
            b.horizon_ms,
            b.spread_capture_bps,
            b.price_move_bps,
            b.net_markout_bps,
            o.spread_capture_bps,
            o.price_move_bps,
            o.net_markout_bps
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn serialize_results_json(
    bench_ops_per_sec: f64,
    bench_ns_per_op: f64,
    base_naive: &PerformanceReport,
    base_real: &PerformanceReport,
    opt_oos: &PerformanceReport,
    sweep: &[(f64, PerformanceReport)],
    cal_rows: &[str006_hft_engine::simulator::CalibrationRow],
    cal_err_before: f64,
    cal_err_after: f64,
    opt: &str006_hft_engine::optimizer::OptimizationResult,
) -> String {
    let report_json = |r: &PerformanceReport| -> String {
        let curve: Vec<String> = r
            .markout_curve
            .iter()
            .map(|m| {
                format!(
                    "{{\"horizon_ms\":{},\"spread_capture_bps\":{:.4},\"price_move_bps\":{:.4},\"gross_markout_bps\":{:.4},\"net_markout_bps\":{:.4}}}",
                    m.horizon_ms, m.spread_capture_bps, m.price_move_bps, m.gross_markout_bps, m.net_markout_bps
                )
            })
            .collect();
        let regimes: Vec<String> = r
            .markout_1s_by_regime_bps
            .iter()
            .map(|(reg, cnt, val)| {
                format!(
                    "{{\"regime\":\"{}\",\"count\":{},\"net_markout_1s_bps\":{:.4}}}",
                    reg.name(),
                    cnt,
                    val
                )
            })
            .collect();
        format!(
            "{{\"label\":\"{}\",\"total_fills\":{},\"maker_fills\":{},\"taker_fills\":{},\"fill_rate_pct\":{:.2},\"cancel_in_flight_rate_pct\":{:.2},\"volume_usd\":{:.2},\"net_pnl_usd\":{:.2},\"fees_usd\":{:.2},\"max_drawdown_usd\":{:.2},\"pnl_per_million_usd\":{:.2},\"avg_spread_capture_bps\":{:.4},\"avg_adverse_100ms_bps\":{:.4},\"avg_adverse_1s_bps\":{:.4},\"avg_net_markout_100ms_bps\":{:.4},\"avg_net_markout_1s_bps\":{:.4},\"win_rate_1s_pct\":{:.2},\"effective_trades_neff\":{:.2},\"trade_autocorr_rho\":{:.4},\"sharpe_proxy\":{:.3},\"t2t_p50_us\":{:.3},\"t2t_p99_us\":{:.3},\"markout_curve\":[{}],\"regimes\":[{}]}}",
            r.label,
            r.total_fills,
            r.maker_fills,
            r.taker_fills,
            r.fill_rate_pct,
            r.cancel_in_flight_rate_pct,
            r.volume_usd,
            r.net_pnl_usd,
            r.fees_usd,
            r.max_drawdown_usd,
            r.pnl_per_million_usd,
            r.avg_spread_capture_bps,
            r.avg_adverse_100ms_bps,
            r.avg_adverse_1s_bps,
            r.avg_net_markout_100ms_bps,
            r.avg_net_markout_1s_bps,
            r.win_rate_1s_pct,
            r.effective_trades_neff,
            r.trade_autocorr_rho,
            r.sharpe_proxy,
            r.tick_to_trade_latency.p50_us,
            r.tick_to_trade_latency.p99_us,
            curve.join(","),
            regimes.join(",")
        )
    };

    let sweep_json: Vec<String> = sweep
        .iter()
        .map(|(lat, rep)| {
            format!(
                "{{\"latency_ms\":{:.2},\"fills\":{},\"net_pnl_usd\":{:.2},\"net_markout_100ms_bps\":{:.4},\"net_markout_1s_bps\":{:.4},\"cif_rate_pct\":{:.2}}}",
                lat,
                rep.total_fills,
                rep.net_pnl_usd,
                rep.avg_net_markout_100ms_bps,
                rep.avg_net_markout_1s_bps,
                rep.cancel_in_flight_rate_pct
            )
        })
        .collect();

    let cal_json: Vec<String> = cal_rows
        .iter()
        .map(|c| {
            format!(
                "{{\"metric\":\"{}\",\"live\":{:.4},\"uncalibrated\":{:.4},\"calibrated\":{:.4},\"bias_before\":{:.4},\"bias_after\":{:.4}}}",
                c.metric, c.live_value, c.uncalibrated_sim, c.calibrated_sim, c.bias_before, c.bias_after
            )
        })
        .collect();

    format!(
        "{{\n  \"benchmark\": {{\"ops_per_sec\": {:.1}, \"ns_per_event\": {:.1}}},\n  \"calibrated_weights\": {{\"beta_obi\": {:.4}, \"beta_ofi\": {:.4}, \"beta_tfi\": {:.4}, \"beta_lead_lag\": {:.4}, \"beta_momentum\": {:.4}, \"microprice_blend\": {:.2}}},\n  \"optimized_params\": {{\"risk_aversion_gamma\": {:.4}, \"vol_spread_scale\": {:.3}, \"adverse_selection_scale\": {:.3}, \"queue_keep_bonus_ticks\": {:.3}, \"toxicity_pull_threshold\": {:.3}, \"min_make_edge_ticks\": {:.3}, \"enable_taker_leg\": {}}},\n  \"baseline_naive\": {},\n  \"baseline_realistic\": {},\n  \"optimized_oos\": {},\n  \"latency_sweep\": [{}],\n  \"calibration\": {{\"error_before\": {:.4}, \"error_after\": {:.4}, \"rows\": [{}]}}\n}}\n",
        bench_ops_per_sec,
        bench_ns_per_op,
        opt.calibrated_weights.beta_obi,
        opt.calibrated_weights.beta_ofi,
        opt.calibrated_weights.beta_tfi,
        opt.calibrated_weights.beta_lead_lag,
        opt.calibrated_weights.beta_momentum,
        opt.calibrated_weights.microprice_blend,
        opt.best_params.risk_aversion_gamma,
        opt.best_params.vol_spread_scale,
        opt.best_params.adverse_selection_scale,
        opt.best_params.queue_keep_bonus_ticks,
        opt.best_params.toxicity_pull_threshold,
        opt.best_params.min_make_edge_ticks,
        opt.best_params.enable_taker_leg,
        report_json(base_naive),
        report_json(base_real),
        report_json(opt_oos),
        sweep_json.join(","),
        cal_err_before,
        cal_err_after,
        cal_json.join(",")
    )
}

fn run_okx_cli(paths: &[&String]) {
    println!("==============================================================================");
    println!("  STR-006 HFT Engine — OKX Live Market Data Paper-Trading & Fee Break-Even");
    println!("==============================================================================\n");

    let mut all_analyses: Vec<OkxPaperAnalysis> = Vec::new();

    for path in paths {
        let (tape, summary) = match load_okx_jsonl(path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[ERROR] {}: {}", path, e);
                continue;
            }
        };

        println!(
            "--- {} ({}) ---",
            summary.inst_id, path
        );
        println!(
            "  Duration: {:.1}s | Book Updates: {} | Trades: {} (${:.2} vol) | Events: {} | Seq Gaps: {}",
            summary.duration_sec,
            summary.book_updates,
            summary.trade_prints,
            summary.trade_volume_usd,
            summary.total_events,
            summary.seq_gaps
        );
        println!(
            "  Mean Mid: ${:.6} | Tick: {} | Mean Spread: {:.2} ticks ({:.2} bp, P95: {:.2} bp)",
            summary.mean_mid_usd,
            summary.tick_size,
            summary.mean_spread_ticks,
            summary.mean_spread_bps,
            summary.p95_spread_bps
        );
        println!(
            "  Measured OKX Feed Latency: P50={:.1} ms | P99={:.1} ms",
            summary.feed_latency_p50_ms, summary.feed_latency_p99_ms
        );

        let analysis = run_okx_paper_analysis(&tape, summary);

        println!(
            "\n  [Gross 0-Fee OOS Microstructure Edge] (Train 50% -> OOS Test 50%):"
        );
        print_comparison_table(&[&analysis.baseline_zero_fee, &analysis.optimized_zero_fee]);

        println!("\n  [Decomposed Markout Curve on Live OKX OOS Fills (0 bp Gross, bps)]:");
        print_markout_comparison(&analysis.baseline_zero_fee, &analysis.optimized_zero_fee);

        println!("\n  [OKX Spot Fee-Tier Break-Even Sweep (Optimized HFT on Live OKX OOS)]:");
        println!(
            "    {:<20} | {:>9} | {:>6} | {:>9} | {:>10} | {:>10} | {:>10}",
            "OKX Fee Tier", "Maker bp", "Fills", "Net PnL$", "Fees$", "1s NetMkt", "$/1M Vol"
        );
        println!(
            "    {:-<20}-+-{:-<9}-+-{:-<6}-+-{:-<9}-+-{:-<10}-+-{:-<10}-+-{:-<10}",
            "", "", "", "", "", "", ""
        );
        for item in &analysis.fee_tier_sweep {
            let r = &item.report;
            println!(
                "    {:<20} | {:>+6.1} bp | {:>6} | {:>+9.4} | {:>+10.4} | {:>+7.2} bp | {:>+10.1}",
                item.tier.name,
                item.tier.maker_fee_bps,
                r.total_fills,
                r.net_pnl_usd,
                r.fees_usd,
                r.avg_net_markout_1s_bps,
                r.pnl_per_million_usd
            );
        }
        println!(
            "  => Live OBI -> 1s Mid IC: {:+.3} | Theoretical Max Maker Fee (Half-Spread, 0 AS): {:+.2} bp",
            analysis.live_obi_1s_ic,
            analysis.half_spread_ceiling_bps
        );
        if !analysis.lead_lag_decay.is_empty() {
            let decay_str: Vec<String> = analysis
                .lead_lag_decay
                .iter()
                .map(|p| format!("{}ms={:+.3}", p.horizon_ms, p.ic))
                .collect();
            println!(
                "  => Cross-Venue Lead-Lag IC ({} lead ticks): {}",
                analysis.summary.lead_ticks,
                decay_str.join(" | ")
            );
        }
        println!(
            "  => Empirical Break-Even Maker Fee on {}: {:+.2} bp (vs OKX Retail VIP0 +8.00 bp; spread gap = {:+.2} bp)\n",
            analysis.summary.inst_id,
            analysis.break_even_maker_fee_bps,
            analysis.half_spread_ceiling_bps - 8.0
        );

        all_analyses.push(analysis);
    }

    if !all_analyses.is_empty() {
        let out_dir = Path::new("results");
        if fs::create_dir_all(out_dir).is_ok() {
            let json = serialize_okx_results_json(&all_analyses);
            let out_path = out_dir.join("okx_paper_results.json");
            if fs::write(&out_path, json).is_ok() {
                println!("[OKX] Exported live paper-trading results to {}", out_path.display());
            }
        }
    }
}

fn serialize_okx_results_json(analyses: &[OkxPaperAnalysis]) -> String {
    let entries: Vec<String> = analyses
        .iter()
        .map(|a| {
            let s = &a.summary;
            let tiers: Vec<String> = a
                .fee_tier_sweep
                .iter()
                .map(|t| {
                    format!(
                        "{{\"tier\":\"{}\",\"maker_fee_bps\":{:.2},\"taker_fee_bps\":{:.2},\"fills\":{},\"net_pnl_usd\":{:.4},\"fees_usd\":{:.4},\"net_markout_1s_bps\":{:.4},\"pnl_per_million_usd\":{:.2}}}",
                        t.tier.name,
                        t.tier.maker_fee_bps,
                        t.tier.taker_fee_bps,
                        t.report.total_fills,
                        t.report.net_pnl_usd,
                        t.report.fees_usd,
                        t.report.avg_net_markout_1s_bps,
                        t.report.pnl_per_million_usd
                    )
                })
                .collect();
            let mk_opt: Vec<String> = a
                .optimized_zero_fee
                .markout_curve
                .iter()
                .map(|m| {
                    format!(
                        "{{\"horizon_ms\":{},\"spread_capture_bps\":{:.4},\"price_move_bps\":{:.4},\"gross_markout_bps\":{:.4}}}",
                        m.horizon_ms, m.spread_capture_bps, m.price_move_bps, m.gross_markout_bps
                    )
                })
                .collect();
            let ll_json: Vec<String> = a
                .lead_lag_decay
                .iter()
                .map(|p| {
                    format!(
                        "{{\"horizon_ms\":{},\"ic\":{:.4},\"samples\":{}}}",
                        p.horizon_ms, p.ic, p.sample_count
                    )
                })
                .collect();
            format!(
                "{{\"inst_id\":\"{}\",\"duration_sec\":{:.2},\"book_updates\":{},\"trade_prints\":{},\"lead_ticks\":{},\"trade_volume_usd\":{:.2},\"seq_gaps\":{},\"mean_mid_usd\":{:.8},\"tick_size\":{:.10},\"mean_spread_ticks\":{:.3},\"mean_spread_bps\":{:.4},\"p95_spread_bps\":{:.4},\"half_spread_ceiling_bps\":{:.4},\"live_obi_1s_ic\":{:.4},\"feed_latency_p50_ms\":{:.2},\"feed_latency_p99_ms\":{:.2},\"baseline_gross_fills\":{},\"baseline_gross_1s_bps\":{:.4},\"optimized_gross_fills\":{},\"optimized_gross_1s_bps\":{:.4},\"optimized_gross_pnl_usd\":{:.4},\"break_even_maker_fee_bps\":{:.4},\"lead_lag_decay\":[{}],\"markout_curve_gross\":[{}],\"fee_tiers\":[{}]}}",
                s.inst_id,
                s.duration_sec,
                s.book_updates,
                s.trade_prints,
                s.lead_ticks,
                s.trade_volume_usd,
                s.seq_gaps,
                s.mean_mid_usd,
                s.tick_size,
                s.mean_spread_ticks,
                s.mean_spread_bps,
                s.p95_spread_bps,
                a.half_spread_ceiling_bps,
                a.live_obi_1s_ic,
                s.feed_latency_p50_ms,
                s.feed_latency_p99_ms,
                a.baseline_zero_fee.total_fills,
                a.baseline_zero_fee.avg_net_markout_1s_bps,
                a.optimized_zero_fee.total_fills,
                a.optimized_zero_fee.avg_net_markout_1s_bps,
                a.optimized_zero_fee.net_pnl_usd,
                a.break_even_maker_fee_bps,
                ll_json.join(","),
                mk_opt.join(","),
                tiers.join(",")
            )
        })
        .collect();
    format!("{{\n  \"instruments\": [\n    {}\n  ]\n}}\n", entries.join(",\n    "))
}

fn run_research_suite_cli() {
    println!("==============================================================================");
    println!("  STR-007 + STR-008 + MATH-002 Executable Research & Verification Suite (Rust)");
    println!("==============================================================================\n");

    // -------------------------------------------------------------------------
    // PART 1: STR-007 (Equal vs Size-Weighted Markout, Thin-Queue Signal, Cancel EV)
    // -------------------------------------------------------------------------
    let spec = InstrumentSpec::default();
    let tape = generate_synthetic_tape(spec, 20_000, 2027_007);
    let (_tr, te) = split_tape_walk_forward(&tape, 0.50);
    let mut base_s = BaselineStrategy::new(
        spec,
        FairPriceEngine::new(spec, MicropriceTable::default(), MultiFactorWeights::default()),
    );
    let base_sim = run_simulation(&te, &mut base_s, SimulatorConfig::realistic(7), Some("STR-007 Base"));
    let eq_sz = compare_equal_vs_size_weighted_markout(&base_sim.fills);
    let thin_sim = evaluate_thin_queue_signal(&te, 0.20, 100);

    // Also test STR-007 Thin-Queue signal on live recorded OKX BTC-USDT if available!
    let live_btc_path = Path::new("recordings/leadlag_BTC-USDT.jsonl");
    let thin_live_okx = if live_btc_path.exists() {
        load_okx_jsonl(live_btc_path)
            .ok()
            .map(|(lt, _)| evaluate_thin_queue_signal(&lt, 0.20, 100))
    } else {
        None
    };

    let cancel_eval = evaluate_cancel_vs_keep(&CancelDecisionInputs {
        p_toxic_fill: 0.65,
        expected_toxic_loss_bps: 3.5,
        p_cancel_in_flight: 0.15,
        p_benign_fill: 0.15,
        expected_benign_edge_bps: 0.8,
        lost_queue_value_bps: 0.25,
        inventory_relief_bps: 0.10,
    });

    println!("[STR-007] Market-Making Toxicity & Thin-Queue Escape Analysis:");
    println!(
        "  Equal vs Size-Weighted Net Markout (100ms / 1s / 5s): 100ms eq={:+.2}bp vs sz={:+.2}bp | 1s eq={:+.2}bp vs sz={:+.2}bp | 5s eq={:+.2}bp vs sz={:+.2}bp",
        eq_sz[5].equal_weight_net_bps, eq_sz[5].size_weight_net_bps,
        eq_sz[8].equal_weight_net_bps, eq_sz[8].size_weight_net_bps,
        eq_sz[10].equal_weight_net_bps, eq_sz[10].size_weight_net_bps
    );
    println!(
        "  Thin-Queue (<20% depth share -> 100ms outward shift) on Sim: {:.2}% ({}/{}) vs Thick {:.2}% (Lift: {:.2}x)",
        thin_sim.thin_outward_rate_pct, thin_sim.thin_outward_moves, thin_sim.thin_observations,
        thin_sim.thick_outward_rate_pct, thin_sim.lift_ratio
    );
    if let Some(tl) = thin_live_okx {
        println!(
            "  Thin-Queue (<20% depth share -> 100ms outward shift) on LIVE OKX BTC-USDT: {:.2}% ({}/{}) vs Thick {:.2}% (Lift: {:.2}x)",
            tl.thin_outward_rate_pct, tl.thin_outward_moves, tl.thin_observations,
            tl.thick_outward_rate_pct, tl.lift_ratio
        );
    }
    println!(
        "  Cancel-vs-Keep EV (§6 example): EV_keep={:+.2}bp | EV_cancel={:+.2}bp | Net Advantage={:+.2}bp -> {}\n",
        cancel_eval.ev_keep_bps,
        cancel_eval.ev_cancel_bps,
        cancel_eval.net_cancel_advantage_bps,
        if cancel_eval.should_cancel { "CANCEL" } else { "KEEP" }
    );

    // -------------------------------------------------------------------------
    // PART 2: STR-008 (Cross-Exchange Quote Bounds, Dual-Venue Ledger, CRN Speed Valuation)
    // -------------------------------------------------------------------------
    let (bounds, base_l, slip_l, be_delta) = run_str008_worked_example();
    let crn = evaluate_crn_speed_value(
        &te,
        || {
            OptimizedHftStrategy::new(
                FairPriceEngine::new(spec, MicropriceTable::default(), MultiFactorWeights::default()),
                RiskConfig::default(),
                OptimizedStrategyParams::default(),
            )
        },
        1.5,
        12.0,
        25.0, // $25/hr colocation & low-latency infra cost
        42,
    );

    println!("[STR-008] Cross-Exchange Market Making & CRN Paired Latency Valuation:");
    println!(
        "  §3.4 Executable-Depth Quote Bounds: H_sell_VWAP={:.2}, H_buy_VWAP={:.2} -> L Quotes: {:.2} / {:.2}",
        bounds.h_sell_vwap_b, bounds.h_buy_vwap_a, bounds.final_bid, bounds.final_ask
    );
    println!(
        "  §4.2 Dual-Venue Ledger Verification: Gross=${:.2} - Fees=${:.5} + Funding=${:+.2} = Net ${:+.5} (Unhedged ∫|N|dt = {:.3} unit·s)",
        base_l.total_gross_pnl, base_l.total_fees_usd, base_l.total_funding_usd, base_l.net_pnl_usd, base_l.unhedged_exposure_unit_sec
    );
    println!(
        "  §4.2 Hedge Exit +$0.02 Slippage Test: Net ${:+.5} | Exact Break-Even Exit Slippage δ = ${:.5}/unit",
        slip_l.net_pnl_usd, be_delta
    );
    println!(
        "  §6 CRN Paired Speed Valuation (1.5ms vs 12.0ms on identical path, infra=$25/hr): Fast=${:+.2}/hr ({} fills, CIF {:.1}%) vs Slow=${:+.2}/hr ({} fills, CIF {:.1}%) -> Gross Speed Value=${:+.2}/hr | Net ROI=${:+.2}/hr\n",
        crn.fast_pnl_per_hour_usd, crn.fast_fills, crn.fast_cif_rate_pct,
        crn.slow_pnl_per_hour_usd, crn.slow_fills, crn.slow_cif_rate_pct,
        crn.gross_speed_value_per_hour_usd, crn.net_speed_roi_per_hour_usd
    );

    // -------------------------------------------------------------------------
    // PART 3: MATH-002 (20,000 x 500 = 10M Trades Exact Kelly & Loss Clustering Monte Carlo)
    // -------------------------------------------------------------------------
    let t0 = Instant::now();
    let e_star = solve_misclassification_breakeven([0.52, 0.54, 0.58], [0.01, 0.02, 0.04]) * 100.0;
    let h_fracs = [
        risk_constrained_kelly(0.52, 0.05, 0.20) * 100.0,
        risk_constrained_kelly(0.54, 0.05, 0.20) * 100.0,
        risk_constrained_kelly(0.58, 0.05, 0.20) * 100.0,
    ];
    let mc_indep = run_math002_monte_carlo(20_000, 500, 0.0, false, "Independent (e=0%)");
    let mc_err30 = run_math002_monte_carlo(20_000, 500, 0.30, false, "Independent (e=30%)");
    let mc_err67 = run_math002_monte_carlo(20_000, 500, 2.0 / 3.0, false, "Independent (e=66.7%)");
    let mc_clust = run_math002_monte_carlo(20_000, 500, 0.0, true, "Clustered Losses (e=0%)");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    println!(
        "[MATH-002] Exact 20,000 × 500 Monte Carlo (40M total trades simulated in {:.0} ms):",
        elapsed_ms
    );
    println!(
        "  Analytical Verification: Risk-Constrained Kelly H = [{:.4}%, {:.4}%, {:.4}%] | Misclass Break-Even e* = {:.2}%",
        h_fracs[0], h_fracs[1], h_fracs[2], e_star
    );
    println!(
        "  Paired D (Tiered 1/2/4%) - K (Fixed 2.333%): {:+.2} ± {:.2} bp/trade (95% CI: [{:.2}, {:.2}] bp)",
        mc_indep.paired_d_minus_k_bps,
        mc_indep.paired_d_minus_k_ci95_half_bps,
        mc_indep.paired_d_minus_k_bps - mc_indep.paired_d_minus_k_ci95_half_bps,
        mc_indep.paired_d_minus_k_bps + mc_indep.paired_d_minus_k_ci95_half_bps
    );
    println!(
        "    {:<3} {:<24} | {:>12} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Grp", "Sizing Scheme", "g ± SE (bp)", "W P05", "W P50", "MDD50%", "MDD95%", "P<80%", "DD>20%"
    );
    println!("    {:-<99}", "");
    for s in &mc_indep.schemes {
        println!(
            "    {:<3} {:<24} | {:>5.2} ± {:>4.3} | {:>6.3} | {:>6.3} | {:>6.2}% | {:>6.2}% | {:>6.2}% | {:>6.2}%",
            s.code,
            s.name,
            s.mean_log_growth_bps,
            s.se_log_growth_bps,
            s.wealth_p05,
            s.wealth_p50,
            s.mdd_p50_pct,
            s.mdd_p95_pct,
            s.prob_below_80_init_pct,
            s.prob_mdd_gt_20_pct
        );
    }
    println!("\n  [MATH-002 Stress Matrix — Tiered D vs Fixed K & Risk-Constrained H]:");
    for sc in [&mc_indep, &mc_err30, &mc_err67, &mc_clust] {
        let d = &sc.schemes[3];
        let h = &sc.schemes[7];
        println!(
            "    {:<25} | D g={:>5.2}bp | D-K={:>+6.2}bp | D MDD95={:>5.2}% | D P<80%={:>5.2}% | H P<80%={:>5.2}%",
            sc.label,
            d.mean_log_growth_bps,
            sc.paired_d_minus_k_bps,
            d.mdd_p95_pct,
            d.prob_below_80_init_pct,
            h.prob_below_80_init_pct
        );
    }

    // Export JSON summary
    let out_dir = Path::new("results");
    if fs::create_dir_all(out_dir).is_ok() {
        let schemes_json: Vec<String> = mc_indep
            .schemes
            .iter()
            .map(|s| {
                format!(
                    "{{\"code\":\"{}\",\"name\":\"{}\",\"g_bps\":{:.3},\"se_bps\":{:.4},\"w_p05\":{:.3},\"w_p50\":{:.3},\"w_p95\":{:.3},\"mdd_p50_pct\":{:.2},\"mdd_p95_pct\":{:.2},\"prob_below_80_pct\":{:.3},\"prob_mdd_gt_20_pct\":{:.3}}}",
                    s.code, s.name, s.mean_log_growth_bps, s.se_log_growth_bps, s.wealth_p05, s.wealth_p50, s.wealth_p95, s.mdd_p50_pct, s.mdd_p95_pct, s.prob_below_80_init_pct, s.prob_mdd_gt_20_pct
                )
            })
            .collect();
        let stress_json: Vec<String> = [&mc_indep, &mc_err30, &mc_err67, &mc_clust]
            .iter()
            .map(|sc| {
                let d = &sc.schemes[3];
                let h = &sc.schemes[7];
                format!(
                    "{{\"label\":\"{}\",\"d_g_bps\":{:.2},\"d_minus_k_bps\":{:.2},\"d_mdd_p95_pct\":{:.2},\"d_below_80_pct\":{:.2},\"h_below_80_pct\":{:.2}}}",
                    sc.label, d.mean_log_growth_bps, sc.paired_d_minus_k_bps, d.mdd_p95_pct, d.prob_below_80_init_pct, h.prob_below_80_init_pct
                )
            })
            .collect();
        let json = format!(
            "{{\n  \"str007\": {{\"eq_1s_bps\": {:.4}, \"sz_1s_bps\": {:.4}, \"thin_sim_pct\": {:.2}, \"thick_sim_pct\": {:.2}, \"thin_sim_lift\": {:.2}, \"cancel_adv_bps\": {:.4}}},\n  \"str008\": {{\"quote_bid\": {:.2}, \"quote_ask\": {:.2}, \"worked_net_pnl\": {:.5}, \"slip_net_pnl\": {:.5}, \"breakeven_delta\": {:.5}, \"unhedged_unit_sec\": {:.3}, \"crn_fast_hr\": {:.2}, \"crn_slow_hr\": {:.2}, \"crn_gross_speed_hr\": {:.2}, \"crn_net_roi_hr\": {:.2}}},\n  \"math002\": {{\"runtime_ms\": {:.1}, \"misclass_breakeven_pct\": {:.2}, \"paired_d_minus_k_bps\": {:.2}, \"schemes\": [{}], \"stress\": [{}]}}\n}}\n",
            eq_sz[8].equal_weight_net_bps,
            eq_sz[8].size_weight_net_bps,
            thin_sim.thin_outward_rate_pct,
            thin_sim.thick_outward_rate_pct,
            thin_sim.lift_ratio,
            cancel_eval.net_cancel_advantage_bps,
            bounds.final_bid,
            bounds.final_ask,
            base_l.net_pnl_usd,
            slip_l.net_pnl_usd,
            be_delta,
            base_l.unhedged_exposure_unit_sec,
            crn.fast_pnl_per_hour_usd,
            crn.slow_pnl_per_hour_usd,
            crn.gross_speed_value_per_hour_usd,
            crn.net_speed_roi_per_hour_usd,
            elapsed_ms,
            e_star,
            mc_indep.paired_d_minus_k_bps,
            schemes_json.join(","),
            stress_json.join(",")
        );
        let out_path = out_dir.join("str007_008_math002_results.json");
        if fs::write(&out_path, json).is_ok() {
            println!("\n[Export] Saved unified research suite results to {}", out_path.display());
        }
    }
}


