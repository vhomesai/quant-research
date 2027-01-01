use str006_hft_engine::feed::{ArbiterAction, DualFeedArbiter, FeedHealth};
use str006_hft_engine::metrics::{
    alpha_decay_remaining, compute_markout_curve, max_acceptable_latency_ms, FillRecord,
};
use str006_hft_engine::order_manager::{OrderManager, OrderState};
use str006_hft_engine::orderbook::OrderBook;
use str006_hft_engine::pricing::{fit_multi_factor_ridge, FairPriceEngine, MicropriceTable, MultiFactorWeights};
use str006_hft_engine::risk::{RiskConfig, RiskManager, RiskRejectReason};
use str006_hft_engine::simulator::{
    generate_synthetic_tape, run_simulation, split_tape_walk_forward, SimulatorConfig,
};
use str006_hft_engine::strategy::{OptimizedHftStrategy, OptimizedStrategyParams};
use str006_hft_engine::types::{
    ExecReport, ExecReportKind, FeedLine, InstrumentSpec, MarketEventKind, MarketPacket, OrderType,
    Side, VolRegime,
};

#[test]
fn test_alpha_decay_matches_str006_ch3() {
    let rem_5ms = alpha_decay_remaining(3.0, 10.0, 5.0);
    assert!((rem_5ms - 2.12132).abs() < 1e-3, "got {}", rem_5ms);

    let tmax = max_acceptable_latency_ms(3.0, 1.0, 10.0);
    assert!((tmax - 15.8496).abs() < 1e-2, "got {}", tmax);
}

#[test]
fn test_dual_feed_arbiter_dedup_gap_and_recovery() {
    let mut arbiter = DualFeedArbiter::new(10001, 16);
    let make_pkt = |seq, feed, ts| MarketPacket {
        seq,
        feed,
        exchange_ts: 1000,
        local_recv_ts: ts,
        kind: MarketEventKind::Delete { order_id: seq },
    };

    // Seq 10001 arrives on Feed B first, then duplicate on Feed A.
    match arbiter.on_packet(make_pkt(10001, FeedLine::FeedB, 1100)) {
        ArbiterAction::Apply(v) => assert_eq!(v.len(), 1),
        _ => panic!("expected apply"),
    }
    assert!(matches!(
        arbiter.on_packet(make_pkt(10001, FeedLine::FeedA, 1150)),
        ArbiterAction::Duplicate
    ));

    // Gap: 10003 arrives before 10002 -> must invalidate book!
    assert!(matches!(
        arbiter.on_packet(make_pkt(10003, FeedLine::FeedA, 1200)),
        ArbiterAction::InvalidateBook {
            missing_seq: 10002,
            received_seq: 10003
        }
    ));
    assert!(matches!(arbiter.health(), FeedHealth::GapDetected { .. }));

    // Late 10002 arrives on Feed B -> stitches 10002 & 10003 seamlessly and restores health!
    match arbiter.on_packet(make_pkt(10002, FeedLine::FeedB, 1250)) {
        ArbiterAction::Apply(v) => {
            assert_eq!(v.len(), 2);
            assert_eq!(v[0].seq, 10002);
            assert_eq!(v[1].seq, 10003);
        }
        _ => panic!("expected stitched apply"),
    }
    assert!(arbiter.is_healthy());
    assert_eq!(arbiter.expected_seq(), 10004);
}

#[test]
fn test_orderbook_fifo_queue_and_weighted_mid_str006_sec53() {
    let mut book = OrderBook::with_capacity(64);
    // STR-006 Section 5.3 exact example: Bid 100.00 (50), Ask 100.10 (5000)
    // Using tick_size = 0.01 -> bid=10000, ask=10010.
    book.add_order(1, Side::Bid, 10000, 20, false);
    book.add_order(2, Side::Bid, 10000, 30, true);
    book.add_order(3, Side::Ask, 10010, 5000, false);

    let bbo = book.bbo();
    assert!(bbo.valid);
    assert_eq!(bbo.bid_price, 10000);
    assert_eq!(bbo.bid_qty, 50);
    assert_eq!(bbo.ask_price, 10010);
    assert_eq!(bbo.ask_qty, 5000);

    let qpos = book.queue_position(2).unwrap();
    assert_eq!(qpos.qty_ahead, 20);
    assert_eq!(qpos.qty_behind, 0);

    let spec = InstrumentSpec {
        tick_size: 0.01,
        ..InstrumentSpec::default()
    };
    let mut pe = FairPriceEngine::new(spec, MicropriceTable::default(), MultiFactorWeights::default());
    let sig = pe.on_event(1000, &MarketEventKind::Delete { order_id: 999 }, &book);
    let weighted_mid_usd = spec.ticks_to_price(0) + sig.weighted_mid_ticks * spec.tick_size;
    assert!(
        (weighted_mid_usd - 100.00099).abs() < 1e-4,
        "expected ~100.00099, got {}",
        weighted_mid_usd
    );

    // Partial execute consumes front order 1, advancing order 2's queue_ahead!
    book.reduce_order(1, 15);
    assert_eq!(book.queue_position(2).unwrap().qty_ahead, 5);
}

#[test]
fn test_markout_three_way_decomposition_str006_sec82() {
    // STR-006 Section 8.2 exact example:
    // Buy fill at 100.00, mid at fill = 100.05, future mid = 100.02 ->
    // SpreadCapture = +0.05 (+4.9975 bp), PriceMove = -0.03 (-2.9985 bp), Markout = +0.02 (+1.9990 bp)
    let mut future = [None; 11];
    future[5] = Some(10002.0); // 100ms horizon (in 0.01 ticks)
    let fill = FillRecord {
        exchange_ts: 1_000_000,
        side: Side::Bid,
        fill_price: 10000,
        qty: 10,
        is_maker: true,
        was_cancel_in_flight: false,
        mid_at_fill_ticks: 10005.0,
        spread_at_fill_ticks: 10.0,
        initial_queue_ahead: 0,
        regime: VolRegime::Normal,
        fee_ticks_per_unit: 0.0,
        future_mids_ticks: future,
    };

    let curve = compute_markout_curve(&[fill]);
    let m100 = curve[5];
    assert!(m100.spread_capture_bps > 4.99 && m100.spread_capture_bps < 5.01);
    assert!(m100.price_move_bps < -2.99 && m100.price_move_bps > -3.01);
    assert!((m100.gross_markout_bps - (m100.spread_capture_bps + m100.price_move_bps)).abs() < 1e-9);
    assert!(m100.gross_markout_bps > 1.99 && m100.gross_markout_bps < 2.01);
}

#[test]
fn test_cancel_in_flight_lifecycle_and_worst_case_risk() {
    let mut om = OrderManager::new();
    let cid = om.allocate_id();
    om.on_submit(cid, Side::Bid, 100_000, 10, OrderType::PostOnlyLimit, 1_000);
    // PendingNew must already count in live_open_qty!
    assert_eq!(om.live_open_qty(), (10, 0));

    om.on_exec_report(
        &ExecReport {
            client_id: cid,
            exchange_ts: 2_000,
            local_recv_ts: 3_000,
            kind: ExecReportKind::OrderAck {
                price: 100_000,
                qty: 10,
                initial_queue_ahead: 25,
            },
        },
        -0.2,
        1.5,
    );
    assert_eq!(om.active_order_on_side(Side::Bid).unwrap().state, OrderState::Open);

    // Send cancel -> PendingCancel still counts as live fill risk!
    assert!(om.on_cancel_request(cid, 4_000));
    assert_eq!(om.live_open_qty(), (10, 0));

    // Fill arrives while cancel is in flight (STR-006 Section 11.4 race!)
    let fill = om.on_exec_report(
        &ExecReport {
            client_id: cid,
            exchange_ts: 5_000,
            local_recv_ts: 6_000,
            kind: ExecReportKind::FullFill {
                fill_price: 100_000,
                fill_qty: 10,
                is_maker: true,
            },
        },
        -0.2,
        1.5,
    );
    assert!(fill.unwrap().4, "should flag cancel_in_flight = true");
    assert_eq!(om.stats.cancel_in_flight_fills, 1);
    assert_eq!(om.net_position_lots, 10);
    assert_eq!(om.live_open_qty(), (0, 0));

    // Subsequent CancelReject leaves state cleanly Filled.
    om.on_exec_report(
        &ExecReport {
            client_id: cid,
            exchange_ts: 7_000,
            local_recv_ts: 8_000,
            kind: ExecReportKind::CancelReject { remaining_qty: 0 },
        },
        -0.2,
        1.5,
    );
    assert!(om.active_order_on_side(Side::Bid).is_none());
}

#[test]
fn test_avellaneda_stoikov_capacity_and_kill_switch() {
    let mut risk = RiskManager::new(RiskConfig::default());
    // Long inventory must push reservation price DOWN to encourage selling & discourage buying!
    let r_flat = risk.reservation_price_ticks(100_000.0, 0, 3.0);
    let r_long = risk.reservation_price_ticks(100_000.0, 40, 3.0);
    let r_short = risk.reservation_price_ticks(100_000.0, -40, 3.0);
    assert!(r_long < r_flat);
    assert!(r_short > r_flat);

    // Capacity optimal sizing Q* = (alpha - C) / (2k)
    let q_small = risk.optimal_order_size_lots(0.3, Side::Bid, 0);
    let q_large = risk.optimal_order_size_lots(1.2, Side::Bid, 0);
    assert!(q_large >= q_small);

    // Kill-switch blocks all new orders after max drawdown breach
    risk.update_equity(1_000.0);
    risk.update_equity(-12_000.0);
    assert!(risk.kill_switch_active);

    let om = OrderManager::new();
    let res = risk.check_new_order(Side::Bid, 99_999, 5, true, 10_000, 9_000, 2.0, &om);
    assert_eq!(res, Err(RiskRejectReason::KillSwitchTriggered));
}

#[test]
fn test_ridge_regression_recovers_linear_signal() {
    let mut samples = Vec::new();
    for i in 0..400 {
        let x0 = ((i % 17) as f64 - 8.0) / 8.0;
        let x1 = ((i % 13) as f64 - 6.0) / 6.0;
        let x2 = ((i % 11) as f64 - 5.0) / 5.0;
        let x3 = ((i % 7) as f64 - 3.0) * 0.5;
        let x4 = ((i % 5) as f64 - 2.0) * 0.25;
        let y = 0.4 * x0 + 0.3 * x1 + 0.2 * x2 + 0.8 * x3 + 0.1 * x4;
        samples.push(([x0, x1, x2, x3, x4], y));
    }
    let w = fit_multi_factor_ridge(&samples, 1e-4, 0.0);
    assert!((w.beta_obi - 0.4).abs() < 0.02);
    assert!((w.beta_lead_lag - 0.8).abs() < 0.02);
}

#[test]
fn test_end_to_end_simulation_determinism() {
    let spec = InstrumentSpec::default();
    let tape = generate_synthetic_tape(spec, 3_000, 12345);
    let (_train, test) = split_tape_walk_forward(&tape, 0.5);

    let run_once = || {
        let pricing = FairPriceEngine::new(
            spec,
            MicropriceTable::default(),
            MultiFactorWeights::default(),
        );
        let mut strat = OptimizedHftStrategy::new(
            pricing,
            RiskConfig::default(),
            OptimizedStrategyParams::default(),
        );
        run_simulation(&test, &mut strat, SimulatorConfig::realistic(7), None)
    };

    let r1 = run_once();
    let r2 = run_once();
    assert_eq!(r1.report.total_fills, r2.report.total_fills);
    assert!((r1.report.net_pnl_usd - r2.report.net_pnl_usd).abs() < 1e-9);
    assert!(r1.events_processed > 1_000);
}

#[test]
fn test_okx_jsonl_parser_and_l2_translation() {
    use str006_hft_engine::okx::load_okx_jsonl;
    let tmp = std::env::temp_dir().join("str006_okx_unit_test.jsonl");
    let sample = concat!(
        "{\"type\":\"instrument\",\"instId\":\"DOGE-USDT\",\"tickSz\":\"0.00001\",\"lotSz\":\"0.000001\",\"minSz\":\"10\"}\n",
        "{\"type\":\"books\",\"action\":\"snapshot\",\"instId\":\"DOGE-USDT\",\"ts_ms\":1700000000000,\"recv_ns\":1700000000015000000,\"seq\":100,\"prev_seq\":-1,\"bids\":[[\"0.04607\",\"5000\"],[\"0.04606\",\"8000\"]],\"asks\":[[\"0.04608\",\"4500\"],[\"0.04609\",\"9000\"]]}\n",
        "{\"type\":\"books\",\"action\":\"update\",\"instId\":\"DOGE-USDT\",\"ts_ms\":1700000000200,\"recv_ns\":1700000000218000000,\"seq\":101,\"prev_seq\":100,\"bids\":[[\"0.04607\",\"4200\"]],\"asks\":[]}\n",
        "{\"type\":\"lead\",\"venue\":\"binance\",\"instId\":\"DOGE-USDT\",\"ts_ms\":1700000000220,\"recv_ns\":1700000000220000000,\"bid\":\"0.04608\",\"ask\":\"0.04609\",\"mid\":\"0.046085\"}\n",
        "{\"type\":\"trade\",\"instId\":\"DOGE-USDT\",\"ts_ms\":1700000000250,\"recv_ns\":1700000000265000000,\"px\":\"0.04608\",\"sz\":\"300\",\"side\":\"buy\"}\n"
    );
    std::fs::write(&tmp, sample).unwrap();
    let (tape, summary) = load_okx_jsonl(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(summary.inst_id, "DOGE-USDT");
    assert_eq!(summary.book_updates, 2);
    assert_eq!(summary.trade_prints, 1);
    assert_eq!(summary.lead_ticks, 1);
    assert_eq!(summary.seq_gaps, 0);
    assert!((summary.mean_spread_ticks - 1.0).abs() < 1e-6);
    assert!((summary.mean_spread_bps - 2.1704).abs() < 0.05);
    assert_eq!(tape.initial_book_events.len(), 4);
    assert_eq!(tape.events.len(), 3);
}

#[test]
fn test_str007_equal_vs_size_weighted_markout_and_cancel_decision() {
    use str006_hft_engine::str007::{
        compare_equal_vs_size_weighted_markout, evaluate_cancel_vs_keep, CancelDecisionInputs,
    };

    // Two tiny benign fills (+2 bp each, qty=1) and one huge toxic sweep (-5 bp, qty=20):
    // Equal-weighted mean = (+2 +2 -5)/3 = -0.33 bp, or make tiny fills +3 bp -> eq = +0.33 bp > 0
    // while size-weighted = (3 + 3 - 100)/22 = -4.27 bp < 0! (Exact STR-007 §3 paradox!)
    let make_fill = |qty, fut_mid| {
        let mut fm = [None; 11];
        fm[8] = Some(fut_mid); // 1s horizon
        FillRecord {
            exchange_ts: 1_000_000,
            side: Side::Bid,
            fill_price: 10000,
            qty,
            is_maker: true,
            was_cancel_in_flight: false,
            mid_at_fill_ticks: 10000.0,
            spread_at_fill_ticks: 2.0,
            initial_queue_ahead: 0,
            regime: VolRegime::Normal,
            fee_ticks_per_unit: 0.0,
            future_mids_ticks: fm,
        }
    };
    let fills = vec![
        make_fill(1, 10003.0),  // +3 bp
        make_fill(1, 10003.0),  // +3 bp
        make_fill(20, 9995.0),  // -5 bp
    ];
    let rows = compare_equal_vs_size_weighted_markout(&fills);
    let r1s = rows[8];
    assert!(r1s.equal_weight_net_bps > 0.0, "eq={}", r1s.equal_weight_net_bps);
    assert!(r1s.size_weight_net_bps < -4.0, "sz={}", r1s.size_weight_net_bps);
    assert!(r1s.size_toxicity_skew_bps < -4.0);

    // Pre-emptive cancel decision: high toxic fill prob -> should_cancel = true
    let dec = evaluate_cancel_vs_keep(&CancelDecisionInputs {
        p_toxic_fill: 0.65,
        expected_toxic_loss_bps: 3.5,
        p_cancel_in_flight: 0.15,
        p_benign_fill: 0.15,
        expected_benign_edge_bps: 0.8,
        lost_queue_value_bps: 0.25,
        inventory_relief_bps: 0.10,
    });
    assert!(dec.should_cancel);
    assert!(dec.net_cancel_advantage_bps > 1.0);
}

#[test]
fn test_str008_exact_worked_example_and_replay_parity() {
    use str006_hft_engine::str008::{
        run_str008_worked_example, verify_replay_parity, VenueMarginState,
    };
    use str006_hft_engine::types::OrderCommand;

    let (bounds, base, slip, delta) = run_str008_worked_example();

    // STR-008 §4.2 exact quote bounds: 99.88 / 100.15
    assert!((bounds.h_sell_vwap_b - 99.98).abs() < 1e-9);
    assert!((bounds.h_buy_vwap_a - 100.04).abs() < 1e-9);
    assert!((bounds.final_bid - 99.88).abs() < 1e-9);
    assert!((bounds.final_ask - 100.15).abs() < 1e-9);

    // Exact 5-trade P&L identity: 1.20 - 1.00046 - 0.10 + 0.04 = +0.13954
    assert!((base.total_gross_pnl - 1.20).abs() < 1e-9);
    assert!((base.total_fees_usd - 1.00046).abs() < 1e-9);
    assert!((base.total_funding_usd - (-0.06)).abs() < 1e-9);
    assert!((base.net_pnl_usd - 0.13954).abs() < 1e-6, "got {}", base.net_pnl_usd);
    assert!((base.unhedged_exposure_unit_sec - 0.128).abs() < 1e-9);

    // +$0.02 hedge exit shift -> -$0.06054, break-even delta ≈ $0.01395/unit
    assert!((slip.net_pnl_usd - (-0.06054)).abs() < 1e-6, "got {}", slip.net_pnl_usd);
    assert!((delta - 0.01395).abs() < 1e-4, "got {}", delta);

    // Separate per-venue margin check (§3.5 example: L=52 vs 50+5 -> -3 shortfall!)
    let venue_l = VenueMarginState { stressed_equity: 52.0, initial_margin: 50.0, maint_margin: 50.0, buffer_k: 5.0 };
    let venue_h = VenueMarginState { stressed_equity: 180.0, initial_margin: 50.0, maint_margin: 50.0, buffer_k: 5.0 };
    assert!(!venue_l.can_open_new());
    assert!((venue_l.maint_headroom() - (-3.0)).abs() < 1e-9);
    assert!(venue_h.can_open_new());

    // Deterministic replay parity check (§2)
    let c1 = vec![OrderCommand::Cancel { client_id: 1 }, OrderCommand::Cancel { client_id: 2 }];
    let c2 = vec![OrderCommand::Cancel { client_id: 1 }, OrderCommand::Cancel { client_id: 3 }];
    assert_eq!(verify_replay_parity(&c1, &c1), Ok(2));
    assert_eq!(verify_replay_parity(&c1, &c2).unwrap_err().0, 1);
}

#[test]
fn test_math002_kelly_misclassification_and_hard_dd_cap() {
    use str006_hft_engine::math002::{
        risk_constrained_kelly, run_math002_monte_carlo, solve_misclassification_breakeven,
    };

    // Exact Risk-Constrained Kelly fractions H from MATH-002 §10.4: 0.5549%, 1.1114%, 2.2360%
    let h0 = risk_constrained_kelly(0.52, 0.05, 0.20) * 100.0;
    let h1 = risk_constrained_kelly(0.54, 0.05, 0.20) * 100.0;
    let h2 = risk_constrained_kelly(0.58, 0.05, 0.20) * 100.0;
    assert!((h0 - 0.5549).abs() < 0.01, "h0={}", h0);
    assert!((h1 - 1.1114).abs() < 0.01, "h1={}", h1);
    assert!((h2 - 2.2360).abs() < 0.01, "h2={}", h2);

    // Exact symmetric misclassification break-even threshold: 58.36%
    let e_star = solve_misclassification_breakeven([0.52, 0.54, 0.58], [0.01, 0.02, 0.04]) * 100.0;
    assert!((e_star - 58.36).abs() < 0.05, "e_star={}", e_star);

    // Fast 1,000-path sanity check: D == G identically, and J strictly caps peak drawdown <= 20%
    let sim = run_math002_monte_carlo(1_000, 500, 0.0, false, "test");
    assert!((sim.schemes[3].mean_log_growth_bps - sim.schemes[6].mean_log_growth_bps).abs() < 1e-9);
    assert_eq!(sim.schemes[9].prob_mdd_gt_20_pct, 0.0);
    assert!(sim.paired_d_minus_k_bps > 4.5 && sim.paired_d_minus_k_bps < 6.5);
}


