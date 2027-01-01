# STR-006 Executable HFT Engine & Walk-Forward Simulator (Rust)

An executable, zero-dependency Rust implementation and optimization of [**STR-006: Building an HFT System from Scratch**](../report.md), extending the paper's architecture with the institutional components identified as missing in Chapter 13 (Avellaneda–Stoikov inventory risk, pre-trade risk & kill-switch, quadratic capacity/impact sizing, queue-aware optimal cancel/requote, and the Section 12.4 simulator credibility calibration loop).

## Architecture Map (STR-006 Chapters → Code)

| Module | STR-006 Reference | Key Capabilities |
|---|---|---|
| [`src/types.rs`](src/types.rs) | §2.1, §4.1, §11.2 | Fixed-point integer `PriceTicks` / `QtyLots`, ITCH events, order commands, execution reports, deterministic Xoshiro256** PRNG |
| [`src/feed.rs`](src/feed.rs) | §4.1, Fig. 3 | Dual-feed A/B sequence arbiter, deduplication, gap detection & book invalidation, reorder stitching, snapshot recovery, feed telemetry |
| [`src/orderbook.rs`](src/orderbook.rs) | §4.2 | Local L3 order book with preallocated order slab, intrusive FIFO queues per price level, O(1) cached BBO, multi-level OBI, L2 probabilistic queue estimator |
| [`src/pricing.rs`](src/pricing.rs) | §5.1–§5.5 | Mid Price, Weighted Mid, Empirical Stoikov Microprice table `(OBI × Spread)`, Cont–Kukanov–Stoikov OFI, TFI, Lead-Lag, Momentum, Ridge OLS calibrator |
| [`src/order_manager.rs`](src/order_manager.rs) | §11.4, Fig. 5 | Full async order lifecycle (`PendingNew` → `Open`/`PartiallyFilled` → `PendingCancel` → `Filled`/`Canceled`/`Rejected`), cancel-in-flight fill tracking, worst-case pending exposure |
| [`src/risk.rs`](src/risk.rs) | §13.2, §13.4, §13.5 | Avellaneda–Stoikov reservation price & optimal spread, quadratic impact capacity sizing `Q* = (α-C)/(2k)`, drawdown kill-switch, STP, staleness & vol halts |
| [`src/strategy.rs`](src/strategy.rs) | §9, §10, Fig. 4 | Unified `HftStrategy` trait shared by sim & live; `BaselineStrategy` (Ch. 10) vs. `OptimizedHftStrategy` (Multi-Factor + A-S + Toxicity Guard + Queue-Aware Cancel/Requote `V_requote > V_keep`) |
| [`src/metrics.rs`](src/metrics.rs) | §3, §6.2, §8.2–§8.3, §12 | 3-way Markout decomposition (`SpreadCapture + PriceMove(τ) = Markout(τ)`), 11 horizons (`1ms`–`5s`), regime stratification, latency percentiles, Alpha decay `t_max`, effective independent trades `N_eff` |
| [`src/simulator.rs`](src/simulator.rs) | §11, §12.4, Fig. 6 | Discrete-event min-heap simulator, Naive vs. Realistic execution modes, 4-component heavy-tailed latency model, FIFO queue & cancel-in-flight matching, synthetic microstructure generator, Section 12.4 Calibration Loop |
| [`src/optimizer.rs`](src/optimizer.rs) | §5.4–§5.5, §14 | Walk-forward Train/Test split, strictly out-of-sample Microprice & Ridge weight fitting, multi-stage coordinate hyperparameter search, latency-sweep ablation |
| [`src/okx.rs`](src/okx.rs) | Live Exchange Adapter | Zero-dependency OKX v5 JSONL parser (`books` + `trades` + instrument specs), L2-to-book replay, live `corr(OBI, ΔM_1s)` IC, and OKX VIP0→MM fee-tier break-even paper trading |
| [`scripts/okx_recorder.py`](scripts/okx_recorder.py) | Live Feed Capture | Zero-dependency Python 3 RFC 6455 TLS WebSocket v5 recorder for OKX Global (`ws.okx.com`) & OKX US (`wsus.okx.com`) |

## Quick Start

```bash
cd strategies/STR-006/hft-engine

# 1. Run unit and integration tests (verifies STR-006 formulas, state machines & OKX parser)
cargo test

# 2. Run synthetic microstructure benchmark, walk-forward optimization & §12.4 calibration
cargo run --release -- --events 50000

# 3. Record live OKX v5 L2 order books & trades (no API key required — public channels)
python3 scripts/okx_recorder.py --instruments BTC-USDT,DOGE-USDT,DOGS-USDT --duration 60 --out-dir recordings

# 4. Replay live OKX recordings in paper-trading mode + OKX VIP0..MM fee-tier break-even sweep
cargo run --release -- --okx-jsonl recordings/BTC-USDT.jsonl recordings/DOGE-USDT.jsonl recordings/DOGS-USDT.jsonl
```

Synthetic runs export `results/str006_results.json`; OKX paper-trading runs export `results/okx_paper_results.json`.

