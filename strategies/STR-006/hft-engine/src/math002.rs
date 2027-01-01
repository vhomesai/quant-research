//! MATH-002: Kelly Criterion, Tiered Risk Sizing (1%/2%/4%), Signal Misclassification Threshold,
//! Markov Loss Clustering & Drawdown-Constrained Dynamic Position Sizing.
//!
//! Faithfully reproduces and verifies the complete Monte Carlo engine of MATH-002 (Jan 2027):
//! - Exact 20,000 paths × 500 trades (10,000,000 simulated trades) using `xorshift32(13, 17, 5)`
//!   seeded `20251008`
//! - All 11 sizing schemes (`A` through `K`), including Spicy's 1%/2%/4% tiered sizing (`D`),
//!   equal-mean fixed risk 2.3333% (`K`), Full/Half/Quarter Kelly (`E`, `F`, `G`),
//!   Risk-Constrained Kelly (`H`: negative-moment condition), Vol-Target (`I`), and
//!   Hard 20% Peak-Drawdown Feedback Cap (`J`)
//! - Exact analytical root-finder for the symmetric misclassification break-even (`~58.36%`)
//! - Markov Loss-Clustering stress scenario (`±20pp` hidden regime, `5%` switch prob, `ρ=0.9`)

/// Exact xorshift32(13, 17, 5) specified in MATH-002 §10.4.
#[derive(Debug, Clone, Copy)]
pub struct XorShift32 {
    state: u32,
}

impl XorShift32 {
    pub fn new(seed: u32) -> Self {
        Self { state: seed.max(1) }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
    }
}

/// Binary-search Risk-Constrained Kelly fraction `f_H` satisfying:
///   `p * (1 + f)^(-lambda) + (1 - p) * (1 - f)^(-lambda) <= 1`
/// where `lambda = ln(1 / alpha) / ln(1 / (1 - beta))` controls `P(inf E_t <= (1-beta) E_0) <= alpha`
/// (MATH-002 §9 & §10.4; default `alpha = 0.05`, `beta = 0.20`).
pub fn risk_constrained_kelly(win_prob: f64, alpha: f64, beta: f64) -> f64 {
    let full_kelly = (2.0 * win_prob - 1.0).max(0.0);
    if full_kelly <= 0.0 {
        return 0.0;
    }
    let lambda = (1.0 / alpha).ln() / (1.0 / (1.0 - beta)).ln();
    let mut lo = 0.0_f64;
    let mut hi = full_kelly;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let lhs = win_prob * (1.0 + mid).powf(-lambda) + (1.0 - win_prob) * (1.0 - mid).powf(-lambda);
        if lhs <= 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Exact theoretical expected log-growth per trade (in bps) for tiered fractions `f_obs[3]`
/// given equal-prior true win rates `p_true[3]` and symmetric misclassification probability `e`.
pub fn expected_tiered_log_growth_bps(p_true: [f64; 3], f_obs: [f64; 3], misclass_e: f64) -> f64 {
    let mut g = 0.0;
    for i in 0..3 {
        let p = p_true[i];
        for j in 0..3 {
            let prob_j_given_i = if i == j { 1.0 - misclass_e } else { 0.5 * misclass_e };
            let f = f_obs[j];
            let lg = p * (1.0 + f).ln() + (1.0 - p) * (1.0 - f).ln();
            g += (1.0 / 3.0) * prob_j_given_i * lg;
        }
    }
    g * 10_000.0
}

/// Solve exact symmetric misclassification threshold `e*` where tiered sizing `D` (1%, 2%, 4%)
/// has zero log-growth advantage over equal-mean fixed sizing `K` (2.3333%) (MATH-002: ~58.36%).
pub fn solve_misclassification_breakeven(p_true: [f64; 3], f_tiers: [f64; 3]) -> f64 {
    let mean_f = (f_tiers[0] + f_tiers[1] + f_tiers[2]) / 3.0;
    let fixed_g = expected_tiered_log_growth_bps(p_true, [mean_f; 3], 0.0);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let diff = expected_tiered_log_growth_bps(p_true, f_tiers, mid) - fixed_g;
        if diff > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Debug, Clone)]
pub struct SchemeStats {
    pub code: &'static str,
    pub name: &'static str,
    pub mean_log_growth_bps: f64,
    pub se_log_growth_bps: f64,
    pub wealth_p05: f64,
    pub wealth_p50: f64,
    pub wealth_p95: f64,
    pub mdd_p50_pct: f64,
    pub mdd_p95_pct: f64,
    pub prob_mdd_gt_20_pct: f64,
    pub prob_below_80_init_pct: f64,
    pub prob_terminal_loss_pct: f64,
}

#[derive(Debug, Clone)]
pub struct Math002ScenarioResult {
    pub label: String,
    pub misclass_rate: f64,
    pub clustered_losses: bool,
    pub schemes: Vec<SchemeStats>,
    pub paired_d_minus_k_bps: f64,
    pub paired_d_minus_k_ci95_half_bps: f64,
}

/// Run the full MATH-002 Monte Carlo experiment (`num_paths` × `trades_per_path`) across all 11
/// sizing schemes (`A`–`K`) under independent or Markov-clustered losses and misclassification `e`.
pub fn run_math002_monte_carlo(
    num_paths: usize,
    trades_per_path: usize,
    misclass_e: f64,
    clustered_losses: bool,
    label: &str,
) -> Math002ScenarioResult {
    let p_true = [0.52_f64, 0.54, 0.58];
    let f_d = [0.01_f64, 0.02, 0.04];
    let f_e = [0.04_f64, 0.08, 0.16]; // Full Kelly = 2p - 1
    let f_f = [0.02_f64, 0.04, 0.08]; // Half Kelly
    let f_g = [0.01_f64, 0.02, 0.04]; // Quarter Kelly (matches D!)
    let f_h = [
        risk_constrained_kelly(p_true[0], 0.05, 0.20),
        risk_constrained_kelly(p_true[1], 0.05, 0.20),
        risk_constrained_kelly(p_true[2], 0.05, 0.20),
    ];
    let f_i = [
        0.015 / (1.0 - (2.0 * p_true[0] - 1.0).powi(2)).sqrt(),
        0.015 / (1.0 - (2.0 * p_true[1] - 1.0).powi(2)).sqrt(),
        0.015 / (1.0 - (2.0 * p_true[2] - 1.0).powi(2)).sqrt(),
    ];
    let f_k = 7.0 / 300.0; // 2.3333% equal mean risk control

    let names: [(&'static str, &'static str); 11] = [
        ("A", "Fixed $100 (1% initial)"),
        ("B", "Fixed 1% Equity"),
        ("C", "Fixed 2% Equity"),
        ("D", "Tiered 1% / 2% / 4%"),
        ("E", "Full Kelly (4/8/16%)"),
        ("F", "Half Kelly (2/4/8%)"),
        ("G", "Quarter Kelly (1/2/4%)"),
        ("H", "Risk-Constrained Kelly"),
        ("I", "1.5% Vol-Target Sizing"),
        ("J", "Hard 20% Peak-DD Cap"),
        ("K", "Equal-Mean Fixed 2.33%"),
    ];

    let mut gs = vec![vec![0.0_f64; num_paths]; 11];
    let mut ws = vec![vec![0.0_f64; num_paths]; 11];
    let mut mdds = vec![vec![0.0_f64; num_paths]; 11];
    let mut below_80 = [0u64; 11];
    let mut mdd_gt_20 = [0u64; 11];
    let mut term_loss = [0u64; 11];
    let mut paired_dk = vec![0.0_f64; num_paths];

    let mut rng = XorShift32::new(2025_1008);

    for path in 0..num_paths {
        // Hidden regime state: +1 = good (+20pp), -1 = bad (-20pp) when clustered_losses is true
        let mut good_state = rng.next_f64() < 0.5;

        let mut eq = [1.0_f64; 11];
        let mut pk = [1.0_f64; 11];
        let mut mdd = [0.0_f64; 11];
        let mut hit80 = [false; 11];

        for _step in 0..trades_per_path {
            // 1. Draw true tier uniformly in {0, 1, 2}
            let u_cat = rng.next_f64();
            let true_tier = if u_cat < (1.0 / 3.0) {
                0usize
            } else if u_cat < (2.0 / 3.0) {
                1usize
            } else {
                2usize
            };

            // 2. Observed tier with symmetric misclassification `misclass_e`
            let u_err = rng.next_f64();
            let u_dir = rng.next_f64();
            let obs_tier = if u_err < misclass_e {
                let shift = if u_dir < 0.5 { 1 } else { 2 };
                (true_tier + shift) % 3
            } else {
                true_tier
            };

            // 3. Draw realized win/loss (+1R / -1R)
            let p_eff = if clustered_losses {
                if good_state {
                    (p_true[true_tier] + 0.20).min(0.99)
                } else {
                    (p_true[true_tier] - 0.20).max(0.01)
                }
            } else {
                p_true[true_tier]
            };
            let outcome = if rng.next_f64() < p_eff { 1.0_f64 } else { -1.0_f64 };

            // 4. Regime transition (5% switch probability -> rho_state = 0.90)
            if rng.next_f64() < 0.05 {
                good_state = !good_state;
            }

            // 5. Apply all 11 sizing schemes on the exact same trade outcome!
            // A: Fixed 0.01 of initial capital (stops trading once equity <= 0.01)
            let f_a = if eq[0] > 0.01 { 0.01 / eq[0] } else { 0.0 };
            let dd_j = 1.0 - eq[9] / pk[9];
            let f_j = f_d[obs_tier]
                .min(f_h[obs_tier])
                .min(0.015)
                .min((0.5 * (0.20 - dd_j)).max(0.0));

            let fracs = [
                f_a,
                0.01,
                0.02,
                f_d[obs_tier],
                f_e[obs_tier],
                f_f[obs_tier],
                f_g[obs_tier],
                f_h[obs_tier],
                f_i[obs_tier],
                f_j,
                f_k,
            ];

            for s in 0..11 {
                eq[s] = (eq[s] * (1.0 + outcome * fracs[s])).max(1e-12);
                if eq[s] > pk[s] {
                    pk[s] = eq[s];
                }
                let d = 1.0 - eq[s] / pk[s];
                if d > mdd[s] {
                    mdd[s] = d;
                }
                if eq[s] < 0.80 - 1e-12 {
                    hit80[s] = true;
                }
            }
        }

        let inv_n = 10_000.0 / trades_per_path as f64;
        for s in 0..11 {
            let g_val = eq[s].ln() * inv_n;
            gs[s][path] = g_val;
            ws[s][path] = eq[s];
            mdds[s][path] = mdd[s] * 100.0;
            if mdd[s] > 0.20 + 1e-12 {
                mdd_gt_20[s] += 1;
            }
            if hit80[s] {
                below_80[s] += 1;
            }
            if eq[s] < 1.0 - 1e-12 {
                term_loss[s] += 1;
            }
        }
        paired_dk[path] = gs[3][path] - gs[10][path];
    }

    let pct_sorted = |arr: &mut [f64], p: f64| -> f64 {
        arr.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((p * arr.len() as f64).ceil() as usize)
            .saturating_sub(1)
            .min(arr.len() - 1);
        arr[idx]
    };

    let mut schemes = Vec::with_capacity(11);
    for s in 0..11 {
        let mean_g = gs[s].iter().sum::<f64>() / num_paths as f64;
        let var_g = gs[s].iter().map(|x| (x - mean_g).powi(2)).sum::<f64>()
            / (num_paths.saturating_sub(1).max(1) as f64);
        let se_g = (var_g / num_paths as f64).sqrt();

        let w05 = pct_sorted(&mut ws[s], 0.05);
        let w50 = pct_sorted(&mut ws[s], 0.50);
        let w95 = pct_sorted(&mut ws[s], 0.95);
        let m50 = pct_sorted(&mut mdds[s], 0.50);
        let m95 = pct_sorted(&mut mdds[s], 0.95);

        schemes.push(SchemeStats {
            code: names[s].0,
            name: names[s].1,
            mean_log_growth_bps: mean_g,
            se_log_growth_bps: se_g,
            wealth_p05: w05,
            wealth_p50: w50,
            wealth_p95: w95,
            mdd_p50_pct: m50,
            mdd_p95_pct: m95,
            prob_mdd_gt_20_pct: 100.0 * mdd_gt_20[s] as f64 / num_paths as f64,
            prob_below_80_init_pct: 100.0 * below_80[s] as f64 / num_paths as f64,
            prob_terminal_loss_pct: 100.0 * term_loss[s] as f64 / num_paths as f64,
        });
    }

    let dk_mean = paired_dk.iter().sum::<f64>() / num_paths as f64;
    let dk_var = paired_dk.iter().map(|x| (x - dk_mean).powi(2)).sum::<f64>()
        / (num_paths.saturating_sub(1).max(1) as f64);
    let dk_ci95 = 1.96 * (dk_var / num_paths as f64).sqrt();

    Math002ScenarioResult {
        label: label.to_string(),
        misclass_rate: misclass_e,
        clustered_losses,
        schemes,
        paired_d_minus_k_bps: dk_mean,
        paired_d_minus_k_ci95_half_bps: dk_ci95,
    }
}
