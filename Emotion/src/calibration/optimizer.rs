//! A documented, dependency-free optimizer for the calibration objective
//! (paper §5.1).
//!
//! Paper §5.1 states: *"In practice use a declared bounded or regularized
//! parameter domain and a documented optimizer. This is a definition of an
//! estimation objective, not a claim that a unique maximum exists, that an
//! optimizer finds it, or that it is unbiased."* The engine itself performs
//! **no** automatic online parameter learning (paper §5.1); calibration is an
//! explicit, offline batch operation.
//!
//! The optimizer is a **multi-start Nelder–Mead simplex** — a derivative-free
//! method well suited to the unconstrained factor parameterization of
//! [`crate::calibration::encoding`]. It operates on the flat 19-element factor
//! vector, honours explicit box bounds (the *"bounded parameter domain"*), and
//! supports optional ridge regularization (the *"regularized parameter domain"*).
//! No third-party dependencies are used; the implementation is self-contained.

use std::cell::Cell;

/// Configuration for the calibration optimizer (paper §5.1).
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizerConfig {
    /// Maximum number of Nelder–Mead iterations (simplex operations) per start.
    pub max_iterations: usize,
    /// Maximum total objective evaluations across all restarts.
    pub max_evaluations: usize,
    /// Relative simplex spread at which the search is declared converged:
    /// `(fmax − fmin) ≤ simplex_rel_tol · (|fmin| + 1)`.
    pub simplex_rel_tol: f64,
    /// Ridge regularization weight `λ ≥ 0` on `‖θ_factor‖²` added to the
    /// (negative) log-likelihood objective.
    pub regularization: f64,
    /// Number of multi-start runs (the best point across all starts is kept).
    /// At least one start is always run.
    pub restarts: usize,
    /// Seed for the deterministic restart perturbation / initialization.
    pub seed: u64,
    /// Optional box bounds `(lower, upper)`, each the same length as the factor
    /// vector. `None` leaves the domain unbounded.
    pub bounds: Option<(Vec<f64>, Vec<f64>)>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        OptimizerConfig {
            max_iterations: 4_000,
            max_evaluations: 200_000,
            simplex_rel_tol: 1e-8,
            regularization: 0.0,
            restarts: 1,
            seed: 0x1234_5678,
            bounds: None,
        }
    }
}

impl OptimizerConfig {
    /// Construct with explicit box bounds (paper §5.1 bounded parameter domain).
    pub fn with_bounds(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        OptimizerConfig {
            bounds: Some((lower, upper)),
            ..OptimizerConfig::default()
        }
    }
}

/// Outcome of an optimization run.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeResult {
    /// Best factor vector found (the minimizer of the supplied objective).
    pub x: Vec<f64>,
    /// Objective value at `x` (the value the optimizer minimized).
    pub objective: f64,
    /// Total Nelder–Mead iterations performed across all restarts.
    pub iterations: usize,
    /// Total objective evaluations performed across all restarts.
    pub evaluations: usize,
    /// Whether the final (best) restart met the convergence tolerance.
    pub converged: bool,
    /// Number of multi-start runs actually performed.
    pub restarts_run: usize,
}

impl OptimizeResult {
    /// Objective evaluations per second-style reporting helper: the mean number
    /// of evaluations consumed per restart.
    pub fn evaluations_per_restart(&self) -> f64 {
        if self.restarts_run == 0 {
            0.0
        } else {
            self.evaluations as f64 / self.restarts_run as f64
        }
    }
}

/// Deterministic xorshift64* generator for restart perturbation (no
/// third-party dependencies).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

/// Clip a candidate point into the box bounds, if any are declared.
fn clip(x: &mut [f64], bounds: &Option<(Vec<f64>, Vec<f64>)>) {
    if let Some((lo, hi)) = bounds {
        for i in 0..x.len() {
            if x[i] < lo[i] {
                x[i] = lo[i];
            } else if x[i] > hi[i] {
                x[i] = hi[i];
            }
        }
    }
}

/// Run a single Nelder–Mead simplex from `init` minimizing `f`.
///
/// `f` receives a factor vector and returns a scalar objective to minimize
/// (typically the negative log-likelihood plus any regularization). `evals` is
/// the *cumulative* evaluation counter shared across all restarts; the run may
/// evaluate the objective while `evals.get() < budget_end`, so each restart
/// receives its own share `budget_end − evals_at_entry` of the global budget.
fn nelder_mead_once<F: Fn(&[f64]) -> f64>(
    f: F,
    init: &[f64],
    config: &OptimizerConfig,
    evals: &Cell<usize>,
    budget_end: usize,
) -> OptimizeResult {
    let n = init.len();
    let mut eval = |x: &[f64]| -> f64 {
        evals.set(evals.get() + 1);
        f(x)
    };

    // Build the initial simplex: the start vertex plus one unit-perturbed vertex
    // per coordinate (scaled relative to the start magnitude within bounds).
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let mut x0 = init.to_vec();
    clip(&mut x0, &config.bounds);
    let f0 = eval(&x0);
    simplex.push((x0.clone(), f0));
    for k in 0..n {
        let step = if x0[k].abs() > 1e-6 {
            0.05 * x0[k].abs()
        } else {
            0.05
        };
        let mut xk = x0.clone();
        xk[k] += step;
        clip(&mut xk, &config.bounds);
        if xk == x0 {
            // The base point sits exactly on a box bound and the perturbation
            // clipped back onto it, which would duplicate a simplex vertex.
            // Reflect the step toward the interior instead.
            xk = x0.clone();
            xk[k] -= step;
            clip(&mut xk, &config.bounds);
        }
        let fk = eval(&xk);
        simplex.push((xk, fk));
    }

    let (alpha, gamma, beta, sigma) = (1.0_f64, 2.0_f64, 0.5_f64, 0.5_f64);
    let mut iterations = 0usize;
    let mut converged = false;

    loop {
        if evals.get() >= budget_end {
            break;
        }
        if iterations >= config.max_iterations {
            break;
        }
        iterations += 1;

        // Order vertices by objective (ascending).
        simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let f_min = simplex[0].1;
        let f_max = simplex[n].1;
        if (f_max - f_min) <= config.simplex_rel_tol * (f_min.abs() + 1.0) {
            converged = true;
            break;
        }

        // Centroid of the best n vertices (exclude the worst).
        let mut centroid = vec![0.0_f64; n];
        for vertex in simplex.iter().take(n) {
            for (c, v) in centroid.iter_mut().zip(vertex.0.iter()) {
                *c += v;
            }
        }
        for c in centroid.iter_mut() {
            *c /= n as f64;
        }

        let (worst, worst_f) = (simplex[n].0.clone(), simplex[n].1);

        // Reflection.
        let mut xr = centroid.clone();
        for i in 0..n {
            xr[i] = centroid[i] + alpha * (centroid[i] - worst[i]);
        }
        clip(&mut xr, &config.bounds);
        let fr = eval(&xr);

        if fr < simplex[0].1 {
            // Expansion.
            let mut xe = centroid.clone();
            for i in 0..n {
                xe[i] = centroid[i] + gamma * (xr[i] - centroid[i]);
            }
            clip(&mut xe, &config.bounds);
            let fe = eval(&xe);
            if fe < fr {
                simplex[n] = (xe, fe);
            } else {
                simplex[n] = (xr, fr);
            }
        } else if fr < simplex[n - 1].1 {
            simplex[n] = (xr, fr);
        } else {
            // Contraction.
            if fr <= worst_f {
                let mut xc = centroid.clone();
                for i in 0..n {
                    xc[i] = centroid[i] + beta * (xr[i] - centroid[i]);
                }
                clip(&mut xc, &config.bounds);
                let fc = eval(&xc);
                if fc < fr {
                    simplex[n] = (xc, fc);
                } else {
                    shrink(&mut simplex, &mut eval, &config.bounds, sigma);
                }
            } else {
                let mut xc = centroid.clone();
                for i in 0..n {
                    xc[i] = centroid[i] + beta * (worst[i] - centroid[i]);
                }
                clip(&mut xc, &config.bounds);
                let fc = eval(&xc);
                if fc < worst_f {
                    simplex[n] = (xc, fc);
                } else {
                    shrink(&mut simplex, &mut eval, &config.bounds, sigma);
                }
            }
        }
    }

    simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    OptimizeResult {
        x: simplex[0].0.clone(),
        objective: simplex[0].1,
        iterations,
        evaluations: evals.get(),
        converged,
        restarts_run: 1,
    }
}

/// Shrink all non-best vertices toward the best vertex (inside a fixed-point
/// loop iteration).
fn shrink<F: FnMut(&[f64]) -> f64>(
    simplex: &mut [(Vec<f64>, f64)],
    eval: &mut F,
    bounds: &Option<(Vec<f64>, Vec<f64>)>,
    sigma: f64,
) {
    let best = simplex[0].0.clone();
    for vertex in simplex.iter_mut().skip(1) {
        let mut xi = best.clone();
        for k in 0..xi.len() {
            xi[k] = best[k] + sigma * (vertex.0[k] - best[k]);
        }
        clip(&mut xi, bounds);
        let fx = eval(&xi);
        *vertex = (xi, fx);
    }
}

/// Minimize `f` over the factor vector using multi-start Nelder–Mead
/// (paper §5.1: *"a declared bounded or regularized parameter domain and a
/// documented optimizer"*).
///
/// Runs `config.restarts` starts (at least one), each a fresh Nelder–Mead
/// simplex; the first start begins at `init`, the remaining starts are
/// deterministic perturbations of `init` within the declared bounds. The result
/// holds the best point across all starts.
///
/// The objective `f` is expected to be the negative log-likelihood (plus any
/// regularization); it must return a finite, non-`NaN` value on feasible
/// points and may return `f64::INFINITY` to penalize infeasible points.
pub fn minimize<F: Fn(&[f64]) -> f64>(
    f: F,
    init: &[f64],
    config: &OptimizerConfig,
) -> OptimizeResult {
    let restarts = config.restarts.max(1);
    let evals = Cell::new(0usize);
    let per_budget = (config.max_evaluations / restarts).max(1);

    let mut best: Option<OptimizeResult> = None;
    let mut rng = Rng(config.seed ^ 0x9e37_79b9);

    for r in 0..restarts {
        let start = if r == 0 {
            init.to_vec()
        } else {
            let mut x = init.to_vec();
            match &config.bounds {
                Some((lo, hi)) => {
                    for i in 0..x.len() {
                        // Perturb by up to ±20% of the bound width, clamped.
                        let width = (hi[i] - lo[i]).abs();
                        let delta = rng.uniform(-0.2, 0.2) * width.max(1e-3);
                        x[i] = (x[i] + delta).clamp(lo[i], hi[i]);
                    }
                }
                None => {
                    for v in x.iter_mut() {
                        *v += rng.uniform(-0.2, 0.2) * (v.abs().max(1e-3));
                    }
                }
            }
            clip(&mut x, &config.bounds);
            x
        };

        let evals_before = evals.get();
        // Each restart receives its own share `per_budget` of the global
        // evaluation budget; the run stops at `budget_end` on the cumulative
        // counter, so every restart can iterate while the total evaluations
        // still honor the declared `max_evaluations` cap.
        let budget_end = evals_before
            .saturating_add(per_budget)
            .min(config.max_evaluations);
        let run = nelder_mead_once(&f, &start, config, &evals, budget_end);
        // `run.evaluations` is the cumulative counter; recover this run's count.
        let run_evals = evals.get() - evals_before;
        let combined = OptimizeResult {
            x: run.x,
            objective: run.objective,
            iterations: run.iterations + best.as_ref().map(|b| b.iterations).unwrap_or(0),
            evaluations: run_evals + best.as_ref().map(|b| b.evaluations).unwrap_or(0),
            converged: run.converged || best.as_ref().map(|b| b.converged).unwrap_or(false),
            restarts_run: r + 1,
        };
        best = Some(match best {
            None => combined,
            Some(prev) => {
                if combined.objective < prev.objective {
                    combined
                } else {
                    prev.with_evals_and_restarts(
                        combined.evaluations,
                        combined.iterations,
                        combined.restarts_run,
                        combined.converged,
                    )
                }
            }
        });
    }

    best.expect("at least one restart is always run")
}

impl OptimizeResult {
    /// Rebuild a result keeping its point/objective but with updated aggregate
    /// counters and the best-so-far convergence flag.
    fn with_evals_and_restarts(
        self,
        evaluations: usize,
        iterations: usize,
        restarts_run: usize,
        converged: bool,
    ) -> Self {
        OptimizeResult {
            x: self.x,
            objective: self.objective,
            iterations,
            evaluations,
            converged,
            restarts_run,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimizes_a_simple_quadratic() {
        // f(x) = ||x - 3||^2, minimum at x = 3 (2d).
        let f = |x: &[f64]| (x[0] - 3.0).powi(2) + (x[1] - 3.0).powi(2);
        let cfg = OptimizerConfig {
            max_iterations: 5_000,
            max_evaluations: 50_000,
            simplex_rel_tol: 1e-9,
            regularization: 0.0,
            restarts: 1,
            seed: 1,
            bounds: None,
        };
        let res = minimize(f, &[0.0, 0.0], &cfg);
        assert!((res.x[0] - 3.0).abs() < 1e-4, "x0 = {}", res.x[0]);
        assert!((res.x[1] - 3.0).abs() < 1e-4, "x1 = {}", res.x[1]);
        assert!(res.objective < 1e-7);
    }

    #[test]
    fn respects_box_bounds() {
        let f = |x: &[f64]| (x[0] - 10.0).powi(2) + (x[1] + 10.0).powi(2);
        let lo = vec![-1.0, -1.0];
        let hi = vec![1.0, 1.0];
        let cfg = OptimizerConfig {
            max_iterations: 5_000,
            max_evaluations: 50_000,
            simplex_rel_tol: 1e-9,
            regularization: 0.0,
            restarts: 1,
            seed: 7,
            bounds: Some((lo, hi)),
        };
        let res = minimize(f, &[0.0, 0.0], &cfg);
        assert!(res.x[0] <= 1.0 + 1e-9 && res.x[0] >= -1.0 - 1e-9);
        assert!(res.x[1] <= 1.0 + 1e-9 && res.x[1] >= -1.0 - 1e-9);
        // Best feasible point inside the box is a corner.
        assert!((res.x[0] - 1.0).abs() < 1e-3);
        assert!((res.x[1] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn ridge_regularization_shrinks_toward_origin() {
        // Without regularization the minimum is at 5; with strong ridge the
        // optimum is pulled toward 0.
        let unreg = OptimizerConfig {
            max_iterations: 5_000,
            max_evaluations: 50_000,
            simplex_rel_tol: 1e-9,
            regularization: 0.0,
            restarts: 1,
            seed: 2,
            bounds: None,
        };
        let reg = OptimizerConfig {
            max_iterations: 5_000,
            max_evaluations: 50_000,
            simplex_rel_tol: 1e-9,
            regularization: 5.0,
            restarts: 1,
            seed: 2,
            bounds: None,
        };
        let r_unreg = minimize(
            |x: &[f64]| (x[0] - 5.0).powi(2) + (x[1] - 5.0).powi(2),
            &[0.0, 0.0],
            &unreg,
        );
        let r_reg = minimize(
            |x: &[f64]| {
                (x[0] - 5.0).powi(2) + (x[1] - 5.0).powi(2) + 5.0 * (x[0].powi(2) + x[1].powi(2))
            },
            &[0.0, 0.0],
            &reg,
        );
        let norm_unreg = (r_unreg.x[0].powi(2) + r_unreg.x[1].powi(2)).sqrt();
        let norm_reg = (r_reg.x[0].powi(2) + r_reg.x[1].powi(2)).sqrt();
        assert!(norm_reg < norm_unreg + 1e-6, "{norm_reg} vs {norm_unreg}");
    }

    #[test]
    fn multi_start_keeps_best_across_restarts() {
        // A bumpy function with two basins; multi-start should not do worse than
        // single start from the same init.
        let f = |x: &[f64]| {
            let a = (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
            let b = (x[0] + 1.0).powi(2) + (x[1] + 1.0).powi(2) + 0.5;
            a.min(b)
        };
        let cfg = OptimizerConfig {
            max_iterations: 5_000,
            max_evaluations: 200_000,
            simplex_rel_tol: 1e-9,
            regularization: 0.0,
            restarts: 8,
            seed: 99,
            bounds: Some((vec![-3.0, -3.0], vec![3.0, 3.0])),
        };
        let res = minimize(f, &[2.0, 2.0], &cfg);
        assert_eq!(res.restarts_run, 8);
        assert!(res.objective < 1e-6, "best objective = {}", res.objective);
    }

    #[test]
    fn every_restart_receives_its_share_of_the_evaluation_budget() {
        // Regression: the per-restart budget must be measured against the
        // *cumulative* evaluation counter with each restart's own share added,
        // so every restart actually iterates. A previous implementation reused
        // one static per-restart budget, so once the first restart exhausted
        // its share, every later restart broke out of the loop immediately
        // after its initial simplex (zero iterations).
        //
        // Setup: a strongly oscillatory objective that (from the chosen start)
        // never meets the convergence test, so the binding constraint is the
        // evaluation budget. With restarts = 2 and max_evaluations = 600 each
        // restart must be allowed its share of ~300 evaluations; the total must
        // approach the declared cap. Under the bug the second restart was
        // starved (total ≈ half the budget).
        let oscillatory = |x: &[f64]| {
            (1000.0 * x[0]).sin().abs()
                + (1000.0 * x[1]).sin().abs()
                + 1e-9 * (x[0] * x[0] + x[1] * x[1])
        };
        let cfg = OptimizerConfig {
            max_iterations: 100_000,
            max_evaluations: 600,
            simplex_rel_tol: 1e-15,
            regularization: 0.0,
            restarts: 2,
            seed: 5,
            bounds: None,
        };
        let res = minimize(oscillatory, &[0.5, 0.5], &cfg);
        assert_eq!(res.restarts_run, 2);
        assert!(
            res.evaluations >= 550,
            "budget-limited multi-start used only {} evaluations — later restarts were starved",
            res.evaluations
        );
    }
}
