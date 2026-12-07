//! **C2 `Perception`** verification suite — online variational filtering (state posterior).
//!
//! Locks the mathematics of `paper.md` §4 (Theorems 1–2) and `verify/verify_engine.py`
//! §B as regression gates, exactly as `ENGINEERING.md` §3 C2 prescribes:
//!
//! - **Theorem 2 / §B** — the filter matches an independent brute-force enumeration
//!   of causal posteriors to $< 10^{-12}$ (reference harness: $\sim 10^{-16}$);
//! - **joint evidence exactness** — accumulated $\ln p(o_{0:T})$ equals brute-force
//!   enumeration of *every* state path;
//! - **Theorem 1 tie-in** — at the exact posterior, $\mathcal{F}[q_t] =
//!   -\ln p(o_t \mid o_{<t})$ with $\mathrm{KL} = 0$;
//! - **Theorem 2 complexity** — empirical linear $\mathcal{O}(N_S d)$ scaling;
//! - **production integration** — `&dyn GenerativeModel`, `Arc` + threads, presets,
//!   and long-horizon log-space evidence integrity.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use active_inference::model::{
    GenerativeModel, HabitFactor, InitialStateFactor, LikelihoodFactor, PreferenceFactor, Prob,
    SparseGenerativeModel, TransitionFactor, epistemic_foraging_world, line_world,
};
use active_inference::perceive::{
    OnlineFilter, filter, filter_initial, filter_initial_step, filter_step,
};

/// The `verify/verify_engine.py` §B reference model: 3 states, 3 observations,
/// 2 actions, uniform prior $D$ — `A2`, `B2` transcribed literally from the harness.
fn hmm3() -> SparseGenerativeModel {
    let a = LikelihoodFactor::from_rows(
        3,
        3,
        3,
        vec![
            vec![(0, 0.8), (1, 0.1), (2, 0.1)],
            vec![(0, 0.1), (1, 0.8), (2, 0.1)],
            vec![(0, 0.1), (1, 0.1), (2, 0.8)],
        ],
    )
    .unwrap();
    let b = TransitionFactor::from_action_rows(
        3,
        3,
        vec![
            vec![
                vec![(0, 0.6), (1, 0.3), (2, 0.1)],
                vec![(0, 0.2), (1, 0.6), (2, 0.2)],
                vec![(0, 0.1), (1, 0.3), (2, 0.6)],
            ],
            vec![
                vec![(0, 0.5), (1, 0.3), (2, 0.2)],
                vec![(0, 0.3), (1, 0.5), (2, 0.2)],
                vec![(0, 0.2), (1, 0.3), (2, 0.5)],
            ],
        ],
    )
    .unwrap();
    let c = PreferenceFactor::uniform(3).unwrap();
    let d = InitialStateFactor::uniform(3).unwrap();
    let e = HabitFactor::uniform(1, 2).unwrap();
    SparseGenerativeModel::new(a, b, c, d, e).unwrap()
}

/// Independent brute-force joint evidence $p(o_{0:T})$: enumerates all $N_S^T$ state
/// paths directly from the raw factor tables (no filtering, no shared code).
fn brute_force_joint(m: &SparseGenerativeModel, seq_o: &[usize], seq_a: &[usize]) -> Prob {
    assert_eq!(seq_o.len(), seq_a.len() + 1);
    let n = m.n_states();
    let depth = seq_o.len();
    let mut total = 0.0;
    let mut path = 0usize;
    let n_paths = n.pow(depth as u32);
    while path < n_paths {
        let mut states = vec![0usize; depth];
        let mut rem = path;
        for slot in states.iter_mut() {
            *slot = rem % n;
            rem /= n;
        }
        let mut p = m.initial_ref().prob(states[0]) * m.likelihood().prob(states[0], seq_o[0]);
        for k in 1..depth {
            p *= m.transition(seq_a[k - 1]).prob(states[k - 1], states[k]);
            p *= m.likelihood().prob(states[k], seq_o[k]);
        }
        total += p;
        path += 1;
    }
    total
}

/// §B — filtering exactness against independent causal-posterior enumeration
/// (`paper.md` Theorem 2; harness §B, tolerance $10^{-12}$).
#[test]
fn section_b_filtering_matches_brute_force_causal_posterior() {
    let m = hmm3();
    let seq_o = [0usize, 2usize];
    let seq_a = [0usize];

    // Implementation under test: the C2 filter, t = 0 then t = 1.
    let q0 = filter_initial(&m, m.initial_ref(), seq_o[0]).unwrap();
    let q1 = filter(&m, &q0, seq_a[0], seq_o[1]).unwrap();

    // Independent causal (filtered) posteriors, enumerated by hand from the tables:
    //   t = 0: post(s0) ∝ D[s0] · A[s0][o0]                    (observation o0 only)
    //   t = 1: post(s1) ∝ A[s1][o1] · Σ_s0 B[a0][s0→s1]·post(s0)
    let mut unnorm0 = [0.0; 3];
    for (s, slot) in unnorm0.iter_mut().enumerate() {
        *slot = m.initial_ref().prob(s) * m.likelihood().prob(s, seq_o[0]);
    }
    let z0: Prob = unnorm0.iter().sum();
    let exact0: Vec<Prob> = unnorm0.iter().map(|w| w / z0).collect();

    let mut unnorm1 = [0.0; 3];
    for (s1, slot) in unnorm1.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (s0, w) in unnorm0.iter().enumerate() {
            acc += m.transition(seq_a[0]).prob(s0, s1) * w;
        }
        *slot = m.likelihood().prob(s1, seq_o[1]) * acc;
    }
    let z1: Prob = unnorm1.iter().sum();
    let exact1: Vec<Prob> = unnorm1.iter().map(|w| w / z1).collect();

    let err0 = exact0
        .iter()
        .enumerate()
        .map(|(s, want)| (q0.prob(s) - want).abs())
        .fold(0.0, f64::max);
    let err1 = exact1
        .iter()
        .enumerate()
        .map(|(s, want)| (q1.prob(s) - want).abs())
        .fold(0.0, f64::max);

    assert!(
        err0 < 1e-12,
        "filtering t=0 diverged from exact posterior: max|err| = {err0:e}"
    );
    assert!(
        err1 < 1e-12,
        "filtering t=1 diverged from exact posterior: max|err| = {err1:e}"
    );
    // Both posteriors are honest simplices.
    for q in [&q0, &q1] {
        let mass: Prob = q.iter().map(|(_, p)| p).sum();
        assert!((mass - 1.0).abs() < 1e-14);
    }
}

/// Joint evidence exactness — the filter's accumulated $\ln p(o_{0:T})$ over a
/// three-observation / two-action sequence equals brute-force enumeration of every
/// state path, and the $t = 2$ posterior matches its causal enumeration too.
#[test]
fn joint_log_evidence_matches_brute_force_path_enumeration() {
    let m = hmm3();
    let seq_o = [0usize, 2usize, 1usize];
    let seq_a = [0usize, 1usize];

    let mut f = OnlineFilter::new(&m);
    f.start(seq_o[0]).unwrap();
    f.step(seq_a[0], seq_o[1]).unwrap();
    f.step(seq_a[1], seq_o[2]).unwrap();
    assert_eq!(f.observations(), 3);

    let joint = brute_force_joint(&m, &seq_o, &seq_a);
    assert!(joint > 0.0);
    assert!(
        (f.log_evidence() - joint.ln()).abs() < 1e-12,
        "log-evidence {} != ln(joint) {}",
        f.log_evidence(),
        joint.ln()
    );
    assert!((f.evidence() - joint).abs() < 1e-12);
    // Evidence is a chain: total = sum of the per-step increments.
    let mut running = 0.0;
    // (start + 2 steps consumed in order; recompute increments from a fresh replay)
    let s0 = filter_initial_step(&m, m.initial_ref(), seq_o[0]).unwrap();
    let s1 = filter_step(&m, &s0.posterior, seq_a[0], seq_o[1]).unwrap();
    let s2 = filter_step(&m, &s1.posterior, seq_a[1], seq_o[2]).unwrap();
    for step in [&s0, &s1, &s2] {
        running += step.log_evidence;
    }
    assert!((f.log_evidence() - running).abs() < 1e-15);

    // t = 2 causal posterior vs independent enumeration.
    let mut unnorm = vec![0.0; 3];
    for (s, slot) in unnorm.iter_mut().enumerate() {
        *slot = m.initial_ref().prob(s) * m.likelihood().prob(s, seq_o[0]);
    }
    for k in 1..3 {
        let mut next = vec![0.0; 3];
        for (sk, slot) in next.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (sp, w) in unnorm.iter().enumerate() {
                acc += m.transition(seq_a[k - 1]).prob(sp, sk) * w;
            }
            *slot = m.likelihood().prob(sk, seq_o[k]) * acc;
        }
        unnorm = next;
    }
    let z: Prob = unnorm.iter().sum();
    for (s, want) in unnorm.iter().enumerate() {
        let got = f.belief().prob(s);
        assert!(
            (got - want / z).abs() < 1e-12,
            "posterior t=2 diverged at state {s}: got {got}, want {}",
            want / z
        );
    }
}

/// Theorem 1 tie-in — the filter's posterior is the exact free-energy minimiser:
/// $\mathcal{F}[q_t] = -\ln p(o_t \mid o_{<t})$ with $\mathrm{KL}(q_t \| p) = 0$,
/// at both the $t = 0$ base case and an ordinary Equation (1) step.
#[test]
fn theorem1_posterior_saturates_the_vfe_bound_at_every_step() {
    let m = hmm3();

    let s0 = filter_initial_step(&m, m.initial_ref(), 0).unwrap();
    let v0 = m
        .factor_a()
        .variational_free_energy(&s0.predicted, &s0.posterior, 0)
        .unwrap();
    assert!(
        v0.kl_divergence < 1e-12,
        "KL at exact posterior = {}",
        v0.kl_divergence
    );
    assert!((v0.free_energy - (-s0.log_evidence)).abs() < 1e-12);

    let s1 = filter_step(&m, &s0.posterior, 0, 2).unwrap();
    let v1 = m
        .factor_a()
        .variational_free_energy(&s1.predicted, &s1.posterior, 2)
        .unwrap();
    assert!(
        v1.kl_divergence < 1e-12,
        "KL at exact posterior = {}",
        v1.kl_divergence
    );
    assert!((v1.free_energy - (-s1.log_evidence)).abs() < 1e-12);
    // Perturbing away from the posterior strictly raises F above the bound.
    let wrong = active_inference::SparseVec::from_dense(&[0.1, 0.8, 0.1]).unwrap();
    let v_wrong = m
        .factor_a()
        .variational_free_energy(&s1.predicted, &wrong, 2)
        .unwrap();
    assert!(v_wrong.free_energy > -s1.log_evidence + 1e-6);
}

/// Theorem 2 complexity — a fixed number of filter steps on spreading models of
/// size $N_S \in \{50, \dots, 800\}$ (constant $d = 3$) must scale linearly: a
/// 16× increase in $N_S$ is required to cost less than 64× the time (quadratic
/// would cost ≈256×). Best-of-3 wall clock keeps CI noise from dominating.
#[test]
fn theorem2_filter_step_scales_linearly_in_state_space() {
    fn spreading_model(n: usize) -> SparseGenerativeModel {
        // Uninformative likelihood (every state emits each of 3 observations with
        // mass 1/3) ⇒ the posterior equals the prediction and the belief spreads to
        // full support, forcing the Θ(N_S d) accumulator path every step.
        let a = LikelihoodFactor::from_rows(
            n,
            3,
            3,
            vec![vec![(0, 1.0 / 3.0), (1, 1.0 / 3.0), (2, 1.0 / 3.0)]; n],
        )
        .unwrap();
        let spread: Vec<Vec<(usize, Prob)>> = (0..n)
            .map(|s| {
                let mut targets = vec![s];
                if s > 0 {
                    targets.push(s - 1);
                }
                if s + 1 < n {
                    targets.push(s + 1);
                }
                targets.sort_unstable();
                let w = 1.0 / targets.len() as Prob;
                targets.into_iter().map(|t| (t, w)).collect()
            })
            .collect();
        let b = TransitionFactor::from_action_rows(n, 3, vec![spread]).unwrap();
        let c = PreferenceFactor::uniform(3).unwrap();
        let d = InitialStateFactor::uniform(n).unwrap();
        let e = HabitFactor::uniform(1, 1).unwrap();
        SparseGenerativeModel::new(a, b, c, d, e).unwrap()
    }

    fn time_filter(n: usize) -> Duration {
        const STEPS: usize = 5000;
        let model = spreading_model(n);
        let mut best = Duration::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut f = OnlineFilter::new(&model);
            f.start(0).unwrap();
            for i in 0..STEPS {
                f.step(0, i % 3).unwrap();
            }
            // Sink: full-support belief (Θ(N_S) work) with a valid simplex.
            let sink = black_box(f.belief().nnz());
            assert!(sink >= n);
            let mass: Prob = f.belief().iter().map(|(_, p)| p).sum();
            assert!((mass - 1.0).abs() < 1e-12);
            best = best.min(t0.elapsed());
        }
        best
    }

    let t50 = time_filter(50);
    let t800 = time_filter(800);
    let ratio = t800.as_secs_f64() / t50.as_secs_f64().max(1e-9);
    assert!(
        ratio < 64.0,
        "filter scaling looks super-linear: t(800)/t(50) = {ratio:.1}× (linear ≈16×, quadratic ≈256×); \
         t50 = {t50:?}, t800 = {t800:?}"
    );
}

/// Production integration — one `Arc<SparseGenerativeModel>` shared by four worker
/// threads yields bit-identical posteriors and log-evidence to the single-threaded
/// run (fearless concurrency, `paper.md` §13.2).
#[test]
fn arc_model_shared_across_threads_is_bit_identical() {
    let model = Arc::new(line_world(20, 19, 0.2, 0).unwrap());
    let seq: [(usize, usize); 6] = [(1, 1), (1, 2), (0, 1), (1, 2), (1, 3), (1, 4)];

    fn run<'a>(
        model: &'a SparseGenerativeModel,
        seq: &[(usize, usize)],
    ) -> OnlineFilter<'a, SparseGenerativeModel> {
        let mut f = OnlineFilter::new(model);
        f.start(0).unwrap();
        for &(action, obs) in seq {
            f.step(action, obs).unwrap();
        }
        f
    }

    let baseline = run(&model, &seq);
    let baseline_dense = baseline.belief().to_dense();

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let model = Arc::clone(&model);
            std::thread::spawn(move || {
                let f = run(&model, &seq);
                (f.belief().to_dense(), f.log_evidence(), f.observations())
            })
        })
        .collect();
    for (tid, handle) in handles.into_iter().enumerate() {
        let (dense, log_evidence, observations) = handle.join().expect("worker thread panicked");
        assert_eq!(dense, baseline_dense, "thread {tid} posterior diverged");
        assert_eq!(log_evidence, baseline.log_evidence());
        assert_eq!(observations, baseline.observations());
    }
}

/// Production integration — deterministic line-world trajectory through the
/// stateful filter: belief tracks the executed movement exactly, evidence is
/// certain, counters and diagnostics stay coherent.
#[test]
fn line_world_deterministic_trajectory_tracks_movement() {
    let model = line_world(6, 5, 0.0, 0).unwrap(); // noiseless: A = δ, observations certain
    let mut f = OnlineFilter::new(&model);

    f.start(0).unwrap();
    f.step(1, 1).unwrap(); // right
    f.step(1, 2).unwrap(); // right
    f.step(1, 3).unwrap(); // right
    assert_eq!(f.belief().argmax(), (3, 1.0));
    assert_eq!(f.log_evidence(), 0.0); // every observation had probability 1
    assert_eq!(f.observations(), 4);

    f.step(0, 2).unwrap(); // turn around, walk left
    assert_eq!(f.belief().argmax(), (2, 1.0));
    assert!(f.last_step().is_some());
    let step = f.last_step().unwrap();
    // The last step predicted left from state 3, then observed 2 at state 2.
    assert_eq!(step.predicted.argmax(), (2, 1.0));
    assert_eq!(step.posterior.argmax(), (2, 1.0));
}

/// Production integration — epistemic foraging (`paper.md` §11, §K): an ambiguous
/// first observation leaves the cause untouched; selecting the informative modality
/// concentrates the posterior on the cause implied by the observation.
#[test]
fn epistemic_foraging_filter_concentrates_on_the_observed_cause() {
    let model = epistemic_foraging_world(0.9).unwrap();
    let mut f = OnlineFilter::new(&model);

    f.start(0).unwrap(); // ambiguous modality m0: p(o|s) = [0.5, 0.5] for both causes
    assert!((f.belief().prob(0) - 0.5).abs() < 1e-12);
    assert!((f.belief().prob(1) - 0.5).abs() < 1e-12);
    assert!((f.log_evidence() - 0.5f64.ln()).abs() < 1e-12);

    f.step(1, 0).unwrap(); // select informative modality m1, observe o = 0
    assert!((f.belief().prob(2) - 0.9).abs() < 1e-12); // cause h0, accuracy 0.9
    assert!((f.belief().prob(3) - 0.1).abs() < 1e-12);
    assert_eq!(f.belief().argmax(), (2, 0.9));
}

/// Production integration — long-horizon log-space evidence: 5001 observations whose
/// per-step evidence ≈ 0.85 make the naive product underflow to 0 long before the
/// end, while `log_evidence` stays exact, finite, and equal to the running sum of
/// increments.
#[test]
fn long_horizon_log_space_evidence_resists_underflow() {
    let model = line_world(10, 9, 0.15, 0).unwrap();
    let mut f = OnlineFilter::new(&model);

    f.start(0).unwrap();
    let mut manual = f.last_step().unwrap().log_evidence;
    // Sweep the full line 0 ↔ 9 (proper wall bounce), observing the true position.
    let mut pos = 0usize;
    let mut dir: i64 = 1;
    for _ in 0..5000 {
        let next = pos as i64 + dir;
        if !(0..=9).contains(&next) {
            dir = -dir;
        }
        let action = usize::from(dir == 1); // 1 = right, 0 = left
        pos = (pos as i64 + dir) as usize;
        f.step(action, pos).unwrap();
        manual += f.last_step().unwrap().log_evidence;
    }

    assert_eq!(f.observations(), 5001);
    assert!((f.log_evidence() - manual).abs() < 1e-9);
    assert!(
        f.log_evidence() < -745.0,
        "evidence deep past the f64 floor"
    );
    assert_eq!(f.evidence(), 0.0); // the naive product *would* have underflowed
    assert!(f.negative_log_evidence() > 745.0);
    assert!(f.belief().prob(pos) > 0.99, "belief tracked the trajectory");
    let mass: Prob = f.belief().iter().map(|(_, p)| p).sum();
    assert!((mass - 1.0).abs() < 1e-12);
}
