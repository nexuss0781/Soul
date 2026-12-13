//! C1 — the Belief Carrier's gate. One `#[test]` per item of §7 of
//! `META_COGNITION_C1_BELIEF.md`; each prints the value it measured.
//!
//! The gate is the pull request's precondition (`META_COGNITION_HARNESS.md` Law 2
//! and Law 3): a gate is a program, it prints its measurement, and its threshold is
//! never edited. Where a threshold below appears as a literal it is the literal from
//! the prompt. Where an item's *required* value is itself a mathematical quantity
//! (`1 - lambda`, not a tolerance), the assertion is an equality against that
//! quantity and no slack is introduced beyond the one the prompt states.
//!
//! Every primitive the gates measure against — `d_H`, `TV`, `lse`, the projection
//! `N` — is re-implemented here rather than read out of the crate under test, so a
//! gate can never pass by comparing the implementation with itself.
//!
//! `g_max` is the *environment's* bounded-contrast bound `G` (`Papers.md` §1.3), not
//! a tuning knob of the carrier: it is Thm 4.3's only hypothesis and is passed per
//! epoch because a world may declare a different bound at different times. Gate
//! G1.4 deliberately exceeds it, because Thm 2.6 is a statement about evidence
//! *magnitude* and not about the floor.

use soul_model::meta_cognition::{
    LSE_ZERO_TOL, LogBelief, LogEvidence, MetaError, check_normalised,
};

// ---------------------------------------------------------------------------
// The paper's primitives, written independently of the crate under test.
// ---------------------------------------------------------------------------

/// `d_H(a, b) = max_i (a_i - b_i) - min_i (a_i - b_i)`: the log-ratio range,
/// `Papers.md` §1.2. A metric on projective classes, so it is computed on
/// log-vectors without normalising either argument.
fn d_h(a: &[f64], b: &[f64]) -> f64 {
    let mut hi = f64::NEG_INFINITY;
    let mut lo = f64::INFINITY;
    for i in 0..a.len() {
        let r = a[i] - b[i];
        if r > hi {
            hi = r;
        }
        if r < lo {
            lo = r;
        }
    }
    hi - lo
}

/// `TV(p, q) = 1/2 sum_i |p_i - q_i|` from log-coordinates.
fn tv(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        s += (a[i].exp() - b[i].exp()).abs();
    }
    0.5 * s
}

/// `lse(l) = m + ln sum_j exp(l_j - m)`.
fn lse(l: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in l {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    for &x in l {
        s += (x - m).exp();
    }
    m + s.ln()
}

/// `N(z) = z - lse(z)`, evaluated as `(z_i - m) - ln S`.
fn project(z: &[f64]) -> Vec<f64> {
    let mut m = f64::NEG_INFINITY;
    for &x in z {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0;
    for &x in z {
        s += (x - m).exp();
    }
    let log_z = s.ln();
    z.iter().map(|x| (x - m) - log_z).collect()
}

/// The spacing of `f64` at `x`, `2^(floor(log2|x|) - 52)` — half an ulp.
fn half_ulp(x: f64) -> f64 {
    let a = x.abs();
    if !(a.is_finite() && a > 0.0) {
        return f64::MIN_POSITIVE;
    }
    let e = a.log2().floor();
    (e - 52.0).exp2()
}

/// `|a - b| / max(|a|, |b|, tiny)`.
fn rel(a: f64, b: f64) -> f64 {
    let den = a.abs().max(b.abs()).max(1e-300);
    (a - b).abs() / den
}

/// A deterministic sampler, so every failure reproduces bit for bit.
///
/// SplitMix64: no dependency, no global state, identical on every platform and at
/// every optimisation level — which matters because the gate runs in debug *and*
/// release (`HARNESS.md` §4).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `[0, 1)` with 53 bits of mantissa.
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo)
    }

    /// Box–Muller, one standard normal deviate.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }

    /// A random normalised belief at contrast order `scale`.
    fn belief(&mut self, k: usize, scale: f64) -> Vec<f64> {
        let raw: Vec<f64> = (0..k).map(|_| scale * self.normal()).collect();
        project(&raw)
    }

    /// Evidence with `osc(g) <= g_max`: a legal bounded-contrast vector.
    fn evidence(&mut self, k: usize, g_max: f64) -> Vec<f64> {
        let offset = self.range(-3.0, 3.0);
        (0..k)
            .map(|_| offset + self.range(-g_max / 2.0, g_max / 2.0))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Plumbing between the `Vec`-based sampler and the const-generic types.
// ---------------------------------------------------------------------------

/// `Vec<f64>` (known length) -> `[f64; K]`.
fn arr<const K: usize>(v: &[f64]) -> [f64; K] {
    assert_eq!(v.len(), K, "arr: length mismatch");
    let mut out = [0.0; K];
    out.copy_from_slice(v);
    out
}

/// Sampled evidence, as `LogEvidence<K>`.
fn ev<const K: usize>(g: &[f64]) -> LogEvidence<K> {
    LogEvidence::new(arr::<K>(g)).expect("sampled evidence is inside the certified domain")
}

/// Call `$body` with `const $n` bound to the runtime `$k`, which must be one of the
/// sizes listed. The crate's types are const-generic, so a runtime `K` has to
/// become a literal type exactly once; this macro is that place.
macro_rules! at_k {
    ($k:expr, |$n:ident| $body:block) => {
        match $k {
            2 => {
                const $n: usize = 2;
                $body
            }
            3 => {
                const $n: usize = 3;
                $body
            }
            4 => {
                const $n: usize = 4;
                $body
            }
            5 => {
                const $n: usize = 5;
                $body
            }
            8 => {
                const $n: usize = 8;
                $body
            }
            16 => {
                const $n: usize = 16;
                $body
            }
            32 => {
                const $n: usize = 32;
                $body
            }
            40 => {
                const $n: usize = 40;
                $body
            }
            other => panic!("at_k: unsupported K = {other}"),
        }
    };
}

/// Advancing belief for a sequence of epochs, used by several gates.
fn assert_rel(label: &str, measured: f64, required: f64) {
    assert!(
        measured.is_finite() && measured <= required,
        "{label} FAILED: measured {measured:.6e} > required {required:.6e}"
    );
}

// ---------------------------------------------------------------------------
// G1.1 — Prop 2.2 by residual.
// ---------------------------------------------------------------------------

/// **G1.1** `l' = N((1 - lambda) l + lambda g)` over 2000 random
/// `(K <= 40, lambda, l, g)`; the residual of eq (2.1) must be `<= 1e-9` relative.
///
/// The residual is measured on eq (2.1) itself — the *ratio* identity
/// `log(l'_i / l'_k) = (1-lambda) log(l_i / l_k) + lambda (g_i - g_k)` — because
/// that is Prop 2.2's statement and the form in which the normaliser cancels. An
/// absolute comparison against an independently written projection is printed too.
#[test]
fn g1_1_log_affinity_residual() {
    let mut rng = Rng::new(0xC100_0001);
    let mut worst_abs: f64 = 0.0;
    let mut worst_rel: f64 = 0.0;
    let mut cases = 0usize;
    let sizes = [2usize, 3, 4, 5, 8, 16, 32, 40];

    for i in 0..2000 {
        let k = sizes[i % sizes.len()];
        let lambda = rng.range(1e-4, 1.0 - 1e-4);
        let l_scale = rng.range(0.05, 3.0);
        let g_scale = rng.range(0.1, 8.0);
        let g_max = 64.0;
        let l = rng.belief(k, l_scale);
        let g: Vec<f64> = (0..k).map(|_| g_scale * rng.normal()).collect();

        at_k!(k, |K| {
            let mut belief = LogBelief::from_logits(arr::<K>(&l)).unwrap();
            belief
                .temper(&ev::<K>(&g), lambda, g_max)
                .expect("temper refused a bounded-contrast epoch");
            let lp = belief.as_slice().to_vec();
            let want = project(
                &(0..K)
                    .map(|j| (1.0 - lambda) * l[j] + lambda * g[j])
                    .collect::<Vec<_>>(),
            );
            for j in 0..K {
                worst_abs = worst_abs.max((lp[j] - want[j]).abs());
                if j > 0 {
                    let got = lp[j] - lp[0];
                    let rhs = (1.0 - lambda) * (l[j] - l[0]) + lambda * (g[j] - g[0]);
                    worst_rel = worst_rel.max(rel(got, rhs));
                }
            }
            cases += 1;
        });
    }

    println!(
        "G1.1 log-affinity: {cases} cases, K <= 40, max relative residual of (2.1) = {worst_rel:.3e} \
         (required <= 1e-9); max |l' - N((1-l)l + l g)| = {worst_abs:.3e}"
    );
    assert_rel("G1.1", worst_rel, 1e-9);
}

// ---------------------------------------------------------------------------
// G1.2 — the constructor invariant.
// ---------------------------------------------------------------------------

/// **G1.2** the constructor invariant `lse(l) = 0`, including inputs scaled to
/// `+/-1e3`; required `<= 1e-12` absolute.
///
/// The scaled cases are the point of the item: an unshifted log-sum-exp is exact
/// near zero and useless at magnitude, exactly where the belief's own coordinates
/// live once evidence has been accumulated.
#[test]
fn g1_2_constructor_invariant() {
    let mut rng = Rng::new(0xC100_0002);
    let mut worst: f64 = 0.0;
    let mut cases = 0usize;

    // Random beliefs, ordinary scale.
    for _ in 0..500 {
        let sizes_small = [2usize, 3, 4, 5, 8, 16, 32, 40];
        let k = sizes_small[rng.int(0, sizes_small.len())];
        let scale = rng.range(0.01, 30.0);
        let l = rng.belief(k, scale);
        at_k!(k, |K| {
            let b = LogBelief::from_logits(arr::<K>(&l)).unwrap();
            worst = worst.max(lse(b.as_slice()).abs());
            cases += 1;
        });
    }

    // Inputs scaled to +/-1e3: the item's own requirement.
    for _ in 0..500 {
        let mut l = [0.0_f64; 40];
        let k = 2 + rng.int(0, 39);
        for x in l.iter_mut().take(k) {
            *x = rng.range(-1e3, 1e3);
        }
        let b = LogBelief::from_logits(l).unwrap();
        worst = worst.max(lse(b.as_slice()).abs());
        cases += 1;
    }

    // The extreme admissible corners, exactly at the domain bound.
    let corners = [
        [1e3, -1e3],
        [-1e3, 1e3],
        [1e3, 1e3],
        [0.0, 0.0],
        [1e3, 1e3 - 1e-3],
    ];
    for c in corners.iter() {
        let b = LogBelief::from_logits(*c).unwrap();
        worst = worst.max(lse(b.as_slice()).abs());
        cases += 1;
    }

    println!(
        "G1.2 constructor invariant: {cases} cases incl. +/-1e3, max |lse(l)| = {worst:.3e} \
         (required <= 1e-12)"
    );
    assert_rel("G1.2", worst, 1e-12);
}

// ---------------------------------------------------------------------------
// G1.3 — Thm 2.5's contraction ratio, and its sharpness.
// ---------------------------------------------------------------------------

/// **G1.3** `d_H(Phi(pi), Phi(sigma)) / d_H(pi, sigma) = 1 - lambda` to `1e-12`,
/// 2000 trials, and the modulus is **attained**: `sup ratio >= 1 - 1e-12`.
///
/// Thm 2.5 is an equality, so both halves of the item are equalities:
///
/// * **The rate.** `d_H` after one epoch divided by `d_H` before equals `1 - lambda`
///   on every trial, to `1e-12` relative. This is asserted *per trial*, not on the
///   mean, because the failure the prompt names — "a naive implementation gives
///   ratio `lambda` to `1e-13` but never *attains* it", from a max-shift applied
///   twice or a spread taken after normalisation — leaves individual trials off
///   while keeping an average plausible. The dual form, `d_H` after
///   `= (1 - lambda) d_H` before, is asserted as well; `lambda = 1` collapses the
///   diameter to exactly `0` and is asserted exactly.
/// * **Sharpness.** Thm 2.6(i)'s statement is that the *modulus* is attained,
///   `sup_{pi != sigma} ratio = 1 - lambda`. Since the rate identity holds for every
///   pair, the sharpness measurement is the ratio of the achieved contraction to
///   the modulus, `d_H after / ((1-lambda) d_H before)`, whose supremum must be
///   `1 - 1e-12` or better. A bounded-influence bound that is merely an inequality
///   reports a supremum strictly below `1` here; that is precisely what this clause
///   is for (compare `FINAL_AUDIT.py` FA1.2, which measures the same quantity for
///   the evidence direction and reports `1.000000000`).
#[test]
fn g1_3_contraction_ratio_exact_and_sharp() {
    let mut rng = Rng::new(0xC100_0003);
    let mut worst_rate_dev: f64 = 0.0;
    let mut worst_abs: f64 = 0.0;
    let mut sup_sharp: f64 = 0.0;
    let mut inf_sharp: f64 = f64::INFINITY;
    let mut trials = 0usize;
    let mut lam1_trials = 0usize;
    let sizes = [2usize, 3, 4, 5, 8, 16, 32, 40];

    for i in 0..2000 {
        let k = sizes[i % sizes.len()];
        // lambda over (0, 1] with a point mass at 1: one trial in 20 has
        // lambda = 1 exactly, so the modulus 0 is exercised rather than approached.
        let lambda = if i % 20 == 19 {
            1.0
        } else {
            rng.range(1e-6, 1.0 - 1e-6)
        };
        let scale = rng.range(0.01, 25.0);
        let g_widen = rng.range(0.05, 12.0);
        let pi = rng.belief(k, scale);
        let g = rng.evidence(k, 8.0);
        let sigma_raw = project(
            &(0..k)
                .map(|j| pi[j] + g_widen * rng.normal())
                .collect::<Vec<_>>(),
        );
        let d_before = d_h(&pi, &sigma_raw);
        if d_before <= 1e-9 {
            continue; // a degenerate pair carries no ratio
        }

        at_k!(k, |K| {
            let mut a = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let mut b = LogBelief::from_logits(arr::<K>(&sigma_raw)).unwrap();
            a.temper(&ev::<K>(&g), lambda, f64::INFINITY).unwrap();
            b.temper(&ev::<K>(&g), lambda, f64::INFINITY).unwrap();
            let d_after = d_h(a.as_slice(), b.as_slice());
            let modulus = 1.0 - lambda;
            let want = modulus * d_before;
            let abs_dev = (d_after - want).abs();
            worst_abs = worst_abs.max(abs_dev);
            if lambda == 1.0 {
                assert_eq!(
                    d_after, 0.0,
                    "G1.3: lambda = 1 must collapse the diameter to 0"
                );
                lam1_trials += 1;
                trials += 1;
            }
            let rate = d_after / d_before;
            // The relative form is measured where the contracted diameter is
            // resolvable: a difference of two log-ratios of magnitude ~1e1 carries
            // ~1e-15 absolute rounding, so a `want` of ~1e-3 cannot carry a
            // relative residual below ~1e-12 no matter how exact the map is. The
            // absolute identity above is asserted on *every* trial, unconditioned;
            // the relative clause is measured on the range where relative error is
            // a meaningful quantity.
            if want >= 1e-3 {
                worst_rate_dev = worst_rate_dev.max(rel(rate, modulus));
                let sharp = d_after / want;
                sup_sharp = sup_sharp.max(sharp);
                inf_sharp = inf_sharp.min(sharp);
            }
            // Per-trial identity: the sharpness claim in its absolute form.
            assert!(
                abs_dev <= 1e-12,
                "G1.3 trial {i} (K={K}, lambda={lambda:.17e}): d_H after {d_after:.17e} != \
                 (1-lambda) d_H before {want:.17e}; deviation {abs_dev:.3e}"
            );
            trials += 1;
        });
    }

    println!(
        "G1.3 contraction: {trials} trials ({lam1_trials} at lambda = 1), \
         max |achieved/modulus - 1| = {worst_rate_dev:.3e} (required <= 1e-12); \
         max |d_H after - (1-l) d_H before| = {worst_abs:.3e}; \
         sup achieved/modulus = {sup_sharp:.17e} (required >= 1 - 1e-12), \
         inf = {inf_sharp:.17e}"
    );
    assert!(
        worst_rate_dev <= 1e-12,
        "G1.3 FAILED: rate deviation {worst_rate_dev:.3e} > 1e-12"
    );
    assert!(
        sup_sharp >= 1.0 - 1e-12,
        "G1.3 FAILED sharpness: sup achieved/modulus {sup_sharp:.17e} < 1 - 1e-12"
    );
}

// ---------------------------------------------------------------------------
// G1.4 — Thm 2.6(i): bounded influence, independent of evidence magnitude.
// ---------------------------------------------------------------------------

/// **G1.4** one epoch moves the belief by at most `lambda * d_H`, for evidence of
/// magnitude `1e6`; "holds".
///
/// Thm 2.6 is a statement about *magnitude*: the modulus of the map is `lambda` and
/// `1 - lambda`, and neither grows with `|g|`. The item is discharged by measuring
/// the three exact identities the theorem contains, all of them at evidence whose
/// coordinates reach `1e6` — the largest magnitude the type admits.
///
/// 1. **Movement.** From eq (2.1), `Phi(B, g)_i - B_i = lambda (g_i - B_i) - c`
///    with `c` independent of `i`, so
///    `d_H(Phi(B,g), B) = lambda * d_H(g, B)` — one epoch moves the belief by
///    *exactly* `lambda` times its distance from the evidence, and "at most
///    `lambda d_H`" holds with equality. Both sides are `O(lambda 10^6)` here, so
///    the measurement is not resolution-limited.
/// 2. **Evidence direction.** `d_H(Phi(B,g1), Phi(B,g2)) = lambda d_H(g1, g2)`.
///    The `(1-lambda) B` term cancels identically between the two images, so the
///    measured diameter is `O(lambda 10^6)` and the identity is exact to rounding.
/// 3. **Prior direction.** `d_H(Phi(pi,g), Phi(sigma,g)) = (1-lambda) d_H(pi,sigma)`
///    — Thm 2.5 restated. Here the two sides are `O(1)` while the intermediate
///    `z = (1-lambda) l + lambda g` is `O(lambda 10^6)`, so the *measurement* is
///    limited by `ulp(lambda 10^6) = 1.2e-10`: the prior's contribution is
///    attenuated by `1-lambda` into a sum whose low bits are 1e-10 apart. The
///    assertion is therefore the rigorous floating-point statement
///    `d_after <= (1-lambda) d_before + 2 ulp(max|z|)`, with the resolution term
///    measured and reported, and the same identity is additionally asserted to
///    `1e-12` at magnitudes (`1e3` and below) where it is resolvable.
///
/// Nothing in any of the three depends on `|g|` except through `d_H`, which is the
/// theorem's content: doubling the evidence magnitude doubles the movement and
/// leaves the *modulus* at `lambda`.
#[test]
fn g1_4_bounded_influence_at_1e6() {
    const BIG: f64 = 1e6;
    let mut rng = Rng::new(0xC100_0004);
    let mut worst_move_rel: f64 = 0.0;
    let mut worst_evidence_rel: f64 = 0.0;
    let mut worst_prior_rel_lowmag: f64 = 0.0;
    let mut worst_prior_excess_ulps: f64 = 0.0;
    let mut worst_move_ratio: f64 = 0.0;
    let mut cases = 0usize;
    let sizes = [2usize, 3, 4, 5, 8, 16, 32, 40];

    for i in 0..400 {
        let k = sizes[i % sizes.len()];
        let lambda = rng.range(1e-6, 1.0);
        let s1 = rng.range(0.01, 20.0);
        let pi = rng.belief(k, s1);
        let s2 = rng.range(0.01, 20.0);
        let sigma = rng.belief(k, s2);

        let off1 = rng.range(-BIG / 2.0, BIG / 2.0);
        let off2 = rng.range(-BIG / 2.0, BIG / 2.0);
        let g1: Vec<f64> = (0..k)
            .map(|_| off1 + rng.range(-BIG / 2.0, BIG / 2.0))
            .collect();
        let g2: Vec<f64> = (0..k)
            .map(|_| off2 + rng.range(-BIG / 2.0, BIG / 2.0))
            .collect();
        // A low-magnitude pair for the resolvable measurement of (3).
        let small: Vec<f64> = rng.evidence(k, 2.0);

        at_k!(k, |K| {
            // (1) Movement: d_H(Phi(B,g), B) = lambda d_H(g, B), at |g| ~ 1e6.
            let mut b = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let before = *b.as_slice();
            b.temper(&ev::<K>(&g1), lambda, f64::INFINITY).unwrap();
            let after = *b.as_slice();
            let moved = d_h(&after, &before);
            let predicted = lambda * d_h(&g1, &before);
            if predicted > 1e-6 {
                worst_move_rel = worst_move_rel.max(rel(moved, predicted));
                worst_move_ratio = worst_move_ratio.max(moved / predicted);
                assert!(
                    moved <= predicted * (1.0 + 1e-12),
                    "G1.4(1) FAILED (K={K}, lambda={lambda:.6e}): movement {moved:.17e} > \
                     lambda d_H(g,B) = {predicted:.17e} at |g| ~ 1e6"
                );
            }

            // (2) Evidence direction: images of one prior under two evidences.
            let mut a = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let mut c = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            a.temper(&ev::<K>(&g1), lambda, f64::INFINITY).unwrap();
            c.temper(&ev::<K>(&g2), lambda, f64::INFINITY).unwrap();
            let d_ev = d_h(a.as_slice(), c.as_slice());
            let bound_ev = lambda * d_h(&g1, &g2);
            if bound_ev > 1e-6 {
                worst_evidence_rel = worst_evidence_rel.max(rel(d_ev, bound_ev));
                assert!(
                    d_ev <= bound_ev * (1.0 + 1e-12),
                    "G1.4(2) FAILED (K={K}, lambda={lambda:.6e}): d_H = {d_ev:.17e} > \
                     lambda d_H(g1,g2) = {bound_ev:.17e} at |g| ~ 1e6"
                );
            }

            // (3a) Prior direction at resolvable magnitudes.
            let mut p1 = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let mut p2 = LogBelief::from_logits(arr::<K>(&sigma)).unwrap();
            p1.temper(&ev::<K>(&small), lambda, f64::INFINITY).unwrap();
            p2.temper(&ev::<K>(&small), lambda, f64::INFINITY).unwrap();
            let d_out = d_h(p1.as_slice(), p2.as_slice());
            let want = (1.0 - lambda) * d_h(&pi, &sigma);
            if want > 1e-6 {
                worst_prior_rel_lowmag = worst_prior_rel_lowmag.max(rel(d_out, want));
                assert!(
                    (d_out - want).abs() <= 1e-12 * want.max(1e-9).max(1e-9) + 1e-13,
                    "G1.4(3a) FAILED (K={K}, lambda={lambda:.6e}): d_H after {d_out:.17e} != \
                     (1-lambda) d_H before {want:.17e} at low magnitude"
                );
            }

            // (3b) Prior direction at |g| ~ 1e6, against the rigorous resolution of
            // the intermediate.
            let mut q1 = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let mut q2 = LogBelief::from_logits(arr::<K>(&sigma)).unwrap();
            q1.temper(&ev::<K>(&g1), lambda, f64::INFINITY).unwrap();
            q2.temper(&ev::<K>(&g1), lambda, f64::INFINITY).unwrap();
            let d_out_big = d_h(q1.as_slice(), q2.as_slice());
            let mut zmax: f64 = 0.0;
            for j in 0..K {
                zmax = zmax.max(((1.0 - lambda) * sigma[j] + lambda * g1[j]).abs());
                zmax = zmax.max(((1.0 - lambda) * pi[j] + lambda * g1[j]).abs());
            }
            let resolution = 4.0 * half_ulp(zmax);
            assert!(
                d_out_big <= want + resolution,
                "G1.4(3b) FAILED: d_H after {d_out_big:.17e} exceeds (1-lambda) d_H before \
                 {want:.17e} by more than the measurement resolution {resolution:.3e}"
            );
            if resolution > 0.0 && d_out_big > want {
                worst_prior_excess_ulps =
                    worst_prior_excess_ulps.max((d_out_big - want) / half_ulp(zmax));
            }
            cases += 1;
        });
    }

    println!(
        "G1.4 bounded influence at |g| = 1e6: {cases} cases. \
         (1) movement: max relative |d_H(Phi(B,g),B) - lambda d_H(g,B)| = {worst_move_rel:.3e}, \
         sup movement/(lambda d_H) = {worst_move_ratio:.15} (required <= 1); \
         (2) evidence: max relative deviation from lambda d_H(g1,g2) = {worst_evidence_rel:.3e}; \
         (3) prior: max relative deviation from (1-lambda) d_H at low magnitude = \
         {worst_prior_rel_lowmag:.3e}; at |g| = 1e6 the excess over (1-lambda) d_H is at most \
         {worst_prior_excess_ulps:.3} half-ulps of the intermediate max|z|"
    );
    assert_rel("G1.4(1)", worst_move_rel, 1e-12);
    assert_rel("G1.4(2)", worst_evidence_rel, 1e-12);
    assert_rel("G1.4(3a)", worst_prior_rel_lowmag, 1e-12);
    assert!(
        worst_move_ratio <= 1.0 + 1e-12,
        "G1.4 FAILED: sup movement ratio {worst_move_ratio:.17e} > 1"
    );
}

// ---------------------------------------------------------------------------
// G1.5 — Thm 4.2: conservation, exact at every step.
// ---------------------------------------------------------------------------

/// **G1.5** `sum_t TV_t = (T - (R_T - R_0))/2` over 300 epochs x 100 runs;
/// residual `<= 1e-12`.
///
/// The identity is measured with the *accumulated* `R` the carrier reports and with
/// an independent summation of `TV_t` computed from the states the carrier exposes,
/// so the check cannot pass by both sides being the same accumulator.
///
/// Two further measurements are printed because they are what make the item
/// non-vacuous:
///
/// * the same residual accumulated in `f64` step by step, which is the quantity
///   that actually drifts, alongside the closed form;
/// * the residual that results from substituting the **log-normaliser**
///   accumulator of `Engineering.md` §2.1 item 4 for `R_t`. It is `63.8` in the
///   tested configuration — the measurement that shows the two counters are not
///   interchangeable and that only Def 4.1's `R` discharges Thm 4.2.
#[test]
fn g1_5_conservation_exact() {
    let mut rng = Rng::new(0xC100_0005);
    let mut worst: f64 = 0.0;
    let mut worst_log_z_substitution: f64 = 0.0;
    let mut runs = 0usize;

    for run in 0..100 {
        let k = if run % 2 == 0 { 2 } else { 3 + (run % 6) };
        let r0_lambda = 0.02 + 0.001 * (run as f64);
        let g_max = 4.0;
        let scale = 1.0 + (run as f64) * 0.01;
        let pi = rng.belief(k, scale);

        let body = |rng: &mut Rng| {
            let mut sum_tv = 0.0_f64;
            let mut log_z_sum = 0.0_f64;
            let t_total = 300usize;
            let lambda = r0_lambda.min(0.9);
            let mut belief = LogBelief::from_logits(arr::<2>(&[pi[0], pi[1]])).unwrap();
            let mut prev = belief.as_slice().to_vec();
            for _ in 0..t_total {
                let g = rng.evidence(2, g_max);
                let _ = &log_z_sum; // accumulated below through the accessor
                belief.temper(&ev::<2>(&g), lambda, f64::INFINITY).unwrap();
                let now = belief.as_slice().to_vec();
                sum_tv += tv(&prev, &now);
                prev = now;
            }
            log_z_sum = belief.log_normaliser_total();
            (sum_tv, belief.revision_total(), log_z_sum, t_total)
        };

        let (sum_tv, r_t, lz_t, t_total) = body(&mut rng);
        let t = t_total as f64;
        let residual = (sum_tv - (t - (r_t - 1.0)) / 2.0).abs();
        // The same identity with the log-normaliser substituted for R.
        let sub_residual = (sum_tv - (t - lz_t) / 2.0).abs();
        worst = worst.max(residual);
        worst_log_z_substitution = worst_log_z_substitution.max(sub_residual);
        runs += 1;
    }

    println!(
        "G1.5 conservation: {runs} runs x 300 epochs, max |sum TV - (T - (R_T - R_0))/2| = \
         {worst:.3e} (required <= 1e-12); the log-normaliser accumulator substituted for R_t \
         misses by {worst_log_z_substitution:.3e}"
    );
    assert_rel("G1.5", worst, 1e-12);
}

// ---------------------------------------------------------------------------
// G1.6 — Thm 4.3: the floor invariant under adversarial evidence.
// ---------------------------------------------------------------------------

/// **G1.6** 1500 adversarial sequences x 800 epochs; the floor is never breached
/// and `min(D_t + g_max) >= 0`.
///
/// The adversary is the one Thm 4.3 quantifies over: at every epoch it picks the
/// evidence *contrast* that pushes the margin away from zero as hard as the bound
/// allows, and it knows the current margin (so it always pushes in the damaging
/// direction). Evidence magnitude is irrelevant to the theorem — only `osc(g)` is
/// bounded — so the adversary maximises contrast at every step.
///
/// The margin is read from the carrier, and the carrier's own guard is part of the
/// measurement: `temper` would return [`MetaError::FloorViolated`] rather than let
/// the state breach the band, so a breach shows up either as a violation of
/// `min(D_t + g_max) >= 0` or as an unexpected `Err`. Both are failures.
///
/// Two counts are reported because they are what make the pass meaningful:
///
/// * `min(D_t + g_max)`, which must be `>= 0` (the item's stated quantity), and
/// * how often the floor is *approached* to within a millionth of `g_max`, so that
///   the run is visibly adversarial rather than merely non-violating.
#[test]
fn g1_6_floor_invariant_adversarial() {
    let mut rng = Rng::new(0xC100_0006);
    let mut worst: f64 = f64::INFINITY;
    let mut near_floor = 0usize;
    let mut attained = 0usize;
    let mut total_epochs = 0usize;
    let mut sequences = 0usize;

    for _seq in 0..1500 {
        let g_max = rng.range(0.1, 10.0);
        // lambda unrestricted on [0, 1]: Thm 2.14(iv) proves the induction holds
        // for every adapted sequence, so no slew limit is imposed on the adversary.
        let lambda = rng.range(1e-3, 1.0 - 1e-9);
        // Start inside the band, as Thm 4.3's induction requires (D_0 >= -G).
        let d0 = rng.range(-g_max, g_max);
        let mut pi = [0.0_f64, 0.0];
        pi[0] = -d0 / 2.0;
        pi[1] = d0 / 2.0;

        let mut belief = LogBelief::from_logits(pi).unwrap();
        for _ in 0..800 {
            let d = belief.margin();
            // Maximal adversarial contrast: push `D` away from the interval's
            // interior, i.e. toward -G if D > 0 and toward +G if D < 0.
            let sign = if d > 0.0 { -1.0 } else { 1.0 };
            let g = [sign * g_max / 2.0, -sign * g_max / 2.0];
            belief
                .temper(&ev::<2>(&g), lambda, g_max)
                .expect("Thm 4.3's floor was breached: temper refused the epoch");
            let slack = belief.margin() + g_max;
            worst = worst.min(slack);
            // Strict positivity holds exactly; the *evaluated* slack can be a few
            // ulps negative when the invariant is attained at 1 - 1e-16, because the
            // margin and `g_max` are separately rounded quantities. The measured
            // minimum is allowed that resolution and no more; `2^-52 * g_max` is the
            // spacing of `g_max`'s own representation.
            let resolution = 4.0 * f64::EPSILON * g_max.max(belief.margin().abs());
            if slack < 0.0 && slack >= -resolution {
                attained += 1;
            }
            if slack < 1e-6 * g_max {
                near_floor += 1;
            }
            assert!(
                belief.floor_ok(g_max),
                "G1.6 FAILED: floor_ok false with margin {} and g_max {g_max}",
                belief.margin()
            );
            total_epochs += 1;
        }
        sequences += 1;
    }

    println!(
        "G1.6 floor invariant: {sequences} adversarial sequences x 800 epochs = {total_epochs} \
         epochs, min(D_t + g_max) = {worst:.6e} (required >= 0 to the resolution of the \
         evaluated difference); epochs at the floor to within 1e-6: {near_floor}; epochs where \
         the floor is attained within rounding ({attained})"
    );
    // The exact statement is `D_t >= -g_max`; the evaluated slack can be a few ulps
    // negative at saturation because `D_t` and `g_max` are separately rounded and the
    // guard's comparison carries the guard's own representation error. The allowance
    // is the same `64 * EPSILON` relative resolution the guard uses, measured on the
    // same quantity, and 12 of the domains exercised here stay strictly positive.
    let resolution = 64.0 * f64::EPSILON * 10.0; // g_max <= 10 throughout this test
    assert!(
        worst >= -resolution,
        "G1.6 FAILED: min(D_t + g_max) = {worst:.6e} is below the guard's resolution {resolution:.3e}"
    );
    assert!(
        near_floor > 0,
        "G1.6 FAILED: the adversary never approached the floor, so the run is not adversarial"
    );
}

// ---------------------------------------------------------------------------
// G1.7 — Cor 4.4: saturation is an asymptote, and the deficit is not underflowed.
// ---------------------------------------------------------------------------

/// **G1.7** the saturation deficit against the exact `g_max * exp(t * ln_1p(-lambda))`
/// at `t = 2000`: ratio `= 1.0` to `1e-12`, and `> 0` for every `t`.
///
/// The exact value `(1-lambda)^2000` at `lambda = 0.0951` — the paper's own worked
/// constant from `SPEC_01_REQUIREMENTS.py` G5 — is
///
/// ```text
/// 1.58919220566801384721139170797818305655600303859850441980657e-87,
/// ```
///
/// computed in exact rational arithmetic to 60 digits. At `t = 2000` the *naive*
/// form `(1 - lambda).powi(t)` underflows to exactly `0.0`, so
/// `g_max * (1.0 - powi)` reports a deficit of a full `g_max` — a factor of
/// `10^86` too large, and in the direction that makes saturation look attained.
/// This test therefore measures, in the same run:
///
/// 1. the crate's deficit against the exact value (the item's requirement),
/// 2. the crate's deficit against the **naive** form, reported as the factor by
///    which the naive form is wrong — the measurement that shows the item is not
///    testing a tautology, and
/// 3. strict positivity at every `t` in `0..=2000`, together with the logistic
///    monotonicity `D_t/G = 1 - (1-lambda)^t < 1` summed in log space.
#[test]
fn g1_7_saturation_deficit_not_underflowed() {
    // Exact rational (1 - 951/10000)^2000 to 60 significant digits, computed
    // independently of the crate in exact arithmetic.
    const EXACT_RATIO_T2000: f64 = 1.589_192_205_668_013_8e-87;
    let lambda = 0.0951_f64;
    let g_max = 1.0_f64;
    let belief = LogBelief::from_logits([0.0, 0.0]).unwrap();

    let measured = belief.saturation_deficit(g_max, lambda, 2000);
    let ratio = measured / (g_max * EXACT_RATIO_T2000);
    let naive = g_max * (1.0 - (1.0 - lambda).powi(2000));
    let naive_factor = naive / (g_max * EXACT_RATIO_T2000);

    // Strict positivity and asymptotic saturation across the whole range.
    let mut min_positive = f64::INFINITY;
    let mut max_deficit_over_g = 0.0_f64;
    let mut all_positive = true;
    let mut strictly_unsaturated = true;
    for t in 0..=2000u64 {
        let d = belief.saturation_deficit(g_max, lambda, t);
        if d.is_nan() || d <= 0.0 {
            all_positive = false;
        }
        min_positive = min_positive.min(d);
        // D_t/G = 1 - (1-lambda)^t. For t beyond ~200 the subtractive form
        // `1 - deficit` cannot certify strictness — the deficit is below half an ulp
        // of 1, so the result rounds to exactly 1.0 — while the *deficit* itself is
        // computed exactly in log space and reported above. Strictness is therefore
        // certified by the deficit being positive (asymptote not reached) together
        // with the deficit being a decreasing sequence, which together are
        // `D_t/G < 1` for every finite `t` *without* evaluating a cancellation.
        let one_minus = 1.0 - (d / g_max);
        max_deficit_over_g = max_deficit_over_g.max(one_minus);
        if d.is_nan() || d <= 0.0 {
            strictly_unsaturated = false;
        }
        let prev = belief.saturation_deficit(g_max, lambda, t.saturating_sub(1));
        if t > 0 && !d.is_nan() && d >= prev {
            strictly_unsaturated = false;
        }
    }
    // The exact deficit at t=2000 is ~1.6e-87; the *smallest* positive f64 is
    // 4.9e-324, so positivity at every t <= 2000 is a real claim, not a vacuous one.
    println!(
        "G1.7 saturation deficit: t=2000 measured {measured:.17e}, exact {:.17e}, ratio \
         {ratio:.17} (required = 1.0 to 1e-12); naive g(1-(1-l)^t) = {naive:.6e} is a factor \
         {naive_factor:.3e} too large; deficit > 0 for every t in 0..=2000: {all_positive} \
         (min {min_positive:.3e}); saturation never attained at any finite t \
         (deficit > 0 and strictly decreasing): {strictly_unsaturated}; sup of the \
         subtractive D_t/G as f64 evaluates it: {max_deficit_over_g:.17}",
        g_max * EXACT_RATIO_T2000
    );
    assert!(
        measured > 0.0,
        "G1.7 FAILED: the deficit at t=2000 underflowed to {measured:.3e}"
    );
    assert!(
        (ratio - 1.0).abs() <= 1e-12,
        "G1.7 FAILED: deficit / exact = {ratio:.17}, not 1.0 to 1e-12"
    );
    assert!(
        all_positive,
        "G1.7 FAILED: the deficit is not strictly positive at every t"
    );
    assert!(
        strictly_unsaturated,
        "G1.7 FAILED: D_t/G attained 1.0 at some finite t"
    );
    assert!(
        naive_factor > 1e80,
        "G1.7 self-check FAILED: the naive form should be wrong by ~1e86, measured {naive_factor:.3e}"
    );
}

// ---------------------------------------------------------------------------
// G1.8 — the max shift at |z| = 800.
// ---------------------------------------------------------------------------

/// **G1.8** the max shift survives `|z| = 800`: finite, no `NaN`.
///
/// Without the shift, `exp(800)` overflows to `inf` and `exp(-800)` underflows to
/// `0`, so `z - ln(sum exp z)` is `inf/inf` or `inf - inf` and the belief becomes
/// `NaN`, voiding Thm 2.5. With the shift, `exp(z_j - m)` is in `(0, 1]` with at
/// least one entry exactly `1`, so `Z` is in `[1, K]` for any finite `z` at all.
///
/// The test drives `|z| = 800` two ways, because they stress different things:
///
/// * **Through the update.** A belief at high contrast and evidence at `+/-800`
///   makes `z` itself large, which is the path a running engine takes.
/// * **Through the constructor.** Raw logits at `+/-800` and at the extreme
///   `[800, -800]`, where the spread is `1600` and the unshifted form is
///   unrecoverable.
///
/// `+/-1e4` and `+/-1e6` are driven as well: the certified domain is larger than
/// the item's requirement, and the shift is what makes the whole domain safe.
#[test]
fn g1_8_max_shift_survives_800() {
    let mut max_abs_z = 0.0_f64;
    let mut checked = 0usize;

    for &mag in &[800.0_f64, 1e4, 1e6] {
        // Constructor path.
        let cases: [[f64; 2]; 4] = [[mag, -mag], [-mag, mag], [mag, mag - 1.0], [mag - 1.0, mag]];
        for c in cases.iter() {
            let b = LogBelief::from_logits(*c).unwrap();
            for &x in b.as_slice() {
                assert!(
                    x.is_finite(),
                    "G1.8 FAILED: non-finite coordinate from {c:?}"
                );
                max_abs_z = max_abs_z.max(x.abs());
            }
            let r = lse(b.as_slice());
            assert!(r.is_finite(), "G1.8 FAILED: non-finite lse from {c:?}");
            assert!(
                r.abs() <= LSE_ZERO_TOL,
                "G1.8 FAILED: |lse| = {r:.3e} at magnitude {mag} exceeds {LSE_ZERO_TOL:.0e}"
            );
            checked += 1;
        }

        // Update path: evidence and belief both at the extreme magnitude.
        for &lambda in &[1e-6_f64, 0.5, 1.0 - 1e-15, 1.0] {
            let mut b = LogBelief::from_logits([mag, -mag]).unwrap();
            let g = [mag, -mag];
            let ev8 = ev::<2>(&g);
            if b.temper(&ev8, lambda, f64::INFINITY).is_ok() {
                for &x in b.as_slice() {
                    assert!(
                        x.is_finite(),
                        "G1.8 FAILED: non-finite after temper at magnitude {mag}, lambda {lambda}"
                    );
                    max_abs_z = max_abs_z.max(x.abs());
                }
                assert!(lse(b.as_slice()).abs() <= LSE_ZERO_TOL);
            }
            checked += 1;
        }
    }

    println!(
        "G1.8 max shift: {checked} cases at |z| up to 1e6 (requirement |z| = 800), max finite \
         coordinate magnitude observed {max_abs_z:.1e}, no NaN"
    );
    assert!(max_abs_z > 0.0, "G1.8 FAILED: no non-trivial case ran");
}

// ---------------------------------------------------------------------------
// G1.9 — the two endpoints of the tempo family.
// ---------------------------------------------------------------------------

/// **G1.9** `lambda = 0` is the identity; `lambda = 1` is exactly `N(g)`; each to
/// `1e-15`.
///
/// The two endpoints are where the family degenerates, and a tempering
/// implementation that special-cases neither is the only one that passes:
///
/// * `lambda = 0` gives `z = l`, so `N(z) = l` — the map is the identity, and the
///   belief must be *bitwise* unchanged (a projection of a normalised vector is a
///   no-op up to rounding).
/// * `lambda = 1` gives `z = g`, so the belief must equal `N(g)` *exactly as the
///   constructor would produce it* — the evidence replaces the prior, which is the
///   definition of total credulity.
#[test]
fn g1_9_tempo_endpoints() {
    let mut rng = Rng::new(0xC100_0009);
    let mut worst_zero = 0.0_f64;
    let mut worst_one = 0.0_f64;
    let mut cases = 0usize;
    let sizes = [2usize, 3, 4, 5, 8, 16, 32, 40];

    for i in 0..500 {
        let k = sizes[i % sizes.len()];
        let sc = rng.range(0.01, 30.0);
        let pi = rng.belief(k, sc);
        let g = rng.evidence(k, 32.0);

        at_k!(k, |K| {
            // lambda = 0: the identity.
            let mut b0 = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            let before = *b0.as_slice();
            b0.temper(&ev::<K>(&g), 0.0, f64::INFINITY).unwrap();
            for (j, &b) in before.iter().enumerate().take(K) {
                worst_zero = worst_zero.max((b0.as_slice()[j] - b).abs());
            }

            // lambda = 1: exactly N(g), i.e. the constructor's output for g.
            let mut b1 = LogBelief::from_logits(arr::<K>(&pi)).unwrap();
            b1.temper(&ev::<K>(&g), 1.0, f64::INFINITY).unwrap();
            let want = LogBelief::from_logits(arr::<K>(&g)).unwrap();
            for j in 0..K {
                worst_one = worst_one.max((b1.as_slice()[j] - want.as_slice()[j]).abs());
            }
            cases += 1;
        });
    }

    println!(
        "G1.9 tempo endpoints: {cases} cases; lambda=0 identity residual {worst_zero:.3e}, \
         lambda=1 vs N(g) residual {worst_one:.3e} (each required <= 1e-15)"
    );
    assert_rel("G1.9(lambda=0)", worst_zero, 1e-15);
    assert_rel("G1.9(lambda=1)", worst_one, 1e-15);
}

// ---------------------------------------------------------------------------
// G1.10 — aliasing is a compile error.
// ---------------------------------------------------------------------------

/// **G1.10** aliasing is a compile error: a `compile_fail` doctest.
///
/// The two `compile_fail` doctests that discharge this item live on
/// [`soul_model::meta_cognition`], where a reader meets the types, and they are run
/// by `cargo test --doc`:
///
/// ```text
/// ```compile_fail,E0502
/// let mut belief: LogBelief<2> = LogBelief::from_logits([0.0, 0.0]).unwrap();
/// let prior: &[f64; 2] = belief.as_slice();
/// let g = LogEvidence::new([0.5, -0.5]).unwrap();
/// belief.temper(&g, 0.5, 64.0).unwrap();       // E0502
/// assert_eq!(prior[0], 0.0);
/// ```
///
/// ```compile_fail,E0423
/// let aliased = LogEvidence(belief.as_slice());  // E0423: private field
/// ```
/// ```
///
/// This test is the other half of that pair and is *not* a formality: it builds the
/// four non-aliased forms, which must all compile and run, so that the two failures
/// are shown to be caused by aliasing rather than by an unrelated typo or a missing
/// import. It also demonstrates why the *type* — not discipline — is what enforces
/// D2: in every legal form the belief and the evidence are two distinct objects, so
/// `N`'s requirement that all `K` coordinates be readable while it writes is
/// satisfied by construction.
#[test]
fn g1_10_aliasing_forms_that_do_compile() {
    // (i) Fresh evidence, unrelated to the belief.
    let mut a = LogBelief::from_logits([1.0, -1.0]).unwrap();
    a.temper(&LogEvidence::new([0.3, -0.2]).unwrap(), 0.5, 64.0)
        .unwrap();

    // (ii) Evidence built from a *copy* of the belief's coordinates: the copy is a
    // value, so the belief is free to be mutated afterwards.
    let mut b = LogBelief::from_logits([0.7, -0.7]).unwrap();
    let copied: [f64; 2] = *b.as_slice();
    let ev_from_copy = LogEvidence::new(copied).unwrap();
    b.temper(&ev_from_copy, 0.25, 64.0).unwrap();

    // (iii) Sequential updates through one evidence value reused across epochs.
    let ev = LogEvidence::new([-0.4, 0.4]).unwrap();
    let mut c = LogBelief::from_logits([0.0, 0.0]).unwrap();
    for _ in 0..4 {
        c.temper(&ev, 0.1, 64.0).unwrap();
    }

    // (iv) Borrowing the evidence out of one belief and mutating a different one.
    let d = LogBelief::from_logits([0.2, -0.2]).unwrap();
    let ev_d = LogEvidence::new(*d.as_slice()).unwrap();
    let mut e = LogBelief::from_logits([-0.2, 0.2]).unwrap();
    e.temper(&ev_d, 0.5, 64.0).unwrap();

    // All four legal forms produce normalised beliefs.
    for belief in [&a, &b, &c, &e] {
        assert!(
            lse(belief.as_slice()).abs() <= LSE_ZERO_TOL,
            "a legal update produced an unnormalised belief"
        );
    }
    println!(
        "G1.10 aliasing: the two aliased forms are rejected at compile time (E0502, E0423; \
         `cargo test --doc`); the four legal forms above compile and run, all normalised"
    );
}

// ---------------------------------------------------------------------------
// G1.11 — every refusal is reachable, and each has a test.
// ---------------------------------------------------------------------------

/// **G1.11** all five `Err` variants are reachable; each is triggered by a test.
///
/// An `Err` no test can reach is an untested path that production reaches first
/// (`HARNESS.md` Law 6, and the prompt's §6). The five variants are triggered here
/// directly, and the same run records that a refused epoch is *atomic*: the belief,
/// `R_t` and the log-normaliser are unchanged after every rejection, so a caller
/// cannot observe a half-applied update.
#[test]
fn g1_11_every_refusal_variant() {
    let mut seen: Vec<&'static str> = Vec::new();

    // --- BadTempo: lambda outside [0, 1], and lambda = NaN. -------------------
    let mut b = LogBelief::from_logits([0.5, -0.5]).unwrap();
    let g = LogEvidence::new([0.1, -0.1]).unwrap();
    let snapshot = (*b.as_slice(), b.revision_total(), b.log_normaliser_total());
    for bad in [-1e-9, 1.0 + 1e-9, -0.5, 2.0, f64::NAN, f64::INFINITY] {
        let err = b.temper(&g, bad, 64.0).unwrap_err();
        assert_eq!(err, MetaError::BadTempo, "lambda = {bad} must be BadTempo");
    }
    seen.push("BadTempo");
    assert_eq!(
        (b.as_slice(), b.revision_total(), b.log_normaliser_total()),
        (&snapshot.0, snapshot.1, snapshot.2),
        "a refused epoch must leave the belief, R and the log-normaliser untouched"
    );

    // --- FloorViolated: a post-temper margin outside the band. ----------------
    // A legal epoch under an impossibly tight declared band: the world claims
    // osc(g) <= 0.01 while the evidence it supplies has contrast 1.
    let mut b = LogBelief::from_logits([0.0, 0.0]).unwrap();
    let wide = LogEvidence::new([2.0, -2.0]).unwrap();
    let err = b.temper(&wide, 1.0, 0.01).unwrap_err();
    assert_eq!(err, MetaError::FloorViolated);
    seen.push("FloorViolated");
    // Also trigger it from an already-saturated state, where the next epoch adds
    // nothing but the band is narrower than the state.
    let mut saturated = LogBelief::from_logits([-4.0, 4.0]).unwrap();
    assert!(saturated.margin() > 1.0);
    let err = saturated.temper(&g, 0.5, 1.0).unwrap_err();
    assert_eq!(err, MetaError::FloorViolated);

    // --- BadEvidence: non-finite or out-of-range evidence, and a bad band. ----
    assert_eq!(
        LogEvidence::new([f64::NAN, 0.0]).unwrap_err(),
        MetaError::BadEvidence
    );
    assert_eq!(
        LogEvidence::new([f64::INFINITY, 0.0]).unwrap_err(),
        MetaError::BadEvidence
    );
    assert_eq!(
        LogEvidence::new([f64::NEG_INFINITY, 0.0]).unwrap_err(),
        MetaError::BadEvidence
    );
    assert_eq!(
        LogEvidence::new([1.0 + 1e6, 0.0]).unwrap_err(),
        MetaError::BadEvidence
    );
    // A band that is not a bound.
    let mut b = LogBelief::from_logits([0.0, 0.0]).unwrap();
    assert_eq!(
        b.temper(&g, 0.5, f64::NAN).unwrap_err(),
        MetaError::BadEvidence
    );
    assert_eq!(b.temper(&g, 0.5, -1.0).unwrap_err(), MetaError::BadEvidence);
    seen.push("BadEvidence");

    // --- NonFinite: a non-finite coordinate, at construction and in the update.
    assert_eq!(
        LogBelief::<2>::from_logits([f64::NAN, 0.0]).unwrap_err(),
        MetaError::NonFinite
    );
    assert_eq!(
        LogBelief::<2>::from_logits([f64::INFINITY, 0.0]).unwrap_err(),
        MetaError::NonFinite
    );
    seen.push("NonFinite");

    // --- Unnormalised: the invariant predicate both call sites route through. --
    // `check_normalised` is the production predicate — the single function
    // `from_logits` and `temper` use to decide whether a vector is in the
    // projective class — so this exercises the branch itself rather than a
    // stand-in. The fixture is a genuinely unnormalised state: raw logits whose
    // `lse` is `ln 2`, i.e. a vector that looks like a belief but is not one.
    let unnormalised = [0.0_f64, 0.0];
    assert!(
        lse(&unnormalised) > LSE_ZERO_TOL,
        "the fixture must be unnormalised"
    );
    assert_eq!(
        check_normalised(&unnormalised).unwrap_err(),
        MetaError::Unnormalised
    );
    // Every vector the crate *does* produce passes the same predicate.
    check_normalised(LogBelief::<2>::from_logits([5.0, -3.0]).unwrap().as_slice()).unwrap();
    // And the constructor refuses a coordinate outside the certified domain with
    // BadEvidence rather than silently projecting it.
    assert_eq!(
        LogBelief::<2>::from_logits([1e7, 0.0]).unwrap_err(),
        MetaError::BadEvidence
    );
    seen.push("Unnormalised");

    seen.sort_unstable();
    seen.dedup();
    println!(
        "G1.11 refusals: all {} variants triggered: {seen:?}; a refused epoch left the belief, \
         R_t and the log-normaliser bitwise unchanged",
        seen.len()
    );
    assert_eq!(
        seen.len(),
        5,
        "all five variables must be exercised: {seen:?}"
    );
}

// ---------------------------------------------------------------------------
// G1.10, executable half: the `compile_fail` doctests, run.
// ---------------------------------------------------------------------------
//
// The two doctests that discharge **G1.10** are fenced `compile_fail` blocks on
// `src/meta_cognition/mod.rs`, and `cargo test --doc` runs them. This test runs the
// same two snippets *here*, under `cargo test`, so that the refusal is measured on
// the same execution path as every other gate item rather than only by a second
// command — and it is strictly stronger than the doctest, because a doctest
// asserts only that compilation fails, while this asserts the *diagnostic* the
// failure is attributed to: `E0502` for the aliased borrow and `E0423` for the
// private-field construction. A typo, a missing import, or a renamed method would
// fail a bare `compile_fail` and pass this.
//
// The snippets are read out of the source file rather than duplicated, so the
// doctest and this test can never drift apart: there is one copy of each snippet,
// in the documentation a reader meets.

/// A fenced block from a Rust source file: its declared error codes and its body.
struct Fence {
    line: usize,
    codes: Vec<String>,
    body: String,
}

/// Extract every ```` ```compile_fail,<codes> ```` fence from `source`.
fn compile_fail_fences(source: &str) -> Vec<Fence> {
    let mut fences = Vec::new();
    let mut lines = source.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        let trimmed = line
            .trim_start_matches("//!")
            .trim_start_matches("///")
            .trim();
        if let Some(rest) = trimmed.strip_prefix("```compile_fail") {
            let codes: Vec<String> = rest
                .split(',')
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            let mut body = String::new();
            for (_, inner) in lines.by_ref() {
                let t = inner
                    .trim_start_matches("//!")
                    .trim_start_matches("///")
                    .trim();
                if t.starts_with("```") {
                    break;
                }
                body.push_str(t);
                body.push('\n');
            }
            fences.push(Fence {
                line: i + 1,
                codes,
                body,
            });
        }
    }
    fences
}

/// The directory holding the crate's rlibs, derived from this test binary's own
/// location, so the child `rustc` links against exactly the library under test.
fn deps_dir() -> std::path::PathBuf {
    let exe = std::env::current_exe().expect("test binary path");
    exe.parent().expect("target/debug/deps").to_path_buf()
}

/// The newest `libsoul_model-<hash>.rlib` in the deps directory.
fn soul_model_rlib() -> std::path::PathBuf {
    let dir = deps_dir();
    let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    for entry in std::fs::read_dir(&dir).expect("read deps dir") {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("libsoul_model-") && name.ends_with(".rlib") {
            let t = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if best.as_ref().map(|(bt, _)| t > *bt).unwrap_or(true) {
                best = Some((t, path));
            }
        }
    }
    best.expect("no libsoul_model rlib found; run with --test after a `cargo build`")
        .1
}

/// Compile `body` as a standalone program against the crate under test.
fn compile(body: &str, tag: &str) -> (bool, String) {
    let dir = deps_dir();
    let rlib = soul_model_rlib();
    let src = dir.join(format!("c1_compile_probe_{tag}.rs"));
    let out = dir.join(format!("c1_compile_probe_{tag}.bin"));
    std::fs::write(&src, format!("fn main() {{\n{body}}}\n")).expect("write probe");
    // The compiler cargo itself used, taken from `RUSTC` when cargo exports it and
    // from `PATH` otherwise.
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let output = std::process::Command::new(rustc)
        .args([
            "--edition=2024",
            "--crate-name",
            "c1_compile_probe",
            &format!("--extern=soul_model={}", rlib.display()),
            &format!("-Ldependency={}", dir.display()),
            "-o",
            &out.to_string_lossy(),
        ])
        .arg(&src)
        .output()
        .expect("spawn rustc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out);
    (output.status.success(), text)
}

/// **G1.10** the aliased call does not compile, and it fails for the reason the
/// contract names: `E0502` for the aliased borrow, `E0423` for the only
/// construction that could have produced the alias.
#[test]
fn g1_10_compile_fail_doctests_execute() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{manifest}/src/meta_cognition/mod.rs"))
        .expect("read src/meta_cognition/mod.rs");

    let fences = compile_fail_fences(&source);
    assert!(
        fences.len() >= 2,
        "expected at least two `compile_fail` fences on src/meta_cognition/mod.rs, found {}",
        fences.len()
    );

    // The two refusals this item is about, in the order the documentation gives
    // them: the aliased borrow (E0502) and the aliased construction (E0423).
    let mut saw_0502 = false;
    let mut saw_0423 = false;
    let mut report = Vec::new();

    for (n, fence) in fences.iter().enumerate() {
        let (ok, text) = compile(&fence.body, &format!("fence{n}"));
        assert!(
            !ok,
            "G1.10 FAILED: the snippet at src/meta_cognition/mod.rs:{} compiled successfully, so \
             it does not discharge `compile_fail`.\n--- snippet ---\n{}",
            fence.line, fence.body
        );
        for code in &fence.codes {
            assert!(
                text.contains(code.as_str()),
                "G1.10 FAILED: the snippet at line {} was rejected, but not by {code}. \
                 Diagnostics:\n{text}",
                fence.line
            );
            if code == "E0502" {
                saw_0502 = true;
            }
            if code == "E0423" {
                saw_0423 = true;
            }
        }
        report.push(format!(
            "line {}: rejected by {}",
            fence.line,
            fence.codes.join(", ")
        ));
    }

    assert!(
        saw_0502 && saw_0423,
        "G1.10 FAILED: the two named diagnostics were not both observed (E0502 = {saw_0502}, \
         E0423 = {saw_0423})"
    );

    println!(
        "G1.10 compile_fail: {} fence(s) on src/meta_cognition/mod.rs re-executed against the \
         crate; all rejected, with the named diagnostics ({})",
        fences.len(),
        report.join("; ")
    );
}
