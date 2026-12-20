# Engineering the Meta-Cognition Engine

### A Component Decomposition, Implementation Language Verdict, and End-to-End Build Specification

---

**What this document is.** `Papers.md` proves *what* the meta-cognition engine must be. This document specifies *how to build it*: the component decomposition, the exact interface between every pair of components, the failure modes each component must be protected from, and the arithmetic and memory budgets. Every component here traces to a numbered theorem in `Papers.md`; nothing is invented that the mathematics does not require, and nothing the mathematics requires is left to the implementer's discretion.

**Reading order.** §1 gives the language verdict. §2 decomposes the engine into nine components, each with its own theorem, interface, and failure modes. §3 fixes the interface graph and proves it acyclic. §4 traces one epoch. §5 sets the resource budgets and refusal points. §6 isolates the single `unsafe` region. §7 gives the dependency-correct build order, stage by stage. §8 specifies the telemetry. §9 states every guarantee with its boundary and names the instrument that checks it. §10 summarises.

**The one-sentence result.** The engine is **seven stateful components over two shared numeric types**, all of them downstream of a single load-bearing identity — `l' = (1-λ)·l + λ·g` in log-coordinates (Prop 2.2) — and the language must therefore be chosen by *which language makes that identity's preconditions enforceable by the compiler*, not by which is faster.

---

## §1. Language Verdict: Rust, on Mathematical Grounds

This verdict is not a preference and not a fashion. It is forced by five specific properties of `Papers.md`, each of which is a *theorem precondition* rather than a performance target. The verdict is **Rust**, and the margin is decisive because the deciding criteria are semantic, not quantitative.

### §1.1 The five implementation-binding claims

`Papers.md` makes exactly five claims that bind the implementation. Each one converts into a language requirement.

| # | Mathematical claim | Source | What it demands of the language |
|---|---|---|---|
| **D1** | Every equality-type claim holds to **relative tolerance ≤ 10⁻⁹**, with the residual reported | §1.5 (falsifiability note) | Floating-point evaluation must be *reproducible and inspectable*. No silent contraction, no silent precision demotion. |
| **D2** | `l' = 𝒩((1−λ)l + λg)` reads **all K** coordinates before writing any | Prop 2.2, Def 2.1 | The prior and the evidence must be **provably distinct buffers**. Aliasing must be a compile-time error, not a runtime corruption. |
| **D3** | `Σ TV = (T − (R_T − R_0))/2` holds **at every step** | Thm 4.2 | No operation anywhere in the loop may invoke **undefined behaviour**. An identity that holds "except where the program is UB" is not an identity. |
| **D4** | `K*` is the **unique minimiser** of `V(K)`; the tempo is *identified* | Thm 2.13 | Numerical precision must not silently degrade. An `f32` leak changes the argmin (§1.3, measured). |
| **D5** | The no-collapse floor `inf_t D_t ≥ −G` holds for **every adversarial sequence** | Thm 4.3 | The guarantee is over *all* inputs, so its enforcement cannot depend on the implementer remembering a precondition. |

### §1.2 Why D1–D5 favour Rust

**D2 is the decisive one, and it is not close.** Prop 2.2 requires that `l` and `g` be distinct buffers: the normaliser reads all K coordinates, so an in-place update that overwrites the prior while still needing it voids the identity.

*Verified with real `g++`, not asserted.* A tempering function written idiomatically in C++ (`double* prior, const double* evidence`), compiled with `-O2 -Wall -Wextra -std=c++17`, emits **no diagnostic whatsoever** on an aliased call and produces:

```
correct = -1.495105 -2.040105 -2.000105 -2.060105 -1.320105 -2.155105
aliased = -1.880698 -2.180698 -1.580698 -2.480698 -1.180698 -1.980698
L1/2 divergence = 0.840000
```

The belief is silently wrong, the identity (2.1) is voided, and every downstream theorem (contraction, floor, conservation) is now operating on garbage. In Rust the same call **cannot be written**: `fn temper(&mut self, evidence: &LogEvidence<K>, lambda: f64)` requires disjoint borrows, and passing one buffer as both arguments is a borrow-checker error at compile time. The invariant stops being a comment and becomes a type-system fact. **This is the single strongest argument in this document, and it is empirically demonstrated rather than argued.**

**D3 is the second decisive one, and the measurement is alarming.** C++ signed integer overflow is undefined behaviour, so the optimiser is entitled to assume it never happens — which means an invariant check *can be deleted*. Verified with `g++`, both at `-O0` and `-O2`:

```
bool conservation_holds(int a, int b) { int sum = a + b; return sum >= a; }

g++ -O0 :  conservation_holds(INT_MAX, 1) = false     <- correct: the law is violated
g++ -O2 :  conservation_holds(INT_MAX, 1) = true      <- the check has been OPTIMISED AWAY
```

At `-O2` the compiler reasons "`a + b` cannot overflow, therefore `sum >= a` is always true" and reduces the function to a constant. A conservation identity that "holds at every step" (Thm 4.2) is checked by exactly this kind of predicate — and under optimisation the predicate **reports success unconditionally, including when the law is broken**. The guarantee is not merely weakened; it is inverted.

Rust makes integer overflow *defined* (panic in debug, explicit wrap in release) and bounds-checks indexing by default. For a paper whose central claim is an *exact per-step identity*, "no UB anywhere" is not hygiene — it is the precondition of the theorem. There is no C++ flag that restores this guarantee, because the UB is in the language, not the flags.

**D4 follows from D1.** Rust has **no implicit numeric coercion**: `f32` and `f64` do not mix without an explicit `as`, and integers never silently become floats. C++ promotes and truncates silently. The measured cost of an `f32` leak at `q = 10⁻²` is an argmin error of `1.22×10⁻⁶` in `K*` — which sounds small until one recalls that `K*` *is* the tempo, and that Thm 2.13's entire content is that this number is uniquely identified. A type system that makes the leak impossible is worth more than a compiler that vectorises the loop 8% better.

**D1 is served by explicit control.** Rust's `f64::mul_add` exists but is *opt-in*, and there is no `-ffast-math`; the default guarantees the evaluation order the paper quantifies against. This matters because the paper's tolerance is `10⁻⁹` while FMA contraction perturbs the last bit (`1.8×10⁻¹⁶` per operation, measured). Those are compatible only if the arithmetic is *specified* rather than left to the optimiser's discretion.

**D5 is served structurally.** The floor invariant is enforced in a component that owns the margin (§4), and Rust's ownership model means no other component can mutate it behind the guard's back.

### §1.3 Where C++ would actually win, and why those wins do not decide it

The counter-case is stated for completeness. C++ wins on three axes:

1. **Ecosystem maturity for numerical work** — Eigen, BLAS/LAPACK bindings, MKL. For the **MPS tensor contraction** (Thm 3.4, `O(χ³nd²)`), a tuned C++ kernel would outperform a naive Rust one.
2. **Compile-time and template expressiveness** — expression templates allow fusion of the log-sum-exp chain without allocation.
3. **Team familiarity**, which is a real engineering cost but not a mathematical argument.

None of these is decisive, for a reason internal to the paper: **the performance-critical path is not the correctness-critical path.** The arithmetic intensity of the engine is *low* — the tempered update is `7K + O(1)` flops (§8.1 of `Papers.md`), memory-bandwidth-bound at large K, and the per-epoch cost at K = 65 536 is 458 756 flops, i.e. microseconds. The engine will be dominated by *I/O and the body*, not by flops. There is no performance regime in which a 1.3× BLAS advantage changes the architecture, while there is a correctness regime in which a single aliasing bug voids Prop 2.2 — the identity on which every other theorem in the paper depends.

The MPS hot loop is the one genuine exception. It is therefore specified (§2.6, §6) as an **isolated, `unsafe`-bounded, separately-audited kernel** with a safe Rust interface and a conformance instrument against a naive reference. Rust permits exactly this: `unsafe` is *localised and visible*, and the safe interface around it is checked. C++'s `unsafe` is the default state of the whole program.

### §1.4 Verdict

> **Rust.** Decided by D2 (aliasing is a compile error, not a silent corruption), D3 (no UB, so per-step identities hold), and D4 (no implicit coercion, so the identified tempo cannot silently degrade) — all three being *preconditions of theorems*, not performance claims. The single performance-sensitive kernel (MPS contraction) is isolated behind a safe interface and audited separately, which is the correct engineering response to C++'s one genuine advantage.

The experiments behind §1.2 are reproducible: `lang_check/run.sh` compiles `alias_demo.cpp` (D2) and `ub_demo.cpp` (D3) with `g++` at both optimisation levels and reproduces the outputs quoted above. They are the evidence base for the verdict, not illustrations of it.

The remainder of this document specifies the engine in Rust terms where the distinction is load-bearing (ownership, `Result`, no coercion) and in language-neutral terms elsewhere.

---

## §2. Component Decomposition

The engine is **nine components** in four layers. Every component has exactly one theorem it discharges, one piece of state it owns, and one failure mode it is responsible for preventing.

```
┌─────────────────────────────────────────────────────────────────────┐
│  LAYER 4 — SUPERVISION                                              │
│   C9  Effort Controller      (Thm 6.5)   decides HOW HARD to work   │
│   C8  Affect / Reporter      (Thm 7.8, 7.9)  states confidence      │
├─────────────────────────────────────────────────────────────────────┤
│  LAYER 3 — CALIBRATION & TEACHER                                    │
│   C7  Teacher Interface      (Thm 7.2, 7.3, 7.4, 7.5)               │
│   C6  Calibrator             (Thm 7.9, convex 1-D)                  │
├─────────────────────────────────────────────────────────────────────┤
│  LAYER 2 — MONITORING                                               │
│   C5  Change Detector        (Thm 6.3, Prop 6.8, Prop 6.6)          │
│   C4  Alarm (e-process)      (Thm 6.2)                              │
├─────────────────────────────────────────────────────────────────────┤
│  LAYER 1 — CORE STATE                                               │
│   C1  Belief Carrier         (Prop 2.2, Thm 2.5, 2.6, 4.2, 4.3)     │
│   C2  Tempo Estimator        (Thm 2.9, 2.13)                        │
│   C3  Saturating Estimator   (Thm 5.2)                              │
│   (C3b Tensor Extension      (Thm 3.2, 3.3, 3.4, 8.6))              │
└─────────────────────────────────────────────────────────────────────┘
```

### §2.0 The two shared numeric types

Before the components: the engine has **two** numeric types and no third. This is a consequence of §1.2 (no implicit coercion) — the type is part of the interface.

| Type | Representation | Invariant enforced by the constructor | Used by |
|---|---|---|---|
| `LogBelief<K>` | `[f64; K]` in **normalised log-coordinates** (`lse = 0`) | `lse(l) = 0` to ≤ 1e-12, all finite | C1, C2, C9, C8 |
| `LogOdds` | `f64` (the K=2 margin `D = l₁ − l₀`) | finite, and `|D| ≤ D_max` | C1, C2, C4, C5, C8 |

The normalisation invariant is load-bearing: Prop 2.2's affine form holds only in normalised coordinates, and `Thm 2.5`'s contraction is *exact* only there. A `LogBelief` that is not normalised is a type error, and the constructor is the only way to make one. This single decision eliminates an entire class of bugs that a C++ implementation would catch only in testing.

---

### §2.1 C1 — Belief Carrier

**Discharges:** Prop 2.2 (log-affinity), Thm 2.5 (contraction), Thm 2.6 (bounded influence), Thm 4.2 (conservation), Thm 4.3 (floor invariant), Cor 4.4.

**Owns:** the normalised log-belief `l ∈ ℝ^K`, and the conserved quantity `R_t` (the log normaliser accumulator).

**Interface (the whole public surface):**

```
trait BeliefCarrier<K> {
    /// Prop 2.2: l' = N((1-lam)l + lam*g). Requires distinct buffers (D2).
    fn temper(&mut self, evidence: &LogEvidence<K>, lambda: f64) -> Result<(), TempoError>;

    /// Thm 4.3: saturating guard on the margin. Cannot be bypassed.
    fn margin(&self) -> f64;                    // D_t
    fn floor_ok(&self, g: f64) -> bool;         // D_t >= -G

    /// Thm 4.2: the conserved quantity, exposed read-only.
    fn revision_total(&self) -> f64;            // R_t

    /// Cor 4.4: true saturation is asymptotic; this reports the exact deficit.
    fn saturation_deficit(&self, g: f64) -> f64;  // G - D_t, always > 0
}
```

**Implementation specification (mathematical, not code):**

1. **Temper.** Compute `z_i = (1−λ)·l_i + λ·g_i` for all `i`, into a **fresh** buffer; then `l ← 𝒩(z)` via the max-shifted log-sum-exp: `m = max z`, `l_i = z_i − (m + log Σ exp(z_j − m))`. The fresh buffer is not an optimisation detail — it is the precondition of Prop 2.2, and it is why the signature takes `&LogEvidence` (immutable) and `&mut self` (exclusive).
2. **Numerical contract.** All arithmetic in `f64`. No `mul_add` unless explicitly enabled per-call and recorded, because §1.5's tolerance is quantified against the specified order. The max-shift is mandatory: without it, `exp` overflows at `|z| > 709` and the belief becomes `NaN`, voiding Thm 2.5.
3. **Floor guard.** Before returning, verify `|D| ≤ D_max` where `D_max = G` (the bounded-contrast constant); if violated, return `Err(FloorViolated)` rather than silently clamping. The *clamping* is the estimator's job (§2.3); the *detection* is the carrier's. This separation is what makes Thm 4.3 auditable: the carrier proves the invariant held, or reports that it did not.
4. **Conservation accounting.** Accumulate `R_t += log Z_t` where `Z_t = Σ_j exp(z_j − m)`; expose `revision_total()`. Thm 4.2 then holds by construction, and `instruments/verify_paper.py`'s conservation check becomes a property of the type rather than a hope.

**Failure modes this component prevents:**

| Failure | Consequence if unguarded | Guard |
|---|---|---|
| Aliased buffers (D2) | identity (2.1) voided — measured TV error **1.998** | `&mut` / `&` disjointness, compile-time |
| Missing max-shift | `NaN` belief, Thm 2.5 voided | mandatory shift in `temper` |
| Unnormalised state | contraction no longer exact, silently | `LogBelief` constructor is the only constructor |
| Silent clamp | hides a Thm 4.3 violation | `Result`, not clamp |
| `f32` leak (D4) | tempo argmin drifts, measured `1.22e-6` | no implicit coercion; one float type |

---

### §2.2 C2 — Tempo Estimator

**Discharges:** Thm 2.9 (tempo = Riccati gain), Thm 2.13 (identifiability), Cor 2.10 (design equation), Prop 2.12 (what is *not* identifiable).

**Owns:** the current `(q̂, r̂)` estimate and the derived `λ*`.

**The mathematical content, as an algorithm.** Thm 2.13 says `λ*` is identified by the unique minimiser of `V(K) = ((1−K)²q + K²r)/(1 − (1−K)²)`. But the engine should not run a minimiser — Thm 2.9 gives the closed form, and Thm 2.13's role is to *justify* the closed form and to provide a **verification cross-check**:

- **Production path:** `s = ½(q + √(q² + 4qr))`, `λ* = s/(s + r)`. Closed form, `O(1)`, no iteration, no tuning.
- **Audit path (run offline, and in the acceptance instrument):** minimise `V(K)` numerically and assert agreement with the closed form to `1e-7`. This is exactly what `instruments/SPEC_01_REQUIREMENTS.py` R1 does, and it is the empirical discharge of Thm 2.13.

**How `(q̂, r̂)` are obtained — the subtle part, and a place the paper is explicit.** Prop 2.12 says `q/r` is **not** identifiable from the residuals of a **frozen-gain** filter. So the engine must not try. The correct procedure:

1. **Estimate `r̂` from the residual variance** at the current gain — this is legitimate, since the residual variance depends on `r` and `K`.
2. **Estimate `q̂` from the residual's *whiteness* defect**, not its variance. Measured: `argmin_K |AC₁(residuals)|` recovers `K*` to ±0.002 across six regimes (`instruments/SPEC_01_REQUIREMENTS.py` R1, second criterion), while inverting `ρ₁ = −r/(q+2r)` directly is badly conditioned and mislabels the ratio.
3. **Recompute `λ*`** from `(q̂, r̂)` and apply it directly. **No slew limit** — see below.

**The slew limit has been removed, and its removal is a theorem.** An earlier revision of this document imposed `λ ← λ + clip(λ* − λ, ±δ_λ)`, introducing a parameter `δ_λ` that the mathematics did not authorise — and thereby contradicting Rem 6.7's "no fourth knob". That parameter was **wrong**, and `Thm 2.14` shows why.

The contraction modulus is **multiplicative**, not additive. By `Thm 2.14`, for any adapted tempo sequence the *T*-step modulus is exactly

```
∏_{t<T} (1 − λ_t)  =  (1 − λ̄_T)^T ,     λ̄_T = 1 − exp( (1/T) Σ_t log(1 − λ_t) )
```

so `Thm 2.5` holds verbatim with the **effective tempo** `λ̄_T` in place of `λ`. The floor invariant (`Thm 4.3`) survives because each update is a convex combination for *every* `λ_t ∈ [0,1]` independently. Conservation (`Thm 4.2`) is termwise. **No invariant refers to the slew rate `|λ_{t+1} − λ_t|`**, so there is nothing for a slew limit to protect.

Therefore: **apply `λ*` directly; do not clip it.** What the engine *must* do instead is accumulate the effective tempo as a **log-mean**:

```
log_modulus += log1p(-λ_t)          // NOT modulus *= (1-λ_t)
λ̄_T = 1 - exp(log_modulus / T)
```

**This is a refusal-grade requirement, with a measured consequence.** The naive product form `1-(∏(1-λ_t))^{1/T}` **underflows**: over `T = 4000` epochs at `λ ≈ 0.4` the product hits `0` in `f64` and the formula reports `λ̄ = 1` — *total credulity* — where the correct value is `0.378` (measured, `instruments/SPEC_02_TEMPO.py` A3). An error of `0.62` in the tempo is a factor `e^{0.62T}` in the implied modulus. This is the **second instance of the same underflow class** as Cor 4.4 (`(1−λ)^t` at large `t`); both are excluded in the engine: the log-space form is mandatory.

A slew limit is still *permitted* as an optional transient-shaping device (by `Cor 2.16` it only slows the approach of `λ̄_T` to `λ*` by `O(λ*/δ_λ)` epochs), but it is **not required for conformance** and it is not a knob the model needs. Default: absent.

**Failure mode prevented:** a `λ` computed from a degenerate `(q̂, r̂)` (e.g. `r̂ = 0` on constant input) yields `λ = 1` — total credulity, and Thm 4.3's floor becomes vacuous. The estimator therefore **clamps `q̂, r̂` to a floor** (the paper's instruments use `1e-4`, and that floor is explicitly *not* tuning — it is a guard against the degenerate estimator) and returns `Result`.

---

### §2.3 C3 — Saturating Estimator

**Discharges:** Def 5.1, Thm 5.2 (deviation control under heavy tails), Thm 5.3 (rate ladder), Thm 5.4 (sample complexity), Prop 8.4 (the saturation trade).

**Owns:** the location estimate `m̂` and the scale `a`.

**Specification.** Solve `Σ_i ψ(a(z_i − m̂)) = 0` with the canonical `ψ(x) = b·log(1 + x/b + x²)` at `b = ½`. The root is found by bisection (monotone `ψ` ⟹ monotone estimating function ⟹ guaranteed bracket), not Newton, because the paper's guarantee is over the *root*, and bisection is unconditionally convergent while Newton can leave the bracket on heavy tails. Contract: `O(n log(1/ε))`, measured `1.04/4.41/119.8` ms at `n = 10³/10⁴/10⁵`.

**Two derived requirements the paper states explicitly and that must not be dropped:**

1. **A saturating *variance* estimate is required alongside the saturating mean.** `Papers.md` records that with a data-driven variance proxy on `Pareto(2.5)` the certificate was violated in ≈99% of runs, and with the true variance, 0.00%. This is a *design requirement derived from a failure*, and the engine must therefore pair `m̂` with a saturating scale estimate — not a sample variance.
2. **Scale calibration.** `a ≈ √(2 log(1/α)) ≈ 2` (Prop 8.4's rule), giving premium ≤ 0.5 pp when clean and > 40 pp defence when corrupt. This is the one place the paper *trades* rather than wins, and the engine must expose the premium/defence pair as a reported quantity rather than hide it.

---

### §2.4 C3b — Tensor Extension

**Discharges:** Prop 3.1, Thm 3.2, Thm 3.3 (tensor necessity), Thm 3.4 (MPS exactness), Thm 8.6 (positive-gain contraction).

**When it activates — and this is a decision point, not a configuration flag.** Thm 3.3 says the vector state is *inadequate* iff Axiom A fails. Thm 3.2 says the failure is *measurable*: `KL(J‖Π) = I(X₁;…;Xₙ|S)`. The engine therefore **estimates the conditional multi-information** and promotes to the tensor representation only when it exceeds a threshold. This is the paper's "measurable diagnostic, not a modelling convenience" made operational.

**Two hard constraints from the mathematics:**

- **The bond dimension must be `χ ≥ rank_k` at every cut** (Thm 3.4, Prop 8.2). Measured TV truncation error at `n = 8`: `0.386, 0.234, 0.071, 0.0056` for `χ = 1,2,4,8` — **algebraic, not exponential** decay, so under-provisioning is not benign. The engine must therefore *measure the Schmidt ranks* and refuse to run with `χ` below the observed maximum, rather than silently truncating.
- **The gain must satisfy the admission rule** (`Cor 8.8`). An earlier revision restricted the tempo to diagonal/positive gains because `Thm 8.6`'s Birkhoff constant was the only bound available. That restriction was **not necessary** — it was an artefact of using the Hilbert metric. `Thm 8.7` supplies the correct modulus, exact and submultiplicative, with no positivity hypothesis:

  ```
  ρ(L) = ½ · max over row pairs (i,j) of ‖L_i − L_j‖₁
  ```

  The engine therefore admits any `K×K` gain passing a **two-part `O(K²)` check**:

  | Check | Condition | Why |
  |---|---|---|
  | **(a) well-definedness** | all row sums equal | else `Λ1` is not constant, `𝒩(·)` cannot cancel it, and the update is not a map on the projective class at all — measured: a c=1 input shift moves the projective image by **0.700** for a violated gain vs **3.3e-16** for a valid one |
  | **(b) non-expansiveness** | `ρ(Λ) ≤ 1` | by `Thm 8.7(i)`, `osc(Λz) ≤ ρ(Λ)·osc(z)` for **all** z, so this is necessary *and* sufficient — not a heuristic |

  This **widens** the admissible class from "diagonal only" to "any equal-row-sum gain with `ρ ≤ 1`", which includes rotations, learned basis changes, and stochastic matrices. Two guards remain, both refusal-grade:

  - `ρ(Λ) > 1` is **legal but expanding** — the belief's log-range grows. That is a legitimate design choice (e.g. a deliberate re-sharpening) but it must be **declared**, not accidental. Measured: `17 426/20 000` random admissible gains expand, so this is the common case and silence about it is not acceptable.
  - `Thm 8.6`'s Birkhoff constant is **retained** as a tighter bound where the gain is strictly positive; the engine uses `min(ρ_⋆, ρ_Birkhoff)` and reports which bound was active.

  **Submultiplicativity is structural, not empirical.** `ρ_⋆` is an operator norm, so submultiplicativity is automatic, and transient growth is ruled out by construction. The inequality is checked in **exact rational arithmetic** (worst ratio exactly ≤ 1 over 60 rational gains to `n=8`). Apparent `1e-5`/`1e-9` excesses in float and LP-based evaluations are accumulated rounding and solver tolerance respectively, which is why the exact check is the one that carries weight.

**Memory budget.** `O(χ²nd)`: 16.38 MB at `n=1000, χ=32`; 163.84 MB at `n=10000, χ=32`; 65.54 MB at `n=1000, χ=64`. At `n = 10⁴, χ = 64` the budget is 655 MB — the point at which the engine must refuse and report, not swap.

---

### §2.5 C4 — Alarm (e-process)

**Discharges:** Def 6.1, Thm 6.2 (Ville).

**Owns:** the running e-process statistic `E_t` and the level `α`.

**Specification.** `E_t = exp(λ Σ(g_s − c) − ½λ²s²t)`; alarm at the first `t` with `E_t ≥ 1/α`. `O(1)` per sample. False-alarm probability `≤ α` at *every* horizon with **no correction** — this is the content of Ville, and it is why the engine needs no alpha-spending schedule.

**Numerical guard.** `E_t` must be carried in **log space** (`log E_t`), because `E_t` overflows `f64` after `~709` accumulations of a positive drift. The alarm is then `log E_t ≥ −log α`. Without this, the alarm fires spuriously at the overflow point — a failure the paper's own `np.exp` guard notes.

**Stress requirement.** The instrument must include *opportunistic repeated testing* across levels (the paper's S8: max empirical 0.0450 ≤ 0.05), because a correct Ville bound tested once is not evidence of anytime-validity.

---

### §2.6 C5 — Change Detector

**Discharges:** Thm 6.3 (GLR suffix-minimum reduction), **Thm 6.10 (exact alarm, `O(log² T)`)**, **Thm 6.11 (exact maximum and localiser)**, Prop 6.8 + Cor 6.9 (windowed exactness, memory-constrained mode), Prop 6.6 (what to monitor).

**Owns:** the candidate stack (or window), the threshold `h`, and the monitored stream.

**The single most important line in this document.** Prop 6.6: **monitor residuals, never errors.** The measured consequence: a GLR at `h = 10` on the *error* stream fires at `t = 30` on a healthy slow learner — by design, because the error rate has a monotone transient mean. The same detector on the *residual* stream stays silent for 1500 epochs with two regime switches (best statistic 6.97 < 12). An implementation that monitors errors will alarm constantly, and every downstream component (C6 calibration, C7 teacher) will act on spurious change points.

**Two admissible detector modes, and when each is correct:**

| Mode | Cost | Memory | Exactness | Use when |
|---|---|---|---|---|
| Segment tree of lines (Thm 6.10) | `O(log² T)`/sample | `O(T log T)` | exact alarm, unbounded | **default** |
| Segment tree of prefix extremes (Thm 6.11) | `O(log² T)`/sample typical, `Θ(T)` worst case (Thm 6.11(i′)) | `O(T)` | exact maximum **and** localiser, unbounded | **audit default**: the statistic is reported per epoch and, past the cost cap below, once per alarm-generating epoch |
| Windowed (`W` fixed) | `O(1)`/sample | `O(W)` | exact **inside** the window (Prop 6.8) | memory-constrained only |
| Suffix-minimum stack | `Θ(T²)` work | `Θ(T)` | exact | reference implementation for `T ≤ ~10⁴` |

Both exact modes are the default; the windowed detector is now a memory optimisation rather than a necessity. Measured per-epoch cost at `T` from `10³` to `1.6·10⁴`: alarm `2.46×`, maximum `1.15×`, against `16×` for a rescan.

**The maximum has an adversarial cost, and it is capped.** Thm 6.11(i′) exhibits
the degenerate family `P_i = √T − √(T−i)`, on which every candidate statistic is
exactly `1/2` while every block bound exceeds it by `Θ(width/T)`, so nothing prunes
and the query visits `T+1` nodes. Measured (counted node visits, `C5` gate G5.11):
`1 025 / 2 049 / 4 097 / 8 193 / 16 385` for `T = 1 024…16 384` — exactly `T+1`.

This is a property of the **bound**, not a defect in the implementation: box bounds
cannot beat `Θ(T)` on that family, and a tighter bound is not available from
`(min P, max P)` alone. The engine therefore carries a cost cap:

```
max_ops  = max(64·ceil(log2² T), T/8)      // the engine's declared ceiling
on_query_exceeded -> return ExactMaximum::Capped { bound: incumbent, ops }
```

`incumbent` is a valid lower bound on the maximum (it is an attained value) and the
return is typed, so a caller always knows whether it holds the exact maximum or a
certified bound. The **alarm** is unaffected — Thm 6.10's lines are exact at
`O(log² T)` in the worst case, so detection correctness never depends on this cap.
Only the *reported statistic* can be a bound, and only on a stream that already
warns.

**Sizing `W`, if the windowed mode is selected.** Cor 6.9 ties `W` to the delay law `δ²·delay ≈ 16`. Measured: `delta=0.5 → delay ≈ 64`, `delta=1.0 → 16`, `delta=2.0 → 4`. The engine sets `W ≥ 2·16/δ²_min`, where `δ_min` is the smallest change it is required to catch: `W = 128` for `δ ≥ 0.5`, `W = 8` for `δ ≥ 2.0`. With Theorems 6.10/6.11 this rule is needed **only** on a platform that cannot afford `O(T)` memory; the default engine has no window and therefore no missing-parameter question at all.

---

### §2.7 C6 — Calibrator

**Discharges:** Thm 7.9 (temperature identifiable, convex 1-D), Thm 7.5 (refit-on-detection), Observed facts O1/O2.

**Owns:** `τ̂` and the calibration buffer.

**Specification.** Minimise `ℒ_n(τ) = Σ[z_t log σ(τD_t) + (1−z_t) log(1 − σ(τD_t))]` over `τ > 0`. `ℒ_n` is convex in `τ` (Thm 7.9), so **bisection on the derivative** is unconditionally correct: `dℒ/dτ = Σ D_t(σ(τD_t) − z_t)`, monotone in `τ`, with a guaranteed sign change on `[τ_lo, τ_hi]`. Newton converges in 8–12 iterations but can overshoot into `τ < 0` where `σ(τD)` is meaningless for `D > 0`; the engine uses bisection on a bracketed interval and reports iteration count.

**There IS a closed form, and it is the drift-free ceiling.** `Thm 7.12`: the two-hypothesis margin is a stationary AR(1) with mean `±g²/2` and variance `λg²/(2−λ)`, so the true log-odds is `2·E[d]/Var[d]·D = (2−λ)/λ·D`. Hence

```
τ* = (2 − λ)/λ
```

At `λ* = 0.0951` this is **`20.025`**. It is **independent of `γ`** — the contrast `g²` cancels between signal mean and signal variance. That cancellation is the whole reason every `f(λ,γ)` candidate had to fail: `(1−λ)/(λγ)` divides by `γ` where the derivation multiplies by nothing, so it can only be right at whichever single contrast makes the spurious factor equal one, which is exactly the two-anchor coincidence that made it look validated (`50.6/49.2/55.0%` held-out failure).

Measured `τ̂` over a 15-fold contrast range is `20.63, 20.12, 19.94, 19.99, 18.72` — between-contrast sd `0.68` against within-contrast (seed) sd `0.59`. The apparent `γ`-dependence is at the noise floor. Pooled over 5 contrasts × 6 seeds: `19.71` vs `20.03`.

**Drift lowers it, and only lowers it** (`Cor 7.14`). Drift destroys the accuracy the margin claims, so the calibrated multiplier shrinks: at `γ = 1.5`, `τ̂` runs `20.06 → 11.17 → 8.63 → 6.55 → 5.06 → 3.68` over drift `0 → 10⁻²`. This explains the second paper anchor exactly: regime B's `6.45` is the `ρ ≈ 10⁻³` value, not a failure of the formula. Regime A's `18.95` sits at the ceiling to `5.7%`.

**Consequence for C6: `τ̂` is now a refit *bounded by* a computable ceiling, not a search in the dark.** Concretely:
- **refit** on detection (Thm 7.5) — a stale `τ` is 6.75× worse in ECE after a shift (`0.0054` vs `0.0008`), the measured justification for wiring C6 to C5;
- **admit the refit only if `τ̂ ≤ (2−λ)/λ·(1+tol)`**, using `tol ≈ 5%`. This is the first *falsifiable* check on a fitted temperature: it catches over-claimed hit-recording (`τ̂ = 27.8`) and margin-normaliser bugs (`τ̂ = 154.1`) with no extra data (`instruments/SPEC_03_CALIBRATION.py` E1/E2);
- **check `(2−λ)/λ` against the pooled estimate** over contrasts. If the pooled `τ̂` exceeds the ceiling, the fault is in the harness, not the regime;
- expose `τ̂`, the ceiling, and the residual `(2−λ)/λ − τ̂` as telemetry. The residual is now *interpretable*: it is the drift penalty.

**The wiring detail that matters:** the calibrator consumes the **teacher's agreement indicator** `z_t = 1{â_t = a*_t}`, which comes from C7. Without a teacher, `ℒ_n` is unidentifiable (Thm 7.4(i)) and `τ̂` must stay at its declared default of `1` — *with that fact reported*, since a default of 1 is known to be miscalibrated (O1) and will cause C9 to spend near-maximal effort.

---

### §2.8 C7 — Teacher Interface

**Discharges:** Thm 7.2 (necessity, and exactly how many bits), Thm 7.3 (calibration certificate), Thm 7.4 (reinforcement), Cor 7.6 (the five levers).

**Owns:** the teacher-error posterior `(a₀, b₀, n)` and the label stream.

**The interface is a five-field record and nothing else** (Cor 7.6 — "this exhausts the interface"):

| Field | Meaning | Consumed by |
|---|---|---|
| `z_t : bool` | agreement indicator | C6 (likelihood), C9 (ground truth for effort) |
| `e_t : f64` | teacher error rate, with Hoeffding half-width | Thm 7.3 certificate; downstream risk bounds |
| `n : u64` | calibration sample size | Thm 7.3 width `√(log(1/δ)/2n)` |
| `timing : Timestamp` | when the correction arrived | C5 (change point) |
| `supplies_confidence : bool` | whether `τ` feedback is available | C6 activation |

**What the engine must report about the teacher.** `H(a*|o)` — the bits the teacher must supply (Thm 7.2). Exactly `h(0.1) = 0.4689955935892812…` bits at channel quality `0.9`; `FA9.1`'s `0.4688` is its 400 000-draw plug-in estimate, low by `1.99e-4`, and is evidence for that value rather than the value. This is a *requirement the engine publishes to its teacher*, not a quantity it computes for itself, and it is the concrete answer to "the teacher does not yet exist": the engine specifies what the teacher must provide before the teacher is built.

**Failure mode prevented:** a teacher supplying labels but no confidence feedback leaves `τ = 1`, and by Thm 7.4(iii) the system then spends effort almost always. The interface therefore makes `supplies_confidence` **mandatory**, so the deficit is visible at construction rather than discovered as wasted effort later.

---

### §2.9 C8 — Affect / Reporter

**Discharges:** Def 7.7, Thm 7.8 (cannot be a gain), Thm 7.9 (correct locus), Cor 7.10 (the separation).

**Owns:** two derived scalars and **no parameters**:

- valence `v_t = tanh(D_t / D_ref)` — signed confidence;
- arousal `ϱ_t = min(1, L_t / log(1/α₀))` — Ville-calibrated alarm evidence.

**The architectural firewall, and it is enforced by the type system.** Thm 7.8 says affect **cannot** be a control gain — every modulation is dominated by the fixed Riccati gain (measured: fixed 0.0956 vs arousal-scaled 0.1766 vs `|e|`-proportional 0.1209; four designs tested, all harmful). Therefore:

```
// C8 may READ the belief. It may not WRITE the tempo.
fn report(&self, belief: &LogBelief<K>, alarm: &EProcess) -> Affect;   // only signature
```

There is **no** `set_lambda` on C8. The tempo is owned exclusively by C2, and the borrow checker plus module privacy make the modification physically impossible outside C2's module. This is the cleanest example in the engine of a *negative theorem* shaping an interface: because Thm 7.8 forbids the obvious design, the obvious design is unrepresentable.

---

### §2.10 C9 — Effort Controller

**Discharges:** Def 6.4, Thm 6.5 (effort optimality), Remark 6.7 (no fourth knob).

**Owns:** the evidence budget `u` and the stopping decision.

**Specification.** Closed form `u* = (1/c)·log(acn/b)`, `J(u*) = (b/cn)(1 + log(acn/b))`. No iteration, no threshold. Measured: `u* = 7.82, 17.03, 30.85, 44.67` nats at `n = 10², 10⁴, 10⁷, 10¹⁰` — the `Θ(log n)` law, an `≈13` nat increase per decade.

**The property that makes this component elegant and must not be broken:** the marginal value `−∂_u ε = ac·e^{−cu}` is strictly decreasing and tends to 0, so *the system automatically stops investing as it becomes confident*. There is no threshold to tune. Any implementation that adds a threshold has re-introduced a free parameter that Remark 6.7 says does not exist.

**The coupling to C6 that is easy to miss.** The stopping rule consults **reported** confidence, which is C8's calibrated output. If `τ` is stale or defaulted, the stopping rule consults a *wrong* confidence and spends effort on the wrong epochs — the measured `9.9%` saving (and `75%` in the closed-loop run) is exactly the value of fixing `τ`. C9's efficiency is therefore *downstream of C6's correctness*, and the engine must report both.

---

## §3. The Interface Graph, and Why It Is Acyclic

Dependencies (arrow = "consumes"):

```
C1 Belief ◄──── C2 Tempo (reads residuals, NEVER writes belief params)
   ▲                ▲
   │                │
   ├── C3 Estimator ┘
   ├── C5 Detector ──► C4 Alarm (shares the residual stream)
   │        │
   │        ▼
   └── C8 Affect ◄── C6 Calibrator ◄── C7 Teacher
            │             ▲
            ▼             │
          C9 Effort ──────┘  (consumes calibrated confidence)
```

The graph is **acyclic by construction**, and this is a theorem-level requirement rather than a design taste: Thm 7.1 proves the composite map contracts at modulus `1−λ`, and a cycle in the dependency graph would permit a component to feed back into the tempo *within an epoch*, destroying the single-application structure that Thm 7.1 governs. The acyclicity is therefore the engineering shadow of the mathematics.

**Three cross-cutting invariants, each enforced once and globally:**

1. **The residual is the only monitoring stream** (Prop 6.6) — C4, C5, C2 all consume it; none consumes errors.
2. **The tempo is written only by C2** (Thm 7.8) — enforced by module privacy.
3. **Reported confidence is written only by C6/C8** (Thm 7.9) — and read by C9.

---

## §4. Execution Trace of One Epoch

```
epoch t:
  1. body ──────────────► g_t : LogEvidence<K>          (immutable, borrowed)
  2. C5 computes residual e_t = z_t − μ̂_{â_t}          (Prop 6.6 stream)
  3. C4 updates log E_t; may raise alarm                (Thm 6.2, O(1))
  4. C5 updates windowed GLR; may raise change point    (Prop 6.8, O(1))
  5. if change point: C2 re-estimates (q̂, r̂) → λ*      (Thm 2.13)
                      C6 refits τ̂ on post-change window (Thm 7.5)
  6. C1.temper(&g_t, λ)                                 (Prop 2.2; fresh buffer)
       ├─ floor guard: |D| ≤ G?  else Err              (Thm 4.3)
       └─ accumulate R_t                               (Thm 4.2)
  7. C3 solves for μ̂ (bisection, saturating)            (Thm 5.2)
  8. C8 computes (v_t, ϱ_t) from (D_t, L_t)             (Def 7.7)
  9. C6 emits τ̂ ; C8 emits reported confidence σ(τ̂D_t) (Thm 7.9)
 10. C9 decides u and whether to continue               (Thm 6.5)
 11. action a_t emitted; C7 records z_t when teacher arrives
```

**Per-epoch cost.** `7K + O(1)` flops for the temper (measured: 458 756 flops at `K = 65 536`), `O(1)` for the alarm, `O(1)` for the windowed GLR, `O(n log(1/ε))` for the estimator at its solve points, `O(log n)` for the effort decision. **Total per epoch is `O(K + n log(1/ε))` and dominated by the estimator, not the belief.**

---

## §5. Resource Budgets and Refusal Points

The engine must **refuse** rather than degrade. Each refusal is derived from a theorem or a measured bound.

| Resource | Budget | Source | Refusal condition |
|---|---|---|---|
| Belief memory | `K × 8` bytes (+ one scratch buffer) | Prop 8.1: exactness needs `Ω(K)` | never refuse; `K` is small |
| MPS memory | `χ²nd × 8` bytes | Thm 3.4, Cor 3.5 | 16.38 MB @ `1000,32`; **refuse** if `> 1 GB` or if `χ < max rank_k` |
| Estimator work | `O(n log(1/ε))`; 119.8 ms @ `n=10⁵` | Thm 5.2 | refuse if `n` exceeds the variance-estimate validity |
| GLR (exact alarm) | `O(log² T)` worst case, `Θ(T)` memory | Thm 6.10 | — never capped |
| Exact maximum | `O(log² T)` typical, `Θ(T)` worst case | Thm 6.11(i′) | **cap at `max(64·log₂²T, T/8)` and return `Capped`**; the alarm still fires correctly |
| GLR (windowed) | `O(W)`, `W ≥ 2·16/δ²` | Prop 6.8, Cor 6.9 | refuse to claim exactness if `W < 16/δ²` |
| e-process | `O(1)`, in log space | Thm 6.2 | refuse if `log E_t` not finite |
| Calibration buffer | `O(n_τ)` | Thm 7.9 | refit requires `n_τ ≥ 100` for a usable bracket |
| Effective tempo | `O(1)` (one accumulator) | Thm 2.14 | **refuse** if the log accumulator is non-finite, and refuse the product form outright (it underflows: measured `λ̄=1` vs true `0.378`) |

**Staged-proposal accounting.** The implementation's `meta_cognition::work::WorkReport` separately measures detector alarm/maximum visits, tempo/calibration/estimator scans, history materialization, detector path copies, history fork copies, detached C7 work, and restore replay. `WorkReport::proposal_budget` declares conservative per-proposal caps from retained-state sizes. These implementation counters do not change the theorem budgets above: the exact-maximum cap still contains its `T/8` term and successful change-point refits can scan retained history, so the declared proposal budget can be linear in `T`. It is not evidence of a universal sublinear worst case. Ordered journal restore remains a separate, explicitly counted linear operation.

**The one budget that is a theorem and not a resource:** conservation (Thm 4.2). `Σ TV = (T − (R_T − R_0))/2`, so at `T = 10⁶` the total lifetime revision is `≤ 5×10⁵`. This is a *hard cap on total change*, and a component that requests more revision than the budget allows is requesting something the mathematics forbids. The engine must expose this as a monotone counter (§2.1, `revision_total`) and treat its approach to the cap as a first-class telemetry signal.

---

## §6. The One `unsafe` Region, and Its Conformance Instrument

Exactly one component needs performance tuning: the **MPS contraction** of C3b (`O(χ³nd²)`, Thm 3.4). It is specified as:

- safe interface: `fn contract(&self, other: &Mps) -> Result<Mps, BondError>`;
- an `unsafe` core that indexes pre-sized buffers without bounds checks;
- a **conformance instrument** that runs the unsafe core and a naive safe reference on identical inputs and asserts agreement to `1e-12` relative, on random bond dimensions, at every cut;
- a **Schmidt-rank assertion** at the boundary: the safe interface re-computes `rank_k` and returns `Err(BondTooSmall)` before any unsafe code runs.

This is the entire justification for the "isolate the one C++-advantage kernel" decision of §1.3. The `unsafe` is localised, the safe boundary re-establishes every invariant the theorem requires, and the instrumentation is the same standard the rest of the paper is held to.

---

## §7. Build Order (Dependency-Correct)

Each stage is independently acceptable — it has its own instrument and its own theorem — so the engine can be built and validated incrementally without a big-bang integration.

| Stage | Components | Theorem discharged | Acceptance instrument |
|---|---|---|---|
| **1** | C1 | Prop 2.2, Thm 2.5, 2.6, 4.2, 4.3 | log-affinity residual `≤1e-9`; contraction sup-ratio `=1−λ`; conservation residual `≤1e-12` |
| **2** | C2 | Thm 2.9, 2.13, 2.14, Cor 2.16 | closed form vs `V(K)` argmin `≤1e-7`; whiteness criterion agreement; log-space accumulation |
| **3** | C5, C4 | Thm 6.2, 6.3, 6.10, 6.11, Prop 6.6 | exact alarm, maximum and localiser at `O(log² T)`; false-alarm `≤α` **with repeated testing** |
| **4** | C3 | Thm 5.2 | violation `≤2δ` at 2% contamination; bounded influence; breakdown curve monotone |
| **5** | C6, C7 | Thm 7.9, 7.3, 7.4, 7.5 | ECE reduction; `n^{-1/2}` width; stale-vs-refit separation |
| **6** | C8, C9 | Thm 7.8, 7.9, 6.5 | affect-modulation *must fail* (negative test); effort `Θ(log n)` |
| **7** | C3b | Thm 3.2, 3.3, 3.4, 8.6, 8.7, Cor 8.8 | Schmidt ranks; `KL = I`; exact modulus `ρ_⋆` and the `O(K²)` admission rule |
| **8** | all | Thm 7.1 + §9 contract | the nine-clause end-to-end audit |

**Stage 6 contains a negative test, and it is mandatory.** The acceptance instrument for C8 asserts that arousal-modulated gains do **worse** than the fixed Riccati gain. A build that "passes" by making affect help has *failed* — it means the modulation is secretly changing something else, and Thm 7.8 has been violated somewhere upstream. A negative theorem is only as strong as the negative test that guards it.

---

## §8. What the Engine Must Report (Telemetry as Evidence)

The paper's §1.5 demands that every equality-type claim report its residual. The engine inherits this: it must expose the quantities that let an external auditor re-derive the paper's claims from the running system.

| Telemetry | Theorem it evidences | Expected |
|---|---|---|
| `log_affinity_residual` | Prop 2.2 | `≤1e-9` relative |
| `contraction_ratio` | Thm 2.5 | `=1−λ` to `1e-12` |
| `revision_total` | Thm 4.2 | `ΣTV=(T−ΔR)/2` |
| `floor_min_margin` | Thm 4.3 | `≥−G`, never breached |
| `saturation_deficit` | Cor 4.4 | `>0` always, `=G(1−λ)^t` |
| `tempo_lambda` | Thm 2.9 | equals `K*(q̂,r̂)` |
| `tempo_argmin_err` | Thm 2.13 | `≤1e-7` |
| `effective_tempo_lambda_bar` | Thm 2.14 | log-mean; in `[min λ_t, max λ_t]` |
| `log_modulus_accumulator` | Thm 2.14 | `Σ log1p(−λ_t)`, finite |
| `gain_rho` | Thm 8.7 | `½ max_{i,j} ‖Λ_i − Λ_j‖₁`, computed `O(K²)` |
| `gain_active_bound` | Thm 8.6 / 8.7 | `min(ρ_⋆, ρ_Birkhoff)`, and which was active |
| `gain_expanding` | Cor 8.8 | `true` iff `ρ > 1` — must be declared, not accidental |
| `gain_rowsum_spread` | Cor 8.8(a) | `≤1e-12` or the gain is rejected |
| `alarm_rate` | Thm 6.2 | `≤α` |
| `glr_statistic`, `window_W` | Prop 6.8 | capture `≥99%` when `W≥delay` |
| `estimator_violations` | Thm 5.2 | `violations/audits ≤ 2δ`, where an audit splits the window in half, fits each half at level `δ/2`, and counts a violation iff `\|m̂₁−m̂₂\| > h₁+h₂` (union bound: each half fails with prob `≤ δ`, so the rate is `≤ 2δ` — the same constant, no new parameter). Audits require `n ≥ 64`; below that Thm 5.2's precondition does not hold and nothing is counted |
| `tau_hat`, `tau_bracket` | Thm 7.9 | refit on change |
| `tau_is_hardcoded` | Thm 7.12 | must be `false` — a formula exists, but drift makes the true value regime-dependent, so the engine refits and checks the refit against the ceiling `(2−λ)/λ` |
| `tau_ceiling_residual` | Thm 7.12, Cor 7.14 | `(2−λ)/λ − τ̂ ≥ 0`; the residual *is* the drift penalty, so it is diagnostic rather than noise |
| `ece` | O1/O2 | `~0.002` fitted |
| `effort_u`, `cost_J` | Thm 6.5 | `Θ(log n)` |

A run is **conformant** iff every row is within its stated tolerance *and* the negative test of §7 Stage 6 holds.

---

## §9. Guarantees, Boundaries, and Their Discharge

Every component specification above rests on a theorem, and each theorem has a boundary at which it stops applying. Those boundaries are stated here rather than discovered at runtime.

**§9.1. The tempo needs no slew limit.** `Thm 2.14` proves the `T`-step modulus is the product `∏(1−λ_t) = (1−λ̄_T)^T`, so `Thm 2.5` holds with the effective (log-mean) tempo for **any** adapted sequence `λ_t`; `Thm 4.3`'s floor holds because each step is a convex combination for every `λ_t ∈ [0,1]`; `Thm 4.2` holds termwise. No invariant contains a slew rate, so a slew limit would be a parameter the mathematics does not support, and the engine has none. `Cor 2.16` gives the convergence `λ̄_T = λ* + O(T^{-1/2})`. The one implementation consequence is that the effective tempo is a **log-mean and is accumulated in log space**; the naive product form underflows and reports `λ̄ = 1` (total credulity) where the truth is `0.378`.

**§9.2. The calibration temperature is a closed form, with a computable ceiling.** `Thm 7.12`: `τ* = (2−λ)/λ`, derived from the AR(1) stationarity of the margin. It is **independent of `γ`**, because the contrast cancels between signal mean and signal variance — which is why `(1−λ)/(λγ)` is false: it carries a spurious `1/γ` and is right only at the single contrast where that factor equals one. Drift (`Cor 7.14`) is the sole source of regime dependence, and it acts in one direction only, so `(2−λ)/λ` is a **computable ceiling**: a refit is admitted only if `τ̂ ≤ (2−λ)/λ·(1+tol)`. The calibrator is mandatory — `ℒ_n` is identified only from teacher labels — but it is now bounded and falsifiable rather than a search in the dark.

**§9.3. Detection is exact with no window.** `Thm 6.10`: the alarm is `S_t ≥ h ⟺ Q_t ≥ min_τ L_τ(P_t)`, a minimum-of-lines query (branch `P_τ ≤ P_t`) together with a maximum-of-lines query (branch `P_τ > P_t`), maintained by a segment tree of Li Chao trees in `O(log² T)` per epoch. `Thm 6.11`: the maximum statistic and the change-point localiser are exact at the same cost, by a best-bound-first descent of a segment tree of prefix extremes — for a node of `τ`-range ending at `hi`, `S ≤ max((P_t−min P)², (P_t−max P)²)/(2(t−hi))` is a rigorous bound, so pruning is exact rather than approximate. `W` is therefore a *memory* parameter whose default is "no window", not an exactness parameter.

**§9.4. The tensor tempo has an exact modulus for arbitrary gains.** `Thm 8.7`: `ρ(Λ) = ½·max_{i,j}‖Λ_i − Λ_j‖₁`, exact, submultiplicative, and free of any positivity hypothesis. `Thm 8.6`'s Birkhoff bound is **retained and is the sharper tool** for strictly positive `Λ`; it bounds the Poincaré metric of the map on the **simplex**, which is a smaller object than the oscillation norm on **log-coordinates**, so it must not be used as the general modulus. The `O(K²)` admission rule (`Cor 8.8`) requires equal row sums and `ρ ≤ 1`, which admits rotations, learned basis changes, and any equal-row-sum gain — a strictly wider class than "positive or diagonal".

**§9.5. Boundaries the engine must not cross.**

| Boundary | Consequence if crossed |
|---|---|
| The saturation premium is real (Prop 8.4): clean-evidence accuracy is `0.35 pp` worse than linear influence | the engine is *minimax*, not universally dominant, and must not be specified as if it were |
| Axiom A or an exact tensor is assumed | if neither holds, `Thm 3.3`'s irreducible error `I*` is incurred and no engineering recovers it |
| The detector must watch **residuals**, never errors (Prop 6.6) | an error-stream detector alarms continuously on a healthy slow learner |
| `τ̂` is identified only from teacher labels (`Thm 7.4`) | without a teacher, `ℒ_n` is unidentifiable and `τ̂` stays at its declared default of `1`, which is known to be miscalibrated and must be reported as such |
| `ρ_⋆ ≤ 1` and equal row sums (`Cor 8.8`) | otherwise the update is not a map on the projective class at all |

**§9.6. Each theorem and where it is checked.**

| Component | Theorems | Instrument | Checked by |
|---|---|---|---|
| C2 tempo | `Thm 2.9`, `2.13`, `2.14`, `Cor 2.16` | `instruments/SPEC_02_TEMPO.py` | closed form vs `V(K)` argmin `≤1e-7`; whiteness criterion agreement; modulus identity to `6.3e-14`; floor unbroken over 3000 arbitrary tempo paths |
| C5 detector | `Thm 6.10`, `6.11` | `instruments/SPEC_04_DETECTION.py` | `0` mismatches over `17 280` decisions; maximum exact to `7.4e-16`; alarm `2.46×`, maximum `1.15×` per epoch over a `16×` range |
| C6 calibrator | `Lemma 7.11`, `Thm 7.12`, `Cor 7.14` | `instruments/SPEC_03_CALIBRATION.py` | `γ`-independence at between/within sd ratio `1.15`; drift moves it only down; ceiling rejects `27.8` and `154.1` |
| C3b tensor | `Thm 8.6`, `8.7`, `Cor 8.8` | `instruments/SPEC_05_TENSOR_TEMPO.py` | exact vs LP `4.7e-16`; submultiplicative in exact rationals; diagonal reduces to `1−λ` to `1e-12` |
| all nine clauses | `Papers.md` §9.3 | `instruments/SPEC_01_REQUIREMENTS.py` | requirement audit, 8/8 |
| independent re-derivation | `Thm 6.10`, `6.11`, `7.12` | `instruments/SPEC_06_INDEPENDENT.py` | second implementation, no shared code |

## §10. Summary

| Question | Answer |
|---|---|
| **Rust or C++?** | **Rust**, decided by D2 (aliasing must be a compile error), D3 (no UB, since per-step identities are theorems), D4 (no implicit coercion, so the identified tempo cannot silently degrade). C++'s advantages are in the one kernel that is isolated behind a safe interface. |
| **How many components?** | Nine, in four layers, over two shared numeric types, with an acyclic interface graph. |
| **What is the load-bearing identity?** | `l' = (1−λ)l + λg` in normalised log-coordinates (Prop 2.2) — every component is downstream of it. |
| **What must never be violated?** | Monitor residuals not errors (Prop 6.6); tempo written only by C2 (Thm 7.8); fresh buffer in `temper` (Prop 2.2). |
| **What must the engine refuse?** | `χ < max rank_k`; general matrix gains; `W` below the delay law; non-finite `log E_t`; `n_τ < 100` for a τ bracket. |
| **How is it accepted?** | Stage-by-stage instruments (§7) plus the nine-clause end-to-end audit, plus the **negative test** that affect modulation must fail. |
