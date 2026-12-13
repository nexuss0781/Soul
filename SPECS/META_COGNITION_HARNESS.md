# Meta-Cognition Harness — Build Contract, Component Map, and Gate Discipline

**Status:** Execution-ready. Read this file first; it is the shared contract every
component agent works under.
**Normative sources:** `meta_cognition/Verifications/Papers.md` (what must be true)
and `meta_cognition/Verifications/Engineering.md` (how to build it). Where this
document and those disagree, those win and this file is corrected.
**Target:** `src/meta_cognition/` in `soul-model`, plus `tests/meta_cognition_*.rs`.

---

## §0. What is being harnessed

The meta-cognition engine is **nine stateful components, plus one kernel, in four
layers, over two shared numeric types**. Ten unit prompts follow:

| # | Prompt file | Component | Layer | One-line responsibility |
|---|---|---|---|---|
| 1 | `META_COGNITION_C1_BELIEF.md` | **C1 Belief Carrier** | 1 — Core state | Owns the normalised log-belief and the conserved revision accumulator |
| 2 | `META_COGNITION_C2_TEMPO.md` | **C2 Tempo Estimator** | 1 — Core state | Owns `(q̂, r̂)` and the identified tempo `λ*` |
| 3 | `META_COGNITION_C3_ESTIMATOR.md` | **C3 Saturating Estimator** | 1 — Core state | Owns the robust location `m̂` and the saturating scale `a` |
| 4 | `META_COGNITION_C3B_TENSOR.md` | **C3b Tensor Extension** | 1 — Core state | Owns the bond dimension `χ`, the Schmidt ranks, and the gain admission test |
| 5 | `META_COGNITION_C4_ALARM.md` | **C4 Alarm (e-process)** | 2 — Monitoring | Owns the anytime-valid statistic `log E_t` and level `α` |
| 6 | `META_COGNITION_C5_DETECTOR.md` | **C5 Change Detector** | 2 — Monitoring | Owns the exact GLR: alarm, maximum, localiser, no window |
| 7 | `META_COGNITION_C6_CALIBRATOR.md` | **C6 Calibrator** | 3 — Calibration | Owns `τ̂`, the ceiling test, and the calibration buffer |
| 8 | `META_COGNITION_C7_TEACHER.md` | **C7 Teacher Interface** | 3 — Calibration | Owns the five-field teacher record and the bits-required report |
| 9 | `META_COGNITION_C8_AFFECT.md` | **C8 Affect / Reporter** | 4 — Supervision | Owns valence and arousal; **cannot** write the tempo |
| 10 | `META_COGNITION_C9_EFFORT.md` | **C9 Effort Controller** | 4 — Supervision | Owns the evidence budget `u*` and the stopping decision |

**Stage 10, the assembly, is `META_COGNITION_HARNESS_ACCEPTANCE.md`.** It is the
only prompt that may declare the harness complete, and it cannot pass unless all
nine component gates pass *and* the negative test fails as it must.

### The load-bearing identity

Everything is downstream of one line:

```
l' = 𝒩((1 − λ)·l + λ·g)        in normalised log-coordinates, 𝒩 = log-sum-exp shift
```

`Papers.md` Prop 2.2. If an implementation is correct here and wrong about
everything else, it is repairable. If it is wrong here, every other theorem is
being applied to garbage — the tempered belief silently leaves the projective
class and the contraction, floor, and conservation results all refer to an object
that no longer exists.

---

## §1. The four rules that apply to every component agent

### Rule 1 — One component per PR, one path ownership per PR

You own exactly these paths:

```
src/meta_cognition/<your_component>/**      (new)
tests/meta_cognition_<your_component>.rs    (new)
```

You may **add** one line to `src/meta_cognition/mod.rs` registering your module.
You may not edit any other component's directory, and you may not edit
`Papers.md` or `Engineering.md` at all. If your task appears impossible inside
your paths, **stop and write the blocker in the PR body** — do not reach outside.

This is not bureaucracy. `Engineering.md` §3 proves the interface graph acyclic,
and acyclicity is the engineering form of Thm 7.1's `1−λ` composite contraction.
An agent that edits two components can introduce a cycle no reviewer will see.

### Rule 2 — A gate is a program, not a claim

Every component prompt ends with a gate: a list of named assertions with numeric
thresholds. You discharge the gate by **writing `tests/meta_cognition_<c>.rs`
so that each assertion is a `#[test]`**, and reporting the observed value in the
PR body next to the required value.

A gate item measured with a weakened threshold is a gate failure. If your measured
value misses the threshold, the component is not done — fix the component, or
report the miss with the diagnosis. Never edit the threshold.

### Rule 3 — Refuse, do not degrade

`Engineering.md` §5 is a list of refusal points and it is normative. When a
precondition fails, return a typed error. Never clamp silently, never fall back
to a default that changes the mathematics, never widen a tolerance.

The pattern:

```rust
pub enum MetaError { /* per component */ }

// Detection is the carrier's job; clamping is the estimator's job.
if !(self.margin().abs() <= self.g_max) { return Err(MetaError::FloorViolated); }
```

An `Err` is a conforming outcome. A silent correction is a conformance failure
even when the resulting number looks right, because the audit cannot distinguish
it from a correct run.

### Rule 4 — No parameter the mathematics does not authorise

`Papers.md` Rem 6.7: the engine has **three** knobs (`λ`-derivation via `q, r`;
the detector threshold `h`; the effort constants `a, b, c`). A component that
introduces a fourth — a slew limit, a leaky integrator, an ad-hoc learning rate,
a hand-tuned epsilon — has failed review regardless of its test results.

Corollary: derived constants are **computed, not written**. `τ* = (2−λ)/λ` is a
formula, not `20.025`. If `λ` changes, the ceiling changes with it.

---

## §2. The two shared numeric types

Both live in `src/meta_cognition/types.rs`, written and owned by the **C1 agent**,
and every later component consumes them. They are in the C1 PR because C1 cannot
be built without them and nobody else may change them.

```rust
/// A belief in normalised log-coordinates: lse(l) == 0 to <= 1e-12, all finite.
/// The ONLY constructor enforces the invariant (see C1 prompt, gate G1.2).
pub struct LogBelief<const K: usize> { /* private */ }

/// The K=2 margin D = l1 - l0, finite and |D| <= D_max.
pub struct LogOdds { /* private */ }
```

**Why the invariant is in the constructor and not in a comment.** `Thm 2.5`'s
contraction is *exact* only in normalised coordinates; `Prop 2.2`'s affine form
holds only there. An unnormalised `LogBelief` is a type error, and the type system
is the only mechanism that makes it one. This is `Engineering.md` §2.0 and it is
not negotiable by a downstream component.

---

## §3. Build order and the gate chain

Each stage is independently acceptable: its own instrument, its own theorem, its
own PR. This mirrors `Engineering.md` §7 exactly.

| Stage | Components | Gate headline | Blocked on |
|---|---|---|---|
| **1** | C1 | log-affinity residual `≤1e-9`; contraction ratio `=1−λ` to `1e-12`; conservation residual `≤1e-12` | — |
| **2** | C2 | closed form vs `V(K)` argmin `≤1e-7`; whiteness agreement; log-space accumulator | C1 |
| **3** | C4, C5 | alarm `0/17280` decisions; maximum exact `≤1e-15`; localiser `120/120`; `O(log²T)`/epoch | C1 |
| **4** | C3 | violation `≤2δ` at 2% contamination; bounded influence; breakdown monotone | C1 |
| **5** | C6, C7 | `ECE` reduction; `γ`-independence; ceiling rejects known-bad `τ̂` | C1, C5 |
| **6** | C8, C9 | affect modulation **must lose** (negative test); effort `Θ(log n)` | C6, C7 |
| **7** | C3b | Schmidt ranks; `KL = I`; `ρ_⋆` exact and admission `O(K²)` | C1 |
| **8** | all | nine-clause end-to-end audit | stages 1–7 |

Stages 2, 3, 4 and 7 are independent of each other once C1 lands, so they can run
as parallel agents — this is exactly why path ownership is strict.

**Stage 6 contains a negative test and it is mandatory.** The C8 gate asserts that
arousal-modulated gains do **worse** than the fixed Riccati gain (measured:
fixed `0.0956` vs arousal-scaled `0.1766` vs `|e|`-proportional `0.1209`). A build
that "passes" by making affect help has *failed*: it means the modulation is
reaching the tempo through some path Thm 7.8 forbids. A negative theorem is only
as strong as the negative test that guards it.

---

## §4. What a component PR must contain

Every PR body carries these six sections, or it is not reviewable:

1. **Component and layer**, and the theorem IDs it discharges.
2. **Interface** — the public surface, copied from your prompt, with any deviation
   and its justification.
3. **Gate table** — every gate item: assertion, required value, measured value.
   Measured values are pasted from a real run, not estimated.
4. **Refusal paths exercised** — which typed errors the tests trigger, and how.
5. **What is deliberately absent** — the refusal you implemented, plus anything
   your prompt forbade. This section exists because a reviewer's first question is
   "where is the tuning parameter", and the answer must be "there isn't one".
6. **Blockers**, if any, stated rather than worked around.

Title format: `feat(meta-cognition): C<n> <component name>`.

---

## §5. Conformance language

Use exactly these words, and only in these senses:

- **CONFORMANT** — every gate item met, every refusal exercised, no unauthorised
  parameter.
- **NON-CONFORMANT** — a gate item missed. Name it and the measured value.
- **BLOCKED** — impossible inside the owned paths without violating a theorem.
  A blocker is a legitimate terminal state and is never resolved by weakening.

Never report "mostly passing", "works in practice", or a tolerance widened to fit.
The suite in `meta_cognition/Verifications/` is the standard, and it is exact.
