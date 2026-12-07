# Emotion-Engine — Documentation

Integration documentation for `emotion-engine` **v0.2.0**: a label-free,
continuous-state engine for affective dynamics. This directory is written for
the engineer or automated system that will *embed* the crate — in particular an
AGI runtime that needs a mathematically specified, exactly computable model of
internal affective dynamics rather than a classifier over emotion labels.

The crate is a complete, shipped product: Component I (existence, transition,
coupling), Component II (exact sequential state estimation) and Component III
(calibration, identifiability, empirical testing) are implemented, tested and
gated in CI. What these documents add is the **integration surface**: one facade,
one API space, and the material needed to consume it correctly and safely.

---

## Read in this order

| # | Document | Read it for |
|---|---|---|
| 1 | [ARCHITECTURE.md](ARCHITECTURE.md) | The end-to-end picture: mathematics → modules → data flow, guarantees, complexity, and the decisions a host system must respect. |
| 2 | [API_REFERENCE.md](API_REFERENCE.md) | Every public item, grouped by role, with signatures, semantics, error behaviour and the facade path to use. |
| 3 | [AGI_INTEGRATION.md](AGI_INTEGRATION.md) | Recipes: the streaming loop, prediction and planning, counterfactual branching, missing observations, multi-channel sensors, calibration, monitoring, failure policy. |
| 4 | [FACADE.md](FACADE.md) | The unified API space itself: why it exists, what it adds, what moved where, and the rules that keep it stable. |
| 5 | [API_MIGRATION.md](API_MIGRATION.md) | Old module paths → facade paths, including the APIs that were previously not reachable from the crate root. |
| 6 | [VERIFICATION.md](VERIFICATION.md) | What is proven, by which test, and how to reproduce the gates locally and in CI. |
| 7 | [ERRORS.md](ERRORS.md) | The complete error taxonomy and the recovery policy for each variant. |
| 8 | [GLOSSARY.md](GLOSSARY.md) | Symbols (`A`, `μ`, `L`, `D`, `F_Δ`, `Q_Δ`, `m`, `P`, `z`, `ℓ`, …) and their exact meaning in the API. |

If you only have five minutes: read [ARCHITECTURE.md § Quick start](ARCHITECTURE.md#quick-start)
and [API_REFERENCE.md § Cheat sheet](API_REFERENCE.md#cheat-sheet).

---

## What the engine is, in one paragraph

The latent state `X_t ∈ ℝ²` follows the linear stochastic differential equation

```text
dX_t = ( −A (X_t − μ) + u_t ) dt + L dW_t,      A = Aᵀ ≻ 0,   D = L Lᵀ ⪰ 0
```

observed through scalar linear-Gaussian measurements `Y = hᵀX + ε`,
`ε ~ N(0, r)`, `r > 0`. The engine answers, exactly and without numerical time
stepping: *what is the distribution of `X_t` given everything observed so far,
and what will the next observation look like?* It outputs Gaussian
distributions — a mean `m`, a covariance `P`, a predictive density and its
log-likelihood — never categories, thresholds or labels.

---

## The three components

| Component | Paper | Question it answers | Facade namespace |
|---|---|---|---|
| **I — existence, transition, coupling** | §3 | Is the model well posed, and what is the exact transition `(F_Δ, G_Δ, Q_Δ)` over an interval? Where does it settle? | `facade::component_i` |
| **II — exact sequential estimation** | §4 | Given a record stream, what is the conditional distribution now, and the predictive distribution next? | `facade::component_ii`, `facade::traits` |
| **III — calibration and validation** | §5 | Which parameters explain a dataset, what is identifiable, and does the model survive out-of-sample and misspecification tests? | `facade::calibration_api` |

Cross-cutting: the record language (`facade::records`), the parameter contract
(`facade::parameters`), diagnostics (`facade::diagnostics_api`), the fixed-size
linear-algebra substrate (`facade::linear_algebra`) and the error taxonomy
(`facade::error_api`).

---

## The one import you need

```rust
use emotion_engine::prelude::*;   // model, records, both engines, errors
```

For the complete space — Component I substrate, linear algebra, empirical-study
types — use the facade itself:

```rust
use emotion_engine::facade::*;
```

Both are additive re-exports. All original module paths
(`emotion_engine::engine::Engine`, `emotion_engine::calibration::empirical::…`)
keep working unchanged; see [API_MIGRATION.md](API_MIGRATION.md).

---

## Hard constraints a host system must respect

1. **No online learning.** The engine never adapts its parameters while
   streaming (paper §5.1). Calibration is an explicit, offline, batch operation.
2. **Records are ordered.** Timestamps must be non-decreasing; a late record is
   rejected with `Error::TimestampRegression` and changes nothing (§6.1).
3. **Failures are reported, never repaired silently.** An indefinite covariance
   fails with `Error::CovarianceNotPsd`; only sub-tolerance rounding on a
   singular boundary is corrected, and every correction is counted in
   `NumericalDiagnostics` (§6.3).
4. **The state is two-dimensional and fixed-size.** `O(1)` memory, `Θ(1)` time
   per record, no allocation per record (paper §7, Thm 10).
5. **No third-party dependencies, `#![forbid(unsafe_code)]`.** The crate is
   safe Rust with a standard-library-only implementation.

---

## Version and compatibility

`emotion_engine::facade::VERSION` reports the crate version (`"0.2.0"`).
MSRV is **1.74**, edition **2021**. The public surface is additive within a minor
version; see [FACADE.md § Stability rules](FACADE.md#stability-rules).
