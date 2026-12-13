# Prompt — C3b Tensor Extension (stage 7 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C3b, the Tensor Extension**. C3b is **layer 1 — core
state** and it is *conditional*: it activates only when the vector state is
provably inadequate.

You are stage 7, blocked on C1. You contain the **only `unsafe` code in the entire
engine**, and you therefore carry the strictest conformance requirement in the
build.

Base: `main`. PR title `feat(meta-cognition): C3b tensor extension`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.4** and **§6** — the
   specification and the `unsafe`-region conformance rule.
3. `meta_cognition/Verifications/Engineering.md` **§9.4** — the exact modulus.
4. `Papers.md` §3 (Prop 3.1, Thm 3.2, 3.3, 3.4) and §8 (Thm 8.6, Thm 8.7, Cor 8.8).
5. `meta_cognition/Verifications/instruments/SPEC_05_TENSOR_TEMPO.py` — the executable form.

## What you own

```
src/meta_cognition/tensor/mod.rs      (NEW)
src/meta_cognition/tensor/mps.rs      (NEW — the safe interface)
src/meta_cognition/tensor/kernel.rs   (NEW — THE ONLY `unsafe` IN THE ENGINE)
src/meta_cognition/tensor/gain.rs     (NEW — the admission test)
tests/meta_cognition_c3b_tensor.rs    (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Prop 3.1 | The tensor representation exists and is well-defined |
| Thm 3.2 | The vector state is measurably inadequate: `KL(J‖Π) = I(X₁;…;Xₙ\|S) > 0` |
| Thm 3.3 | Tensor necessity under Axiom A failure; irreducible error `I*` otherwise |
| Thm 3.4 | MPS exactness: `χ ≥ rank_k` at **every** cut |
| Thm 8.6 | Birkhoff contraction for **positive** gains — exact, but not general |
| Thm 8.7 | The general modulus `ρ(Λ) = ½ max_{i,j} ‖Λ_i − Λ_j‖₁` — exact, positivity-free |
| Cor 8.8 | Admission: equal row sums **and** `ρ(Λ) ≤ 1`, an `O(K²)` test |

## Three decisions you must implement correctly

### (1) Activation is a measurement, not a flag

Thm 3.3 says the vector state is inadequate **iff** Axiom A fails. Thm 3.2 says the
failure is *measurable*: `KL(J‖Π) = I(X₁;…;Xₙ|S)`. So:

```rust
/// Estimate the conditional multi-information. Promote iff it exceeds threshold.
pub fn should_promote(samples: &[ChannelSample], threshold: f64) -> Promote;
```

There is no `use_tensor: bool` configuration. Promotion is the output of a
diagnostic, and the diagnostic's value is reported as telemetry.

### (2) The bond dimension must be measured, and under-provisioning refused

`χ ≥ rank_k` at **every** cut. Truncation error at `n = 8` is `0.386, 0.234, 0.071,
0.0056` for `χ = 1,2,4,8` — **algebraic, not exponential** decay, so
under-provisioning is not benign. Your safe interface must recompute `rank_k` and
return `Err(MetaError::BondTooSmall)` **before any unsafe code runs**.

Memory: `O(χ²nd)`. Refuse above `1 GB` with `Err(MetaError::MemoryBudget)`; the
reference points are 16.38 MB at `(n=1000, χ=32)` and 655 MB at `(n=10⁴, χ=64)`.

### (3) The gain admission test is two parts, and both are refusal-grade

```
ρ(Λ) = ½ · max over row pairs (i,j) of ‖Λ_i − Λ_j‖₁
```

| Check | Condition | Failure if violated |
|---|---|---|
| **(a) well-definedness** | all row sums equal (spread `≤ 1e-12`) | `Λ1` is not constant, `𝒩` cannot cancel it, and the update is not a map on the projective class at all. Measured: a `c=1` input shift moves the projective image by **0.700** instead of `3.3e-16` |
| **(b) non-expansiveness** | `ρ(Λ) ≤ 1` | by Thm 8.7(i) `osc(Λz) ≤ ρ(Λ)·osc(z)` for all `z`, so this is necessary **and** sufficient |

`ρ > 1` is **legal but expanding** and must be **declared**, not accidental:
measured `17 426 / 20 000` random admissible gains expand, so silence is not
acceptable. Expose `gain_expanding: bool` and `gain_active_bound`.

Use `min(ρ_⋆, ρ_Birkhoff)` when the gain is strictly positive, and report which
bound was active. Birkhoff (`Thm 8.6`) is the sharper tool on positive gains; it is
not the general modulus, because it bounds the Poincaré metric of the map on the
**simplex**, a smaller object than the oscillation norm on **log-coordinates**.

## The `unsafe` rule — read this twice

Exactly one module may contain `unsafe`: `tensor/kernel.rs`, indexing pre-sized
buffers in the MPS contraction, `O(χ³nd²)`.

Required, all of them:

1. Safe wrapper `pub fn contract(&self, other: &Mps) -> Result<Mps, MetaError>`.
2. Every invariant the theorem needs is **re-established at the safe boundary**
   (bond dimension, rank check, length equality) before `unsafe` is entered.
3. A **conformance instrument**: run the unsafe kernel and a naive safe reference on
   identical inputs, assert relative agreement `≤ 1e-12`, over random bond
   dimensions, at every cut.
4. `#![deny(unsafe_code)]` at the crate root with a single `#[allow(unsafe_code)]`
   on that one module — so a second `unsafe` anywhere is a compile error.

Gate item **G4.5** below enforces (4) by grepping the tree. If `unsafe` appears
anywhere else, the gate fails.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G4.1** | `KL(J‖Π)` equals measured `I(X₁;X₂\|S)` for `ρ ∈ {0.2,0.4,0.6}` | `≤ 1e-6`, and `> 0` for every `ρ > 0` |
| **G4.2** | MPS reduced-density rank `≤ χ` at every cut, `χ ∈ {1,2,3}`, `n = 6` | ranks match `1 ; 2 ; 2,3,3,3,2` |
| **G4.3** | `ρ(Λ)` vs LP optimum | `≤ 1e-15`; reference `4.7e-16` |
| **G4.4** | `ρ((1−λ)I) = 1−λ`; submultiplicative `ρ(AB) ≤ ρ(A)ρ(B)`; exact rationals | `≤ 1e-12`, worst ratio `≤ 1` over 60 rational gains to `n = 8` |
| **G4.5** | `unsafe` appears in exactly one file | grep the tree; exactly one hit, in `kernel.rs` |
| **G4.6** | unsafe kernel vs safe reference | `≤ 1e-12` relative, random `χ`, all cuts |
| **G4.7** | `BondTooSmall` fires before `unsafe` runs | a test with `χ` one below `max rank_k` returns the error and executes no kernel code |
| **G4.8** | row-sum spread rejected | `1e-9` spread → `Err`; `1e-13` spread → `Ok` |
| **G4.9** | expanding gains are flagged | `17 426/20 000`-scale fraction of random admissible gains report `gain_expanding = true` |
| **G4.10** | negative test: Birkhoff used as the general modulus | fails on `>3%` of random non-positive matrices — assert it fails, proving 8.6 is not general |

G4.10 is a **negative test**. It exists so that a later "simplification" back to a
single Birkhoff bound is caught by the suite rather than by a production incident.

## What is deliberately absent

No `use_tensor` flag. No silent truncation. No single-modulus shortcut. No `unsafe`
outside one file. No swap.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
