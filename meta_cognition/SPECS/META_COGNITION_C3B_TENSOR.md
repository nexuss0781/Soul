# Prompt — C3b Tensor Extension (stage 7, before C6)

Paste this whole file. `META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C3b, the Tensor Extension**. C3b is conditional: it
activates only when the vector state is provably inadequate. It also contains the
**only `unsafe` code in the entire engine**, and therefore carries the strictest
conformance requirement in the build.

**Depends on C1.** C3, C2, C4, C5 run in parallel with you.

**You do not open a pull request until every gate item passes** — including G4.5,
which fails if an `unsafe` **operation** appears anywhere but `tensor/kernel.rs`, or
if the engine-root `#![deny(unsafe_code)]` is missing.

---

## 1. Read before you write

1. `META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.4** and **§6** — specification and the `unsafe` rule
3. `Engineering.md` **§9.4** — the exact modulus
4. `Papers.md` §3 (Prop 3.1, Thm 3.2, 3.3, 3.4) and §8 (Thm 8.6, 8.7, Cor 8.8)
5. `instruments/SPEC_05_TENSOR_TEMPO.py`

```sh
python3 ../Verifications/instruments/SPEC_05_TENSOR_TEMPO.py
```

## 2. Paths

```
src/meta_cognition/tensor/mod.rs        (create)
src/meta_cognition/tensor/mps.rs        (create — the safe interface)
src/meta_cognition/tensor/kernel.rs     (create — THE ONLY unsafe IN THE ENGINE)
src/meta_cognition/tensor/layout.rs     (create — SiteTensor + MEMORY_BUDGET_BYTES; breaks mps <-> kernel)
src/meta_cognition/tensor/gain.rs       (create — the admission test)
tests/meta_cognition_c3b_tensor.rs      (create)
src/meta_cognition/mod.rs               (add one line)
src/meta_cognition/mod.rs               (#![deny(unsafe_code)] is set by C1; verify)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Prop 3.1 | The tensor representation is well-defined |
| Thm 3.2 | The vector state is measurably inadequate: `KL(J‖Π) = I(X₁;…;Xₙ\|S) > 0` |
| Thm 3.3 | Tensor necessity under Axiom A failure; irreducible error `I*` otherwise |
| Thm 3.4 | MPS exactness: `χ ≥ rank_k` at **every** cut |
| Thm 8.6 | Birkhoff contraction for **positive** gains — exact, not general |
| Thm 8.7 | `ρ(Λ) = ½ max_{i,j} ‖Λ_i − Λ_j‖₁` — exact, positivity-free |
| Cor 8.8 | Admission: equal row sums **and** `ρ(Λ) ≤ 1`, an `O(K²)` test |

## 4. Three decisions to implement correctly

### (1) Activation is a measurement, not a flag

Thm 3.3: the vector state is inadequate **iff** Axiom A fails. Thm 3.2: the
failure is *measurable* as `KL(J‖Π) = I(X₁;…;Xₙ|S)`. So promotion is the output of
a diagnostic:

```rust
pub fn should_promote(samples: &[ChannelSample], threshold: f64) -> Promote;
```

There is no `use_tensor: bool`. A configuration flag would let a caller assert
adequacy the mathematics has not established.

### (2) Bond dimension is measured, under-provisioning refused

Truncation error at `n = 8` is `0.386, 0.234, 0.071, 0.0056` for `χ = 1,2,4,8` —
**algebraic, not exponential** decay, so under-provisioning is not benign. The safe
interface recomputes `rank_k` and returns `Err(BondTooSmall)` **before any unsafe
code runs**. Memory `O(χ²nd)`; refuse above `1 GB`.

### (3) Two-part admission, both refusal-grade

| Check | Condition | If violated |
|---|---|---|
| **(a)** well-definedness | row-sum spread `≤ 1e-12` | `Λ1` is not constant, `𝒩` cannot cancel it, the update is not a map on the projective class. Measured: a `c=1` shift moves the projective image by **0.700** instead of `3.3e-16` |
| **(b)** non-expansiveness | `ρ(Λ) ≤ 1` | by Thm 8.7(i) `osc(Λz) ≤ ρ(Λ)·osc(z)` for all `z`, so necessary **and** sufficient |

`ρ > 1` is **legal but expanding** and must be **declared**: measured
`17 426/20 000` random admissible gains expand, so silence is unacceptable. Expose
`gain_expanding: bool` and `gain_active_bound`.

Use `min(ρ_⋆, ρ_Birkhoff)` for strictly positive gains and report which was active.
Birkhoff bounds the Poincaré metric on the **simplex**, a smaller object than the
oscillation norm on **log-coordinates** — it must not be used as the general modulus.

## 5. The `unsafe` rule

Exactly one module may contain `unsafe`: `tensor/kernel.rs`, indexing pre-sized
buffers in the MPS contraction, `O(χ³nd²)`. All four required:

1. Safe wrapper `pub fn contract(&self, other: &Mps) -> Result<Mps, MetaError>`.
2. Every invariant re-established **at the safe boundary** before `unsafe` is entered.
3. A **conformance instrument**: unsafe kernel vs a naive safe reference on
   identical inputs, `≤ 1e-12` relative, random `χ`, every cut.
4. `#![deny(unsafe_code)]` at the module root with a single `#[allow(unsafe_code)]`
   on `kernel.rs`, so a second `unsafe` anywhere is a compile error.

G4.5 enforces (4) by grepping the tree. The root declaration **is itself** the string
`deny(unsafe_code)`, so a naive `grep -rn "unsafe"` matches it — that line is required
by (4) and must never count against the gate. G4.5 therefore runs three greps, and
**all three must hold**:

```text
(a) grep -rn "deny(unsafe_code)" src/meta_cognition/
        -> exactly one hit, and it is in src/meta_cognition/mod.rs
(b) grep -rn "allow(unsafe_code)" src/meta_cognition/
        -> exactly one hit, and it is in src/meta_cognition/tensor/kernel.rs
(c) grep -rn "unsafe" src/meta_cognition/ | grep -vE "deny\(unsafe_code\)|allow\(unsafe_code\)"
        -> every remaining hit is in src/meta_cognition/tensor/kernel.rs, and no other file
```

(a) is the **presence** of the root denial, (b) the **uniqueness** of the kernel's
allow, (c) the **absence** of any `unsafe` operation outside the kernel. Dropping (a)
or (b) would weaken the rule, so the gate is not satisfiable by deleting the
declaration it is supposed to require.

## 6. Refusals

`BondTooSmall` · `MemoryBudget` · `RowSumMismatch` · `ExpandingUndeclared` ·
`NonFinite` · `ReparameterisationFailure` (Thm 8.7 precondition).

## 7. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G4.1** | `KL(J‖Π)` equals measured `I(X₁;X₂\|S)`, `ρ ∈ {0.2,0.4,0.6}` | `≤ 1e-6`, and `> 0` for every `ρ > 0` |
| **G4.2** | MPS reduced-density rank `≤ χ` at every cut, `χ ∈ {1,2,3}`, `n=6` | ranks `1 ; 2 ; 2,3,3,3,2` |
| **G4.3** | `ρ(Λ)` vs LP optimum | `≤ 1e-15`; reference `4.7e-16` |
| **G4.4** | `ρ((1−λ)I) = 1−λ`; `ρ(AB) ≤ ρ(A)ρ(B)` in exact rationals | `≤ 1e-12`; worst ratio `≤ 1` over 60 rational gains to `n=8` |
| **G4.5** | `unsafe` confined to `kernel.rs`, root denial present and unique | the three greps (a)(b)(c) of §5 all pass |
| **G4.6** | unsafe kernel vs safe reference | `≤ 1e-12` relative, random `χ`, all cuts |
| **G4.7** | `BondTooSmall` fires before `unsafe` runs | test with `χ` one below `max rank_k`; no kernel code executes |
| **G4.8** | row-sum spread: `1e-9` → `Err`; `1e-13` → `Ok` | both |
| **G4.9** | expanding gains flagged | `~17426/20000`-scale fraction reports `true` |
| **G4.10** | **negative test: Birkhoff as the general modulus** | fails on `>3%` of random non-positive matrices |
| **G4.11** | all six `Err` variants reachable | each triggered |
| **G4.12** | `tensor/**` module graph is acyclic | parse `use` **and** `pub use` edges over `src/meta_cognition/tensor/**`: DAG, and a synthetic cycle is rejected |

**G4.12 exists because Stage 8 A2 found a real cycle here.** `mps.rs` imported
`kernel` and `kernel.rs` imported `mps::{MEMORY_BUDGET_BYTES, SiteTensor}` — a
two-node SCC, the only one in the whole `src/meta_cognition/**` graph. It is legal
Rust and behaviourally inert, but `Engineering.md` §3's acyclicity is load-bearing
and Stage 8 tests it at module granularity, so the cycle has to go rather than be
contracted away in someone else's test.

Break it by extraction, not by deletion: `layout.rs` owns `SiteTensor` and
`MEMORY_BUDGET_BYTES` and imports only `types`. Then `mps -> kernel -> layout` and
`mps -> layout`. `mps.rs` re-exports both names so **every existing import path
keeps working** — no test and no other component file may be edited to accommodate
this. The resulting edge set, checked by exhaustive SCC search, contains no cycle
with or without `pub use` edges counted.

**G4.4 needs exact rational arithmetic**, not `f64`. `ρ` is an operator norm, so
submultiplicativity is automatic; apparent `1e-5`/`1e-9` excesses in float and LP
are accumulated rounding and solver tolerance. Use `num-rational` or implement
int128 pairs; declare the dependency.

**G4.10 is a negative test.** It exists so a later "simplification" back to a
single Birkhoff bound is caught by the suite rather than in production.

## 8. If a gate item will not pass

`HARNESS.md` §2. G4.4 failing in floats is expected — that is why the test is in
exact rationals, and it is the most likely place to lose a day. G4.3 missing `1e-15`
means your `ρ` is doing `max` over the wrong index pair; it is `max` over **row
pairs**, not over entries.

## 9. Pre-PR

`HARNESS.md` §4, plus: the outputs of all three G4.5 greps (a), (b), (c) pasted into
the PR body — each labelled with the file list it returned. PR title `feat(meta-cognition): C3b tensor extension`. Six sections.
Sign off **CONFORMANT**.
