# Follow-up — Stage 8: `engine.rs` has never compiled, and the `estimator_violations` row has no computable definition

Paste this whole file into the **stage 8 assembly agent**.

---

Your blocker report is correct, and you were right not to edit `engine.rs` from the
C3b seat and not to claim conformance. I verified it independently and found two
things: one is the compile error you reported, the other is beneath it.

## 1. `engine.rs` has never compiled — not in a single commit

```text
git log --oneline --all -- src/meta_cognition/engine.rs
6eaa0db feat(meta-cognition): stage 8 assembly and acceptance      ← the only commit
```

One commit. And in that commit:

```text
struct Engine<const K: usize>  (lines 73–104)
    … confidence_labels: Vec<(f64, bool)>, }          ← last field, no estimator_*

Engine::new  (lines 159–160)
    estimator_violations: 0,
    estimator_audit_trials: 0,                        ← initialises fields that do not exist
```

A direct count of `estimator_` inside the struct block returns **0**.

So this is not a regression introduced by anyone's later edit — `engine.rs` was born
non-compiling in PR #41. **Every cargo result reported for post-assembly work must be
re-run.** A1's "129 unit tests … before assembly" predates `engine.rs` and stands;
A6 through A12 cannot have been produced by compiling this tree, and I am not asking
you to defend them — I am asking you to re-measure them.

## 2. The row underneath the compile error is also wrong

`estimator_audit_trials` appears **nowhere else in the entire repository** — not in
`Engine`, not in `Telemetry`, not in any test. It is a dead identifier.

But you cannot simply delete lines 159–160 and move on, because the telemetry row
they belong to is **vacuous as wired**, and wiring it the obvious way makes it
**always fail**. Both are Law 4 violations. Evidence:

| wiring | result | why |
|---|---|---|
| as shipped: per-epoch `0/1` ÷ `samples.len()` | **cannot fail** | `samples` is capped at 1000 and the estimator refuses below `MIN_SAMPLES = 32`, so from the first refit the ratio is `≤ 1/32 = 0.031`. The row threshold is `2δ = 0.2` at every test's `delta: 0.1`. It passes forever, for any input. |
| cumulative ÷ cumulative trials | **cannot pass** | the clean run feeds `observation: 1.0 + rng.normal()` (`tests/…:361`), so `location → 1.0` while `half_width → 0`. `location.abs() > half_width` is then true essentially always, giving a rate ≈ `1.0 > 0.2`. |

And there is a third mismatch: the certificate is built at **`alpha = 0.05`** —
`SaturatingEstimator::new(alpha)`, `scale_for(α) = √(2·ln(1/α))`, which is exactly
Thm 5.2's `a² = 2log(1/δ)` — while the row is checked against **`2δ = 0.2`**. The row
is therefore **twice the constant of the theorem it cites**. The reference instrument
`FA3.1` measures this claim at `≤ 0.10`, i.e. `2 × 0.05`.

`location.abs() > half_width` is not a Thm 5.2 violation in any case: Thm 5.2 bounds
`|m̂ − μ|`, and `μ` is not available at runtime.

## 3. Resolution — split-sample self-consistency, same constant `2δ`

This is rung 3: implement what the mathematics requires. The event must be
computable, and the constant must not move.

**Audit, on each refit where `n ≥ 64`:**

1. Split the window into two disjoint halves `H₁, H₂`, each `≥ MIN_SAMPLES = 32`.
2. Fit each half with an estimator constructed at level **`δ/2`** —
   `SaturatingEstimator::new(self.delta / 2.0)`. `δ` already exists in
   `EngineConfig`; `new` already exists. **No new parameter.**
3. Count a **violation** iff `|m̂₁ − m̂₂| > h₁ + h₂`.
4. Count a **trial** for every audit performed.

**Why the constant is exactly `2δ`:** Thm 5.2 at level `d = δ/2` gives
`P(|m̂ᵢ − μ| ≥ hᵢ) ≤ 2d = δ` for each half. If both intervals cover `μ`, then
`|m̂₁ − m̂₂| ≤ |m̂₁ − μ| + |m̂₂ − μ| ≤ h₁ + h₂`. So a disagreement implies at least
one half failed, and by the union bound — which needs no independence —

```
P(violation) ≤ P(fail H₁) + P(fail H₂) ≤ δ + δ = 2δ
```

**Exactly the row's existing threshold `2δ`.** Not `4δ`, not `2δ` relaxed. The
theorem's own precondition holds: each half has `m ≥ 32 > 2·ln(2/δ)` and
`m − a² > 0` for `a² = 2ln(2/δ) ≤ 6` at `δ = 0.1`.

Below `n = 64` there is no audit and no trial — Thm 5.2's precondition is not met,
so there is nothing to check. Record skipped audits; do not count them as passing
trials.

**Wire it:**

```rust
// Engine gains the two fields its initializer already names
estimator_violations: usize,     // cumulative violations
estimator_audit_trials: usize,   // cumulative audits performed

// Telemetry
estimator_violations: self.estimator_violations,   // was: per-epoch 0/1
estimator_samples:    self.estimator_audit_trials, // was: self.samples.len()
```

`is_conformant()` and the `row_estimator_violations` test keep their exact form —
`violations / samples <= 2 * delta` — because that form was right; only its inputs
were wrong.

**Cost, reported honestly:** two fits per audit instead of one, audits every 100
epochs. A10's class `O(K + n log(1/ε))` is unchanged, but the counted
`estimator_sample_visits` on refit epochs roughly doubles — re-measure it and paste
the new number. Do not leave the old count in the report.

**If the measured rate exceeds `2δ`**, that is a genuine finding: escalate with the
component, the item, the measured value and a reproducer. Do not adjust the
threshold.

## 4. Format scope — §4 is unsatisfiable as written

`META_COGNITION_HARNESS.md` §4 line 307 requires `cargo fmt --check` clean. That is
workspace-wide, and the workspace is:

```toml
[package] name = "soul-model"
[workspace] members = ["Perception/Text"]
```

`Perception/Text` is owned by **no** component prompt — Law 1 gives every agent
`src/meta_cognition/**` and its own test file, nothing else. So §4 currently demands
an edit that Law 1 forbids every agent from making. That is the same defect class as
G4.5: a gate no conforming implementation can pass.

**Decision:** §4's format and clippy lines are scoped to the package the harness
governs:

```sh
cargo fmt --check --package soul-model
cargo clippy --package soul-model --all-targets -- -D warnings
```

`soul-model` contains all ten components and every test the harness names, and you
have measured it clean. This is a **scope correction, not a threshold change** — no
tolerance moves. Report `Perception/Text` as out of harness scope in
`rust_conformance.md`, the same way you would report anything else you may not touch.

## 5. Sequence

1. **PR A, immediately — unblocks C3b.** Delete `engine.rs:159–160`. They are
   initializers for fields that do not exist and that nothing reads; nothing else in
   the file changes. The crate compiles. Open it, merge it, and tell the C3b agent —
   it has been waiting on exactly this and has gates it could not run.
   *State plainly in the body that PR A is the compile unblock and that A6 remains
   open pending PR B.*
2. **PR B — the row.** Implement §3, apply §4's scope, re-run **A1 through A12**
   plus fmt, clippy and the two Python audits, and rewrite `rust_conformance.md`
   with measured values. A6 does not pass until the row is a real rate.
3. Sign off **CONFORMANT**, or **BLOCKED** naming the component and item.

## 6. Standing rules

- **A gate nobody can satisfy is a specification defect** — but so is a gate nobody
  can *fail*. Both are Law 4. Check which one you have before you touch either the
  code or the threshold.
- **A row whose inputs do not match its theorem is not implemented.** The check
  expression being right is not the same as the numbers feeding it being right.
- You escalated correctly twice now. Keep using the format: component, item,
  measured value, reproducer.
