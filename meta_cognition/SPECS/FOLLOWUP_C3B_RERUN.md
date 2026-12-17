# Follow-up — C3b: the crate unblocks; re-run G4.1–G4.11 and discharge PR #43's limitation

Paste this whole file into the **C3b agent**, once stage 8's PR A has merged.

---

Your report was correct on both counts and you were right to stop where you did.

## 1. What you found, confirmed

`src/meta_cognition/engine.rs:159–160` initialises `estimator_violations` and
`estimator_audit_trials`, fields `Engine` does not declare. I checked the history:
`engine.rs` has **exactly one commit** (`6eaa0db`, PR #41) and it has never compiled.
So the failure you hit is not something your change introduced, and not something you
were permitted to fix — you had the scope boundary exactly right.

Your own work is unaffected and I verified it on the merged tree:

- `tensor/layout.rs` is present; `mps → kernel`, `mps → layout`, `kernel → layout`,
  `layout → types` — **no cycle**, matching the edge set I proved before routing
  this to you.
- The three G4.5 greps are unchanged: root `deny` in `mod.rs`, kernel-only `allow`
  and the single `unsafe {` block in `kernel.rs`.
- `SPEC_05_TENSOR_TEMPO.py` `12/12`.

## 2. What was missing

Nothing in your code. You could not run `G4.1`–`G4.11` through Cargo because the
crate did not build, so PR #43 merged with that limitation recorded. **That
limitation is now to be discharged, not carried.**

Stage 8 has been instructed to open a two-line PR that deletes `engine.rs:159–160`
— the minimal compile unblock, since nothing reads those fields. When it merges:

## 3. What to do

1. Confirm the tree builds: `cargo build` and `cargo test --package soul-model --tests`.
2. **Re-run every gate you own, G4.1 through G4.12**, and paste the measured value
   for each into a follow-up PR body. Include:
   - **G4.12**, the new one — the `tensor/**` module graph over `use` **and**
     `pub use`, accepted as a DAG and rejecting a synthetic cycle.
   - **G4.5's three greps**, verbatim, as you already reported them.
   - `cargo fmt --check --package soul-model` and
     `cargo clippy --package soul-model --all-targets -- -D warnings` — note the
     **`--package soul-model`** scope; `Perception/Text` is outside every component's
     ownership and is no longer part of the harness's format gate.
3. Open `verify(meta-cognition): C3b gates re-run on a compiling tree`, six sections,
   and sign off **CONFORMANT**. PR #43's recorded limitation is closed by this run.

## 4. Do not

- Do not touch `engine.rs`, `telemetry.rs`, or any stage 8 file. The compile fix is
  stage 8's, and the `estimator_violations` row underneath it is a separate stage 8
  item that does not involve `tensor/**`.
- Do not report a gate as passed from an isolated or simulated run. You did the
  right thing reporting them as unrun; now run them.
- Do not widen anything to get a number you want. If a gate fails on a compiling
  tree, that is a real finding: component, item, measured value, reproducer.

## 5. Standing rules

- **Report scope boundaries, do not cross them.** You found a defect outside your
  files and stopped. That is Law 1 working as intended, and it is why the fix went
  to the owner instead of around the rule.
- **A limitation recorded in a PR body is a debt, not a footnote.** It gets
  discharged by a later run that names the same items and passes them.
