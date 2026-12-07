# Verification & upgrade execution plan

Scope: `ENGINEERING.md` C10 and `paper.md` Appendix A (§A–§M), plus the paper-gap
resolution (Theorems 5/6/8, §10 complexity, transition-update cost) and the
pre-linguistic learning lessons (§L/§M).

- [x] Set up a usable local Rust toolchain and inspect only the interfaces needed for the harness.
- [x] Implement §A–§G numerical theorem regressions with independent reference calculations and explicit tolerances, including counterexamples to over-broad statements.
- [x] Implement §H–§I bounded-work/storage regressions and an opt-in release timing smoke test.
- [x] Implement §J–§K end-to-end test models using the production engine.
- [x] Resolve paper gap 1 — Theorem 5 restated with the habit-compensated precision threshold (counterexample below, guarantee above, uniform-habit corollary, habit-weighted tie limits, concentration identity); code audits `habit_threshold` / `theorem_5_holds` / `concentration_bound_holds`.
- [x] Resolve paper gap 2 — Theorem 6 restated in exact integral form with strictness iff nonzero variance and the Popoviciu–Lipschitz bound; degeneracies asserted.
- [x] Resolve paper gap 3 — Theorem 8 restated as per-event ascent + almost-sure consistency; window monotonicity explicitly disclaimed with the conflicting-history counterexample.
- [x] Resolve paper gap 4 — §H complexity: deterministic per-cycle `CycleWork` bound `W(n)` (`src/work.rs`, `EngineStep.work`), measured ≤ bound and exactly affine across sizes 50–800; wall-clock demoted to opt-in smoke test.
- [x] Resolve gap 5 — transition-update quadratic loop: row-major pre/post passes with dense `scratch_next` lookups (`accumulate_transition_dense`), O(nnz·d) per event.
- [x] Implement §L (reward/punishment) and §M (causality) lessons on the production `Engine` in `tests/verify.rs`, plus runnable `examples/prelinguistic_lessons.rs`; mirror both at fixture level in `verify/verify_engine.py` (§A–§M).
- [x] Keep docs in parity: `paper.md` (Thms 5/6/8/9, §11, Appendix A), `ENGINEERING.md`, `README.md`, `verify/README.md`.
- [x] Make the suite an explicit CI gate; document coverage, assumptions and limitations.
- [x] Run formatting, strict Clippy, full Rust tests, release build, rustdoc, Python reference and the lessons example locally.
- [ ] Verify the new gate on official stable CI after the branch is pushed; a local unofficial compiler cannot establish this result.

## Local validation

- Rust compiler: npm-distributed official-component `@toolchain-bin` 1.99.0 sysroot (rustc/cargo/rustdoc/rustfmt/clippy). CI uses dtolnay/rust-toolchain@stable (official).
- `cargo test --locked`: all suites green (lib + 12 integration suites incl. C10 §A–§M with one deliberately ignored timing smoke).
- Python reference: `python3 verify/verify_engine.py` → ALL VERIFICATIONS COMPLETE (§A–§M).
- Lessons example: `cargo run --release --example prelinguistic_lessons` → both lessons pass with the paper §11 numbers.
- `cargo fmt --all -- --check`, strict all-target Clippy, warning-denying rustdoc and release build all pass locally.
- Passing finite regressions is not proof of AGI production readiness; official CI is the shipping gate.
