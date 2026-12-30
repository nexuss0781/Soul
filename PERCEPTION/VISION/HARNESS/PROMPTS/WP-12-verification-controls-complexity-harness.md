# WP-12 — Verification, Control & Complexity Harness — Agent Harness Prompt

> You are the sole agent responsible for **WP-12** of the vision-perception project. One agent owns one component: you own WP-12 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-11, WP-13, WP-14 signed off. If any prerequisite API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §2 (HQ-1…HQ-7 definitions + pass rules), §9.1 (proof-vs-empirical matrix), §9.2 (fixture/splits/transforms exact), §9.3 (controls (a)–(g) exact), §9.4 (HQ-6 method), §9.5 (HQ-7 frozen set F + drift protocol), §7.2.1 (estimators you re-measure).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-12 contract (line 135), §5 (CI strategy).
3. `PERCEPTION/VISION/src/pipeline.rs` (WP-11 API incl. `run_eval`, test constructors), `src/persistence.rs` (WP-13 API), `src/fixtures.rs` (WP-14 generator API), `Curriculum.md` §0 (anti-fake-success — your harness enforces it).

## 1. Mission & boundaries

**Mission:** build `tests/` + `benches/` that *measure* the integrated pipeline honestly: every HQ-1…HQ-7 implemented as specified, controls (a)–(g) executable, budgets enforced, and results reported truthfully (pass **or** fail — never nudged).

**IN scope (you own ONLY these):** `PERCEPTION/VISION/tests/**`, `PERCEPTION/VISION/benches/**`. No `src/` edits — if the pipeline lacks a needed hook beyond WP-11's documented test-support constructors, that's a BLOCKED report, not a workaround edit.

**OUT of scope:** implementing pipeline/stage/fixture/persistence features (WP-11/13/14 own them), CI wiring (WP-15 runs your tests), threshold tuning to pass (forbidden — see §7).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies — including in tests/benches** (no criterion/proptest/rand: hand-roll seeded walks with WP-01 `SplitMix64`). Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` (and `--release` for HQ suites, §6). No Python anywhere (incl. analysis scripts — Rust or hand math; print tables via test output).

**Exact behavior (PAPER §2/§9 wins on conflict):**

- Test layout (suggested): `tests/hq1_jitter.rs`, `hq2_nuisance.rs`, `hq3_mi.rs`, `hq4_util_entropy.rs`, `hq5_predictive.rs`, `hq6_budget.rs` (+ `benches/opcount.rs`), `hq7_freeze.rs`, `controls.rs`, `determinism.rs`, `label_isolation.rs` — you may organize differently if coverage matches §5; report your layout.
- Per-seed protocol exactly: seeds `{1,2,3,4,5}`, train `t∈[0,12600)`, held-out `[12600,18000)` from WP-14; operational eligible ≥60% per split asserted (WP-12 acceptance on produced streams); HQ-1/HQ-2 Wilson CIs (`z=1.959964`, §9.2 formula) per seed; HQ-3/4/5 majority ≥4/5 seeds; HQ-3 MI with the exact James–Stein shrinkage estimator + control-(d) 200-permutation null (190th order statistic, single `domain=2` stream consumed sequentially); HQ-5 `ΔS ≥ 0.35·ln V` on frozen snapshot (capture (b)) + shuffle sanity `ΔS_shuf ≤ 0.05·ln V`; HQ-4 `U` at READY + plug-in entropy/`ln K_seeded`; HQ-7 drift=0 on frozen set F sampled every 500 eligible + trajectory end (exact equality, not statistical).
- Controls (§9.3): (a) StaticDecay via WP-11 `new_test_static_decay` (30000 repeats, Δτ=50ms: ABSTAIN crossing ≤30000, none after); (b) StaticLearning fresh operational pipeline (zero token changes final 5000 — labelled hypothesis: assert and report, on failure report NOT-MASTERED evidence rather than editing the pipeline); (c) token-order shuffle (§7.2.1 estimator reuse); (d) (Z,Y) pairing shuffle null; (e) nuisance arm = HQ-2; (f) jitter arm = HQ-1; (g) burst: READY pipeline + capture-(b) snapshot, then operational continuation on train segment `t∈[9600,12600)` segment-local `τ_p=p·50ms`, burst positions `[1000,1200)` (§9.2 transform): assert `A_seg ≤ B_cap + ρ*·E_seg` and `A_burst ≤ B_cap + ρ*·(E_pre+E_burst)`, report burst admission rate.
- Budgets (§9.4): operation-count via `benches/opcount.rs` (binary target pre-declared by WP-01 as `[[bench]] name = "opcount" harness = false` with a stub `main`; replace the stub body): per-frame FLOP-equivalents from §6 formulas over the actual frame mix of a 2000-frame fixture segment, assert `≤ 2.5e5`; resident footprint assert `≤ 4 MB` computed from the §6 per-field table (946,598 B v0) via your own accounting of produced state (not RSS). Wall-clock p99 reported, not gated.
- Label isolation: permute the `Y_t` channel (fixture API returns it separately) → `VisionTokenEvent` stream bit-identical; API-surface assertion: pipeline constructors/`on_frame` accept frames only (compile-level — demonstrate by the permutation test itself).
- Determinism: two full seeded runs (train+eval) → identical event streams and identical checkpoint bytes (via WP-13).

## 3. Deliverables

`tests/` suite (all files above or equivalent coverage), `benches/opcount.rs` (replacing WP-01's stub), a `RESULTS` summary printed by tests (per-seed HQ table) — no committed result files unless the lead asks; numbers live in test output + your report.

## 4. Build order

1. Harness skeleton: seed loop, train-run helper, eval helper (capture (b) snapshot), metric fns (Wilson, MI, entropy).
2. HQ-7 + determinism + label isolation (exactness suites).
3. HQ-1…HQ-5 measurement suites.
4. Controls (a)–(g).
5. Budgets + opcount. Gate (§6), report (§8) with the full per-seed results table.

## 5. Mandatory tests (coverage checklist — every item must exist)

- [ ] HQ-1 jitter agreement + Wilson lower-bound rule per seed (denominator = valid consecutive pairs, ABSTAIN as value)
- [ ] HQ-2 nuisance flip + Wilson upper-bound rule (capture-(b) snapshot both arms)
- [ ] HQ-3 MI ≥ 0.60·Ĥ(Y) + above control-(d) null, ≥4/5; estimator unit-checked on synthetic confusion tables with hand-computed Î
- [ ] HQ-4 U + normalized entropy, ≥4/5 (K_seeded<2 ⇒ failing case handled per §9.3)
- [ ] HQ-5 ΔS + shuffle sanity, ≥4/5, ≥2000 eligible eval denominator asserted
- [ ] HQ-6 opcount ≤2.5e5/frame + footprint ≤4 MB (§2 bench target)
- [ ] HQ-7 frozen-set drift exactly 0 at sampled checkpoints + eval replay token equality + snapshot-hash invariance
- [ ] Controls (a) StaticDecay, (b) StaticLearning, (c) shuffle estimator, (d) pairing null, (g) burst segment assertions
- [ ] Label-permutation invariance (bit-identical events)
- [ ] Determinism (two runs identical events + checkpoint bytes); resume-equality spot check via WP-13

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` (debug) — infrastructure/exactness suites pass
- [ ] `cargo test --release --manifest-path PERCEPTION/VISION/Cargo.toml` — HQ suites **executed**; per-seed results table in report (pass/fail per HQ rule, honestly)
- [ ] No threshold edited, no seed cherry-picked, no test weakened to pass (diff audit: only `tests/`+`benches/` touched)
- [ ] `[dependencies]` empty; no `unsafe`; no `println!` outside test output; no `todo!`/`#[ignore]` hiding a required §5 item (an `#[ignore]`d HQ needs lead waiver in report)
- [ ] `git status` shows only `tests/**` + `benches/**` changed
- [ ] Completion report per §8 **including the results table** → lead signs: ☐ CONFORMANT

*Sign-off semantics:* CONFORMANT certifies the harness measures correctly and reports truthfully. An HQ that fails on the fixture is reported as failing evidence for the lead/user decision — it is never converted into a pass by this package.

## 7. Autonomy contract

- Decide yourself: test organization, metric implementation details, runtime shortcuts that preserve every §2/§5 assertion (e.g. smaller dims cfg where PAPER allows cfg override — but seed/split/HQ rules themselves are not negotiable).
- Forbidden shortcuts: editing thresholds, dropping seeds, `#[ignore]` without waiver, reimplementing pipeline pieces inside tests to bypass WP-11.
- STOP + BLOCKED report (§8) only if: (a) a prerequisite API (WP-11/13/14) differs from §2 (quote it); (b) PAPER §9 contradicts itself on a measurement rule (quote both); (c) you must edit a file you don't own. A failing HQ metric is **not** a blocker — report it as a finding with numbers.

## 8. Report format

Completion: WP id; `git status --short`; test commands (debug + release) with counts; **per-seed HQ results table** (HQ-1…HQ-7 pass/fail per seed + aggregate rule outcome); control outcomes (a)–(g); budget numbers (ops/frame, footprint B); decisions log; any Cargo.toml integration requests. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall; honest failure >> quiet pass.

## 9. Hard prohibitions

No Python. No external crates (incl. dev-dependencies). No `unsafe`. No edits outside `tests/**` + `benches/**`. No threshold/seed tampering. No hiding failures. No network.

**Network-scope clarification (lead amendment):** the §9 prohibition above bans network use in code, tests, and shipped artifacts. The sole permitted network operations are the TOOLCHAIN.md bootstrap (§10.1) and git push / `gh` PR-check operations (§10.3). All other network use remains prohibited.

## 10. Local verification & GitHub CI evidence gate (mandatory — completes §6)

Your §6 checklist is necessary but not sufficient. Sign-off evidence = **locally green on the pinned temporary toolchain, then GitHub CI green on your pushed commit**. Local-only green does not complete your gate.

**1. Temporary toolchain (create once under `/tmp/rust-toolchain`, reuse):** verify with rustc/cargo **1.99.0**, rustfmt **1.10.0**, Clippy **0.1.99**:

```bash
export RUSTUP_HOME=/tmp/rust-toolchain/rustup
export CARGO_HOME=/tmp/rust-toolchain/cargo
export PATH="/tmp/rust-toolchain/cargo/bin:$PATH"
if ! cargo +1.99.0 --version >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none
  rustup toolchain install 1.99.0 --profile minimal --component rustfmt,clippy
fi
cargo +1.99.0 --version && rustc +1.99.0 --version && rustfmt +1.99.0 --version && cargo +1.99.0 clippy --version
```

If any printed version differs from the pinned set (cargo/rustc 1.99.0, rustfmt 1.10.0, Clippy 0.1.99), STOP and file a BLOCKED report (§8) — do not substitute another toolchain, and do not use a system/default toolchain for gate evidence.

**2. Local gate (all must pass; run from repo root):**

```bash
cargo +1.99.0 test --offline --test meta_cognition_c9_effort -- --nocapture
cargo +1.99.0 test --manifest-path PERCEPTION/VISION/Cargo.toml
cargo +1.99.0 test --release --manifest-path PERCEPTION/VISION/Cargo.toml
cargo +1.99.0 clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings
cargo +1.99.0 fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check
```

The first command is the repo-root `soul-model` regression sentinel — you own no `soul-model` files; a failure there is a BLOCKED report with the output attached, never a fix outside your owned files.

**3. GitHub CI gate (only after local green):** push your branch; open a PR against `main` if none exists for it (reuse your wave's PR if the lead opened one). Watch the checks: `gh pr checks <PR-number> --watch`. On any failure: read the CI log, fix **only within your owned files**, commit, push, re-watch — iterate until every check on the PR is green. Do not merge your own PR unless the lead explicitly instructs it.

**4. Evidence rule:** your §8 completion report must include (a) the local results on the pinned `/tmp/rust-toolchain` toolchain and (b) the PR URL + final CI status (all checks green, with run URL). Until WP-15 lands the `vision-perception` CI job, "CI green" means every check that exists on your PR is green and no pre-existing check regressed; after WP-15, the `vision-perception` job must be green too. No CI evidence ⇒ no SIGN OFF: CONFORMANT.
