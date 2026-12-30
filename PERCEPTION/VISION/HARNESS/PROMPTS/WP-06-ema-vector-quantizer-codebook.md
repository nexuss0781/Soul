# WP-06 — EMA Vector Quantizer & Codebook Manager (VP-5) — Agent Harness Prompt

> You are the sole agent responsible for **WP-06** of the vision-perception project. One agent owns one component: you own WP-06 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01, WP-05, WP-08 signed off (`r_t` residual input comes from WP-08 — direct edge, no shortcut). If any prerequisite API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.4 (VP-5 normative: slot state, seeding state, assignment + hysteresis, EMA update, dormancy decay/retirement, residual cache, recycle rule + order, V1-exit invariant, Proposition 1), §7.1 (streaming k-means++ exact probability + draw-consumption rule), §5.1–§5.3 (two-level IDs, slot machine, post-READY freeze), §4.8 steps 5b/5c/9 (where your methods are called).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-06 contract (line 87).
3. `PERCEPTION/VISION/src/types.rs` (`CodeState`, config), `src/rng.rs` (domain-1 stream), `src/stats.rs` (WP-08 `ResidualCache` input shape — residual value + presence only; you own the cache itself).

## 1. Mission & boundaries

**Mission:** implement VP-5: the codebook that turns unit vectors `h_t` into stable discrete token IDs — seeding (V0), assignment with hysteresis, EMA learning + dormancy (V1), residual-cache recycling, and the V1-exit invariant.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/vq.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** encoder (WP-05 — consume `h`), residual computation (WP-08 — consume `r_t: Option<f64>`), phase orchestration (WP-11 calls your methods in §4.8 order), persistence encoding (WP-13 — you expose state, §2).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. `f64` storage; fixed iteration order everywhere (slot index order); no `HashMap` into outputs.

**Exact behavior (PAPER §4.4/§7.1 wins on conflict):**

- State: `pub struct Codebook { slots: Vec<Slot>, seeded: usize, spawn: SplitMix64, v1_admitted: u64, cache: ResidualCache }`; `Slot { state: CodeState, c: Vec<f64>, m: Vec<f64>, n: f64, usage: u64, generation: u64 }` (private fields; public accessors below). `ResidualCache { present: bool, h_best: Vec<f64>, r_best: f64, frame_id_best: u64 }` (private fields + accessors for WP-13).
- Construction/reset: `pub fn new(cfg: &VisionConfig, reset_count: u64) -> Self` (all slots `Unseeded`, zeroed; spawn stream = `SplitMix64::from_seed(stream_seed(cfg.seed, 1, reset_count))`), `pub fn reset(&mut self, cfg, reset_count)` (every slot `Unseeded`/zeroed, `generation += 1` per §5.4, `seeded=0`, `v1_admitted=0`, cache cleared `present=false`, spawn stream recreated).
- Assignment: `pub fn assign(&self, h: &[f64], z_prev: Option<usize>, cfg: &VisionConfig) -> Option<(usize, f64)>` — nearest `Active` prototype by `d² = ‖h − c_k‖²` (return `(z_t, d²_of_chosen)`); hysteresis vs `z_prev` exactly per §4.4 (`δ_h` margin: incumbent kept unless challenger wins by the §4.4 rule — implement the §4.4 form verbatim); `None` iff no `Active` slot (WP-11's NOACTIVE path). Also `pub fn min_distance_sq(&self, h: &[f64]) -> f64` (`d²_max=4.0` when no Active — §7.1).
- V0 seeding (§7.1/§4.8 step 5b): `pub fn maybe_seed_v0(&mut self, h: &[f64], cfg: &VisionConfig) -> bool` — consumes **exactly one** spawn uniform per call (unconditional draw, even when spawning is impossible — WP-11 calls this on every eligible V0 frame); `p_spawn = min(1, d²/d²_max)` with `d²` from `min_distance_sq` **before** any seed this frame; if `u < p_spawn` ∧ ∃ `Unseeded` ∧ `seeded < V`: seed the **lowest-index** `Unseeded` slot to the §4.4 seeding state (`c=h`, `m=(1−γ)·h`… read §4.4 for the exact `m/n` seeding values — Proposition 1's `c = m/n`, `‖c‖=1` must hold), `state=Active`, `seeded += 1`, return `true`.
- Usage: `pub fn record_assignment(&mut self, z: usize, phase: VisionPhase)` — `usage_z += 1` **iff phase ∈ {V1, V2}** (§4.8 step 5c; caller passes phase, you gate).
- Admitted-frame update (§4.8 step 9, V1 only; caller gates): `pub fn on_admitted_v1(&mut self, h: &[f64], z: usize, r_t: Option<f64>, frame_id: u64, cfg: &VisionConfig)` performing, **in this order**: (1) EMA update of slot `z` + dormancy decay of all slots exactly per §4.4 (incl. `Active→Dormant` at `n_k < n_dead` conditions and `Dormant→Retired` rule — §4.4/§5.2 exact); (2) `v1_admitted += 1` (**increment before recycle check**); (3) residual-cache update if `r_t` is `Some`: replace iff `!present ∨ r_t > r_best` (strict; ties keep earlier frame) storing `(h, r_t, frame_id)`; (4) recycle check: iff `v1_admitted ≥ N_warm` ∧ cache `present` ∧ ∃ `Dormant`: reset lowest-index `Dormant` slot to `(m=(1−γ)·h_best, n=1−γ, c=h_best, usage=0, state=Active)` (generation **not** incremented), clear cache (`present=false`).
- V1 exit: `pub fn enforce_v1_exit_invariant(&mut self)` — guarantee ≥1 `Active` slot per §4.4's exact rule (read it; typical form: promote the highest-`n` `Dormant` slot if no `Active` exists). Called by WP-11 on either V1 exit path.
- Accessors for WP-11/WP-13: `slots()`, `codes_seeded()`, `codes_active()`, `v1_admitted()`, `cache()` (+fields), `spawn_state()`/`restore_spawn_state(u64)`, `restore(slots, seeded, v1_admitted, cache, spawn_state)` for WP-13 (length-checked).
- Post-READY freeze is caller policy (WP-11 makes no mutating calls in V3); document it. Your `assign`/`min_distance_sq` are pure reads.

## 3. Deliverables

`src/vq.rs` complete: `Codebook`, `Slot` (accessors), `ResidualCache` (accessors), methods above, full docs, unit tests in-file.

## 4. Build order

1. State + construction/reset.
2. `assign` + hysteresis (+tests).
3. `maybe_seed_v0` + spawn determinism tests.
4. `on_admitted_v1` (EMA/dormancy/cache/recycle in order) + tests.
5. V1-exit invariant + WP-13 surface. Gate (§6), report (§8).

## 5. Mandatory tests

- **Proposition 1:** after seeding and after recycling, for every seeded slot: `‖c_k‖₂ = 1` (±1e-12) and `c_k == m_k/n_k` (±1e-12) whenever `n_k > 0`.
- **Seeding determinism:** `seed=0, reset_count=0`: first eligible frame (any unit `h`) seeds slot 0 (`p_spawn=1` at zero codes); feeding the identical `h` repeatedly never spawns a duplicate (`d²=0 ⇒ p_spawn=0`, seeded count stays 1 over 100 calls); two fresh codebooks fed the same seeded `h` sequence spawn identical slot states (bit-equal `c`).
- **Draw consumption:** exactly one spawn draw per `maybe_seed_v0` call (assert via stream state advancement: after k calls, state equals a manually advanced reference stream by k steps).
- **Assignment/hysteresis:** two Active prototypes; `h` nearer challenger by `< δ_h` margin keeps `z_prev`; by `> δ_h` switches (construct with explicit unit vectors; read §4.4 margin form first).
- **Recycle timing:** with `N_warm` small in test cfg (e.g. 3): no recycle on admitted frames 1–2 even with `Dormant`+cache present; recycle occurs **on** the 3rd admitted frame; recycled slot fields exactly per §2; cache cleared after; generation unchanged by recycle.
- **Dormancy/retirement:** unassigned Active slot decays `n_k` geometrically and transitions per §4.4/§5.2 thresholds; Retired never becomes Active again except reset.
- **V1-exit invariant:** force all slots Dormant/Unseeded mix → after `enforce_v1_exit_invariant`, ≥1 Active.
- **Usage gating:** `record_assignment` increments only in V1/V2 (test all four phases).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. Proposition 1 + recycle timing
- [ ] Increment-before-recycle-check order in `on_admitted_v1`; exactly-one-draw rule in `maybe_seed_v0`
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/vq.rs`
- [ ] `git status` shows only `src/vq.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: internal representation details, test constructions. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.4/§7.1 rules contradict each other on an observable outcome (quote both); (b) WP-01/WP-05/WP-08 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? Take the §4.4-consistent reading, comment `DECISION(lead-review): …`, list in report (the exact hysteresis comparator form is a likely candidate — flag it). PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist; decisions log (esp. hysteresis form + seeding `m/n` values as implemented). BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/vq.rs`. No generation bump on recycle. No spawn draws outside `maybe_seed_v0`. No network.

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
