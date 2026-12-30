# WP-05 — Online Predictive Linear Encoder (VP-4) — Agent Harness Prompt

> You are the sole agent responsible for **WP-05** of the vision-perception project. One agent owns one component: you own WP-05 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01 + WP-04 signed off. If their public APIs differ from §2, file a BLOCKED report (§8) — do not invent replacements.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.3 (normative: RNG recap, `W_0` init + scale `s_W0`, Welford recursions, forward equations, update equations, Lemmas 2/2′/4 + Corollary statements), §4.1 (dims `D=32, M=384`, `ε0, β_w, λ_w, η_W, η_p, norm_floor, W_max`).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-05 contract (line 77).
3. `PERCEPTION/VISION/src/dcn.rs` (WP-04 output shape `u_t: &[f64]` len `M`), `src/rng.rs` + `src/config.rs` (WP-01).

## 1. Mission & boundaries

**Mission:** implement VP-4: the online predictive linear encoder — state `(W, p, μ_W, σ²_W)`, forward projection to the unit sphere, Welford statistics, and the two learning updates, exactly per §4.3.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/encoder.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** DCN (WP-04 — consume `u_t`), quantization (WP-06), phase policy (WP-11 decides *when* your `update_stats`/`learn` are called — see §2 phase rule), persistence encoding (WP-13 — you expose state slices/restore, §2).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. `f64` throughout; fixed loop order (determinism); no `HashMap` into outputs; no `println!` in `src/`.

**Exact behavior (PAPER §4.3 wins on conflict):**

- State: `Encoder { w: Vec<f64> /* D×M row-major: w[d*M+m] */, p: Vec<f64> /* D */, mu: Vec<f64> /* D */, var: Vec<f64> /* D */ }`.
- Construction/reset: `pub fn new(cfg: &VisionConfig, reset_count: u64) -> Self` and `pub fn reset(&mut self, cfg: &VisionConfig, reset_count: u64)` — draw `W_0` from SplitMix64 stream `stream_seed(cfg.seed, DOMAIN_W0=0, reset_count)`, entries ~ scale `s_W0 = W_max/(2·sqrt(D·M))` via the §4.3 mapping (Gaussian-by-sum-of-12 per §4.3 — read it, do not substitute Box–Muller); `p = 0`, `mu = var = 0`. Accessors `w()`, `p()`, `mu()`, `var()` slices for WP-13. Retain the domain-0 stream in the struct (`w0_stream: SplitMix64`) after the init draws and expose `pub fn w0_stream_state(&self) -> u64` (WP-13 persists/verifies the domain-0 RNG state per PAPER §6).
- Forward (pre-update stats, §4.8 step 3): `z_raw = W·u + p`; `ẑ_d = (z_raw_d − μ_d)/sqrt(σ²_d + ε0)`; `n2 = ‖ẑ‖²`. API: `pub fn forward_into(&self, u: &[f64], z_raw_out: &mut [f64], zhat_out: &mut [f64]) -> bool` returning `‖ẑ‖₂ ≥ norm_floor` (true = eligible-direction exists), plus allocating `pub fn forward(&self, u: &[f64]) -> (Vec<f64>, Vec<f64>, bool)` convenience. `h = ẑ/‖ẑ‖` computed by caller-side helper `pub fn unit_or_none(zhat: &[f64], cfg) -> Option<Vec<f64>>` (return `None` iff norm `< norm_floor`) — WP-11 uses it for the BelowNormFloor dispatch.
- Statistics update (§4.8 step 4; caller gates to V0/V1 valid non-hold frames): `pub fn update_stats(&mut self, z_raw: &[f64], cfg: &VisionConfig)` — West/Welford recursions exactly as §4.3 (decay `β_w` on both moments; `σ²` must stay `≥ 0`; first frame from zero init gives `ẑ = z_raw/sqrt(ε0)` per Lemma 2 — your math must reproduce that).
- Learning updates (§4.8 step 9; caller gates to admitted V1 frames with `h_prev` present): `pub fn learn(&mut self, h_prev: &[f64], h: &[f64], cfg: &VisionConfig)` — `p` update and `W` update from **pre-update snapshots** exactly per §4.3 equations (both updates computed from the same pre-update `(W, p, stats, h, h_prev)`; neither reads the other's result). After the `W` update, project: if `‖W‖_F > W_max`, scale `W *= W_max/‖W‖_F`. Clamp `p` to `[-1,1]^D`. (`λ_w` weight decay applies inside the §4.3 `W` update — read it there.)
- **Phase rule (document in module docs):** this type is phase-agnostic; WP-11 calls `update_stats` only in V0/V1 and `learn` only on admitted V1 frames. In V2/V3 nobody calls either (bitwise freeze follows). Do not add phase logic here.
- Persistence surface for WP-13: `pub fn restore(&mut self, w: &[f64], p: &[f64], mu: &[f64], var: &[f64])` (length-checked debug-assert; WP-13 validates before calling).

## 3. Deliverables

`src/encoder.rs` complete: `Encoder`, forward/stats/learn, accessors/restore, full docs, unit tests in-file.

## 4. Build order

1. State + `W_0` init (+vectors test).
2. Forward + unit helper (+Lemma 2(i)/(ii) tests).
3. `update_stats` (+West property tests).
4. `learn` + projection/clamp (+gradient check).
5. Gate (§6), report (§8).

## 5. Mandatory tests

- **Init vectors:** with `cfg.seed=0, reset_count=0`, first `W` entries match PAPER §4.3 published values (read them there; approx `0.00209, 0.06237, 0.00618, −0.07631…` — assert to the precision §4.3 states, and assert two constructions are bit-identical).
- **Lemma 2(i):** random fixed `u` (seeded in-test via WP-01 RNG), `‖ẑ‖ ≥ norm_floor` ⇒ `unit_or_none` returns `h` with `‖h‖₂ = 1` within `1e-12`.
- **Lemma 2(ii):** craft `u`/`z_raw` with `‖ẑ‖ < norm_floor` (e.g. zero `u` after stats settle to its `z_raw`, or direct state setup) ⇒ `forward_into` returns false and `unit_or_none` returns `None`.
- **West:** 10k seeded random `z_raw` vectors through `update_stats`: every `var_d ≥ 0` always; `mu` converges toward sample mean (loose bound).
- **Gradient check (split):** finite-difference check of the `p` update (full vector) and ≥8 sampled `W` entries against your analytic update direction, ε=1e-6, rel. tol 1e-4 — derive the check from §4.3's stated update equations (if §4.3 defines updates as fixed recurrences rather than gradients of a loss, check the recurrence against a hand-computed 2-step example instead and say so in the test comment).
- **Invariants:** after 500 seeded `learn` calls: `‖W‖_F ≤ W_max + 1e-12` and all `p_d ∈ [-1,1]`; `learn` with `h_prev == h` (perfect prediction) does not NaN.
- **Freeze surface:** `forward` does not mutate state (clone-state compare via accessors before/after).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check` clean
- [ ] `cargo clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings` clean
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. §5 gradient check
- [ ] Pre-update-snapshot semantics in `learn`; projection + clamp invariants hold under test
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/encoder.rs`
- [ ] `git status` shows only `src/encoder.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: scratch/alloc strategy inside `forward`, gradient-check construction, test fixtures. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.3 update equations are contradictory or unimplementable as written (quote them); (b) WP-01/WP-04 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? Take the §4.3-consistent reading, comment `DECISION(lead-review): …`, list in report. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist; gradient-check method note; decisions log. BLOCKED: blocker + file:line quotes + what you tried + what you need. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python (incl. gradient checks — Rust tests or hand derivation). No external crates. No `unsafe`. No edits outside `src/encoder.rs`. No phase logic (WP-11 owns policy). No network.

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
