# WP-01 — Core Types, Config & Error Contracts — Agent Harness Prompt

> You are the sole agent responsible for **WP-01** of the vision-perception project. One agent owns one component: you own WP-01 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §1 (intent/boundaries), §4.1 (all symbols, defaults, domains — lines ~116–178), §4.3 RNG paragraphs (SplitMix64, `stream_seed`, uniforms, test vectors), §8.1 (event field table), §5.4 + §7.3 (event structs).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` §1 (conventions), WP-01 contract (line 41).
3. `Cargo.toml` (repo root, `rust-version = "1.89"`), `active_inference/Cargo.toml` `[lints]` table (mirror it).
4. `Curriculum.md` §0 (honesty contract — you are building measurement-grade foundations).

## 1. Mission & boundaries

**Mission:** create the crate skeleton and lock every shared contract — types, config + validation, errors, deterministic RNG — so all later waves build without ambiguity.

**IN scope (you own ONLY these files):** `PERCEPTION/VISION/Cargo.toml`, `PERCEPTION/VISION/src/lib.rs`, `src/types.rs`, `src/config.rs`, `src/error.rs`, `src/rng.rs`, plus one doc-comment stub file for each future module: `ingest.rs ring.rs dcn.rs encoder.rs vq.rs markov.rs stats.rs gate.rs adapter.rs pipeline.rs persistence.rs sink.rs fixtures.rs` (content: one `//!` line naming the owning WP — this lets the crate compile while later waves are pending; each future WP replaces only its own stub), plus `PERCEPTION/VISION/benches/opcount.rs` (stub `fn main() {}` — WP-12 replaces its body in Wave 7).

**OUT of scope:** any algorithm (ingest/DCN/encoder/VQ/Markov/stats/gate logic), root workspace edits (WP-15), CI edits (WP-15), persistence formats (WP-13 consumes your types later).

## 2. Technical guide (Rust — mandatory)

- Crate: package `vision-perception`, edition **2024**, `rust-version = "1.89"`, **zero external dependencies (std only)**, `[features] fixtures = []` (empty feature; WP-14 fills it later — declare it now so feature-gating compiles). Also declare `[[bench]] name = "opcount" harness = false` (target file stubbed per §1; without the declaration WP-12 could not add the counting binary without editing your manifest).
- Lints (mirror `active_inference`): `unsafe_code = "forbid"`, `missing_docs = "deny"`, `clippy.all = "warn"`. Crate attributes in `lib.rs`: `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, `#![warn(clippy::all)]`.
- `lib.rs` declares **all** modules (including future stubs) so parallel waves never edit it. Nobody else edits `lib.rs` after you.
- Float storage is `f64` everywhere except ring-buffer frames (`f32`, WP-03). No `HashMap` in any output path. No `unsafe`, no threads, no system time, no `println!`/`dbg!` in `src/`.
- Language: Rust only. Python is forbidden anywhere in this project (implementation, scripts, generators).

**Exact contracts to implement (PAPER wins on any conflict):**

- `VisionFrame { timestamp_ns: u64, width: u32, height: u32, channels: u32, pixels: Vec<f32> }` — pixels are normalized floats in `[0,1]` (length `width*height*channels`, checked by WP-02).
- `VisionConfig` — **every §4.1 symbol** with default + `validate() -> Result<(), VisionError>`: dims `H=64, W_px=64, C=3, p_patch=8, D=32, V=64` (derived `P=4096, G=64, M=384` computed, not stored twice — provide accessors); `seed: u64 = 0`; `ε0=1e-4`; `β_w=0.999`; `λ_w=1e-4`; `norm_floor=1e-3`; `W_max=10.0`; `η_p=0.01`; `η_W=0.005`; `γ=0.99`; `n_dead=1e-3`; `N_warm=100`; `δ_h=0.05`; `k_max=8`; `α0=0.1`; `λ=0.999`; `B_ring=16`; `B_cap=200.0`; `ρ*=0.25`; `η_τ=0.01`; `τ_min=0.05, τ_max=0.95`; `β_c=0.95`; `κ=0.5`; weights `w_s=0.35, w_r=0.25, w_I=0.15, w_c=0.25`; `W_win=2000`; `Δt_max_ns=500_000_000`; `guard_ns=60_000_000_000`; `cap_mult=4`.
- Validation domains (full set, §4.1 + validation rule): all dims > 0; `p_patch` divides `H` and `W_px`; `ε0 > 0`; `norm_floor > ε0`; `β_w, β_c, γ, λ ∈ (0,1)` (λ strict); `λ_w, η_W, η_p, η_τ, δ_h ≥ 0`; `W_max > 0`; `α0 > 0`; `n_dead ∈ (0, 1−γ)`; `N_warm ≥ 1`; `k_max < V`; `B_cap ≥ 1`; `ρ* ∈ (0,1]`; `0 ≤ τ_min < τ_max ≤ 1`; `κ ∈ (0,1]`; weights each `≥ 0` and sum `1.0` within `1e-12`; `Δt_max_ns > 0`; `guard_ns > 0`; `cap_mult ≥ 1`; `B_ring ≥ 1`; `W_win ≥ 1`; `seed` unconstrained. Any violation → `ConfigInvalid` naming the field.
- Also provide for WP-13: `same_immutable_group(&self, other) -> bool` over `{H, W_px, C, p_patch, D, V, M, G, k_max, B_ring, W_win}` (derived M/G compared via accessors).
- Enums (exact membership): `AbstainReason { NotReady, ResetHold, BelowNormFloor, CorruptFrame, DimensionMismatch, NonFinitePixel, PixelOutOfRange, FrameGapExceeded }`; `VisionStatus { NOT_READY, CALIBRATING, READY, DEGRADED, RESET }`; `VisionPhase { V0Seed, V1Emerge, V2Calibrate, V3Ready }`; `CodeState { Unseeded, Active, Dormant, Retired }`. All `Copy + Debug + PartialEq + Eq` as applicable.
- Overlay bit constants (`u16`): `STARVE_VALID=1, STARVE_ELIGIBLE=2, CAP_V0=4, CAP_V1=8, CAP_V2=16, RHO_BAND=32` (public consts).
- `VisionTokenEvent` — every §8.1 field with exact types (derive `Clone + Debug + PartialEq` — WP-16's MockSink clones events, WP-12 compares them; same derives for `VisionReadyEvent`/`VisionResetEvent`/`VisionFrame` as fields allow): `frame_id: u64, timestamp_ns: u64, token_id: usize, valid: bool, abstain_reason: Option<AbstainReason>, surprisal: f64, residual_z: f64, epistemic_uncertainty: f64, gate_score: f64, gate_threshold: f64, admitted_to_learning: bool, event_boundary: bool, version: u64`.
- `VisionReadyEvent { status, phase, version, reset_count, codes_seeded, codes_active, overlay_flags, frame_id, timestamp_ns }`; `VisionResetEvent { version, reset_count, frame_id, timestamp_ns }` (types per §5.4/§7.3).
- `VisionError { ConfigInvalid(String), PersistenceCorrupt, PersistenceVersionMismatch { expected_schema: u32, found_schema: u32 }, StreamStateInvalid }` + `Display` + `std::error::Error`.
- RNG (`src/rng.rs` — the ENGINEERING §1 tree omits it; create it, declare `pub mod rng`, and note this in your report as a documented decision): `SplitMix64 { state: u64 }` with `next_u64()` (add `0x9E3779B97F4A7C15`, then finalize `z=(z^(z>>30))*0xBF58476D1CE4E5B9; z=(z^(z>>27))*0x94D049BB133111EB; z^(z>>31)`, all wrapping), free `finalize(z)`, `stream_seed(seed, domain, ctr) = finalize(seed ^ domain*0x9E3779B97F4A7C15 ^ ctr*0xBF58476D1CE4E5B9)` (wrapping), `uniform01(word) = (word >> 11) as f64 * 2^-53`, `next_uniform()` helper, domain consts `0=W0, 1=spawn, 2=shuffle, 16=scene, 17=transform, 18=timing`.

## 3. Deliverables

`Cargo.toml`; `src/lib.rs` (all module decls + crate docs); `types.rs`, `config.rs`, `error.rs`, `rng.rs` (complete); 13 stub module files (one `//!` line each) + `benches/opcount.rs` stub; unit tests inside those files (`#[cfg(test)]`).

## 4. Build order

1. `Cargo.toml` + `lib.rs` skeleton with all stubs → crate compiles empty.
2. `rng.rs` + vector tests (lock determinism first).
3. `config.rs` + validation tests.
4. `types.rs` + `error.rs`.
5. Full gate (§6), then report (§8).

## 5. Mandatory tests

- RNG exact vectors: `stream_seed(0,0,0) == 0`; `stream_seed(0,1,0) == 0xe220a8397b1dcdaf`; `SplitMix64::new(0)` first three `next_u64()` == `0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x6c45d188009454f`; first three spawn uniforms (domain 1, ctr 0) in `[0,1)` and identical across two constructions; `uniform01` mapping at word `0` → `0.0`, word `u64::MAX` → `< 1.0`.
- Config: `VisionConfig::default().validate()` passes; table-driven rejection — one test per violated constraint above (mutate one field per case from a valid base), asserting `ConfigInvalid` and that the message names the field; weight-sum boundary (`1.0 ± 5e-13` passes, `1.0 ± 1e-9` fails — per your implemented tolerance, documented).
- `same_immutable_group`: true for config differing only in mutable fields (e.g. `η_W`), false when any immutable field differs.
- Types: `VisionConfig::default()` accessors return §4.1 values (`P=4096, G=64, M=384`).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check` clean
- [ ] `cargo clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings` clean
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all tests pass (report count)
- [ ] All §5 vectors/assertions pass exactly
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!`/`unimplemented!` in `src/`
- [ ] `git status` shows only your owned files changed/created
- [ ] Completion report filed per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: internal structure, helper functions, test tactics, and any naming the spec does not fix. **Never stall on minor questions; never stop to ask about anything you can resolve from PAPER/ENGINEERING.**
- STOP and file a BLOCKED report (§8) **only** if: (a) PAPER contradicts itself on behavior you must implement; (b) you would need to edit a file you don't own or a frozen file (`src/unified/tool-catalog.json` is untouchable); (c) the spec is genuinely ambiguous between two behaviors with different observable outcomes.
- If PAPER is ambiguous but one reading is consistent with surrounding text, take it, mark the spot with a code comment `DECISION(lead-review): <choice> because <reason>`, and list it in your report.
- On any conflict between this prompt and PAPER/ENGINEERING: **PAPER/ENGINEERING win** — follow them and flag the drift in your report.

## 8. Report format

Completion report (in your final message to the lead): WP id; files created/edited (paste `git status --short` output); test command + pass counts; gate checklist with each box ticked; decisions log (incl. the `rng.rs` module-tree note); anything the lead must integrate later. BLOCKED report: what blocks you, exact quotes (file:line) of the contradiction/missing API, what you tried, what you need decided. A blocker report is a success of honesty, not a failure — a stalled silent agent is the only failure.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside your owned files. No edits to root `Cargo.toml`, `.github/`, `src/unified/`, or any SPEC/HARNESS doc. No stubbing of your own deliverables (stubs are only for *other* WPs' modules, §1). No network calls.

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
