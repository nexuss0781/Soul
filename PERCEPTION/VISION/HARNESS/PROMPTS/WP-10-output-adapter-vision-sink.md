# WP-10 — Output Adapter (VP-9) — Agent Harness Prompt

> You are the sole agent responsible for **WP-10** of the vision-perception project. One agent owns one component: you own WP-10 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01, WP-06, WP-09 signed off (ENG DAG: WP-10 → WP-01, WP-06, WP-09; Wave 5). You consume their outputs as plain values only — import WP-01 types exclusively, never stage code (see §2). If APIs differ from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §8.1 (event schema + truth table — normative), §8.3 (sink trait ownership + value-passing rule), §4.7 (sentinel values per outcome), §7.3 (status/ready-event fields).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-10 contract (line 119).
3. `PERCEPTION/VISION/src/types.rs` (WP-01 event structs), `src/config.rs` (`V` sentinel derivation).

## 1. Mission & boundaries

**Mission:** implement VP-9: construction of `VisionTokenEvent` / `VisionReadyEvent` / `VisionResetEvent` from plain stage values, and **own the `VisionObservationSink` trait** — the crate's only output seam. Stateless: no pipeline state lives here.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/adapter.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** pipeline orchestration/emission timing (WP-11 calls you), host mapping to `Observation`/`FactoredSpace` (host-owned, §8.2 — never import `active_inference` here or anywhere in this crate), sink implementations (WP-16), `lib.rs`/Cargo edits.

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. **No import of WP-11 (or `pipeline`) — values only; this dissolves the WP-10↔WP-11 cycle by construction.**

**Exact behavior (PAPER §8.1/§8.3 wins on conflict):**

- Trait: `pub trait VisionObservationSink { fn emit(&mut self, event: &VisionTokenEvent); fn on_reset(&mut self, event: &VisionResetEvent) {} fn on_ready(&mut self, event: &VisionReadyEvent) {} }` — default no-ops for `on_reset`/`on_ready`. **Why `on_ready` exists although §8.3 names only `emit`+`on_reset`:** §7.3/§8.1 require `VisionReadyEvent` to be "emitted through the sink" and ENG WP-10 requires this WP to "pass through VisionReadyEvent" — a defaulted third method is the minimal channel. Flag `DECISION(lead-review)` in your report with those quotes. This trait has exactly one defining owner: this file.
- Token-event builder: `pub struct TokenEventInput` (public fields, all plain values): `frame_id: u64, timestamp_ns: u64, token: Option<usize>, valid: bool, abstain_reason: Option<AbstainReason>, surprisal: f64, residual_z: f64, epistemic_uncertainty: f64, gate_score: f64, gate_threshold: f64, admitted_to_learning: bool, event_boundary: bool, version: u64` → `pub fn token_event(input: TokenEventInput, cfg: &VisionConfig) -> VisionTokenEvent` performing exactly one transformation: `token_id = input.token.unwrap_or(cfg.vocab_size())` (ABSTAIN sentinel `= V`); all other fields copied verbatim. Also `pub fn abstain_token(cfg) -> usize` helper (= `V`).
- Ready/reset builders: `pub fn ready_event(status: VisionStatus, phase: VisionPhase, version: u64, reset_count: u64, codes_seeded: u32, codes_active: u32, overlay_flags: u16, frame_id: u64, timestamp_ns: u64) -> VisionReadyEvent` and `pub fn reset_event(version: u64, reset_count: u64, frame_id: u64, timestamp_ns: u64) -> VisionResetEvent` — verbatim field copies (WP-11 supplies values; you enforce nothing semantic beyond types).
- Emission helpers: `pub fn emit_token(sink: &mut dyn VisionObservationSink, event: &VisionTokenEvent)`, `pub fn emit_reset(sink: &mut dyn VisionObservationSink, event: &VisionResetEvent)`, `pub fn emit_ready(sink: &mut dyn VisionObservationSink, event: &VisionReadyEvent)` — thin forwarders to the trait methods (WP-11 calls these; it never calls trait methods directly).
- `event_boundary` computation helper: `pub fn event_boundary(z_prev: Option<usize>, z_t: usize, consistent: bool) -> bool` = eligible ∧ prev existed ∧ `z_t ≠ z_prev` ∧ `consistent` (§8.1) — pure helper WP-11 calls.
- Entropy guard: builder must not "fix" invalid combos silently (e.g. `valid=false` with a token) beyond the `token` sentinel rule above — WP-11 guarantees coherent inputs; document preconditions.

## 3. Deliverables

`src/adapter.rs` complete: trait, inputs/builders/helpers above, full docs, unit tests in-file (incl. a recording mock sink in tests).

## 4. Build order

1. Trait + builders.
2. Boundary helper + emit helpers.
3. §5 truth-table tests, gate (§6), report (§8). In your report, quote §8.3's trait definition verbatim as implemented.

## 5. Mandatory tests

- **Truth table (§8.1), one test per row:** invalid frame → `token_id == V`, reason ∈ invalid set preserved; ResetHold → `V` + `ResetHold`; BelowNormFloor → `V` + reason; no-Active → `V` + `NotReady`; eligible pre-READY → token = `z_t`, reason `NotReady`; eligible V3 → token, reason `None`; (eval-mode row is WP-11's emit path — your builder is shared, test the `None` case here).
- Sentinel: `token: None` ⇒ `token_id == cfg.vocab_size()`; `Some(k)` ⇒ `k` verbatim for `k ∈ {0, V−1}`.
- Mock sink: recording sink receives `emit` calls in order with identical events (compare all fields); `on_reset` default: a sink implementing only `emit` compiles and `emit_reset` is a no-op for it; a sink overriding `on_reset` receives the exact reset event; same pair of checks for `on_ready`/`emit_ready`.
- `event_boundary` helper: all four boolean combinations of (prev exists, token changed, consistent) — only (true,true,true) ⇒ true.
- Ready/reset builders: field-for-field equality with inputs.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. full §8.1 truth table
- [ ] Trait defined **only** here; no `use` of `pipeline`/WP-11 anywhere in the file; no `active_inference` import
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/adapter.rs`
- [ ] `git status` shows only `src/adapter.rs` changed
- [ ] Completion report per §8 (incl. §8.3 trait quote) → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: structuring of inputs, test mocks. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §8.3's trait surface contradicts §7.3's ready-event delivery observably (quote both); (b) WP-01 types differ from §2 (quote them); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; §8.3 trait quote; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/adapter.rs`. Never import `active_inference`, `soul-model`, or `pipeline`. Never write `A/B/C/D/E`. No state, no I/O, no network in this module.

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
