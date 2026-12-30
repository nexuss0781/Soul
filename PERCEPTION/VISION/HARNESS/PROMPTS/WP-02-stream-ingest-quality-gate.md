# WP-02 — Stream Ingest & Quality Gate (VP-1) — Agent Harness Prompt

> You are the sole agent responsible for **WP-02** of the vision-perception project. One agent owns one component: you own WP-02 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** WP-01 signed off (types/config/RNG compile). If WP-01's public API is missing or different from §2 below, file a BLOCKED report (§8) — do not invent replacements.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §3.1 (VP-1 role), §4.1 (frame fields/pixel domain), §4.7 (edge-case table — every invalid row), §4.8 step 1 (compare-before-write rule).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-02 contract (line 52).
3. `PERCEPTION/VISION/src/types.rs` + `config.rs` (WP-01 output — your exact input types).
4. `Curriculum.md` §0 (honesty: invalid data must never silently enter learning).

## 1. Mission & boundaries

**Mission:** implement VP-1: decide, for every arrived frame, whether it is structurally valid — exactly per PAPER precedence — and maintain the arrival-timestamp state the whole pipeline depends on.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/ingest.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** DCN/encoder/etc. (later WPs), ring storage mutation (WP-03), any config changes (WP-01), `lib.rs` edits (WP-01 owns it; your module is already declared).

## 2. Technical guide (Rust — mandatory)

Crate rules (same for all WPs): package `vision-perception`, edition 2024, MSRV 1.89, **std only, zero dependencies**, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]` — document every public item. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python anywhere. No `HashMap`-into-outputs, no system time (timestamps come from frames), no `println!` in `src/`.

**Exact behavior (PAPER §4.7/§4.8 wins on conflict):**

- Public API: `pub struct IngestGate { prev_arrived: Option<u64> }` with `pub fn new()`, `pub fn observe(&mut self, frame: &VisionFrame, cfg: &VisionConfig) -> Result<(), AbstainReason>`, `pub fn prev_arrived(&self) -> Option<u64>`, `pub fn clear(&mut self)` (reset path, WP-11 calls it). `observe` returns `Ok(())` iff structurally valid.
- **Validation precedence (first match wins):** `DimensionMismatch` → `NonFinitePixel` → `PixelOutOfRange` → `CorruptFrame` → `FrameGapExceeded`.
  - `DimensionMismatch`: `frame.width != cfg.H_width` or height/channels mismatch config dims, **or** `pixels.len() != width*height*channels` (use checked arithmetic; overflow ⇒ mismatch, never panic).
  - `NonFinitePixel`: any pixel `!is_finite()` (NaN or ±∞).
  - `PixelOutOfRange`: any pixel `< 0.0` or `> 1.0` (bounds inclusive-valid: exactly `0.0`/`1.0` pass).
  - `CorruptFrame`: `prev_arrived` exists and `frame.timestamp_ns < prev`.
  - `FrameGapExceeded`: `prev_arrived` exists and `frame.timestamp_ns - prev > cfg.Δt_max_ns` (equal timestamps are **valid** — monotonicity is non-strict; only `< prev` is corrupt).
- **Compare-before-write (mandatory):** every check reads the *previous* `prev_arrived`; **after** the decision, `prev_arrived := Some(frame.timestamp_ns)` unconditionally — valid, invalid, and hold frames alike (PAPER §4.8 step 1). First frame ever: no monotonic/gap checks possible → passes those two checks.
- The gate is a pure state machine: no allocation per call beyond the returned `Result`; `O(P)` scan for finiteness/range in a single pass (short-circuit on first violation **in precedence order** — note: precedence is by category, so e.g. a NaN later in the array beats an out-of-range earlier value; implement category-ordered checks, not first-bad-pixel).
- `clear()` sets `prev_arrived := None` (used by WP-11 reset; WP-11 decides when).

## 3. Deliverables

`src/ingest.rs` complete: `IngestGate` + `observe`/`prev_arrived`/`clear`, full docs, unit tests in-file.

## 4. Build order

1. Skeleton `IngestGate` + precedence checks.
2. Timestamp state + compare-before-write.
3. §5 tests, then gate (§6), then report (§8).

## 5. Mandatory tests

- Happy path: valid 64×64×3 frame passes; pixels exactly `0.0` and `1.0` pass; equal consecutive timestamps pass.
- Each reason in isolation: wrong dims; wrong `pixels.len()`; one NaN; one `+∞`; one `-0.1`; one `1.1`; decreasing timestamp (`CorruptFrame`); gap `Δt_max+1` (`FrameGapExceeded`); gap exactly `Δt_max` passes.
- Precedence pairs: frame with both NaN and out-of-range → `NonFinitePixel`; both dim-mismatch and NaN → `DimensionMismatch`; both out-of-range and decreasing-τ → `PixelOutOfRange`; gap + NaN → `NonFinitePixel`.
- Compare-before-write: after an invalid frame at τ=100, a valid frame at τ=100 passes monotonicity (prev was updated to 100 despite invalidity); after valid at τ=50 following invalid at τ=100 → `CorruptFrame`.
- First-frame: frame at τ=0 with no prev → valid (no gap/monotonic rejection).
- `clear()`: after clear, a frame with smaller τ than before passes.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check` clean
- [ ] `cargo clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings` clean
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all tests pass (report count), incl. all §5
- [ ] Precedence order exactly as §2 (Dimension → NonFinite → Range → Corrupt → Gap)
- [ ] `[dependencies]` still empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/ingest.rs`
- [ ] `git status` shows only `src/ingest.rs` changed
- [ ] Completion report filed per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: internal scan structure, test tactics, helper functions. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) PAPER contradicts itself on a validation outcome; (b) WP-01 API differs from §2 (quote it); (c) you would need to edit a file you don't own.
- Ambiguous-but-decidable reading? Take it, comment `DECISION(lead-review): …` at the spot, list it in your report. PAPER/ENGINEERING win over this prompt on conflict — follow them and flag drift.

## 8. Report format

Completion: WP id; `git status --short` output; test command + counts; gate checklist ticked; decisions log; anything lead must integrate. BLOCKED: what blocks you, exact file:line quotes, what you tried, what you need. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/ingest.rs`. No panics on malformed input (return reasons; checked arithmetic for lengths). No network.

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
