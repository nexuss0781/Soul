# WP-03 — Bounded Temporal Ring Buffer (VP-2) — Agent Harness Prompt

> You are the sole agent responsible for **WP-03** of the vision-perception project. One agent owns one component: you own WP-03 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** WP-01 signed off. If WP-01's public API differs from §2, file a BLOCKED report (§8) — do not invent replacements.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §3.1 (VP-2 role), §4.1 (`B_ring=16`, frame storage `f32`), §6 VP-2 row (memory formula `B_ring·(P·C·4+16)`), §5.4 item 4 (reset clears ring).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-03 contract (line 60), §1 module tree (`ring.rs`).
3. `PERCEPTION/VISION/src/types.rs` + `config.rs` (WP-01 `VisionFrame`, `B_ring`).
4. `PERCEPTION/VISION/src/ingest.rs` if WP-02 has landed (frame validity is WP-02's job — you store, you don't validate; see §2).

## 1. Mission & boundaries

**Mission:** implement VP-2: a fixed-capacity ring holding the most recent `B_ring` raw frames (pixels + timestamp + frame_id metadata) in bounded, preallocated memory.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/ring.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** validation (WP-02 — you store whatever WP-11 hands you post-validation), DCN (WP-04), persistence of ring contents (WP-13 serializes your slots via your public accessors), `lib.rs`/Cargo edits.

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)` — document every public item. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. No per-push allocation after construction.

**Exact behavior (PAPER §6/WP-03 wins on conflict):**

- Storage: `Vec<f32>` pixel arena of `B_ring * P * C` floats (`P=Cfg dims product`, 4096·3 at v0) + per-slot metadata arrays (`timestamp_ns: u64`, `frame_id: u64`) — logical size `B_ring·(P·C·4 + 16)` bytes (v0: 786,688 B). Allocate once in `new(cfg)`; `push` copies pixels in, never reallocates.
- Public API:
  - `pub struct RingBuffer` + `pub fn new(cfg: &VisionConfig) -> Self`
  - `pub fn push(&mut self, frame_id: u64, timestamp_ns: u64, pixels: &[f32])` — asserts nothing; if `pixels.len()` ≠ slot capacity, this is a caller bug: document it and debug-assert (WP-11 guarantees WP-02-validated frames).
  - `pub fn len(&self) -> usize`, `pub fn capacity(&self) -> usize`, `pub fn is_full(&self) -> bool`
  - `pub fn latest(&self) -> Option<RingFrame<'_>>` where `RingFrame` exposes `frame_id(), timestamp_ns(), pixels() -> &[f32]`
  - `pub fn iter_oldest_first(&self) -> impl Iterator<Item = RingFrame<'_>>` (zero-copy slice views, oldest→newest)
  - `pub fn clear(&mut self)` (reset: logically empty; slot contents unspecified thereafter)
  - Accessors WP-13 needs: `pub fn slot(&self, index_from_oldest: usize) -> Option<RingFrame<'_>>` (index 0 = oldest retained) — WP-13 serializes slots in this order.
- Semantics: capacity `B_ring` (from cfg, ≥1 per WP-01 validation); push beyond capacity overwrites the oldest slot; `len` saturates at capacity; iteration/len/latest are exact after any push/clear sequence. Empty ring: `latest() == None`, iterator empty, `len()==0` (never panic).

## 3. Deliverables

`src/ring.rs` complete: `RingBuffer`, `RingFrame` view type, full docs, unit tests in-file.

## 4. Build order

1. Storage + constructor (preallocation).
2. push/latest/iter/clear + slot accessor.
3. §5 tests, gate (§6), report (§8).

## 5. Mandatory tests

- Empty: `len()==0`, `latest()==None`, iterator empty, `slot(0)==None`.
- Push 3 distinct frames (tiny config: override dims via custom `VisionConfig` with small `H/W_px/C`, e.g. 2×2×1, `B_ring=4` — construct cfg by mutating defaults then `validate()`): len 1,2,3; `latest` is frame 3 with exact pixels/τ/id; iterator order 1,2,3.
- Wrap: push `B_ring+3` frames → `len()==B_ring`, `is_full()`, iterator yields frames `4..=B_ring+3` in order with correct metadata per slot; `slot(0)` == frame 4.
- `clear()`: after clear, len 0, latest None; subsequent push behaves as first frame.
- No-realloc evidence: after `new`, record `capacity` of internal arena via a test-only accessor OR assert via `std::mem` size accounting in test (document your method; if you expose a `#[cfg(test)]` helper, keep it test-only).
- Pixel fidelity: push pattern `[0.0, 0.25, 0.5, 1.0, …]`, read back bit-equal (`assert_eq` on slices; f32 copies are exact).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check` clean
- [ ] `cargo clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings` clean
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. §5
- [ ] Memory accounting matches §2 formula for the test config (assert/evidence documented)
- [ ] No per-push allocation after construction (evidence per §5); `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/ring.rs`
- [ ] `git status` shows only `src/ring.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: internal arena layout, iterator mechanics, test tactics. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) PAPER/WP-03 contract contradicts §2 on observable behavior; (b) WP-01 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? Take the reading consistent with PAPER §6, comment `DECISION(lead-review): …`, list in report. PAPER/ENGINEERING win on conflict.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist ticked; memory evidence; decisions log. BLOCKED: blocker + file:line quotes + what you tried + what you need. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/ring.rs`. No validation logic (that's WP-02). No unbounded growth. No network.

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
