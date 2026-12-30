# WP-14 — Seeded Room-Stream Fixture & Ground-Truth/Eval Generator — Agent Harness Prompt

> You are the sole agent responsible for **WP-14** of the vision-perception project. One agent owns one component: you own WP-14 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** WP-01 signed off (you need only WP-01 types/RNG — Wave 1). If WP-01's API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §9.2 (normative fixture: scene constants, object init draw order, motion/reflection, `Y_t` channel, timing stream, arm transforms, splits, balance ranges), §4.3 (domains 16/17/18 streams).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-14 contract (line 152).
3. `PERCEPTION/VISION/src/types.rs` (`VisionFrame` shape — `pixels: Vec<f32>` normalized `[0,1]`), `src/rng.rs` (WP-01 streams).

## 1. Mission & boundaries

**Mission:** implement the deterministic seeded room generator (feature-gated `fixtures`): scene + moving objects → base frames + `Y_t` labels on a separate channel, timing, and the four transform arms — on-the-fly, byte-stable per seed.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/fixtures.rs` (replace the WP-01 stub wholesale; whole module gated — see §2 feature rule).

**OUT of scope:** pipeline learning/measurement (WP-11/WP-12 consume you), validation (WP-02 — you emit valid frames by construction), `lib.rs`/Cargo edits (the `fixtures` feature was declared by WP-01; if the module declaration needs gating changes, see §7).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` and feature form `--features fixtures`. No Python (incl. generators — Rust only; hashes recorded from your own runs, §5).

**Exact behavior (PAPER §9.2 wins on conflict):**

- Feature gating: wrap **all** public items in `#[cfg(feature = "fixtures")]` so the module compiles empty without the feature (the WP-01 stub declared it ungated; do not edit `lib.rs` — lead may flip the declaration to cfg-gated later; note it in your report).
- Streams: scene RNG = `SplitMix64::from_seed(stream_seed(seed, 16, 0))`, transforms = domain 17 seeded per arm (`stream_seed(seed, 17, arm_id)`), timing = domain 18 (`stream_seed(seed, 18, 0)`) — all draws via WP-01 `uniform01` mapping, consumption order exactly per §9.2.
- Scene (§9.2): wall `(128,128,128)`, floor `(80,80,80)`, boundary row `42 + j` with `j` = first scene-stream draw mapped per §9.2 (`j ∈ {−2,…,2}`); object A red disk `r=5`, Lissajous periods `311/197`, `φ` = second draw; B blue square (pixel-center coverage rule per §9.2); C green bar; init draws in stated order A,B,C with `|v| ≥ 0.3` velocity rejection-redraws; componentwise bbox reflection (`lo=h, hi=64−h`); motion ≤2 px/frame in base generation.
- Labels: `Y_t ∈ {0,1,2,3}` from object A centre `(cx,cy)`: `x<32` left else right; `y<32` top else bottom; `0`=TL, `1`=TR, `2`=BL, `3`=BR (boundary `=32` counts right/bottom) — returned on a **separate channel** (your API returns `(VisionFrame, Y_t)` tuples to the test harness only; the pipeline API takes frames only — never add a label input anywhere).
- Timing: cumulative `τ_t = τ_{t−1} + period_t` from the domain-18 stream exactly per §9.2 (read the period distribution there; τ_0 per §9.2). Timestamps strictly follow the stream (equal allowed only if §9.2 says so).
- Arms (`pub enum Arm { Base=0, Jitter=1, Nuisance=2, Burst=3 }` with `arm_id()`): Base = no per-frame draws (scene+timing only, identical scene init across arms — same seed ⇒ same scene stream prefix). Jitter: per frame `Δx=⌊u·3⌋−1`, `Δy=⌊u·3⌋−1` (that order), zero-fill translate of base bytes. Nuisance: per frame `g=0.75+0.5u`, `b=−0.1+0.2u` (all channels), then per-pixel-channel Gaussian `σ=0.03` Box–Muller (`z0=√(−2·ln(1−u1))·cos(2πu2)`, `z1=√(−2·ln(1−u1))·sin(2πu2)`, pairs from consecutive uniforms in flattened row-major/channel order, odd tail generates a pair and discards second) applied as `x'=clamp(byte/255·g+b,0,1)`, `+σz`, clamp `[0,1]`, byte `⌊x·255+0.5⌋`. Burst: `σ=0.5` noise (same Box–Muller discipline) **only** on frames with segment position `p = t−9600 ∈ [1000,1200)` (i.e. `t∈[10600,10800)`), draws consumed only there, in frame order; other frames are base bytes. Frames emitted as `VisionFrame{pixels: Vec<f32>}` with values `byte/255.0` (after arm quantization to bytes — follow §9.2's byte discipline exactly: transforms operate on bytes, emission converts to f32).
- API: `pub struct RoomFixture` with `pub fn new(seed: u64, arm: Arm) -> Self`, `pub fn next_frame(&mut self) -> (VisionFrame, u8)` (stateful streaming, `O(P)` per frame, no materialized stream), `pub fn frame_id` tracking internally = call counter; plus convenience `pub fn stream(seed, arm) -> impl Iterator<Item=(VisionFrame,u8)>` if natural. Constant `pub const N_STREAM: u64 = 18000`, `TRAIN_END: u64 = 12600`.
- Memory: `O(P)` state (current objects + RNGs); never store the stream.

## 3. Deliverables

`src/fixtures.rs` complete (feature-gated): `Arm`, `RoomFixture`, streaming API, full docs, unit tests in-file (run under `--features fixtures`).

## 4. Build order

1. Scene init (draw order!) + base frames + labels.
2. Timing stream.
3. Arms (jitter → nuisance → burst).
4. §5 tests incl. recorded hashes, gate (§6), report (§8).

## 5. Mandatory tests

- **Determinism:** two fixtures same seed+arm → identical `(pixels, τ, Y)` for first 500 frames (bit-equal f32 via `to_bits`).
- **Recorded hashes:** FNV-1a64 (WP-13's function or local copy in test) over concatenated emitted bytes for seeds 1 and 2, arm Base, first 2000 frames — record constants from your first correct run with a comment pinning them (any later change = spec drift alarm). Also arm-stream separation: Base bytes at seed s equal Jitter's *pre-transform* bases only via scene equality — assert instead: Base vs Jitter differ, Base vs Base equal (above), Nuisance differs from Base on >90% of frames.
- **Scene constants:** frame 0 corner pixels: top-left wall `(128/255)`, bottom-right floor `(80/255)` (within f32 exactness of `byte/255.0`); boundary row within `[40,44]`.
- **Labels:** `Y_t ∈ 0..=3` always; balance over full 18000 for seeds 1..5: each class proportion ∈ `[0.20,0.30]`; per split (train/held-out) ∈ `[0.15,0.35]` (compute in test; 18000×5 frames at 64×64 — keep runtime sane, release profile acceptable here, note if you use `#[ignore]` for debug? No — must run; optimize drawing enough or use smaller cfg? Fixture dims are fixed by §9.2 at 64×64 — generate efficiently (span-fill rows), should be seconds in debug; if too slow, report timings, don't shrink the fixture).
- **Motion/reflection:** object centres (recompute A centre from your state via a test accessor or derive from pixels) stay within `[r, 64−r]`; per-frame centre displacement ≤ 2px + jitter arm offset bounds.
- **Arms discipline:** Jitter: shifted frame equals zero-fill translate of Base at same t (recompute expected in test from Base bytes). Burst: bytes equal Base outside `t∈[10600,10800)`; inside, differ (statistically: >50% pixels differ). Nuisance: per-frame `g,b` recomputation spot-check on frame 0 (replay draws in test).
- **Validity:** every emitted frame passes WP-02 validation against default cfg (import `ingest` in tests — in-crate unit test may use crate modules via `super::super`… if cross-module test access is awkward, assert finiteness/range/length directly and note it).
- **Feature gate:** crate builds/tests with and without `--features fixtures` (both invocations in gate).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean **both** with and without `--features fixtures`
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml --features fixtures` — all pass (report count), incl. determinism/balance/hash suites
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` (no features) — still green (empty module)
- [ ] Draw-order discipline: scene init order A,B,C + rejection rule exactly §9.2 (code-visible; hashes pinned)
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/fixtures.rs`
- [ ] `git status` shows only `src/fixtures.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: drawing implementation (span fills vs per-pixel), state layout, pacing of tests. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §9.2 draw order/distribution contradicts itself observably (quote it); (b) WP-01 RNG/types API differs (quote it); (c) you must edit a file you don't own (incl. `lib.rs` gating — use §2 item-level gating instead and note it).
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER §9.2 wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test commands (both feature modes) + counts + runtimes; recorded hash constants; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/fixtures.rs`. Labels never enter any pipeline-facing API. No materialized 18000-frame storage. No network.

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
