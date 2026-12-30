# WP-11 — First-Learning Curriculum Orchestrator (V0–V3) + Eval Mode — Agent Harness Prompt

> You are the sole agent responsible for **WP-11** of the vision-perception project. One agent owns one component: you own WP-11 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01…WP-10 signed off. If any prerequisite API differs from §2, file a BLOCKED report (§8) before writing orchestration code.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.8 (authoritative per-frame pseudocode incl. TAIL — implement its order literally), §7.2 (phase table), §7.2.1 (estimators + availability), §7.3 (status/overlay lifetimes), §5.4 (reset schema + hold semantics), §8.4 (eval algorithm), §5.3 (READY freeze + Prop. 2).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-11 contract (line 127).
3. Every stage module you compose: `ingest.rs ring.rs dcn.rs encoder.rs vq.rs markov.rs stats.rs gate.rs adapter.rs` (WP-02…10 outputs — your imports must match their public APIs exactly).

## 1. Mission & boundaries

**Mission:** implement the orchestrator: own all stage instances + pipeline state (counters, estimator rings, timestamps, overlays, caches), execute §4.8's per-frame order (TAIL included), run the V0→V3 curriculum, the reset handshake, status derivation, and the §8.4 frozen-model evaluation.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/pipeline.rs` (replace the WP-01 stub wholesale). This includes the public test-support constructors in §2 (WP-12 depends on them).

**OUT of scope:** stage internals (WP-02…10 — call only their public APIs), persistence encoding (WP-13 — expose state accessors, §2), fixture generation (WP-14), HQ measurement (WP-12 — you provide the pipeline + `run_eval`; they measure).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. Deterministic fixed order; sink emission order per §4.8 (token event before any ready event of the same frame).

**Exact behavior (PAPER §4.8/§7.2/§7.3/§5.4/§8.4 win on conflict):**

- `pub struct VisionPipeline` owning: `cfg`, `ingest: IngestGate`, `ring: RingBuffer`, `encoder: Encoder`, `codebook: Codebook`, `markov: MarkovPredictor`, `stats: ResidualStats`, `gate: LearningGate`, estimator rings (`distortion: Ring<f64> cap 1000`, `surprisal: Ring<f64> cap 1000`, `admissions: Ring<u8> cap 2000` — private ring type in this file with fill counts), `phase: VisionPhase`, `overlay_flags: u16`, `version: u64`, `reset_count: u64`, `reset_unacked: bool`, `next_frame_id: u64`, `tau_last_valid: Option<u64>`, `tau_last_eligible: Option<u64>`, `valid_in_phase: u64`, `eligible_in_phase: u64`, `eligible_total: u64`, `admitted_total: u64`, `scored_in_v2: u64`, `v0_hold_count: u64`, `z_prev: Option<usize>`, `h_prev: Option<Vec<f64>>`, `sink: Option<Box<dyn VisionObservationSink>>`, test flags (§below), eval flag (§below).
- Constructor: `pub fn new(cfg: VisionConfig) -> Self` (boot state: phase V0, `reset_count=0`, `version=1`? — read §5.1/§5.4 for initial version value and follow it; gate/encoder/codebook constructed with `reset_count`).
- Per-frame: `pub fn on_frame(&mut self, frame: VisionFrame) -> VisionTokenEvent` executing §4.8 steps 1–11 + TAIL **literally** (shared TAIL from every outcome; normal-exit-before-cap precedence; ≤1 transition/frame; RESETHOLD freeze: timestamp bookkeeping only, `valid_in_phase` NOT incremented; counters/rings per steps 5c/6/11 incl. `scored` predicate `phase==V2 ∧ z_prev existed` → surprisal ring push + `scored_in_v2 += 1`; distortion record iff V1; admission ring push iff V2/V3). Emit token event via adapter (+sink), emit ready event via sink iff `(status, phase, overlay_flags)` changed in TAIL.
- Phase exits (§7.2/§7.2.1): normal criteria (V1: `eligible≥1000 ∧ U≥0.75 ∧ plateau`; V2: `eligible≥2000 ∧ scored≥1000 ∧ ΔS≥0.35·ln V`) before caps (eligible caps 600/3000/3000; valid caps `cap_mult×`); V0 K=0 hold (reset `eligible_in_V0/valid_in_phase` only, `v0_hold_count+=1`, spawn state untouched); V1-exit invariant call on either path; overlay set/clear per §7.3 lifetimes (CAP_V0 clears at any V1 exit; CAP_V1 at any V2 exit; CAP_V2 marker at V2 cap exit, clears in V3 when `ρ̂` defined+in-band, never withholds); `RHO_BAND` evaluate at V2 exit iff `ρ̂` defined (admission ring full) and per eligible V3 frame once defined; READY freeze on entering V3 (from then: no encoder/codebook/stats/mutation calls — §5.3; Markov + gate updates continue per phase table).
- Status: `pub fn status(&self) -> VisionStatus` deriving §7.3 precedence (RESET > DEGRADED(withholding set) > phase status). `pub fn phase()`, `pub fn overlay_flags()`, `pub fn version()`, `pub fn reset_count()` accessors.
- Reset: `pub fn request_reset(&mut self)` (§5.4 items 1–5 atomically; second call while unacked ⇒ no-op returning `Err(StreamStateInvalid)` — signature `-> Result<(), VisionError>`), `pub fn acknowledge_reset(&mut self, version: u64) -> Result<(), VisionError>` (stale ⇒ `StreamStateInvalid`; on success `reset_unacked=false` + ready event). Sink registration: `pub fn register_sink(&mut self, sink: Box<dyn VisionObservationSink>)`.
- Eval (§8.4): `pub enum EvalMode { Bucket, Bypass }`; `pub fn run_eval(&self, frames: impl IntoIterator<Item = VisionFrame>, mode: EvalMode) -> Vec<VisionTokenEvent>` — implementation per §8.4's view mechanics: snapshot = `self.state_view()` (below); scratch = `VisionPipeline::new(cfg)` + `restore_state(snapshot)`; set internal `eval_mode: Option<EvalMode>` on the scratch; drive `on_frame`-equivalent semantics with eval overrides: reported phase V3 for `abstain_reason`, stats updates suppressed, step-10 cache + step-8 `c_t` run, `τ`/`b` frozen (bucket mode: admit ⟺ `φ ≥ τ_snap ∧ b_snap ≥ 1`; bypass: unconditional), no phase transitions/ready events, pass-local `frame_id` from 0, `admitted_to_learning=false` always. `&self` must be bitwise unmutated — scratch-only mutation (no WP-13 dependency: your DAG edges are WP-01…WP-10 only). Captures (a)/(b) (§8.4) are call-sites: the caller invokes `run_eval` on the operational pipeline at READY or at end-of-train — "the snapshot" is simply `self` at that moment; document this mapping in module docs.
- Test-support constructors (public, documented, for WP-12 controls):
  - `pub fn new_test_static_decay(cfg: VisionConfig) -> Self` — StaticDecay configuration (§9.3a): encoder frozen at `W_0` (learn never called), spawning disabled after slot 0 (your V0 branch checks this flag: still consume the spawn draw per eligible frame, but skip seeding beyond the first), Markov/gate learning disabled (bypass recording), **statistics updated on every valid frame** (your step 4 already does this in V0 — the flag must keep it in effect for this test pipeline regardless of phase; document precisely how you implement §9.3a semantics without touching WP-05).
  - `pub fn new_test_bypass(cfg: VisionConfig) -> Self` — permanent bypass mode (for control arms that need `g_t` recording without bucket governance).
  These flags must be unreachable in production `new()` and documented as test-support.
- State-transfer surface (**defined HERE, WP-11-owned**; WP-13 and your own eval consume exactly this — nobody invents a second surface): `pub struct PipelineState` carrying every persisted field group as plain owned values EXCEPT config (config is supplied live at restore): stage states (`w/p/mu/var/w0_stream_state`, codebook slots + spawn state + residual cache, Markov entries/rho/wsum/counts, residual stats, gate `b/τ/c`, ingest `prev_arrived`, ring-buffer slots), estimator rings + fills, all counters, timestamps (`τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible`), `phase/overlay_flags/version/reset_count/reset_unacked/next_frame_id`, caches `h_prev`/`z_prev` (with existence), `scored_in_v2`. Derive `Clone + PartialEq` (PartialEq powers WP-12/eval invariance tests; reachable states never contain NaN). Methods: `pub fn state_view(&self) -> PipelineState`, `pub fn restore_state(&mut self, s: PipelineState)`, plus read-only stage accessors `encoder()`, `codebook()`, `markov()`, `stats()`, `gate()`, `ingest()`, `ring()` for WP-13's writer. WP-13 (same wave) parses bytes *into* a `PipelineState` and calls `restore_state`; it never touches your private fields.

## 3. Deliverables

`src/pipeline.rs` complete: `VisionPipeline`, `EvalMode`, `PipelineState`, estimator rings (private), all methods above, full docs, unit tests in-file.

## 4. Build order

1. State + constructor + accessors.
2. `on_frame` steps 1–11 without TAIL transitions (single-phase V0 behavior) + tests.
3. TAIL: exits/caps/hold/overlay/status + tests.
4. Reset/ack + sink emission + tests.
5. Eval mode + test-support constructors + tests. Gate (§6), report (§8).

## 5. Mandatory tests

- **Determinism:** same synthetic stream twice → identical event streams (all fields).
- **V0 hold:** all-zero frames (BelowNormFloor forever) → stays V0, `v0_hold_count` increments per 2400 valid, status DEGRADED via overlay, no panic; then eligible frames arrive → seeding proceeds (slot 0 on first eligible).
- **Phase walk (small-dim cfg):** alternating checkerboard/gradient frames (cheap dims, e.g. 16×16) → reaches V1; continue → reaches READY **by cap path at the latest** (assert phase V3 within caps; record/report which path — do not weaken §7.2 criteria to force normal exit).
- **Reset handshake:** mid-V1 `request_reset` → RESET status, ResetHold events with frozen counters during hold, stale ack rejected, correct ack → NOT_READY V0, `version` incremented, `next_frame_id` monotonic across reset.
- **Estimator units (via pipeline hooks/small runs):** two-sided plateau cases (rising ⇒ no V1 normal exit — construct via distortion-ring… if direct construction is impractical through frames, test your ring/plateau helper fn directly with synthetic value sequences incl. zero→positive ⇒ false, equal ⇒ true); scored predicate: invalid frame breaks scored chain (assert `scored_in_v2` increments only on scored transitions in a scripted V2-entry scenario — reaching V2 in-test may use cap path).
- **Caps:** valid-cap-only stream (all BelowNormFloor after V1 entry via test cfg/dims) still exits V1/V2 by valid caps (bounded frames), overlays set then cleared per §7.3.
- **Eval:** `state_view()` before vs after `run_eval` compares equal (PartialEq) — operational state untouched; HQ-7-style replay: capture `state_view()` at READY, replay post-READY frames operationally vs via `run_eval` → identical token streams (pass-local `frame_id`s aside); bucket vs bypass modes differ only in admission fields.
- **StaticDecay hook:** `new_test_static_decay` on constant frame ×30000 (small dims ok — use cfg override dims to keep runtime sane, document): token becomes ABSTAIN by crossing ≤30000 with no eligible frame after.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. §5 hold/reset/eval suites
- [ ] §4.8 order literal (TAIL shared; token-before-ready emission); READY freeze bitwise (no mutating stage calls in V3 except Markov/gate-per-table)
- [ ] Premature-return paths: none (every outcome reaches TAIL — audit your `on_frame` returns)
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/pipeline.rs`
- [ ] `git status` shows only `src/pipeline.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: internal counter/ring representations, test stream constructions. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.8 pseudocode vs §7.2 table conflict observably (quote both); (b) a prerequisite WP's API differs from §2 (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry — candidates: eval scratch-restore mechanics, StaticDecay flag mechanics. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts (state actual phase-exit paths observed); gate checklist; decisions log; WP-13 surface coordination note. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/pipeline.rs`. No stage-internal reimplementation (call WP-02…10 APIs). No weakening of §7.2 criteria to make tests pass. No network. Test-support constructors must not alter production `new()` behavior.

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
