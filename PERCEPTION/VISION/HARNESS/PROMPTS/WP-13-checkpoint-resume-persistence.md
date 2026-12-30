# WP-13 — Vision State Persistence / Checkpoint–Resume — Agent Harness Prompt

> You are the sole agent responsible for **WP-13** of the vision-perception project. One agent owns one component: you own WP-13 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01…WP-10 signed off (you serialize their state). WP-11 lands in the same wave 6 and **defines** the state-transfer surface you consume — `PipelineState` + `VisionPipeline::state_view()`/`restore_state()` in `pipeline.rs` (WP-11 prompt §2). If that surface is absent or lacks a field your layout needs at your gate time, BLOCKED report (§8) — do not invent a parallel surface or edit `pipeline.rs` beyond §7.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §6 (per-field byte table — your layout is normative there; total 946,878 B), §5.4 persistence paragraph, §4.1 validation rule, §7.3 (persisted fields).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-13 contract (line 143).
3. `src/memory/format.rs` (repo FNV-1a64 convention: offset/prime/vectors — match it exactly), `SPECS/UNIFIED_DESIGN.md` §6 (whole-mind checkpoint precedent).
4. Stage modules as landed: `encoder.rs codebook(vq).rs markov.rs stats.rs gate.rs ingest.rs ring.rs pipeline.rs adapter.rs` + `config.rs` (field declaration order matters — §2).

## 1. Mission & boundaries

**Mission:** implement `VISION-CHK-v1`: deterministic big-endian save/restore of the *entire* pipeline state (all §6 fields) with FNV-1a64 integrity and the 5-step resume validation order — exact continuation guaranteed.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/persistence.rs` (replace the WP-01 stub wholesale). One pre-authorized micro-amendment is defined in §7 (ingest setter) — use it only if needed, flagged in your report.

**OUT of scope:** stage algorithms, pipeline behavior, config semantics (WP-01), file I/O (you produce/consume byte vectors; callers own storage).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. No `unsafe` transmutes — hand-rolled big-endian encode/decode via `to_be_bytes`/`from_be_bytes` on slices with checked cursor bounds.

**Byte layout (exactly PAPER §6 table order; all integers/floats big-endian):**

Header (48 B): `schema_version: u32 = 1`, then 11 dims as `u32` in §6 order: `H, W_px, C, p_patch, D, V, M, G, k_max, B_ring, W_win`.
Config mutable group (224 B): the 28 mutable fields in **WP-01 `VisionConfig` declaration order** (read `config.rs`; document the resulting offset map in module docs). Immutable dims are *not* repeated here (header carries them).
Ring (786,688 B): 16 slots, oldest→newest: `τ_t u64, frame_id u64, P·C f32` each.
Encoder/stats (784 B group): `W` (`D·M` f64), `p` (`D`), `μ_W` (`D`), `σ²_W` (`D`), `μ_r` (f64), `σ²_r` (f64).
Codebook (34,368 B): per slot `state u8, c_k (D f64), m_k (D f64), n_k f64, usage_k u64, generation_k u64` ×`V`.
Residual cache (273 B): `present u8, h_best (D f64), r_best f64, frame_id_best u64`.
Caches (262 B): `h_prev` (`exists u8` + `D` f64 — always write all D values, zero-filled when absent), `z_prev` (`exists u8` + token `u32`, 0 when absent).
Markov (≤7,744 B): per source: `count u8, ρ_i f64, W_i f64, N_i u64`, then `count` × (`dest u32, w f64`).
LIG (24 B): `b, τ, c_t` (f64 ×3).
Rings (18,012 B): distortion `1000×f64 + fill u32`; surprisal `1000×f64 + fill u32`; admissions `2000×u8 + fill u32` (ring slots written in slot order, not temporal — fill count disambiguates; WP-11 ring semantics must match: slots are overwritten cyclically, contents order = slot order).
Counters/flags (96 B): `next_frame_id u64, version u64, reset_count u64, v0_hold_count u64, valid_in_phase u64, eligible_in_phase u64, v1_admitted u64, scored_in_v2 u64, arrived_total u64, eligible_total u64, admitted_total u64, codes_seeded u32, phase u8, overlay_flags u16, reset_unacked u8`. (`arrived_total` must equal `next_frame_id` at save — single source of truth; on load assert equality else `PersistenceCorrupt`.)
Timestamps (27 B): `τ_prev_arrived`, `τ_last_valid`, `τ_last_eligible` — each `tag u8 (0/1) + value u64` (value written even when tag=0, as 0).
RNG (16 B): spawn-stream state `u64` (from codebook), W0-stream state `u64` (see below).
Trailer (8 B): FNV-1a64 over **all preceding bytes**, big-endian `u64`. FNV-1a64: offset `0xcbf29ce484222325`, prime `0x100000001b3`, per byte `h = (h ^ byte) * prime` wrapping. Vectors: `""→0xcbf29ce484222325`, `"a"→0xaf63dc4c8601ec8c`, `"foobar"→0x85944171f73967e8`.

**Public API (WP-12 resume tests consume this; WP-11 eval does NOT — eval snapshots are WP-11-internal `PipelineState` views per §8.4: no bytes, no WP-13 edge):**

- `pub fn fnv1a64(data: &[u8]) -> u64`
- `pub fn to_bytes(pipeline: &VisionPipeline) -> Vec<u8>`
- `pub fn from_bytes(bytes: &[u8], cfg: &VisionConfig, allow_config_change: bool) -> Result<VisionPipeline, VisionError>`
- `from_bytes` implementation: parse bytes into WP-11's `PipelineState` (imported type; fill it field-for-field from the §2 layout — rings in slot order + fill counts, caches as `Option<_>`), construct `VisionPipeline::new(live_cfg)`, apply the step-5 mutable-config group, then call `restore_state(state)`. You never touch pipeline private fields. If `PipelineState` lacks a field your layout needs ⇒ BLOCKED (quote both) — the lead reconciles; do not edit `pipeline.rs`.
- W0-stream state: WP-05 retains its domain-0 stream and exposes `w0_stream_state()` — persist that value. On load, verify drift: build a fresh `Encoder` from the **persisted** config group (seed + reset_count from the bytes — layout order puts config before RNG fields, so parse it first) and compare its `w0_stream_state()` with the persisted value; mismatch ⇒ `PersistenceCorrupt`. (Using persisted seed matters: live `seed` may legally differ under `allow_config_change`.) Document your method.
- Dynamic size: total length varies only with Markov tracked counts (≤121 B/source). Parser: checked cursor, exact-consumption assert (trailing bytes ⇒ `PersistenceCorrupt`), every length from dims — recompute expected sizes from header dims, never trust payload lengths blindly.

**Resume validation order (every failure: no mutation — `from_bytes` builds a fresh pipeline, so this is structural):**
1. Header `schema_version != 1` ⇒ `PersistenceVersionMismatch { expected_schema: 1, found_schema }`.
2. FNV-1a64 trailer mismatch ⇒ `PersistenceCorrupt`.
3. Header dims vs live `cfg` dims (any of the 11) differ ⇒ `StreamStateInvalid`.
4. Live `cfg.validate()` fails, **or** persisted `‖W‖_F > cfg.W_max` ⇒ `ConfigInvalid`. (‖W‖_F from persisted W bytes, computed in f64.)
5. Apply: mutable config fields from live `cfg` iff `allow_config_change`, else require full config equality (all 28 mutable fields equal; implement field-wise compare via accessors) — inequality with `allow=false` ⇒ `StreamStateInvalid` at this step. Everything else from bytes. RNG states retained from bytes regardless (a live `seed` change affects only future resets/`W_0` redraws — §5.4 semantics).

## 3. Deliverables

`src/persistence.rs` complete: `fnv1a64`, `to_bytes`, `from_bytes`, layout docs with offset map, unit tests in-file.

## 4. Build order

1. FNV + vectors. 2. Writer (`to_bytes`) in §6 order. 3. Reader + validation steps 1–5. 4. `PipelineState` fill mapping + WP-11 `restore_state` wiring. 5. §5 tests, gate (§6), report (§8).

## 5. Mandatory tests

- FNV vectors above (exact `u64` equality).
- **Round-trip structural:** build pipeline (small-dim cfg), drive frames, `to_bytes` → assert length == §6-computed size for the state (compute expected in-test from §2 layout incl. actual Markov counts); `from_bytes` → re-`to_bytes` → **byte-identical**.
- **Continuation equality:** drive N frames, save; restore; drive M more frames on both original and restored → identical event streams (all fields) and identical final checkpoint bytes. Repeat mid-V0, mid-V1, mid-V2 (τ adapting), V3, and **during unacked reset hold** (restore must come back still-holding, counters frozen).
- **Refusals (each asserts error variant + that a pre-existing pipeline is untouched where applicable):** flipped payload byte ⇒ `PersistenceCorrupt`; flipped trailer byte ⇒ `PersistenceCorrupt`; truncated by 1 ⇒ `PersistenceCorrupt`; appended byte ⇒ `PersistenceCorrupt`; `schema_version=2` ⇒ `PersistenceVersionMismatch{1,2}`; live cfg with `V=32` (immutable) ⇒ `StreamStateInvalid`; `allow=false` + changed `η_W` ⇒ `StreamStateInvalid`; `allow=true` + changed `η_W` ⇒ resumes with live `η_W` (assert via behavior/accessor); invalid live cfg (`norm_floor ≤ ε0`) ⇒ `ConfigInvalid` even with `allow=true`; live `W_max` below persisted `‖W‖_F` ⇒ `ConfigInvalid`.
- **Mid-window rings:** save with partially filled rings (fill < capacity, incl. 0) → restore → estimator outputs continue identically (covered by continuation test at V2; assert fills preserved via accessors).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. continuation-equality suite
- [ ] Layout sums to §6 figures at v0 dims (header 48 + config 224 + … = 946,878 B max) — assert in test for a maximal state
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/persistence.rs`; parser panic-free on arbitrary bytes (fuzz-lite: 1000 seeded random byte strings → only `Err`, never panic)
- [ ] `git status` shows only `src/persistence.rs` (+ flagged §7 micro-amendment if used)
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract (+ one pre-authorized micro-amendment)

- Decide yourself: cursor/reader mechanics, byte-offset bookkeeping (document the map), test constructions. **Never stall on minor questions.**
- **Pre-authorized micro-amendment** (lead-approved, flag FIRST in your report): if `IngestGate` lacks a `prev_arrived` setter, add `pub fn set_prev_arrived(&mut self, v: Option<u64>)` to `src/ingest.rs` (one method, no behavior change to existing API). Anything beyond this one ⇒ BLOCKED report.
- STOP + BLOCKED report (§8) for: PAPER §6 layout contradicting §2 arithmetic observably; a stage lacking state accessors/restore beyond the one amendment (quote the gap); config field order unresolvable from WP-01's struct.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER §6 wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short` (micro-amendments called out first if used); test command + counts; byte-layout confirmation (max-size assert); gate checklist; decisions log (W0-state method, config order as found). BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates (no serde/bincode — hand-rolled BE only). No `unsafe`. No edits beyond `src/persistence.rs` + the one flagged micro-amendment. Never mutate on failed validation. No panic on malformed input. No network.
