# WP-16 — Host Integration Boundary (Deferred Delivery; Contract Defined) — Agent Harness Prompt

> You are the sole agent responsible for **WP-16** of the vision-perception project. One agent owns one component: you own WP-16 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01 + WP-10 signed off (you import WP-10's trait; you never edit it). If WP-10's trait differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §8.2 (host-owned mapping), §8.3 (boundary contract), §7.3 (status/withholding), §5.4 (reset/ack sequence the host drives).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-16 contract (line 170).
3. `PERCEPTION/VISION/src/adapter.rs` (WP-10 trait — exact signatures), `src/types.rs` (event/status types).
4. `active_inference/src/model/types.rs` (`Observation = usize`) + `factored.rs` (`FactoredSpace::new(Vec<usize>) -> ModelResult<Self>`) — read to quote signatures correctly in docs; **do not import** them (std-only crate law).

## 1. Mission & boundaries

**Mission:** deliver the *contract* for host integration (this docs+mock delivery): a reference/mock sink + host-side mapping contract that a future host-integration WP implements against `UnifiedAgent` — explicitly **without** implementing that runtime integration now.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/sink.rs` (replace the WP-01 stub wholesale): mock sink, a small host-shim struct demonstrating the mapping/withholding/ack logic against plain values, contract documentation, contract tests.

**OUT of scope (hard deferral):** any `UnifiedAgent`/`soul-model`/`active_inference` dependency or code path; editing root workspace or CI (WP-15); implementing learners/passive-perception injection (future WP); `lib.rs`/Cargo edits.

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` (incl. doctests). No Python. This crate **never imports `active_inference`** — host composition is documented, not compiled against the real crate.

**Exact behavior (PAPER §8.2/§8.3 wins on conflict):**

- `pub struct MockSink { tokens: Vec<VisionTokenEvent>, resets: Vec<VisionResetEvent>, readies: Vec<VisionReadyEvent> }` (derive `Clone + Debug + Default` as fields allow; `VisionTokenEvent`/`VisionReadyEvent` are `Clone` per WP-01 §2; if absent, BLOCKED report, do not edit `types.rs`). Impl `VisionObservationSink`: `emit`/`on_reset`/`on_ready` push clones. Accessors: `token_events()`, `reset_events()`, `ready_events()`, `len()`, `clear()`. Also `pub struct CountingSink { emitted: u64, resets: u64, readies: u64 }` minimal variant (no storage) implementing the trait.
- Host shim (plain-values only): `pub struct HostShim` simulating the future host's per-event decisions with **no active-inference types**: input = `&VisionTokenEvent` + current `VisionStatus`; output = `pub enum HostAction { FeedObservation(usize), FeedAbstain, Withhold }` — rules: `status != Ready` ⇒ `Withhold` (host feeds ABSTAIN upstream per §7.3 — model as `FeedAbstain` when status==READY-but-token==ABSTAIN` vs `Withhold` when status≠READY consuming nothing — define precisely per §8.3 in code docs and tests; the distinction: token==`V` with READY ⇒ feed abstain observation index `V`; status≠READY ⇒ withhold entirely this tick); `status==READY ∧ token != V` ⇒ `FeedObservation(token_id)`. Reset: `pub fn on_reset_shim(&mut self, ev: &VisionResetEvent) -> u64` returns the version to acknowledge (records pending ack; mirrors §5.4: host resets its vision-dependent state, then acks — the shim exposes `pending_ack() -> Option<u64>` and `acknowledge()` clearing it; stale-ack rejection lives in WP-11, shim just tracks the latest).
- Factored-space contract (docs only, module documentation): host composes `FactoredSpace::new(vec![V+1, …other modality cardinalities…])` host-side (`V+1 = 65` for vision alone at v0), handling its `Result` in host code; `o_t = event.token_id ∈ 0..=V` always (cardinality-stable invariant). Quote the verified signatures (§0 item 4) with file paths. **No code** referencing `FactoredSpace` compiles in this crate — prose + a non-doctest fenced snippet clearly marked illustrative-host-code is acceptable; a doctest must not import `active_inference`.
- Module docs must state: runtime host integration is deferred to a future WP; this file is the contract + mock; perception never writes `A/B/C/D/E`; the 13 tool schemas are untouched by anything here.

## 3. Deliverables

`src/sink.rs` complete: `MockSink`, `CountingSink`, `HostShim` + `HostAction`, module contract docs, doctests, unit tests in-file.

## 4. Build order

1. Mock/Counting sinks + trait impls.
2. `HostShim` decision logic + ack tracking.
3. Contract docs (§2 doctest for MockSink usage).
4. §5 tests, gate (§6), report (§8).

## 5. Mandatory tests

- MockSink records `emit` sequence field-identical (construct 3 events incl. ABSTAIN sentinel, assert stored equality); `on_reset` and `on_ready` recorded likewise; `CountingSink` counts match all three; `clear()` empties all three vectors.
- HostShim matrix: READY+token ⇒ `FeedObservation(token)`; READY+ABSTAIN-token ⇒ `FeedAbstain`; NOT_READY/CALIBRATING/DEGRADED/RESET ⇒ `Withhold` with a real token present (tokens computed pre-READY are never fed — §7.3); invalid event (`valid=false`) ⇒ never `FeedObservation(token)` regardless of status.
- Ack flow: `on_reset_shim` sets `pending_ack() == Some(version)`; second reset replaces pending with newer version; `acknowledge()` clears; shim never fabricates an ack for a version it did not receive.
- Cardinality invariant: for all shim outputs, fed observation index `∈ 0..=65` at v0 cfg (`V=64`) — property over generated event combos in test.
- Doctest: module example compiles and runs (MockSink + shim feed path) under `cargo test --doc`.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms); `cargo test --doc` green
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. §5 matrix
- [ ] No `active_inference`/`soul-model` import anywhere in the crate (grep proof in report); `[dependencies]` empty
- [ ] Trait imported from WP-10 only (single defining owner intact); no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/sink.rs`
- [ ] `git status` shows only `src/sink.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: shim surface details beyond §2, doc wording, test matrices. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §8.3 contract contradicts §7.3 withholding/status rules observably (quote both); (b) WP-10 trait differs from §2 (quote it); (c) `VisionTokenEvent` lacks `Clone` (quote the type def — lead issues WP-01 amendment; do not edit `types.rs`); (d) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER wins over this prompt. Deferral honesty is part of the deliverable: never describe the future runtime integration as implemented.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts (incl. doctest count); grep proof of no forbidden imports; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/sink.rs`. Never import `active_inference` or `soul-model`. Never claim runtime integration exists. No network.
