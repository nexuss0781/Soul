# WP-09 — Learning Input Gate (VP-8) — Agent Harness Prompt

> You are the sole agent responsible for **WP-09** of the vision-perception project. One agent owns one component: you own WP-09 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01 + WP-08 signed off. If either API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.8 (normative: timebase rule, persistence factor `c_t`, gate score + Lemma, step 8 bucket/bypass semantics, Theorem 1 + proof, bypass regime, dual-ascent hypothesis + `ρ̂` metric), §4.1 (gate constants).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-09 contract (line 111).
3. `PERCEPTION/VISION/src/config.rs` (WP-01 gate constants), `src/stats.rs` (WP-08 `s_max` helper for `consistent_t`).

## 1. Mission & boundaries

**Mission:** implement VP-8: gate state `(b, τ, c_t)`, the `φ_t` score, and both admission regimes (bypass V0/V1; bucket-governed V2/V3 with dual-ascent only in V2) exactly per §4.8 step 8.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/gate.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** surprisal/residual computation (WP-08 — consume values), phase policy (WP-11 picks bypass vs bucket per frame and calls `update_persistence` only on eligible frames), persistence encoding (WP-13 — expose state, §2).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. All gate ops `O(1)`.

**Exact behavior (PAPER §4.8 wins on conflict):**

- State: `pub struct LearningGate { b: f64, tau: f64, c: f64 }` — `pub fn new(cfg: &VisionConfig) -> Self` (`b=B_cap`, `tau=τ_min`, `c=0`), `pub fn reset(&mut self, cfg: &VisionConfig)` (re-init, §5.4). Accessors `b()`, `tau()`, `c()` + `pub fn restore(&mut self, b: f64, tau: f64, c: f64)` for WP-13.
- Consistency: `pub fn consistent(z_prev: Option<usize>, z: usize, s_t: f64, cfg: &VisionConfig) -> bool` — `(z_prev exists) ∧ (z == z_prev ∨ s_t ≤ κ·s_max(cfg))` (`s_max` via WP-08 helper).
- Persistence update (eligible frames only; caller gates): `pub fn update_persistence(&mut self, consistent: bool, cfg: &VisionConfig)` — `c ← β_c·c + (1−β_c)·(consistent as f64)`.
- Score (pure, no mutation): `pub fn score(&self, s_t: f64, u_res: f64, i_t: f64, cfg: &VisionConfig) -> f64` — `φ = w_s·(s_t/s_max) + w_r·tanh(u_res) + w_I·i_t + w_c·c` (uses current `c`; `s_max` from WP-08). Lemma: result in `[0,1]` for all in-domain inputs.
- Bypass admission (V0/V1): `pub fn admit_bypass(&mut self, cfg: &VisionConfig) -> bool` — `b ← min(B_cap, b + ρ*)`; `τ` unchanged; returns `true` (`g_t=1`). Emitted `gate_threshold` in bypass is `τ_min` (= current `tau`, which WP-11 keeps at `τ_min` by never bucket-adapting in V0/V1) — document this interplay.
- Bucket admission (V2/V3): `pub fn admit_bucket(&mut self, phi: f64, cfg: &VisionConfig, adapt_tau: bool) -> bool` — `b' = min(B_cap, b + ρ*)`; `admit = (phi ≥ tau) ∧ (b' ≥ 1.0)`; `b = b' − (admit as f64)`; iff `adapt_tau` (V2 only): `tau = clip(tau + η_τ·((admit as f64) − ρ*), τ_min, τ_max)`. Returns admit. In V3 caller passes `adapt_tau=false` (τ frozen at calibrated value).
- Fractional bucket levels are permitted (consumption is exactly `1.0`); `b` must never go negative (admission requires `b' ≥ 1` first).

## 3. Deliverables

`src/gate.rs` complete: `LearningGate` + methods above, full docs, unit tests in-file.

## 4. Build order

1. State + `consistent`/`score` (pure parts).
2. `admit_bypass` / `admit_bucket` + `update_persistence`.
3. §5 tests (Theorem-1 property first-class), gate (§6), report (§8).

## 5. Mandatory tests

- **Score range (Lemma):** seeded random inputs across domains (`s ∈ [0,s_max]∪{s_floor}`, `u_res ∈ [0, 50]`, `I ∈ (0,1]`, `c` driven over `[0,1]`): `score ∈ [0,1]` always; `score` does not mutate state (accessors equal before/after).
- **Theorem 1 (governed regime):** adversarial streams through `admit_bucket`: (a) `phi=1.0` always (greedy) — for every prefix `E`: admissions `A ≤ B_cap + ρ*·E` (assert per-prefix, `B_cap=200, ρ*=0.25` default cfg); (b) burst pattern (1000 admits-challenging then 1000 rejects `phi=0`): bound holds per prefix; (c) steady `phi` just above/below `tau` with adaptation on: bound holds and `tau` stays in `[τ_min, τ_max]`.
- **Bypass:** 10k `admit_bypass` calls: always `true`, `b` saturates at `B_cap`, `tau` unchanged at `τ_min`.
- **Bucket mechanics:** from fresh (`b=B_cap`): first `admit_bucket(phi=1.0)` ⇒ true, `b = B_cap+ρ*−1` capped correctly; `phi < tau` ⇒ false and `b` refills by `ρ*` only; `b' < 1` case: drain bucket then assert no admission until refill accumulates ≥1 net (construct exact sequence, hand-verify counts in comments).
- **Dual-ascent direction (hypothesis mechanics):** with `adapt_tau=true` and `phi` always `≥ tau`: `tau` non-decreasing, clipped at `τ_max`; always `< tau`: non-increasing to `τ_min`. (Assert mechanics only — convergence to `ρ*` quantile is the labelled empirical hypothesis, not a unit-test claim.)
- **Persistence:** `c` starts 0; `consistent=false` keeps 0; sequence of `true`s approaches 1 geometrically (`c_k = 1−β_c^k` ±1e-12); `consistent()` truth table: no prev ⇒ false; same-token ⇒ true; `s ≤ κ·s_max` boundary inclusive.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. Theorem-1 prefix property
- [ ] Bypass τ untouched; bucket `b ≥ 0` invariant under all tests; adaptation only via `adapt_tau` flag
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/gate.rs`; all ops O(1)
- [ ] `git status` shows only `src/gate.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: test stream constructions, internal helpers. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.8 step-8 semantics contradict Theorem 1's proof obligations observably (quote both); (b) WP-01/WP-08 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/gate.rs`. No phase enums/policy inside the gate (caller passes `adapt_tau`). No network. The dual-ascent claim must be documented as hypothesis (module docs), never as proven convergence.
