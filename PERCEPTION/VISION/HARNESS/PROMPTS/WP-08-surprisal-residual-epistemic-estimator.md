# WP-08 — Surprisal, Residual & Epistemic Estimator (VP-7) — Agent Harness Prompt

> You are the sole agent responsible for **WP-08** of the vision-perception project. One agent owns one component: you own WP-08 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisites:** WP-01, WP-05, WP-07 signed off. If any prerequisite API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.6 (VP-7 normative: surprisal definition + sentinel, residual `r_t`, residual z-score `u^res_t` from pre-update stats, epistemic `I_t`, update gating), §4.7 (sentinel rows for every abstain case), §4.3 Corollary (finiteness ranges you must preserve), §4.8 steps 6–7 (call order + pre-update rule).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-08 contract (line 103).
3. `PERCEPTION/VISION/src/markov.rs` (WP-07 `prob`, `n_count`), `src/encoder.rs` (WP-05 `h` shapes), `src/config.rs` (WP-01: `β_w, ε0, α0, λ, V`).

## 1. Mission & boundaries

**Mission:** implement VP-7: residual Welford statistics `(μ_r, σ²_r)` (scalar) plus the pure computations of surprisal `s_t`, residual `r_t`, residual z-score `u^res_t`, and epistemic gain `I_t` — owner of `s_t` (WP-07 owns probability only).

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/stats.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** Markov probabilities (WP-07 — consume `prob`/`n_count`), gate score `φ_t` (WP-09 — consume your outputs), phase policy (WP-11 gates `update_residual` calls to V0/V1 ∧ `r_t` defined), persistence encoding (WP-13 — expose state, §2).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. `f64` throughout; deterministic.

**Exact behavior (PAPER §4.6 wins on conflict):**

- State: `pub struct ResidualStats { mu: f64, var: f64 }` — `new()` zeroes, `clear()` re-zeroes (§5.4 residual stats reset). Accessors `mu()`, `var()` + `restore(mu, var)` for WP-13.
- Bounds helpers: `pub fn s_floor(cfg: &VisionConfig) -> f64` (`ln V`), `pub fn s_max(cfg: &VisionConfig) -> f64` (`ln(1/(α0(1−λ)) + V)` for `λ<1`; for `λ=1` cfg this formula is degenerate — §4.6/Lemma 3: follow §4.6's stated handling exactly and document it; default cfg has `λ=0.999`).
- Surprisal: `pub fn surprisal(p_hat: f64, has_prev: bool, cfg: &VisionConfig) -> f64` — if `!has_prev` ⇒ `s_floor(cfg)` (sentinel, regardless of `p_hat`); else `−ln(p_hat)` with `p_hat` from WP-07 (pre-update distribution, §4.8 step 6). Document precondition `p_hat ∈ (0,1]` when `has_prev` (Lemma 3 guarantees `>0`; debug-assert, never panic in release — if `p_hat <= 0.0` defensively return `s_max`? **No** — follow §4.6 exactly; if §4.6 is silent, return `s_floor` and flag `DECISION(lead-review)` in report — unreachable under Lemma 3).
- Residual: `pub fn residual(h: &[f64], h_prev: Option<&[f64]>) -> Option<f64>` — `Some(‖h − h_prev‖²)` iff `h_prev` exists, else `None` (undefined — never fabricate 0).
- Residual z-score: `pub fn residual_z(&self, r: Option<f64>, cfg: &VisionConfig) -> f64` — from **pre-update** `(mu, var)`: `None ⇒ 0.0` (sentinel); `Some(r) ⇒` §4.6 formula exactly (centered/scaled, floored at `0` per Corollary `u^res ≥ 0` — read §4.6 for the exact form incl. `ε0` placement).
- Epistemic gain: `pub fn epistemic_i(n_prev: u64) -> f64` = `1/(N_{z_prev}+1)` (`N:=0` when no prev ⇒ `1.0`); and `pub fn epistemic_from_predictor(p: &MarkovPredictor, z_prev: Option<usize>) -> f64` convenience delegating to WP-07 `n_count` (keeps the `N:=0` rule in one place).
- Update: `pub fn update_residual(&mut self, r: f64, cfg: &VisionConfig)` — scalar West/Welford recursion mirroring WP-05's vector form with decay `β_w` (§4.6/§4.3 exact recursion; `var ≥ 0` invariant). Caller gates (V0/V1 ∧ defined) — you do not check phase.

## 3. Deliverables

`src/stats.rs` complete: `ResidualStats` + free functions above, full docs, unit tests in-file.

## 4. Build order

1. Bounds + surprisal/epistemic (pure functions).
2. Residual + residual_z + update.
3. §5 tests, gate (§6), report (§8).

## 5. Mandatory tests

- **Sentinels (§4.7):** `surprisal(_, has_prev=false) == ln V` for several `p_hat` incl. `1.0`; `epistemic_i(0) == 1.0`; `residual_z(None) == 0.0`; `residual(h, None) == None`.
- **Ranges (Corollary):** seeded random `p_hat ∈ (0,1]` (via a real WP-07 predictor after random updates): `s_t ∈ [0, s_max]` ±1e-12; `I_t ∈ (0,1]` for `N ∈ {0,1,10,10000}`; `residual_z` finite and `≥ 0` over random walks incl. `r=0`, huge `r=1e6`, and zero-variance state.
- **Residual math (hand case):** `h=[1,0], h_prev=[0,0]` ⇒ `r=1.0`; `h==h_prev` ⇒ `Some(0.0)`; 3D hand case in comment.
- **Pre-update semantics:** with known `(mu,var)`, `residual_z` uses stats *before* `update_residual(r)` is called — construct: fresh stats, `residual_z(Some(r))` value A; call `update_residual(r)`; `residual_z(Some(r))` now value B ≠ A (assert both against hand-computed §4.6 values).
- **Welford scalar:** after updates with constant `r=c`: `mu → c` (within decay bound), `var → 0` (≤ initial·β^n + ε); `var` never negative over 10k seeded updates.
- **Clear/restore round-trip:** `restore(mu(), var())` into a fresh instance reproduces identical `residual_z` outputs.

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. sentinel + range suites
- [ ] `s_t` ownership respected (no probability computation here); pre-update stats in `residual_z`
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/stats.rs`
- [ ] `git status` shows only `src/stats.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: test constructions, internal helpers. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.6 formula contradicts §4.7 sentinel rows observably (quote both); (b) WP-01/WP-05/WP-07 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` comment + report entry. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist; decisions log (esp. any `p_hat ≤ 0` or `λ=1` handling). BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/stats.rs`. No probability computation (WP-07's). No phase logic (WP-11's). No network.
