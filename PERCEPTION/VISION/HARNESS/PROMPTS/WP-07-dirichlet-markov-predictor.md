# WP-07 — Bounded-Degree Dirichlet Markov Predictor (VP-6) — Agent Harness Prompt

> You are the sole agent responsible for **WP-07** of the vision-perception project. One agent owns one component: you own WP-07 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** WP-01 signed off (depends only on WP-01 — Wave 1). If WP-01's API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.5 (VP-6 normative: state space excluding ABSTAIN, tracked map + residual mass, `P̂` formula, normalization identity, decay-then-increment update, Lemma 3), §4.6 (`s_t` ownership is WP-08; yours is probability only).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-07 contract (line 95).
3. `PERCEPTION/VISION/src/config.rs` (WP-01: `k_max=8, α0=0.1, λ=0.999, V=64`).

## 1. Mission & boundaries

**Mission:** implement VP-6: per-source bounded tracked-transition tables with uniform residual escape mass, exact normalized predictive probabilities, and the decay/increment learning rule.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/markov.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** surprisal computation (WP-08 calls your `prob`), admission decisions (WP-09 — you update only when WP-11 tells you `g_t=1` in V2/V3), persistence encoding (WP-13 — you expose state, §2).

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. Fixed iteration order; no `HashMap` (per-source entries in a small `Vec`, linear search — `k_max ≤ 8` at v0; document the choice).

**Exact behavior (PAPER §4.5 wins on conflict):**

- State: `pub struct MarkovPredictor { entries: Vec<Vec<(u32 /*dest*/, f64 /*w*/)> > /* per source, len ≤ k_max */, rho: Vec<f64>, wsum: Vec<f64> /* W_i */, counts: Vec<u64> /* N_i */ }`, all length `V` (from cfg).
- Construction/reset: `pub fn new(cfg: &VisionConfig) -> Self` (all zero/empty ⇒ `P̂` uniform — the no-evidence prior), `pub fn clear(&mut self)` (reset to fresh; §5.4).
- Probability: `pub fn prob(&self, from: usize, to: usize, cfg: &VisionConfig) -> f64` implementing §4.5 exactly: `Z_i = W_i + ρ_i + V·α0`; tracked dest: `(w_{i,to} + α0)/Z_i`; untracked: `(ρ_i/(V − |tracked_i|) + α0)/Z_i`. Preconditions (document): `from, to < V` (ABSTAIN=`V` is **not** a state — WP-08/WP-11 guard it; debug-assert). Also `pub fn row_sum_check(&self, from, cfg) -> f64` helper optional for tests (Σ over all `V` dests — test-only use is fine in `#[cfg(test)]`).
- Update (caller gates to admitted V2/V3 frames with `z_prev` present): `pub fn update(&mut self, from: usize, to: usize, cfg: &VisionConfig)` — order: **decay** (`λ` multiplies every `w_{i,·}`, `ρ_i`, `W_i`), **then increment**: if `to` tracked → `w += 1, W_i += 1`; else if `|tracked_i| < k_max` → add `(to, 1.0)`, `W_i += 1`; else (degree full, unseen) → `ρ_i += 1`. Finally `N_i += 1` (on every update with source `i`). There is **no eviction, ever** — the degree invariant `|tracked_i| ≤ k_max < V` is structural.
- Accessors: `pub fn n_count(&self, from: usize) -> u64` (WP-08's `I_t`), `pub fn tracked_count(&self, from: usize) -> usize`, `pub fn is_tracked(&self, from: usize, to: usize) -> bool`, `pub fn weight(&self, from: usize, to: usize) -> f64` (0.0 if untracked).
- Persistence surface for WP-13: `pub fn state_slices(&self) -> (&[Vec<(u32, f64)>], &[f64], &[f64], &[u64])` + `pub fn restore(&mut self, entries, rho, wsum, counts)` (shapes validated by WP-13; debug-assert lengths here).

## 3. Deliverables

`src/markov.rs` complete: `MarkovPredictor` + methods above, full docs (cite §4.5), unit tests in-file.

## 4. Build order

1. State + `prob` (fresh-uniform first).
2. `update` (decay→increment→count).
3. §5 tests, gate (§6), report (§8).

## 5. Mandatory tests

- **Fresh prior:** all-zero predictor: `prob(i,j) == 1/V` for all i,j (exact within 1e-15 relative).
- **Normalization identity:** after ≥200 seeded random updates across sources: for every source `i`, `Σ_j prob(i,j) == 1` (±1e-12) — sum over all `V` destinations explicitly.
- **Update semantics (hand case):** from fresh, `update(3,5)` once ⇒ `prob(3,5) = (1+α0)/(1+V·α0)`, `prob(3,j≠5) = α0/(1+V·α0)` (compute expected in-test from cfg values, assert ±1e-15). Second `update(3,5)` ⇒ decay-then-increment values per §4.5 (hand-derive in comment).
- **Degree invariant:** force >`k_max` distinct dests from one source: `tracked_count == k_max` forever; further unseen dests raise `rho` only (assert `weight` of an unseen dest stays 0 and `prob` uses residual form).
- **Lemma 3 bound:** over a long seeded random walk (10k updates, `λ=0.999` cfg): every observed `-ln(prob(from,to)) ≤ s_max(cfg) + 1e-9` where `s_max = ln(1/(α0(1−λ)) + V)` computed in-test; and `prob > 0` always.
- **`W_i` lockstep:** after random updates, `wsum[i]` equals Σ tracked weights (±1e-9) for all i.
- **Clear:** after `clear()`, state equals fresh (`prob` uniform again, counts 0).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt` + `cargo clippy --all-targets -- -D warnings` clean (manifest-path forms)
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. normalization + Lemma 3 bound
- [ ] Decay-before-increment order; no eviction code path exists
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/markov.rs`
- [ ] `git status` shows only `src/markov.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: entry storage/search mechanics, test walk construction. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.5 formula/update contradicts itself observably (quote it); (b) WP-01 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? Take the §4.5-consistent reading, comment `DECISION(lead-review): …`, list in report. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python. No external crates. No `unsafe`. No edits outside `src/markov.rs`. No eviction/removal operations. `ABSTAIN` (index `V`) must never enter your tables (debug-assert preconditions). No network.
