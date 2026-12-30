# WP-04 — Divisive Contrast Normalization + Patch Summaries (VP-3) — Agent Harness Prompt

> You are the sole agent responsible for **WP-04** of the vision-perception project. One agent owns one component: you own WP-04 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** WP-01 signed off. If WP-01's public API differs from §2, file a BLOCKED report (§8).

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/PAPER.md` §4.2 (VP-3 — the normative DCN + summary definition; implement it verbatim), §4.1 (dims: `H=W_px=64, C=3, p_patch=8, G=64, M=384`; flattening/storage order), §4.3 Lemma 1 statement (what your output must satisfy).
2. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-04 contract (line 69).
3. `PERCEPTION/VISION/src/types.rs` + `config.rs` (WP-01).

## 1. Mission & boundaries

**Mission:** implement VP-3: turn a validated normalized frame (`Vec<f32>`, values in `[0,1]`) into the canonical descriptor `u_t ∈ R^384` (`f64`) via PAPER §4.2 DCN + per-patch population summaries.

**IN scope (you own ONLY this file):** `PERCEPTION/VISION/src/dcn.rs` (replace the WP-01 stub wholesale).

**OUT of scope:** validation (WP-02), storage (WP-03), encoding `W·u` (WP-05), `lib.rs`/Cargo edits. You are a pure function of (frame pixels, cfg) — no state between calls.

## 2. Technical guide (Rust — mandatory)

Crate rules: edition 2024, MSRV 1.89, **std only, zero dependencies**, `forbid(unsafe_code)`, `deny(missing_docs)`. Build/test via `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml`. No Python. Deterministic pure-`f64` arithmetic in fixed loop order (same input ⇒ same output bits, forever).

**Exact behavior (PAPER §4.2 is normative — if this prompt and §4.2 ever differ, §4.2 wins and you flag it):**

- Public API (both, pipeline uses the `_into` form):
  - `pub fn dcn_summaries(pixels: &[f32], cfg: &VisionConfig) -> Vec<f64>` (allocating convenience wrapper)
  - `pub fn dcn_summaries_into(pixels: &[f32], cfg: &VisionConfig, out: &mut [f64])` — `out.len()` must equal `cfg.M()` (384 at v0); zero allocation.
- Steps (§4.2): (1) DCN standardization of the frame per the §4.2 formula (frame statistics with the `ε0` stabilizer — read the exact formula in §4.2, do not invent your own); (2) partition the standardized frame into non-overlapping `p_patch×p_patch` patches in row-major order (`G=64` at v0); (3) per patch `g`, per channel `c`: population mean and population variance (`Σ(x−μ)²/n`, **no Bessel correction anywhere**); (4) patch summary `s_g = [μ_{g,0}, μ_{g,1}, μ_{g,2}, σ²_{g,0}, σ²_{g,1}, σ²_{g,2}]`; (5) `u_t = concat_g s_g` — patch-major outer (row-major patches), channel-inner `[mean₀,mean₁,mean₂,var₀,var₁,var₂]`, length `M=6G=384`, `f64`.
- Precondition (document it): `pixels.len() == P*C` and values already validated by WP-02. Debug-assert lengths; never panic in release on documented precondition violations beyond indexing — document behavior.
- Complexity: `O(P)` time per frame; `_into` is allocation-free. No intermediate `Vec<f32>` copy of the standardized frame is required — compute DCN on the fly per pixel if §4.2's formula allows (two-pass over rows is fine); if you need the standardized frame materialized, use a caller-provided scratch or a stack/heap buffer allocated once per call in the wrapper only (document your choice).

## 3. Deliverables

`src/dcn.rs` complete: both functions, full docs (cite §4.2 in doc comments), unit tests in-file.

## 4. Build order

1. Read §4.2 until the formula/order are unambiguous; note any ambiguity for §7 handling.
2. Implement `_into`, then wrapper.
3. §5 tests (golden vector first — hand-derive it), gate (§6), report (§8).

## 5. Mandatory tests

- **Golden vector (hand-derived, independent of your code):** construct a tiny config (`H=W_px=4, C=1, p_patch=2` → `G=4, M=24`) and a hand-computable frame (e.g. all zeros except one pixel `1.0`); compute expected `u_t` **by hand from §4.2** (show derivation in test comments); assert exact/allclose-with-ε≤1e-12 equality. Constant frame (all `0.5`): every patch mean equals the DCN of `0.5`, every variance `0` — assert.
- **Lemma 1 (affine invariance):** for a random-ish fixed frame with values strictly inside `(0,1)` and transform `x' = a·x + b` (`a=1.7, b=0.13`, still within `[0,1]` after clamping-free choice of values), summaries of `x'` equal summaries of `x` up to `1e-9` (DCN removes global affine change per §4.2 — if §4.2's DCN is per-frame global, this must hold exactly modulo float error; if your reading says otherwise, STOP per §7 before coding the test).
- Ordering: frame with a single bright pixel in patch `g=5` channel 2 → only `s_5` entries deviate from the constant-frame baseline at the expected indices (assert index arithmetic: `out[5*6+2]` is the channel-2 mean slot).
- Output length = `M` for default cfg; `_into` with wrong-length `out` behaves per your docs (debug-assert) — test in debug.
- Determinism: two calls on same input → bit-identical outputs (`assert_eq` on `to_bits`).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check` clean
- [ ] `cargo clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings` clean
- [ ] `cargo test --manifest-path PERCEPTION/VISION/Cargo.toml` — all pass (report count), incl. golden + Lemma 1
- [ ] Patch/summary order exactly §4.1 flattening; population variance (no Bessel)
- [ ] `[dependencies]` empty; no `unsafe`; no `println!`/`dbg!`/`todo!` in `src/dcn.rs`; `_into` allocation-free
- [ ] `git status` shows only `src/dcn.rs` changed
- [ ] Completion report per §8 → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: loop structure, scratch strategy, test constructions. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) §4.2's formula/order is internally contradictory or Lemma 1 cannot hold under it; (b) WP-01 API differs (quote it); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? Take the §4.2-consistent reading, comment `DECISION(lead-review): …`, list in report. PAPER wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short`; test command + counts; golden-vector derivation note; gate checklist; decisions log. BLOCKED: blocker + file:line quotes + what you tried + what you need. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python (incl. no generating golden vectors with Python — hand-derive or derive with a Rust test binary). No external crates. No `unsafe`. No edits outside `src/dcn.rs`. No Bessel correction. No network.
