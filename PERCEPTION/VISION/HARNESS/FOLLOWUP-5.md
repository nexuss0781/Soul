# FOLLOWUP-5 — WP-01 BLOCKED report: lead rulings & fix-it instructions

> **Paste target:** the WP-01 agent. This file is the lead's ruling on its BLOCKED verdict
> (pinned toolchain unavailable / workspace owned by WP-15 / network-instruction conflict).
> It authorizes the operations in §4 and records lead waiver **W-01**. Where this file and
> the original WP-01 prompt differ, **this file wins** until the prompt amendment lands
> (the §9 network-scope clarification is being amended in all 16 prompts in parallel).

## 0. Verdict acknowledgement

Your **BLOCKED** verdict was correct and honest — no local cargo/rustfmt/clippy run was
possible in your sandbox, and you did not fabricate evidence. That is exactly the behaviour
wanted. Nothing in §2 below blames the restraint you showed on root `Cargo.toml`, CI, or a
nested `[workspace]`.

**Sync state you must know:** your WP-01 files have since been merged to `main` by PR #65
(`feat(vision): add WP-01 core contracts`, merge commit `097e707`). `PERCEPTION/VISION/src/`
(types, config, error, rng, lib + 13 stubs), `PERCEPTION/VISION/Cargo.toml`, and
`benches/opcount.rs` are on `main`. PR #65's CI was green for `verify`, `text-perception`,
and `unified` — but **the vision crate has never been compiled by CI** (no
`vision-perception` job exists yet, and the root workspace still lists only
`"Perception/Text"`). Your remaining work is therefore **verification and CI fix-it loops**,
not re-implementation.

## 1. Rulings on your three blockers

### Ruling 1 — Pinned toolchain unavailable → lead waiver W-01

Your inventory matches TOOLCHAIN.md §2: this sandbox class has no cargo/rustc/rustfmt/clippy/
rustup, `/tmp/rust-toolchain` is absent, and the dist hosts (`static.rust-lang.org`,
`sh.rustup.rs`) are unreachable (only `github.com` is). Method A/B installs cannot complete;
Method C fetches the bootstrapper but still needs the blocked payload host.

**Waiver W-01 (recorded here, cite it verbatim in your final report):** for WP-01 in this
sandbox, the §10 *local* pinned-toolchain runs (`cargo +1.99.0 test/test --release/clippy/
fmt` against `/tmp/rust-toolchain`) are **waived by the lead** and replaced by: (a) your
offline checks (re-run per §3.2), and (b) **GitHub CI green** on the verification PR once the
vision job exists (Ruling 2). You must **never claim** local cargo gates ran. This waiver
covers only the missing local toolchain — it does not lower any code/test requirement.

### Ruling 2 — Workspace/CI wiring is WP-15-owned → lead pulls it forward

Your restraint was correct: do **not** edit root `Cargo.toml` or `.github/workflows/ci.yml`,
and do **not** add a nested `[workspace]` to `PERCEPTION/VISION/Cargo.toml` (it would
conflict with the later root-member wiring).

The lead will pull the WP-15 wiring **forward as a separate lead-integration commit**
(root `members += "PERCEPTION/VISION"` + the `vision-perception` CI job mirroring
`text-perception`, exactly per the WP-15 prompt). Sequence: lead lands wiring → your
verification PR (§3.4) triggers the vision job → first real compile of the crate happens in
CI → you fix what it finds (§3.5). Until the wiring lands, do not stall silently: open your
PR, state "awaiting WP-15 wiring pull-forward" in its body, and ping the lead with the PR link.

### Ruling 3 — Network-instruction conflict → real defect, fixed by lead amendment

You were right: §9's blanket "No network calls" contradicted §10 (curl bootstrap, push,
`gh pr checks`). The lead is amending all 16 prompts with this clarification (effective
immediately for you via this file):

> **Network-scope clarification:** §9 bans network use in code, tests, and shipped
> artifacts. The sole permitted network operations are the TOOLCHAIN.md bootstrap (§10.1)
> and git push / `gh` PR-check operations (§10.3). All other network use remains prohibited.

No other network use is authorized by this file.

### Ruling 4 — Your decisions log: all accepted, no changes needed

- `rng.rs` created + declared despite the ENGINEERING tree omission — **approved** (your
  WP-01 prompt requires it; documented decision stands).
- `rho_star` as the Rust spelling of `ρ*` — **approved**.
- `k_max = 0` accepted under PAPER's `≥ 0` domain with the separate `k_max < V` invariant
  enforced in validation — **approved**.

## 2. What "done" means now

WP-01 is **not** signed off. The merged code has never been compiled. SIGN OFF: CONFORMANT
requires: vision-perception CI job green **and** `verify` job green (its C9 sentinel covers
`cargo test --offline --test meta_cognition_c9_effort`) on your verification PR, with waiver
W-01 cited for the waived local runs. Expect first-compile errors — that fix loop is the job.

## 3. Your next actions (in order)

1. **Sync:** `git fetch origin`; base your follow-up branch on current `origin/main`
   (`097e707` or newer). Confirm the merged WP-01 files match what you wrote (diff your
   copies against `PERCEPTION/VISION/src/*`, `Cargo.toml`, `benches/opcount.rs`); report any
   merge discrepancy to the lead — do not silently overwrite.
2. **Re-run offline checks** on the synced tree (same set as your BLOCKED report: rustfmt-parse
   of all 19 files, RNG/spawn-uniform vector bits, stub inventory, forbidden-construct sweep,
   `git status` scope confirmation). Keep outputs for the final report.
3. **Toolchain attempt (once, recorded):** run TOOLCHAIN.md §2 inventory + one Method A
   attempt. Expect the payload host to be unreachable; attach outputs. Do not burn turns
   retrying blocked hosts — waiver W-01 covers the remainder.
4. **Push + PR:** push your follow-up branch and open a PR against `main` titled
   `fix(vision): WP-01 verification green-up`. Body must state: BLOCKED history, waiver W-01
   citation, offline-check results, and (if the vision job is not yet on the PR)
   "awaiting WP-15 wiring pull-forward" per Ruling 2.
5. **CI fix loop:** `gh pr checks <PR> --watch`. On failure, read the log and fix **only
   WP-01-owned files**: `PERCEPTION/VISION/Cargo.toml`, `src/lib.rs`, `src/types.rs`,
   `src/config.rs`, `src/error.rs`, `src/rng.rs`, `benches/opcount.rs` (plus keeping the 13
   future-module stubs as one-line stubs — do not implement another WP). Commit, push,
   re-watch. Repeat until `vision-perception` and `verify` are green. A defect whose fix
   lives outside your owned files ⇒ BLOCKED report to the lead with file:line quotes — never
   a quiet edit.
6. **Final report:** verdict, CI run URLs (all green), offline re-check summary, waiver W-01
   citation, decisions (Ruling 4), and any residual risks. **Do not merge your own PR** —
   the lead merges after reviewing green CI.

## 4. Hard prohibitions (unchanged, plus this file's allowances)

No edits to root `Cargo.toml`, `.github/`, `src/unified/`, SPEC/HARNESS docs, or any other
WP's files. No nested `[workspace]`. No Python (including for checks). No external crates.
No `unsafe`. Permitted network ops are exactly Ruling 3's list. Honest BLOCKED with evidence
always beats a quiet stall or a fabricated green.
