# WP-15 — Workspace & CI Wiring — Agent Harness Prompt

> You are the sole agent responsible for **WP-15** of the vision-perception project. One agent owns one component: you own WP-15 entirely, and you are accountable for its gate. Work autonomously end-to-end until you can honestly sign off **CONFORMANT** (§6). Do not implement any other work package. **Prerequisite:** none in code (ENG DAG: WP-15 → (none)); scheduled in Wave 7 alongside WP-12 so the new CI job lands on completed, green WP-01…WP-14 code. This is a Wave-7 package (with WP-12); its edit surface is config/CI only — zero Rust logic.

## 0. Read first (exact sources, in this order)

1. `PERCEPTION/VISION/SPEC/ENGINEERING.md` WP-15 contract (line 161) + §1 (workspace fit) + §5 (CI strategy).
2. `Cargo.toml` (repo root — current `members`, `rust-version`).
3. `.github/workflows/ci.yml` **in full** — especially the `verify` job (toolchain `1.99.1`, release test exists) and the `text-perception` job (~line 94: toolchain `1.89.0`, fmt/clippy/test steps). Your job mirrors `text-perception`.
4. `PERCEPTION/VISION/Cargo.toml` (WP-01's crate manifest: package name, features, benches table if WP-12 requested one).

## 1. Mission & boundaries

**Mission:** wire the finished crate into the repo: root workspace membership + a `vision-perception` CI job mirroring `text-perception`, with beyond-mirror steps honestly labelled.

**IN scope (you own ONLY these files):** root `Cargo.toml` (the `members` array only), `.github/workflows/ci.yml` (append one job; touch nothing else).

**OUT of scope:** any `src/` change, any change to existing jobs/steps, `soul-model` dependency edges (deferred to the future host WP — adding one now is a defect), tool-catalog edits (frozen forever).

## 2. Technical guide (mandatory facts — re-verify each against the live files; if reality differs, follow the live file and report the drift)

- Root workspace: `rust-version = "1.89"`; members currently include `"Perception/Text"`. **Your edit:** add `"PERCEPTION/VISION"` to `members` (exact string, matching the crate directory). Do not reorder or touch anything else in root `Cargo.toml` (workspace lints/deps stay as-is).
- Existing CI facts (verify by reading `ci.yml` yourself):
  - `verify` job: toolchain `1.99.1`; **does** run `cargo test --release --package soul-model --tests` (release testing already exists in this repo).
  - `text-perception` job: toolchain `1.89.0` via `dtolnay/rust-toolchain` (components rustfmt+clippy), then `cargo fmt --package text-perception -- --check`, `cargo clippy --package text-perception --all-targets -- -D warnings`, `cargo test --package text-perception`. No `--release` step in *this* job.
  - **No `actions/upload-artifact` step exists anywhere in `ci.yml` today** (grep proves it — re-grep before you write).
- New job `vision-perception` (mirror `text-perception` exactly, package swapped):
  ```yaml
  vision-perception:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4          # match the exact action versions the text-perception job uses — copy them, don't invent
      - uses: dtolnay/rust-toolchain@1.89.0
        with:
          components: rustfmt, clippy
      - run: cargo fmt --package vision-perception -- --check
      - run: cargo clippy --package vision-perception --all-targets -- -D warnings
      - run: cargo test --package vision-perception
      - run: cargo test --release --package vision-perception --tests   # NEW for this job (verify-job precedent @1.99.1/soul-model)
      - uses: actions/upload-artifact@v4  # NEW to this repo (no upload step exists today) — match major versioning style of other actions in file
        with:
          name: vision-perception-evidence
          path: ...
  ```
  Copy checkout/action versions and step idioms **from the actual `text-perception` job text** (above is schematic where versions are concerned). The artifact `path:` must point at something real the job produces — if WP-12's harness writes result files, use that path; if it only prints to stdout, use a step that tees test output to a file first (add `run: cargo test --release --package vision-perception --tests 2>&1 | tee vision-results.txt` style only if needed — keep the plain `--release` test step recognizable; when in doubt, artifact path = the tee'd log). Document your choice in the report.
- Comments in YAML: label the two additions inline (`# new-for-this-job: release test (verify job precedent)`, `# new-to-repo: artifact upload`) so reviewers see the labelling the spec requires.

## 3. Deliverables

Root `Cargo.toml` diff = one added members entry. `ci.yml` diff = one appended job (+ inline labels). Nothing else.

## 4. Build order

1. Re-verify §2 facts against live files (record line numbers in report).
2. Root `Cargo.toml` edit.
3. `ci.yml` job append.
4. §5 checks, gate (§6), report (§8).

## 5. Mandatory checks (run and paste outputs in report)

- `cargo metadata --format-version 1` (from repo root) lists package `vision-perception` (grep the JSON).
- `cargo fmt --package vision-perception -- --check`, `cargo clippy --package vision-perception --all-targets -- -D warnings`, `cargo test --package vision-perception`, `cargo test --release --package vision-perception --tests` — all succeed locally from repo root (this also smoke-tests WP-12's suite in release).
- YAML sanity: structural diff vs `text-perception` job shown in report; file still parses (use any locally available YAML parser for validation only — never commit parser scripts; grep-based structure check is acceptable).
- `git diff --stat` shows exactly `Cargo.toml` + `.github/workflows/ci.yml`; `git diff src/unified/tool-catalog.json` empty (frozen surface untouched).

## 6. Gate — SIGN OFF: CONFORMANT (all must pass)

- [ ] `cargo metadata` includes `vision-perception`; root-member string exactly `"PERCEPTION/VISION"`
- [ ] All four local commands in §5 pass from repo root
- [ ] CI job mirrors `text-perception` (toolchain `1.89.0`, same three steps) + two labelled additions (release test, artifact upload)
- [ ] No existing job/step modified; no `soul-model` dependency added anywhere; tool-catalog diff empty
- [ ] `git status` shows only the two owned files changed
- [ ] Completion report per §8 (incl. fact-check line numbers) → lead signs: ☐ CONFORMANT

## 7. Autonomy contract

- Decide yourself: artifact step mechanics (tee vs path), comment wording. **Never stall on minor questions.**
- STOP + BLOCKED report (§8) only if: (a) live `ci.yml`/root `Cargo.toml` differ from §2 facts in a way that changes the mirror (quote actual lines); (b) a local §5 command fails due to another WP's code (name the failing test/file — that's a cross-WP defect report to lead, not a WP-15 fix); (c) you must edit a file you don't own.
- Ambiguous-but-decidable? `DECISION(lead-review)` note in report. ENGINEERING §5/WP-15 wins over this prompt.

## 8. Report format

Completion: WP id; `git status --short` + `git diff --stat`; §5 command outputs (summarized, failures verbatim); fact-check with `ci.yml` line numbers (verify job release line, text-perception job lines, upload-artifact absence grep); gate checklist; decisions log. BLOCKED: blocker + quotes + tried/needed. Honest blocker >> silent stall.

## 9. Hard prohibitions

No Python in committed artifacts (a local YAML-parse one-liner for validation is tooling, not project code — keep it out of the repo). No edits outside the two owned files. No new dependencies in any manifest. No changes to existing CI jobs. No `soul-model → vision-perception` edge. Frozen tool catalog untouchable. No network beyond the CI actions already used in this file's conventions (adding the upload-artifact action itself is the labelled, approved exception).
