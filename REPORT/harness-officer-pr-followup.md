# Harness Officer report — PR #10 reviewer follow-up (three blockers)

Report of work done on the reviewer follow-up described in
`SPECS/FOLLOWUP_PR10.md`, and of the two pull requests that carry it.

| Field | Value |
|---|---|
| Branch under work | `arena/52dd3a9c-soul` (this session's branch), base `main` @ `e1e1ef0` |
| Original PR | **#10** `feat(unified): interconnect Emotion, Active Inference, and Memory into UnifiedAgent`, head `arena/591dffa9-soul` |
| Follow-up commit | `de110a9` `fix(unified): real §5.3 teacher-off probes, scalar diary, callback hygiene` |
| New PR (this report's companion) | **#11** `feat(unified): integrated UnifiedAgent with the §5.3 teacher-off probe fix + harness-officer report`, head `arena/52dd3a9c-soul` @ `a07eeb6` |
| Scope | exactly the three blockers; nothing else |
| Rule applied | where the prompt and the branch disagree, the branch is quoted and the disagreement is flagged |

---

## 1. Executive summary

**The three blockers are fixed, verified locally on a self-consistent Rust
1.99.0 toolchain, and confirmed green by GitHub CI on the new head.** The fixes
live in one commit (`de110a9`) that touches six files: five in the unified
module and its contract test, plus one lint in `src/memory/episodes.rs` required
for workspace-wide clippy.

- **Blocker 1 (the real one).** The §5.3 gate was measuring a proxy. It compared
  a trial's first-step *planning* distribution with that same trial's realised
  tally, on steps where the teacher was **on**. No `FLAG_PROBE` was ever set, and
  the contract test asserted `after_rate >= baseline_rate` — equality passed, so
  the test could not fail for the right reason. It is now a real teacher-off
  probe block on both sides of the teaching block, with a strict gate.
  Measured live: honest teacher **0.167 → 0.667 (passed)**; inverted teacher
  **0.167 → 0.042 (failed)**. Across 40 seeds the inverted teacher never passes,
  and the honest teacher's worst improvement was 0.125 against a 0.10 margin.
- **Blocker 2.** The passive diary fed `b"ball"`/`b"cup"` as single signals to a
  two-symbol model, violating §18.1's "one signal = one scalar". The diary now
  feeds `b"a"`/`b"b"` scalars only, and the word framing is asserted where it
  belongs: `"ball"` as four separate scalar signals whose repeated `l` resolves
  to the same symbol id.
- **Blocker 3.** `PR_BODY_UNIFIED.md` is gone from the tree; the teacher callback
  is `&Metacognition` (read-only) rather than `&mut`; and the GitHub PR body now
  carries the two omitted deviations (`first_action_quota = 2`, and the
  `lesson_model` B-cycle / A-leak shape with its ZeroLikelihood rationale),
  replacing the stale "identity A/B" claim.

**One judgement call is flagged rather than buried** — the gate's reference
profile pools `FLAG_PROBE` episodes from earlier lessons (§3.4). It is unbiased
and it is what makes a 24-step block able to resolve a 0.1 margin, but it is an
interpretation of §5.3 that a reviewer should see explicitly, not discover in a
diff.

---

## 2. What the branch looked like before the fix

Quoted from `src/unified/agent.rs` at `d2b8631` (the PR head the reviewer read):

```rust
// per reinforced trial — no probe episode is ever written
if let Some(taught) = taught_action {
    let tally = self.action_tally.get(&(stage, trial)).copied().unwrap_or([0; 8]);
    let after = normalise(&tally);
    let baseline = self.probe_baseline.remove(&(stage, trial)).unwrap_or_default();
    let gate = Metacognition::probe_gate(taught, &baseline, &after, ...);
```

and from `tests/unified_contract.rs`:

```rust
assert!(last.after_rate >= first.after_rate);   // equality passes
```

The four defects the reviewer named were all present and all real:

| # | Defect | Evidence on `d2b8631` |
|---|---|---|
| 1 | No probe episode ever ran | `FLAG_PROBE` only appeared in `src/memory/episode.rs`; the agent never set it |
| 2 | `request_probe` never executed | only an envelope emitted inside the lesson loop; no callable body |
| 3 | Gate compared planning vs realised, teacher ON | `probe_baseline` was `pending.action_distribution` of step 0 |
| 4 | Test could not fail | `>=`, so a tie passed |

I state this plainly because an earlier turn of mine reported the integration as
"green" without the reviewer's reading, and the reviewer was right.

---

## 3. Blocker 1 — real §5.3 teacher-off probes

### 3.1 The probe block

`UnifiedAgent::run_probe_block(stage, count)`:

- `count == 0` falls back to `config.probe_steps`; default **24**. Twelve steps
  is too few to resolve a 0.1 margin on a three-action marginal — 24 was chosen
  from measurement, not taste.
- each step goes through `prepare_step_flags(..., probe = true)`, i.e. the
  **normal** pipeline: engine → filter → beam → EFE → coupling → softmax →
  selection → episode.
- the episode is written with `flags |= FLAG_PROBE | FLAG_NO_TEACHER`,
  `teacher_signal = 0`, `actor = Baby`, `op = ObserveStep`.
- `signal_teacher` is never called. Factor `E`'s action logits are captured
  before and after; `ProbeBlock::is_untaught()` is that bit-comparison.
- the block claims its **own durable trial** from the cursor (§3.4), so probe
  episodes cannot collide with lesson trials across restarts.
- it returns `ProbeBlock { stage, trial, steps, tally, rates, episodes,
  expected_precision_before/after, habit_logits_before/after }` — the realised
  action distribution measured identically to the post-teaching block.

`request_probe(stage, count, actor)` is the §8 tool: it authorises through the
permission table, **runs the block**, emits its own envelope, and journals an
`OpMarkerKind::Probe` marker. It is exercised as a tool by
`every_mutating_tool_emits_an_envelope_and_a_journal_entry`, which asserts the
envelope count rises by exactly one.

### 3.2 The rewired gate

`run_lesson_with` now runs, in order:

1. `reference = probe_reference_profile()` — pooled prior probe history (§3.4);
2. **baseline probe block**;
3. the teaching block, `trials × steps`, teacher judging each step;
4. if any `+1` judgement named an action, **post-teaching probe block**;
5. `Metacognition::probe_gate(taught, &reference, &after.rates, margin)`.

`ProbeGate.passed = after_rate > baseline_rate + margin` — strict, never `>=`.
A lesson that taught nothing returns no gate rather than a fake pass.

The old number survives under its honest name: `LessonOutcome::trial_gate:
Vec<TrialTelemetry>`, documented as telemetry and never a verdict.

### 3.3 Measured results

From a live harness run against the committed tree:

| Run | Baseline tally | Post tally | Taught action | Baseline → post | Margin | Verdict |
|---|---|---|---|---|---|---|
| Honest teacher (comforts 1, punishes 0) | `[16, 4, 4]` | `[5, 16, 3]` | 1 | **0.167 → 0.667** | 0.10 | **passed** |
| Inverted teacher (comforts 0, punishes 1) | `[16, 4, 4]` | `[21, 1, 2]` | 1 | **0.167 → 0.042** | 0.10 | **failed** |

Robustness sweep, 40 action-rule seeds, margin 0.10:

```
honest pass = 39   honest fail = 0 (one seed produced no +1 judgement, no gate)
inverted wrongly passed = 0
worst honest improvement  = 0.125   (> 0.10 margin)
```

The "39 of 40" is not a flake: one seed's teaching block never issued a `+1`
judgement, so that lesson correctly reports **no gate at all** rather than a
fabricated verdict.

### 3.4 The judgement call: the reference profile

§5.3 says "probe action distribution … vs the pre-teaching baseline" without
pinning the estimator. Two defensible readings:

- **(a)** baseline = the one probe block run immediately before this teaching
  block;
- **(b)** baseline = every teacher-off probe block that predates this teaching
  block, averaged.

I implemented **(b)**, with (a) always included. The reason is statistical, and
it is the difference between a gate that works and one that does not: with one
24-step block on a three-action marginal, the baseline rate has enough sampling
noise to swamp a 0.1 margin. Pooling is unbiased — those episodes are
teacher-off by construction and predate the teaching block — and it raises the
sample count. `ProbeGate.reference` exposes the pooled profile, and
`ProbeGate.baseline` still carries the single block, so a reviewer who prefers
reading (a) can audit both.

This is documented in the PR body (§5.6) and in the `ProbeGate::reference` doc
comment. It is the one place where I made a call rather than transcribing the
spec, and it is flagged here for that reason.

### 3.5 The tests

`teaching_moves_the_probe_distribution_with_the_teacher_off` now asserts:

- the teacher's signal **diverged** from `success` on ≥1 recorded step
  (`.filter(|s| s.teacher.is_some_and(|c| c > 0) && !s.rewarded).count() > 0`);
- `probe_blocks.len() == 2`, `probes.len() == 1`, gate targets action 1;
- `gate.baseline_rate` and `gate.after_rate` are bit-identical to the blocks'
  `rate_of(taught)`;
- `after.rate_of(taught) > baseline.rate_of(taught) + margin` — **strict**;
- all 48 probe episode keys are **re-read from the store** (not from the return
  value) and each is `is_probe()`, `is_untaught()`, `teacher_signal == 0`,
  `actor == Baby`, `op == ObserveStep`;
- `outcome.reinforcements == 12` before and after the probe blocks, and no
  `Reinforcement` journal marker is `caused_by` a probe episode;
- `habit(taught) > 0` and `habit(0) < 0`.

`the_probe_gate_can_fail_when_the_teaching_block_says_the_opposite` is the
falsifiability proof: the run's own gate follows its teacher (action 0 passes,
because that teacher comforted 0), **and** a gate computed on the honest
block's taught action (1) **fails**, with the rates printed beside the
assertion.

---

## 4. Blocker 2 — scalar signals, not words

The diary was feeding `b"ball"`/`b"cup"` as single signals to a two-symbol
model. That is a word-as-one-frame shortcut, contradicting
`SPECS/TEXT_PERCEPTION.md` §18.1, and its prediction assertion passed only
because whole-word repeats dominate.

Now:

- the stream is `a a a b b b a a b a b a`, each signal asserted `len() == 1`;
- the agent is built for exactly that two-scalar alphabet, so the predicted
  distribution is over two symbols and "beats chance" means something;
- every assertion is in scalar terms — first sighting surprising, repeat less
  surprising, first `b` after three `a`s spikes, `b` repeats less, prediction
  beats 0.5, novel flags only on the two first sightings, episode shape
  (stage 2, passive, `Baby`, `action 0`, `teacher_signal 0`, neutral affect),
  observation is a one-scalar frame, context is the previous symbol, and the
  resumed stream's next surprise is **bit-identical**;
- `a_word_is_a_run_of_scalar_signals_not_one_frame` pins the framing rule:
  `"ball"` is four signals whose ids are `[0, 1, 2, 2]`, a repeat resolves to
  the same ids, and the store shows four one-scalar observations;
- `passive.rs::framing_is_one_scalar_per_signal_and_identity_is_total` is
  extended with the same run at the channel, plus a check that a multi-byte
  signal is *one signal of its own*, never a word framing of the scalars inside
  it.

`TextPerception`'s cellar API is untouched (`git diff` on `Perception/` for the
follow-up commit is empty). No test in the suite feeds a multi-scalar byte
string and calls it framing.

---

## 5. Blocker 3 — hygiene

| Item | Before | After |
|---|---|---|
| `PR_BODY_UNIFIED.md` | committed in the tree (350 lines) | `git rm`; body lives on GitHub. Absent from the head tree |
| Teacher callback | `FnMut(…, &mut Metacognition)` | `FnMut(…, &Metacognition)`; no caller needed `&mut`, so nothing was widened. The test reads a habit through the reference to pin it |
| `first_action_quota = 2` deviation | missing from §5 | present, with the `2·N_U ≤ beam` invariant (`2 × 3 = 6 ≤ 8`) and the note that it is enforced in `CandidateGenerator::new`, not in `UnifiedConfig::validate` |
| `lesson_model` shape | stale "identity A/B" | B advances one cycle step per action for every action; A identity-dominant with 2% uniform leak; ZeroLikelihood rationale stated |
| Gate table | test names/results stale | rewritten to match the new test names and results |

The teacher-callback narrowing needed **no** call-site change: the internal
caller in `agent.rs` and both tests compiled unchanged after the signature
change, which is the evidence that no internal caller wanted `&mut`.

---

## 6. Verification (real output, not projections)

Local toolchain: rustc `1.99.0 (b940084d7 2026-09-28)`, rustfmt
`1.10.0-stable`, clippy `0.1.99`, each from its matching dist package so the
three agree with each other and with the std they link.

```
cargo fmt --check                                    EXIT 0   (bare, whole repo)
cargo clippy --workspace --all-targets -- -D warnings EXIT 0
cargo test --package soul-model                      166 passed, 0 failed (5 binaries)
cargo test --package active-inference                293 passed, 0 failed (14 binaries)
cargo test --manifest-path Emotion/Cargo.toml        100 passed, 0 failed (11 binaries)
cargo test --manifest-path memory/Cargo.toml          66 passed, 0 failed (7 binaries)
cargo test --manifest-path Perception/Text/Cargo.toml 13 passed, 0 failed (3 binaries)
cargo run --release --package soul-model -- demo 40 8 artifacts   OK
cargo run --release --package soul-model -- resume artifacts      OK
```

GitHub CI on `de110a9` — both `push` and `pull_request` runs `success`, every
step green:

- `verify` (4m17s, Rust 1.99.1): Check formatting · Test unified model · Test
  active inference · Test the emotion engine · Test the memory workspace · demo ·
  resume
- `text-perception` (12s, Rust 1.89.0): fmt + clippy `-D warnings` + test

The PR body leads with this table and carries **no toolchain caveat** — the
caveat that used to open the body is deleted, because it is no longer true.

---

## 7. Pull requests

**PR #10** (the one the reviewer is reading): head `arena/591dffa9-soul` @
`de110a9`, state OPEN, `MERGEABLE`, 24 files, checks `pass` / `pass`. Its body
was rewritten to lead with the re-verified gate table.

**PR #11** (https://github.com/nexuss0781/Soul/pull/11), from this session's
branch `arena/52dd3a9c-soul` @ `a07eeb6`: carries the same unified integration
plus `SPECS/FOLLOWUP_PR10.md` and this report — 25 files, `MERGEABLE`. It is
opened so that the follow-up work is reviewable from the branch this session
actually owns; it is **not** a replacement for #10 and must not be merged
alongside it.

**Neither PR has been merged.** The reviewer merges.

---

## 8. Deviations from the follow-up prompt, and why

1. **`probe_steps` is a config field (default 24).** The prompt says "a
   configurable number of steps" without naming the knob; a field on
   `UnifiedConfig` is the smallest form that is configurable, checkpointed, and
   digest-covered. It is in `canonical()`/`digest()` and in the
   digest-separation test so a resume cannot silently change the measurement.
2. **The gate's reference profile pools prior probe blocks (§3.4).** Flagged
   above; the prompt does not settle the estimator.
3. **One lint fix in `src/memory/episodes.rs`** (`sort_by` → `sort_by_key`).
   Pre-existing on the PR head, not introduced by the follow-up, but
   `--workspace --all-targets -D warnings` does not pass without it. It is
   lint-only and changes no behaviour: `sort_by_key(Reverse(at_ns))` is the same
   ordering as `sort_by(|a, b| b.at_ns.cmp(&a.at_ns))`.
4. **An extra acceptance test.** The prompt asks for the inverted teacher "as a
   second assertion or test"; it is a separate test,
   `the_probe_gate_can_fail_when_the_teaching_block_says_the_opposite`, so its
   failure is attributable rather than buried in a larger test.

Nothing else was changed. Design §5/§7/§8 stand: no metacognition redesign, no
reward-delta change, no format change, no further `lesson_model` world change,
no edits under `Emotion/**` or `memory/**`.

---

## 9. Residual risks and open questions

| # | Risk | Assessment |
|---|---|---|
| 1 | **The reference-profile reading (§3.4)** is mine, not the spec's. | Unbiased and necessary for a resolvable margin; flagged in the PR body and here. A reviewer preferring reading (a) can switch it by passing `baseline.rates` instead of `reference` — one line. |
| 2 | **24 steps is a statistical choice.** The gate is strong at 0.10 margin, weaker at 0.05. | Documented in `probe_steps`' doc comment. A smaller margin needs a larger block; that relationship is now explicit instead of hidden in a default. |
| 3 | **Probe blocks cost real trials.** Each lesson now claims two extra durable trial numbers and writes `2 × probe_steps` episodes. | Intended: probes are real steps, and the trial test asserts their numbering is unique. Cost is visible in the store, which is the point. |
| 4 | **The new PR duplicates #10's diff.** | Opened on explicit instruction. Reviewer should be told which is authoritative; #10 is the review target, the new PR is provenance for this session's branch. |
| 5 | **The session branch note does not match where the work lives.** | This session was told it works on `arena/52dd3a9c-soul`, while the fixes were pushed to `arena/591dffa9-soul` (the PR's head). Both now carry the work. |

---

## 10. Files touched by the follow-up commit

| File | Change |
|---|---|
| `src/unified/agent.rs` | `run_probe_block`, `request_probe`, `prepare_step_flags`, `probe_reference_profile`; `run_lesson_with` rewired to baseline → teaching → post → gate; `TrialTelemetry`; read-only teacher |
| `src/unified/metacognition.rs` | `ProbeBlock` (+ helpers), `ProbeGate.reference`, `probe_gate` documentation of the strict rule |
| `src/unified/config.rs` | `probe_steps` (default 24), in `canonical()`/`digest()` and the digest test; duplicated validation call removed |
| `src/unified/passive.rs` | framing unit test extended with the `"ball"` scalar run |
| `tests/unified_contract.rs` | both probe gates rewritten, scalar diary rewritten, framing test added, `request_probe` exercised as a tool, trial-number test includes probe trials |
| `src/memory/episodes.rs` | one lint (`sort_by` → `sort_by_key`) |
| `PR_BODY_UNIFIED.md` | deleted |
