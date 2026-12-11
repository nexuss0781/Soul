# Follow-up prompt for PR #10 — three reviewer blockers, nothing else

Copy this whole file as the prompt to the integration agent on PR #10
(branch `arena/591dffa9-soul`). This is a **reviewer follow-up**: the
integration is accepted in substance, but three specific defects must be
fixed before merge. Do not rework anything else. Do not redesign
metacognition (design §5/§7/§8 stands). One follow-up commit (or amend the
fix commit) on the same branch, then update the PR body and stop — the
reviewer merges.

Evidence base: `SPECS/UNIFIED_DESIGN.md` §5.3, §4.2, §8;
`tests/unified_contract.rs` on this branch.

---

## Blocker 1 — §5.3 requires REAL teacher-off probes; PR #10 has none

What exists today (`src/unified/agent.rs::run_lesson_with`): per reinforced
trial, a "gate" compares the trial's first-step planning distribution
(`probe_baseline`) against the trial's realized action tally. No probe
episode is ever run: `FLAG_PROBE` is never set by the agent, there is no
callable `request_probe` execution (only an envelope emitted during lessons),
and `teaching_moves_the_probe_distribution_with_the_teacher_off` asserts
only `last.after_rate >= first.after_rate` (equality passes) on steps where
the teacher was ON. That does not measure the §5.3 property.

Required fix:

1. Add a real probe path to `UnifiedAgent` (name it per §8: the
   `request_probe` tool must execute, not just be named). A probe block:
   - runs a configurable number of steps through the normal step path with
     **no teacher callback**: `teacher_signal = 0`, `FLAG_PROBE` set,
     `actor = Baby`, `op` = the existing observe-step op;
   - applies **no reinforcement** (habits, `C`, `γ̄` writes by judgement do
     not occur; assert habit logits identical before/after a probe block);
   - returns the realized action distribution over the block, measured the
     SAME way for baseline and post-teaching probes.
2. Rewire the gate: baseline = probe block run **before** the teaching
   block; after = probe block run **after** it. `ProbeGate.passed =
   after_rate > baseline_rate + margin` (keep the existing `probe_gate`
   function and `probe_gate_margin` config; set a non-zero margin in the
   test's config if needed for a meaningful assertion).
3. The existing per-trial planning-vs-tally number may stay as telemetry
   under an honest name (e.g. `trial_gate`), but `LessonOutcome.probes`
   and the `request_probe` envelope must refer to the real probes.
4. Rewrite `teaching_moves_the_probe_distribution_with_the_teacher_off`:
   - baseline probes (teacher off) → taught action rate recorded;
   - teaching block via `run_lesson_with` where the teacher signal
     **diverges** from `success` on at least one step (assert such a step
     exists in the recorded episodes);
   - post probes (teacher off) → assert taught rate increased by more than
     the margin, strictly (`> baseline + margin`, not `>=`);
   - assert every probe episode has `is_probe()`, `teacher_signal == 0`,
     and that `outcome.reinforcements` does not change during probe blocks;
   - assert habit(taught) > 0 and habit(0) < 0 as today (keep that part).

Acceptance: the rewritten test passes; a version of the test with the
teacher signal inverted (comfort the untaucht action instead) makes the
gate fail — include that as a second assertion or test to prove the gate
can fail.

## Blocker 2 — passive diary must feed scalars, not whole words

What exists today: `passive_diary_surprise_falls_and_resume_continues_the_stream`
feeds `b"ball"` / `b"cup"` as single signals to a 2-symbol model. That
bypasses the decided text framing (one signal = one scalar's UTF-8 bytes,
`SPECS/TEXT_PERCEPTION.md` §18.1) and the prediction assertion passes only
because whole-word repeats dominate. `perceive_text`'s contract is
"caller supplies one scalar's bytes" — the diary must honour it.

Required fix:

1. Rewrite the diary stream as **single-scalar signals through
   `perceive_text`** (e.g. `b"a"`, `b"b"` repeated in blocks,
   `a a a b b a a b …`), with the agent built for exactly the alphabet the
   stream uses. Keep the existing assertions in scalar terms: first sighting
   surprising, repeats less surprising, first `b` after `a`s spikes,
   next-symbol prediction beats chance for that alphabet size, novel flags
   only on first sightings, episode shape (stage 2, passive, neutral affect,
   context = previous symbol), and bit-identical surprise after resume.
2. Keep one char-framing assertion somewhere cheap: feed `"ball"` **as four
   scalars** via `perceive_text(b"b")`, `(b"a")`, `(b"l")`, `(b"l")` and
   assert symbols are consistent on repeat (identity total across calls) —
   in the diary test or the existing `passive.rs` unit test
   (`framing_is_one_scalar_per_signal_and_identity_is_total`), extended if
   needed. Do not change `TextPerception`'s cellar API.
3. The word-as-one-signal usage may remain available lower-level
   (`observe_passive(symbol)` after framing); what must not remain is the
   diary *gate* depending on it.

Acceptance: diary passes with scalar signals; no test in the suite feeds a
multi-scalar byte string to `perceive_text`/`observe_passive` and calls it
framing.

## Blocker 3 — hygiene: stray PR-body file, callback surface, stale deviation list

1. **Delete `PR_BODY_UNIFIED.md`** from the branch (`git rm`). The PR body
   lives on GitHub only; a body-shaped file in the repo root is not merged.
   Update the GitHub PR body (not a committed file) for items 2–3.
2. **Narrow the teacher callback.** `run_lesson_with` currently passes
   `&mut Metacognition` to the teacher closure. The design's trust boundary
   is that the teacher only *judges*; a `&mut` supervisor in teacher hands
   contradicts §2's "implement metacognition as designed, don't widen it".
   Change the callback's third parameter to `&Metacognition` (read-only
   envelope access) — check all call sites compile unchanged in behaviour;
   if some internal caller genuinely needs `&mut`, stop and document why in
   the PR body instead of widening silently. Add/adjust a test only if a
   call site breaks.
3. **Sync the deviation list in the PR body.** Add the two deviations the
   fix commit introduced but §5 of the body omits:
   `first_action_quota = 2` in `UnifiedConfig` (beam-coverage fix, with the
   `2·N_U ≤ beam` invariant stated), and the `lesson_model` shape change
   (B advances one cycle step per action for every action; A identity-
   dominant with 2% uniform leak) with its ZeroLikelihood rationale.
   Correct the stale §5.8 claim ("identity A/B") to match the shipped
   model. Keep every other §0/§5 statement as is unless Blocker 1/2 changes
   the test names — then update the gate table names/results to match.

## Verification (re-run, report real output)

```sh
cargo fmt --check                      # soul-model + touched packages
cargo clippy --workspace --all-targets -- -D warnings
cargo test --package soul-model
cargo test --package active-inference
cargo test --manifest-path Emotion/Cargo.toml
cargo test --manifest-path memory/Cargo.toml
cargo test --manifest-path Perception/Text/Cargo.toml
```

Plus GitHub CI green on the new head. The PR body must lead with the
re-verified gate table (no toolchain caveat — none remains).

## Out of scope for this follow-up

- Any redesign of metacognition, reward deltas, config defaults, or formats
- Changing `lesson_model`'s world further (the B-cycle/A-leak shape is
  accepted as shipped; only its documentation syncs, Blocker 3.3)
- Touching `Emotion/**`, `memory/**`, or pillar logic files
- Merging the PR (reviewer merges after re-review of this follow-up diff)
