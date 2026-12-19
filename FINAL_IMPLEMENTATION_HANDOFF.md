# Final implementation handoff — fixed completion contract

**Baseline:** merged PR #55, `main` commit `bfbb6a9`. The earlier `ENGINEERING_CLOSURE_REPORT.md` describes PR #54 and must not be followed as an independent, expanding backlog. This document replaces it as the finite completion checklist for the next implementation/review cycle.

**Purpose:** finish the currently requested unified wiring increment and be ready for a future teacher LLM. This is not a request to build an LLM, achieve AGI, create a general autonomous placement learner, or guarantee perfect operation under every imaginable failure. Do not start new architecture or research tasks beyond the items below. If a concrete bug discovered while implementing these items makes one acceptance criterion fail, fix it and report it; otherwise record unrelated observations separately, not as new completion requirements.

## 0. Fixed boundaries and verdict rule

1. Keep `UnifiedAgent` the production CLI and tool owner. Preserve the 13 frozen JSON tool names, argument schemas, permissions, and existing compatibility tests. Do not attach or implement a teacher LLM. `SoulModel` remains the clearly documented compatibility API with different historical behavior; do not silently migrate or remove it.
2. Teacher feedback continues through Emotion before bounded habit reinforcement. Do not allow the teacher to write raw factors or precision. Placement stays the authorized typed embedding-host API; do not add a JSON placement tool or claim a trained placement policy exists.
3. The signed predictor below is **a modest readiness measurement**, not evidence of AGI, generalization, scientific calibration, or authorization for automatic takeover. No code automatically transfers authority when its latch opens. The future teacher LLM and learned autonomous memory placement are explicitly **out of scope for this increment**, and their absence is not a reason to reopen this task once the acceptance criteria pass.
4. Exactness means the specifically enumerated state and tests below, not an unqualified guarantee for arbitrary filesystem, hardware, adversarial interference, or external side effects. Crashes may fail closed; automatic recovery of every half-applied operation and atomic preservation of an older checkpoint generation are **not required**. An interrupted checkpoint may return an error or reopen explicitly non-exact; it must never be presented as exact mixed state.
5. **Completion:** mark this increment complete if every numbered must-pass acceptance item in sections 1–5 passes on the final commit, the documentation reflects the actual boundaries, and CI is green. Report any concrete failed criterion as incomplete; do not add new acceptance requirements after the fact based merely on a preference for a different design. Newly discovered serious defects affecting a listed criterion must still be disclosed; no reviewer can honestly promise to ignore real defects or certify all future behavior.

## 1. Complete teacher-to-C7 without fabricating reliability

### Current evidence

`src/unified/agent.rs::signal_teacher` persists a keyed teacher intent/commit and drives Emotion/habit, but deliberately does not feed a C7 record. `src/unified/automatic.rs` no longer fabricates `e`/`n`. `src/meta_cognition/teacher.rs::TeacherRecord` defines `z` as action agreement, `e` as teacher error rate, `n` as its calibration sample, `timing` as an epoch, and `supplies_confidence` as a distinct capability. The frozen teacher judgment payload cannot supply a measured error rate or sample size. `tests/unified_wiring.rs::teacher_signal_does_not_fabricate_c7_reliability_or_attach_to_a_later_step` asserts the current intentionally deferred behavior.

### Implement the following concrete contract

- Keep the frozen JSON judgment shape unchanged. Add an **embedding-host-only**, explicit, validated C7 reliability configuration/registration API on the same `UnifiedAgent`. It carries the teacher error rate, the supporting sample count, and explicit provenance identifying these as **caller-supplied calibration data**, plus an explicit default-tau opt-in where confidence feedback is absent. It is not a JSON tool and does not let the teacher mutate model factors. Require finite `e` in `[0,1]`, nonzero `n`, bounded nonempty provenance, and existing C7 validation; no `e` or `n` is synthesized from positive/negative comfort. A sample count below the certificate's existing minimum must not be represented as a valid statistical certificate. Do not claim caller-supplied data were independently verified.
- Default when no configuration exists: keep current safe behavior — apply the normal teacher → Emotion/habit event, mark C7 admission unavailable with a clear diagnostic, and **do not silently invent a record**. A correctly configured host plus an eligible judgment must exercise a real, tested teacher → C7 path. If a durable pending-event design is chosen, specify explicit bounded storage and behavior when full; otherwise state that judgments received while unconfigured do not retroactively enter C7. Do not pretend they did.
- Treat non-neutral judgment polarity as `z` only under the documented contract that the label judges the named action; neutral is not a binary C7 label. Use a real monotonically ordered **C1/C7 arrival epoch**, not the nanosecond clock. Retain the judged episode key and event id through arrival, recording sufficient versioned data to restore it. Later and out-of-order episode labels must remain associated with their original episode and must never be attached to a different active-inference step.
- Implement a real C7 arrival operation/adapter compatible with C1–C9 semantics: no fabricated second active-inference action, no accidental extra C1 decision epoch, no double application on retry. If existing `Engine` needs a separate labeled-arrival API, implement it with the appropriate captured pre-label C6 information instead of pretending a label arrives in an unrelated later step. Validate its behavior against `src/meta_cognition/engine.rs` and component tests. Persist the reliability configuration or deliberately require the host to re-register after resume and make the resulting state unambiguously non-exact until then; whichever is chosen must match the continuation tests.
- Existing keyed teacher event lifecycle remains idempotent for an identical accepted retry; conflicting judgments use the current explicit refusal policy. An incomplete intent must fail closed on restore, not silently double apply. Do not weaken the present safety behavior to make tests pass.

### Must-pass acceptance 1

- Exercise the actual host registration and both callback/normal JSON judgment entry paths: configured positive and negative judgments reach C7 exactly once with correct original episode identity, monotonic epoch, the same supplied reliability metadata, and explicit confidence opt-in. Neutral, missing configuration, bad data, duplicate, conflicting correction, delayed/out-of-order episode keys and checkpoint/resume are covered.
- Prove no arbitrary new AI action/epoch is generated when applying delayed feedback; no teacher error rate is inferred from label polarity; no fabricated measured confidence/certificate is reported. Missing configuration produces an observable unavailable status while the ordinary Emotion/habit path remains correct.
- Existing test that expects **no** C7 delivery should be retained or adapted to assert this safe behavior **without configuration**; add the configured positive path, do not delete the safety assertion.

## 2. Implement a bounded, honest readiness predictor and handover latch

### Current evidence

`src/unified/agent.rs::handover_readiness` returns `not_ready`; the old confidence-at-0.5 rule was disabled because confidence from an absolute margin made that classification effectively always true. PR #55 intentionally removed the unsafe latch rather than implementing a predictor.

### Implement the following specific minimal semantics

- Add a transparent binary predictor of whether the **selected action in the current stage** will receive a positive non-neutral judgment. A sufficient simple baseline is per `(stage, action)` positive/negative historical counts with Laplace prior `(1,1)` and score `(positive+1)/(positive+negative+2)`. Predict positive only when score `> 0.5`; ties predict negative. Other explicitly documented, genuinely pre-label deterministic implementations are acceptable if tests prove the same guarantees. The predictor is a baseline, not a claim of a sophisticated learned competence.
- Before any teacher label for the episode, durably associate the immutable predicted class, score, predictor version, episode key, and pre-label ordering with the committed episode. On a later non-neutral judgment, score that exact stored prediction **before** updating predictor counts. Do not compare the label against a post-label output; do not use C6 confidence as a signed binary prediction. Duplicate judgments do not create extra samples; neutral judgments do not score/update the binary predictor. Keep the scoring and C7 reliability admission separate: readiness can be evaluated from actual positive/negative judgments without inventing C7 reliability.
- Keep the last **64** unique, labeled, pre-label samples. Readiness may latch once when at least **58 of 64** predictions are correct and the window contains at least **16 positive and 16 negative labels** (avoids a one-class constant-positive shortcut). State that this is a simple operational gate, not a statistical generalization guarantee. Persist predictor state, pending predictions, window and one-way readiness latch; restore exactly. Clearly expose `not_ready`, collecting, and latched status. The latch is informational/readiness only: it does not autonomously transfer authority or placement.
- For old checkpoints lacking prediction/latch state: open through the explicit existing compatibility path, mark non-exact if needed, start readiness unlatched; do not infer or trust the invalid legacy latch markers.

### Must-pass acceptance 2

- Tests use the **real producer** and labels, not only injected booleans: show both predicted classes, capture-before-label immutability, no duplicate scoring, neutral exclusion, delayed/out-of-order attribution, and identical uninterrupted vs resumed windows/state.
- Verify 57/64 cannot latch; 58/64 can latch only with the required class balance; a constant-positive predictor on a balanced sequence cannot pass. Verify sliding-window replacement, latch once, and resume without duplicate transition. Use deterministic scripted positive and negative evidence; never claim real-world competence from a toy test.

## 3. Prove staged gating and exact continuation over the declared scope

### Current evidence

PR #55 stages a cloned active-inference model and previews C1–C9 before publishing (`src/unified/agent.rs::prepare_step_inputs_raw`), persists gate markers and offers host recovery. `gate_checkpoint_tests::each_proposal_channel_can_veto_the_precommit_gate` checks only a boolean helper. `closed_action_gate_survives_checkpoint_until_explicit_host_recovery` covers a manually closed gate, not each actual proposal failure. Checkpoint manifest is written last (`src/unified/checkpoint.rs` and `UnifiedAgent::checkpoint`); incomplete teacher/placement intent tests exist.

### Implement and must-pass acceptance 3

- Add test-only dependency injection/validation seams that exercise the **actual staged step** with each AI, Emotion and meta proposal rejected, including C9 `stop` and `continue_work` policy. Cover lesson/callback, explicit tool-step, and probe paths. Compare pre/post authoritative model/factors, evidence, Emotion, inference snapshot/RNG, C1–C9 epoch, episode and layer state; only documented refusal marker, gate closure and clock change may differ. A test-only seam must not grant production callers a bypass.
- Test acceptance commits once, rejection remains closed after checkpoint/resume, unauthorized recovery fails, and authorized host recovery with rationale succeeds. Preserve existing gate and permission tests.
- Expand deterministic uninterrupted-versus-resumed tests with a bounded scripted sequence covering: active lesson and probe; keyed teacher feedback and configured C7; pending pre-label predictions and readiness counters; gate open and closed; all five host placements and the real meaning of skill strength; and passive text as its **own** existing path. Compare supported observables including actions/distributions, model/evidence, Emotion, C1–C9 epoch and relevant teacher state, RNG-dependent continuation, predictor/latch state, gate, memory/layer reads and symbols. Bit-exact comparison where deterministic, otherwise justify tolerance. This does **not** require passive text to be newly connected to C1–C9; document that boundary.
- Add fault-injection tests at representative named persistence boundaries: before/during/after the checkpoint commit marker; teacher intent before completion; and placement intent before completion. Existing two intent tests may be reused/extended. Partial, corrupt, or mixed artifacts must either refuse restore or be explicitly non-exact, never silently report exact. Confirm successful completed retries do not double-apply. Preserve older-checkpoint behavior as clearly non-exact/fail-closed where required. Atomic previous-generation rollback is explicitly not a condition of completion.

## 4. Bound long-session interconnect cost

### Current evidence

`src/interconnect/mod.rs::Interconnect::preview` constructs a fresh engine by replaying all `frames` for each proposed action. That is linear in prior frames per step and can yield quadratic accumulated replay across a long run. The repository does not yet demonstrate a supported long-session budget.

### Implement and must-pass acceptance 4

- Remove unbounded full-history replay **per proposal** without changing the result: use a safely clonable staged C1–C9 state or a validated state snapshot plus a bounded replay suffix. A one-time linear journal replay on restore is acceptable for this increment; preserve exact frame compatibility and fail closed on corruption. If cloning is used, verify all future-decision state is copied, not just counters.
- Add a deterministic equivalence test comparing the optimized preview/commit against the existing replay reference across multiple steps and checkpoint/resume, including rejected proposals. Add an operation-count or instrumented scaling test (rather than a flaky wall-clock assertion) demonstrating that preview work does not grow linearly with total historical frames for each new proposal. Document remaining one-time replay and memory/storage limitations; no arbitrary machine-specific performance number is required.

## 5. Documentation, validation and final delivery

### Must-pass acceptance 5

- Update `AUDIT.md`, `SPECS/INTERCONNECTION.md`, README, and the diagram source/generated artifacts only where behavior actually changes. Clearly distinguish: real configured host → C7, default unconfigured unavailable mode, readiness-only latch with no takeover, host-only typed placement, legacy `SoulModel`, and the absent external LLM. Do not claim every subsystem or passive text is newly wired or that memories are unforgettable.
- Keep or strengthen the PR #55 tests; adjust assertions only where a deliberately implemented behavior changes, retaining the old safe-mode coverage. Do not remove tests just to obtain green CI. Preserve frozen teacher schemas; include an explicit catalog regression check.
- Run both repository CI workflows on the **final commit**, including formatting, strict Clippy, debug/release root tests, active-inference, Emotion, memory, text-perception, and CLI demo/resume. If the working environment has no Rust toolchain, report that fact and use actual passing GitHub Actions runs on the final head as validation. Do not imply tests ran locally when they did not.
- Provide a final engineer-facing checklist mapping each acceptance item above to changed files and named tests, actual CI links and final commit, plus the explicit out-of-scope items. If any must-pass item cannot be completed honestly, identify the exact blocker and do **not** label the increment complete.

## Final review decision

Once the implementation is merged, review against this document's numbered acceptance tests—not the older report's stale status. If every must-pass item is demonstrated and the stated frozen/out-of-scope boundaries hold, the verdict for **this unified wiring and future-teacher preparation increment** is **COMPLETE**. Future LLM integration, autonomous learned placement, scientific claims about AGI, full transactional rollback, and additional modalities are separate future tasks and do not prevent this bounded verdict. If a must-pass item fails, name that item and its evidence; do not reopen already passing items without a concrete regression.
