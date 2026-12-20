# Unified wiring and future-teacher readiness audit

**Baseline:** `main` at `aa9108297aa6173116c69a76c50a12a3bd5da316` (merged PR #56; fixed scope is `FINAL_IMPLEMENTATION_HANDOFF.md`).

## Current boundaries

- `UnifiedAgent` remains the production CLI and frozen JSON-tool owner. The 13 teacher tool names, schemas, and permissions are unchanged. `SoulModel` remains a compatibility API with different historical behavior.
- A configured host can supply C7 reliability metadata with bounded provenance. It is caller-supplied, not independently verified. Without registration, keyed teacher judgments still follow Emotion then bounded habit reinforcement, while a journal diagnostic marks C7 unavailable. No reliability is synthesized from judgment polarity, and unconfigured labels are not retroactively admitted.
- Non-neutral configured judgments use the captured pre-label C6 margin and original event/episode identity in a detached C7 arrival. It does not create another active-inference action or C1 epoch. Neutral judgments do not enter C7 or the signed readiness score.
- Readiness uses per-stage/action Laplace `(1,1)` binary predictions captured before labels, a last-64 labeled window, and a one-way latch at 58/64 correct with at least 16 examples of both classes. At most 4096 pending readiness predictions are retained; oldest-first eviction excludes a later label from readiness rather than misattributing it. The keyed pre-label C7 margin has separate journal storage and is unaffected. The latch is informational only; it never transfers authority. This is not a scientific calibration or generalization claim.
- Typed `TeacherPlacementRequest` stays host-only; no placement JSON tool or learned placement policy exists. The external teacher LLM is absent. Passive text remains its own path and is not represented as wired into C1–C9.

## Staged action gate and persistence

Active-inference runs on detached staged state. AI, Emotion, and C1–C9/C9 policy proposals are validated before publication. Rejections close the gate and may write the documented refusal/clock state, but do not publish the candidate model, evidence, affect, snapshot/RNG, episode, or layer changes. Recovery remains an explicit metacognition-authorized host API. No physical actuator is claimed.

Interconnect previews fork the validated engine using path-shared detector nodes, chunk-shared histories and an incremental calibration summary instead of copying all historical detector and label state. Tests count actual detector node and history-element copies in addition to comparing preview against replay. Ordinary proposal staging copies bounded chunks and changed paths; this is not a bound on total preview computation: detector maximum queries and exceptional change-point recalibration may still grow with history. Ordered C1 frames and detached C7 labels remain the recovery source.

`UNIFIED-CHECKPOINT.v1` remains a last-written inventory/commit marker, not a multi-file atomic transaction. Corrupt or interrupted artifacts fail closed or are explicitly non-exact. The named checkpoint-marker, teacher-intent, and placement-intent boundaries do not imply arbitrary crash recovery or previous-generation rollback.

## Acceptance evidence map

| Acceptance area | Primary implementation | Named verification |
|---|---|---|
| Configured/unconfigured teacher-to-C7, idempotency, timing, and resume | `src/unified/agent.rs`, `src/interconnect/mod.rs`, `src/meta_cognition/engine.rs` | `configured_host_c7_arrival_is_keyed_exactly_once_without_a_new_c1_step`; `configured_c7_flows_through_callback_and_frozen_json_judgement_paths`; `neutral_and_delayed_out_of_order_labels_keep_their_original_prediction_identity`; `detached_c7_label_uses_captured_margin_without_advancing_c1`; `configured_c7_and_pending_readiness_resume_without_double_admission`; `teacher_signal_does_not_fabricate_c7_reliability_or_attach_to_a_later_step` |
| Pre-label predictor and readiness latch | `src/unified/readiness.rs`, `src/unified/agent.rs` | `readiness_requires_58_correct_and_both_classes`; `laplace_predictor_can_emit_both_classes_from_real_label_updates`; `score_uses_immutable_prelabel_prediction_and_slides`; producer-driven coverage in `configured_host_c7_arrival_is_keyed_exactly_once_without_a_new_c1_step` and `configured_c7_and_pending_readiness_resume_without_double_admission` |
| Staged gate and continuation | `src/unified/agent.rs`, `src/unified/checkpoint.rs`, `src/unified/placement.rs` | `actual_staged_action_gate_rejects_ai_emotion_and_both_c9_vetoes_without_publication`; `staged_gate_refusals_are_exercised_through_probe_and_lesson_callback_paths`; `closed_action_gate_survives_checkpoint_until_explicit_host_recovery`; `deterministic_resume_continues_teacher_predictor_gate_probe_and_all_placements`; `passive_text_resume_keeps_its_own_path_and_symbol_stream`; `checkpoint_commit_marker_before_during_after_boundaries_fail_closed_or_non_exact`; `unresolved_teacher_intent_is_rejected_on_checkpoint_resume`; `unresolved_placement_intent_is_rejected_on_checkpoint_resume` |
| Preview equivalence and scaling | `src/interconnect/mod.rs`, `src/meta_cognition/engine.rs` | `staging_counts_real_path_and_history_copies_not_only_replayed_frames`; `preview_matches_replay_reference_without_advancing_live_state`; `detached_teacher_arrivals_replay_without_c1_decision_epochs` |
| Docs/catalog/boundaries | `README.md`, `AUDIT.md`, `SPECS/INTERCONNECTION.md`, `DIAGRAMS/build_system_map.py` and generated system-map HTML | frozen catalog regression in `configured_c7_flows_through_callback_and_frozen_json_judgement_paths`; generated diagram reports are described in the handoff |

## Out of scope

External teacher LLM integration, AGI claims, autonomous action/placement authority, passive-text-to-C1–C9 wiring, learned placement policy, arbitrary crash recovery, and previous-generation rollback are not acceptance requirements for this increment.

## Validation status

Local Rust tools (`cargo`, `rustfmt`, and `rustc`) were unavailable in the workspace, so no local compile/test result is claimed. The merged baseline `b8b66c6fa395e1f5e7a18537f477f5b76de61f65` passed [model CI](https://github.com/nexuss0781/Soul/actions/runs/50546619532) and [teacher-tools CI](https://github.com/nexuss0781/Soul/actions/runs/50546619526). Those runs validate the baseline, not later experimental heads.

The clean source tree at `89daf8ce648e4b8c76a8a612b1442d63bb7e0f6e` passed both required workflows: [unified-model-ci run 50558442462](https://github.com/nexuss0781/Soul/actions/runs/50558442462) and [unified-teacher-tools run 50558442463](https://github.com/nexuss0781/Soul/actions/runs/50558442463). The model run passed formatting, strict Clippy, debug and release root tests, Stage 8 and negative-affect checks, active-inference, Emotion, memory, text-perception, and CLI demo/resume; the teacher-tools run passed its formatting, strict Clippy, and component suites. These are validation of that head, not evidence that the unresolved preview-cost criterion passed. No experimental diagnostic run is represented as required CI validation.

### Final preview-cost qualification (PR #58)

The persistent staging changes bound history *copying*, not all work performed by a preview. On the adversarial residual series exercised by `interconnect::tests::preview_counts_actual_detector_search_on_adversarial_histories`, a real `preview_frame` made 129 and 513 detector maximum-search visits at histories of 128 and 512 frames respectively. Its candidate output is checked against the corresponding committed step. The independent `g512_budget` detector test also exercises the existing `max(64 log²(t), t/8)` cap. Change-point handling additionally traverses stored increments and calibration examples for refitting. Consequently the handoff's full per-proposal sublinear-work criterion is **not verified and is violated by the measured search path**; copy-count measurements and passing CI are not conformance evidence for that criterion.

Closing this gap requires an exact-semantics-preserving detector/refit design and end-to-end operation-count evidence covering normal, adversarial, and change-point paths. Reducing the existing search cap or silently changing estimator/calibrator results is not an equivalent fix. The remaining implementation is a draft, not a final conformance signoff. The teacher remains an admission interface rather than an external teacher LLM, and no AGI or autonomous authority claim is made.

### Subsequent partial preview optimizations

The detector heap now carries references to the same immutable block-tree nodes instead of repeatedly traversing from the root for each bound. The heap key and visit budget are unchanged. A reference-algorithm test compares results and visit counts, including budget exhaustion; an instrumented 512-frame adversarial example reduced root-traversal edges from 8,212 to 9 while still performing 513 heap pops. This is an improvement, **not** a sublinear bound on the search itself.

A discarded preview which would refuse a change point for fewer than 100 labels now returns the same refusal without first scanning increments for a tempo fit. The actual committed engine step retains its previous ordering. Instrumented replay comparisons at 128 and 512 frames show zero preview tempo visits versus 10,449 and 41,553 for the original refusal path. At 100 labels, the successful refit still performs those scans. This does not resolve the full preview-cost acceptance item; successful change-point fits and detector searches can still scale with history.

### Preview-cost conformance review (2026-12-19)

An experimental head, `57dc43b0ac2b66eaead4df22d4f3320195f4013e`, was examined with the temporary [diagnostic workflow run](https://github.com/nexuss0781/Soul/actions/runs/50558094230). That workflow only captured output and always exited successfully; it is **not** either required validation workflow. Its strict Clippy capture passed, while the root library test capture reported 157 passing and four failing tests. The four failures occurred in preview-cost assertions added or extended by the experiment; two were in pre-existing tests whose coverage was extended. The adversarial measurement printed by the experiment was:

```text
(history frames, total counted work, detector visits)
(128, 276, 129)
(512, 671, 513)
(2048, 2207, 2049)
```

The experiment was reverted. The source files in the final tree match `b8b66c6`; the temporary workflow and its non-production instrumentation were removed. The measurements above are evidence about the experiment, not a claim that the reverted tree passed those new assertions.

**Sign-off blocker under the fixed contract.** The requested exact-semantics-preserving sublinear bound conflicts with the pinned detector behavior:

- `meta_cognition/Verifications/Papers.md` Thm 6.11(i′) explicitly states that the exact maximum is `Θ(T)` in the worst case and constructs the attaining prefix family. `meta_cognition/Verifications/Engineering.md` §5 accordingly specifies the cap `max(64·log₂²T, T/8)` and a typed `Capped` result.
- `tests/meta_cognition_c5_detector.rs::g512_budget` requires `ops == cap` and `ops == d.maximum_visits`. At `n = 262144`, the cap is `n/8 = 32768`. Preserving that result and honestly counting the visits therefore does not demonstrate sublinear adversarial work. Lowering the cap, reporting fewer visits than were performed, or deleting/weakening the assertion would violate the stated constraints.
- The successful change-point path still performs full-history tempo estimation and calibration fitting. The existing early refusal for fewer than 100 labels does not bound a successful refit, and no exact bounded replacement was demonstrated.

Consequently `CONFORMANCE_CHECKLIST.md` remains **NOT CONFORMANT**. A CONFORMANT verdict would require an explicit contract decision to relax either the pinned exact/capped detector behavior or the sublinear worst-case requirement; neither decision was made, and no safety assertion was weakened to obtain green CI.
