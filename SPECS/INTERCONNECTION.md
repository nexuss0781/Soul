# Unified runtime interconnection — current implementation and boundaries

**Status:** the production `UnifiedAgent` lesson path, staged action validation, ordered C1/C7 journal replay, typed host-side placement, and bounded readiness-only predictor are implemented. C7 is available only after explicit embedding-host registration of caller-supplied calibration data; the default remains visibly unavailable. The readiness latch is operational telemetry and never transfers authority. The external teacher LLM and learned metacognitive placement remain out of scope.

The teacher-facing catalog stays exactly 13 tools. No JSON name, argument, or schema is added or repurposed here.

## Production boundary

```text
CLI / frozen 13-tool dispatcher
              │
              ▼
       UnifiedAgent (production owner)
        ├─ active-inference proposal → detached staging → pre-commit gate
        ├─ accepted step → lesson episode + Emotion snapshot + C1–C9 frame
        ├─ teacher judgment for episode key → intent/commit journal → Emotion/habit path
        ├─ optional typed placement request → MemoryLayers (embedding-host API only)
        └─ checkpoint → versioned artifact inventory/commit marker → resume validation

SoulModel / PracticeOptions
  └─ retained source-compatible Lesson L API; not the CLI or tool host
```

The CLI's teacher is a deterministic toy-environment callback. No external LLM is present. The public compatibility `SoulModel` remains available and has different historical feedback semantics; it is not silently redirected to `UnifiedAgent`.

## Implemented behavior

### Staged action validation

The candidate active-inference step runs on a detached model copy with copied learner evidence and the saved episode snapshot (including its RNG). C1–C9 is previewed from a fork of the current validated engine state, sharing unchanged detector nodes and chunked histories (without replaying historical frames for each proposal). The agent checks:

- nonempty action marginal with finite values in `[0,1]`, sum within `1e-9` of one, and a positive probability for the selected in-range action;
- finite G values;
- positive finite expected/inferred precision and finite Emotion state scalars;
- finite/ranged C1–C9 confidence and effort diagnostics.

Policy is explicit: `continue_work == false` and C9 `effort.stop == true` veto; alarms and change-point signals are advisory and journaled. Only after acceptance is the staged model/evidence/snapshot published. Rejection writes a refusal marker and advances the allowed memory clock, but does not update the authoritative model, learner evidence, affect, snapshot/RNG, lesson episodes, or layers. The gate closes and remains closed across checkpoint/resume until the host calls the explicit metacognition-authorized recovery API with a rationale. No physical actuator is claimed.

Separate persistent stores are not an all-or-nothing transaction for an already accepted step. The whole-checkpoint manifest prevents a mixed artifact set from being called exact; it does not roll back a failed store write.

### Teacher feedback and C7

A teacher event is keyed by the judged episode and a stable identity derived from episode key plus comfort. The event intent is journaled before applying the Emotion/habit update; completion is recorded afterward. Identical completed retries are idempotent. Conflicting corrections are refused; no silent overwrite or revision policy exists. Separate episodes may be judged out of order. Incomplete intents and legacy unkeyed signal records fail restore closed. Neutral judgments are auditable and do not create a binary C7 label.

The frozen teacher payload still provides no teacher error-rate estimate or calibration sample size. An embedding host may explicitly register finite `e`, `n >= 100`, bounded provenance, and confidence/default-τ capability; this data is caller-supplied and provenance is not independently verified. Without registration, the ordinary keyed Emotion/habit path runs, a diagnostic records C7 unavailable, and no reliability is inferred or admitted retroactively. Configured non-neutral polarity is used as `z` only as a judgment of the named action; a detached C7 arrival uses that episode's pre-label C6 margin and an ordered C7 arrival sequence without advancing C1 or creating another AI action. Neutral labels are excluded. Configuration, event identity, original episode key and arrival metadata replay from versioned journal entries. The external JSON schema remains unchanged.

### Handover readiness

The previous rule `reported_confidence >= 0.5` is withdrawn. The current transparent predictor keeps positive/negative counts per `(stage, action)` with Laplace `(1,1)`, captures the binary prediction, score, version, episode key and ordering before the label, and scores the captured prediction before updating counts. Neutral and duplicate judgments are excluded; the last 64 unique labeled samples are retained, and the one-way latch opens only at 58/64 correct with at least 16 labels of each class. At most 4096 unlabelled readiness predictions are retained; when full, the oldest pre-label prediction is evicted and a later judgment is visibly excluded from readiness rather than attached elsewhere. The independently keyed pre-label C6 context remains journaled, so the predictor cap does not discard an otherwise configured C7 arrival. Checkpoints persist/replay predictions, pending entries, the window and latch; legacy checkpoints lacking this state are non-exact and unlatched. This is modest operational readiness telemetry, not a calibration/generalization claim. It never transfers action or placement authority.

### Typed placement API

`TeacherPlacementRequest` is an embedding-host API, not a JSON tool. It admits only `Teacher` or `Metacognition` actors, nonempty keys and key/value fields up to 4096 bytes. Skill requests carry no descriptive value: the procedural store records practice strength only. The other kinds route to semantic, episodic, short-term, or working memory. Short-term and working-memory retention are bounded and eviction is possible. The adapter journals attributable intent/commit markers. The 13-tool catalog does not expose placement.

## Persistence and exactness

`UNIFIED-CHECKPOINT.v1` is written after the checkpoint artifacts, notebook, symbols, and MemoryLayers stores. It inventories relative paths, sizes, and checksums. Resume parses core stores, validates the inventory, then checks config and reconstructs the agent. A missing marker is legacy/non-exact; a mismatch or symlink is rejected. Versioned journal markers carry gate state, operation id, clamp count, teacher reliability configuration, keyed C7 arrivals, pre-label predictions and readiness labels/latch. C1/C7 is rebuilt in journal order. Preview shares immutable history and copies modified detector paths and bounded history chunks; a test counts actual path-node and history-element copies. This bounds staging copies, not all preview computation: the detector maximum query and change-point recalibration can still require history-dependent work. Incomplete teacher events refuse restore. Halted snapshots fail closed rather than silently clearing the halt. Envelope history is transient but future operation ids continue from the checkpoint marker.

`Interconnect::last_preview_work`, `last_commit_work`, and `last_restore_work` expose deterministic production work reports, also surfaced by `UnifiedAgent`. `PreviewWork::proposal_budget` declares the corresponding per-proposal caps, including detector searches, refit scans, estimator work, materialization, and path/chunk copies. Restore replay is accumulated and reported separately. Under the explicit §4 contract amendment in `FINAL_IMPLEMENTATION_HANDOFF.md`, these budgets include the pinned detector's linear worst case and successful history refits; they are not a universal sublinear claim. The compatibility `StepOutput::operations` report and all numerical/error behavior remain unchanged.

This is an explicit commit-marker scheme, not an atomic multi-file directory swap: the prior generation is not retained, and an interrupted overwrite may require backup restoration or non-exact recovery. Exactness applies to a validated committed inventory and the persisted future-decision state; it is not a guarantee of atomic rollback for an arbitrary crash or external side effect.

## Capability matrix

| Edge / feature | Current status | Boundary |
|---|---|---|
| CLI / frozen dispatcher → `UnifiedAgent` | Implemented | external teacher LLM absent |
| Active-inference action → C1–C9 | Implemented on lesson, explicit-step, and probe paths | passive text is not claimed to feed this bridge |
| C1/C7 replay after resume | Implemented from ordered exact-bit frames and detached keyed label events | malformed/legacy embedded teacher frames fail closed |
| Current action validation | Staged before publish | alarms advisory; C9 stop/continue veto; no physical actuator |
| Teacher polarity → Emotion/habit | Implemented for keyed episode | ordinary path remains when C7 host configuration is absent |
| Configured C7 reliability arrival | Implemented with host-supplied validated metadata | provenance is caller-supplied, not verified; frozen JSON unchanged |
| Readiness prediction/latch | Implemented, bounded, pre-label and readiness-only | no automatic authority transfer or competence claim |
| Five typed memory placements | Implemented through host API | catalog unchanged; no learned placement policy; bounded retention |
| Whole-mind resume exactness | Manifest-verified supported state | no previous generation retention or multi-store rollback |
| Legacy `SoulModel` | Compatibility-only | distinct semantics intentionally preserved |

## Explicitly out of scope

- External teacher LLM integration, AGI claims, automatic authority transfer, and learned/autonomous placement.
- Wiring passive text into C1–C9; passive text remains its own path.
- Atomic rollback to an older checkpoint generation or arbitrary crash recovery beyond fail-closed/non-exact reporting at the named boundaries.
- Migration of the distinct compatibility `SoulModel` API into `UnifiedAgent`.
