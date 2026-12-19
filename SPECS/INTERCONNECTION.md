# Unified runtime interconnection — current implementation and boundaries

**Status:** mixed: the production `UnifiedAgent` lesson path, staged action validation, journaled C1–C9 replay, and typed host-side placement are implemented. This is not evidence that every subsystem edge is live. The external teacher LLM is not attached; C7 reliability admission and learned metacognitive placement are deferred; handover readiness is `not_ready` until a valid signed pre-label predictor exists.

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

The candidate active-inference step runs on a detached model copy with copied learner evidence and the saved episode snapshot (including its RNG). C1–C9 is previewed from the current replayed frame history. The agent checks:

- nonempty action marginal with finite values in `[0,1]`, sum within `1e-9` of one, and a positive probability for the selected in-range action;
- finite G values;
- positive finite expected/inferred precision and finite Emotion state scalars;
- finite/ranged C1–C9 confidence and effort diagnostics.

Policy is explicit: `continue_work == false` and C9 `effort.stop == true` veto; alarms and change-point signals are advisory and journaled. Only after acceptance is the staged model/evidence/snapshot published. Rejection writes a refusal marker and advances the allowed memory clock, but does not update the authoritative model, learner evidence, affect, snapshot/RNG, lesson episodes, or layers. The gate closes and remains closed across checkpoint/resume until the host calls the explicit metacognition-authorized recovery API with a rationale. No physical actuator is claimed.

Separate persistent stores are not an all-or-nothing transaction for an already accepted step. The whole-checkpoint manifest prevents a mixed artifact set from being called exact; it does not roll back a failed store write.

### Teacher feedback and C7

A teacher event is keyed by the judged episode and a stable identity derived from episode key plus comfort. The event intent is journaled before applying the Emotion/habit update; completion is recorded afterward. Identical completed retries are idempotent. Conflicting corrections are refused; no silent overwrite or revision policy exists. Separate episodes may be judged out of order. Incomplete intents and legacy unkeyed signal records fail restore closed. Neutral judgments are auditable and do not create a binary C7 label.

The frozen teacher payload does not provide a teacher error-rate estimate, its calibration sample size, or C1 arrival epoch. Therefore comfort polarity is not mapped to C7 error rate, nanoseconds are not mapped to C1 epochs, default-tau is not represented as teacher confidence, and no C7 record is fed into a later unrelated active-inference frame. C7 label admission remains unavailable until an honest reliability and event-arrival contract is defined. The external JSON schema remains unchanged.

### Handover readiness

The previous rule `reported_confidence >= 0.5` was constant true for normal nonnegative margins and is withdrawn. Production handover samples/latches are disabled; legacy markers are ignored and the host reports `not_ready: no signed pre-label predictor`. There is no automatic takeover of actions or placement. Readiness-only semantics would require a separate permission-gated design even after a predictor exists.

### Typed placement API

`TeacherPlacementRequest` is an embedding-host API, not a JSON tool. It admits only `Teacher` or `Metacognition` actors, nonempty keys and key/value fields up to 4096 bytes. Skill requests carry no descriptive value: the procedural store records practice strength only. The other kinds route to semantic, episodic, short-term, or working memory. Short-term and working-memory retention are bounded and eviction is possible. The adapter journals attributable intent/commit markers. The 13-tool catalog does not expose placement.

## Persistence and exactness

`UNIFIED-CHECKPOINT.v1` is written after the checkpoint artifacts, notebook, symbols, and MemoryLayers stores. It inventories relative paths, sizes, and checksums. Resume parses core stores, validates the inventory, then checks config and reconstructs the agent. A missing marker is legacy/non-exact; a mismatch or symlink is rejected. Versioned journal markers carry gate state, operation id, and clamp count. C1–C9 is rebuilt by exact-bit frame replay. Incomplete teacher events refuse restore. Halted snapshots fail closed rather than silently clearing the halt. Envelope history is transient but future operation ids continue from the checkpoint marker.

This is an explicit commit-marker scheme, not an atomic multi-file directory swap: the prior generation is not retained, and an interrupted overwrite may require backup restoration or non-exact recovery. Exactness applies to a validated committed inventory and the persisted future-decision state; it is not a guarantee of atomic rollback for an arbitrary crash or external side effect.

## Capability matrix

| Edge / feature | Current status | Boundary |
|---|---|---|
| CLI / frozen dispatcher → `UnifiedAgent` | Implemented | external teacher LLM absent |
| Active-inference action → C1–C9 | Implemented on lesson, explicit-step, and probe paths | passive text is not claimed to feed this bridge |
| C1–C9 replay after resume | Implemented from exact-bit journal frames | malformed/legacy embedded teacher frames fail closed |
| Current action validation | Staged before publish | alarms advisory; C9 stop/continue veto; no physical actuator |
| Teacher polarity → Emotion/habit | Implemented for keyed episode | C7 reliability/certificate withheld |
| Handover accuracy/takeover | Not ready | signed pre-label predictor and separate authorization design missing |
| Five typed memory placements | Implemented through host API | catalog unchanged; no learned placement policy; bounded retention |
| Whole-mind resume exactness | Manifest-verified supported state | no previous generation retention or multi-store rollback |
| Legacy `SoulModel` | Compatibility-only | distinct semantics intentionally preserved |

## Deferred acceptance work

1. Define a signed, observable pre-label predictor for acceptability, capture immutable prediction identity before label arrival, and validate both classes, balanced data, duplicates, sliding window, and 58/64 threshold. Until then, no latch.
2. Define how teacher reliability and arrival epoch are supplied without fabricating values or changing the frozen JSON contract. Until then, no production C7 teacher record.
3. Regression coverage now verifies unresolved teacher and placement intents are rejected on checkpoint restore. Add fault-injected crash/retry coverage for every write boundary, and compare uninterrupted vs resumed deterministic outputs across passive text, open/closed gate, teacher events, and all placement kinds.
4. If whole-directory rollback is required rather than explicit non-exact/error, introduce generation directories and an atomic current-generation pointer while preserving legacy readers.
5. Integrate an external teacher LLM only as a separately authorized embedding-host project; do not imply that the current toy callback is an LLM.
