# Unified runtime continuity and teacher-readiness audit

**Date:** 2026-12-18 UTC
**Base:** `main` at `0e2254cf4fdee5e539918bddd90d3e902f7eab19` (merged PR #54)
**Scope:** F1–F8 from the supplied engineering closure report. This file records implementation boundaries and validation status for the current follow-up; green checks on PR #54 are historical evidence only.

## Decision

The earlier audit overstated pre-effect gating, handover accuracy, C7 teacher-record semantics, and whole-mind exactness. Those claims are withdrawn. The production CLI and frozen dispatcher use `UnifiedAgent`; public `SoulModel` remains an intentionally retained compatibility implementation and is not evidence of a second production host.

The following are deliberately **not represented as completed**:

1. **Handover readiness (F2): `not_ready`.** There is no valid signed pre-label predictor for action acceptability. C6 confidence is not used as a binary prediction, legacy accuracy markers are ignored, and no production latch/takeover can occur.
2. **C7 teacher reliability (F4): deferred.** The frozen teacher interface reports polarity but not a calibrated error rate, calibration sample size, or C1 arrival epoch. The host does not synthesize those values or pass the judgment to C7. The 13 JSON tool names and schemas remain unchanged.
3. **External teacher LLM and automatic placement learning: future integration.** Typed placement is host-only. No LLM is attached, and no metacognitive placement learner is implemented.

These are precise scope decisions, not inferred success claims. A request to have the external LLM emit placement JSON would require an explicit change to the frozen catalog contract.

## Implemented corrections

### F1 — pre-commit action gate

- Active-inference execution is staged against a detached model copy, copied evidence, and the saved engine snapshot. Staging carries its RNG and affect state; rejection leaves the authoritative factors, evidence, affect, snapshot, RNG, episode store, and layers untouched.
- C1–C9 is previewed from replayed input frames before publication of the staged action. The validator checks the selected-action distribution, G values, precision/continuous affect scalars, and C1–C9 confidence/effort telemetry.
- Policy: C9 `continue_work=false` or `effort.stop=true` vetoes the proposed step; a C4 alarm or change-point is advisory and recorded, not a vote. Teacher signals do not write A–E or precision directly.
- Rejection records a refusal marker and clock advancement only, closes the persistent action gate, and returns `ActionGated`. Gate state is restored from versioned journal markers. Old checkpoints without a gate marker restore closed and non-exact. Recovery is a separate host API requiring the metacognition actor and a bounded rationale; it is not a JSON tool.
- The same open-gate check precedes lessons, explicit steps, probes, placements, teacher signals, reinforcement, forget, and replay. Existing actor permissions remain independent.

The gate covers the model's simulated action/learning effects; the repository has no physical actuator. Post-validation I/O failures across separate stores are not rolled back in memory. The checkpoint commit marker prevents such mixed files from being reported exact on a later restore; see F6.

### F3 — teacher-event attribution and retry behavior

- A correction is anchored to its judged episode key. A deterministic event identity is derived from that key and the signed comfort value.
- An identical committed retry returns its prior delta without repeating Emotion or habit updates. A conflicting correction for the same episode is refused; no implicit revision policy is installed. Different episode keys can be judged out of order.
- The journal records an intent before applying state changes and a completion marker after them. An unresolved intent, orphan completion, legacy signal without replay-safe identity, or legacy C1 frame carrying an unkeyed teacher record fails restore closed. The gate stays closed if event application exits after intent.
- Neutral judgments remain auditable but do not create C7 labels. Since C7 reliability semantics are deferred (F4), accepted teacher events currently update the judged episode, Emotion, and bounded habit path only; they are **not** moved to a later unrelated C1 epoch.

A crash after intent is fail-closed rather than automatically rolled back/replayed. Recovery/transactional replay of a partially applied teacher event remains a deferred engineering item; do not call that crash window solved.

### F5 — typed host placement

- `TeacherPlacementRequest` is a host integration API, not a JSON tool. Only `Teacher` and `Metacognition` actors are accepted; fields are limited to 4096 bytes, keys must be nonempty, and skill values must be empty because the procedural layer stores practice strength, not a descriptive procedure.
- Intent and commit markers are attributed in the lesson journal. Skill readback returns the current strength's exact f64 bits. Temporary and current-task items use their bounded native stores and remain subject to eviction/retention.
- The tool catalog remains the frozen 13 names/schemas. The adapter does not grant a teacher LLM access until an embedding host explicitly calls it.

## Checkpoint exactness (F6)

- `UNIFIED-CHECKPOINT.v1` is written last and contains a sorted recursive inventory of relative file paths, sizes, and checksums for model, learner evidence, Emotion, snapshot, config, notebook, symbols, and all layer stores. Resume validates it after parsing core artifacts and before constructing the agent.
- Missing manifest means legacy/non-exact restore. A manifest mismatch, symlink, unknown journal version, incomplete teacher event, or incompatible legacy embedded C7 frame is rejected or explicitly marked non-exact; it cannot silently report exact.
- The checkpoint journal includes gate state, operation-id counter, clamp count, and event lifecycle. Active-inference and C1–C9 state is replayed from exact-bit journal frames. Habit state is reconstructed from factor E. Envelope history is intentionally transient; the next operation id is restored.
- Files are written independently and the manifest acts as the final commit marker. This does not retain a previous generation and does not make every multi-store write atomic. An interrupted write may require restore from backup or explicit non-exact recovery. Exactness means the manifest-verified artifacts and listed future-decision state agree; it is not a claim that arbitrary host side effects are transactional.

### F7 — legacy boundary

`SoulModel` and `PracticeOptions` remain source-compatible. Their historical outcome/feedback semantics, ablations, and artifacts do not implement the unified Emotion-first teacher path, the staged action gate, C1–C9 replay, or the unified manifest. They are not used by `src/main.rs` or the frozen tool dispatcher. No semantic migration or deletion was made.

### F8 — documented topology

README, this audit, `SPECS/INTERCONNECTION.md`, and the generated diagram sources distinguish implemented runtime paths, the host-only placement door, retained legacy APIs, and the not-ready/deferred teacher and handover paths. Storage is bounded; no memory is described as permanent or unforgettable.

## Acceptance matrix

| Claim | Evidence/implementation | Status |
|---|---|---|
| CLI and frozen dispatcher share one unified production host | `src/main.rs`, `src/unified/tools.rs` | Implemented; legacy API remains explicitly separate |
| Candidate action is staged and gate checked before publish | detached candidate in `src/unified/agent.rs`; C1–C9 `Interconnect::preview` | Implemented; cross-store failure rollback is not atomic |
| Gate survives restart and requires explicit recovery | versioned gate markers, closed restore behavior, host recovery method | Implemented; targeted CI test added |
| Teacher event stays on its episode and identical retry is idempotent | intent/commit journal markers and duplicate/conflict handling; regression test for unresolved-intent checkpoint restore | Implemented for completed events; recovery after intent is fail-closed, not automatic replay |
| C7 reliability/polarity/timing are truthful | no polarity-to-error-rate conversion; C7 withheld absent calibration fields | Deferred pending a valid teacher reliability contract |
| Handover accuracy is meaningful | production predictor and latch disabled; status is `not_ready` | Deferred pending signed pre-label predictor and validation data |
| Five placement kinds have real host semantics | bounded authorized adapter + native readback; regression test for unresolved-intent checkpoint restore | Implemented; no teacher JSON placement tool; recovery after intent is fail-closed |
| Resume cannot silently label mixed artifacts exact | recursive manifest validation, runtime marker, gate state, replayed frames | Implemented; incomplete atomic publication may yield explicit non-exact/error |
| Legacy `SoulModel` boundary is honest | README/API docs and no production dispatch | Implemented |
| Diagram and docs match the runtime | generator executed; generated HTML checked for stale handover claims | Updated; Python syntax and diff whitespace checks pass, Rust/CI validation pending |

## Validation record for this follow-up

No local builds or tests are run under the standing repository constraint (`cargo`/`rustfmt` are also absent in this sandbox). The diagram generator ran; its Python syntax check and `git diff --check` pass. Two regression tests now persist unresolved teacher-event and placement intents into a checkpoint and assert restore rejects them fail-closed. They do not claim automatic recovery or exercise every process-kill point. Both GitHub Actions workflows must validate the final commit; no workflow run exists yet. Checks from PR #54 do not validate this follow-up. Full fault injection at every write boundary, deterministic control-vs-resume comparison across every event boundary, passive-text-to-C1–C9 wiring, and a C7 reliability acceptance suite remain named limitations.
