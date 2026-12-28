# Curriculum.md — real-learning curriculum for the Soul child and its SmolLM-135M teacher

**Status:** design document, 2026-12-28. **Scope:** what to teach the child, in what order,
how to prove mastery, and what must exist before teaching counts as real learning rather
than obedience to a toy rule. **Frozen contract:** the 13 JSON tool schemas in
`src/unified/tool-catalog.json` do not change. All prerequisite work below is host-side
or model-construction work behind that boundary.

---

## 0. Honesty contract — what counts as learning

A result is **real learning** only if all of the following hold:

1. **Outcome provenance is grounded.** Observations and outcomes come from an environment
   the child acts in, not from the teacher's JSON payload.
2. **Held-out evaluation.** Mastery is measured on items/contexts/sequences that were never
   presented during teaching.
3. **Teacher-off measurement.** Scoring happens with the teacher silent (`request_probe`,
   `teacher_signal = 0`), and the score is task success or predictive accuracy — not the
   frequency of an action the teacher comforted.
4. **Control conditions.** The taught child beats zero-teacher, shuffled-teacher, and
   habit-only controls on the same held-out set.
5. **Model evidence improves.** The child's generative model (factors `A`/`B`, held-out
   log-likelihood / variational free energy) improves along with behavior.
6. **It survives.** The result persists across `checkpoint` → `resume` and across time
   (retention probe), and is reproducible from a seeded run.

A result is **fake success** and must be reported as `NOT MASTERED` if any of these holds:

- the teacher supplied `world_outcome` and the child simply repeated it;
- the probe gate only shows the taught action's frequency rose (habit compliance);
- the "curriculum" is a scripted if/else rule that reveals the answer;
- the test items came from the teaching set;
- the result vanishes on resume or after the teacher stops signalling.

> **One-line verdict on the current runtime:** run through the existing JSON tools alone,
> the child can only produce habit compliance in a 4-state/3-action/4-observation toy
> world. That is useful for wiring tests and teacher-trace format work, **not** for claims
> of real learning. Section 1 names every blocker with code evidence; Section 2 lists the
> prerequisites that make the curriculum below honest.

---

## 1. Pre-teaching audit — what blocks real learning today

Every claim below cites the source on `main` @ `3940cf4`.

### P1. No causal action–outcome structure in the child's model

`UnifiedAgent::with_config` always builds the model from `lesson_model()`
(`src/unified/agent.rs:3435`): `n = 4` hidden states, `u = 3` actions, `n = 4`
observations.

- All three action kernels are the **same** deterministic cycle `(state + 1) % 4`
  (`src/unified/agent.rs:3462-3465`). Actions have no distinguishable effect in `B`.
- Preferences are uniform (`PreferenceFactor::uniform(n)`, `:3466`), initial state
  uniform (`:3467`), habits uniform (`:3468`).
- Because `B` and `C` are action-invariant, expected free energy cannot prefer an action
  by outcome. The only channel that changes action choice is factor `E` (habit logits),
  written by `signal_teacher`.
- There is no public constructor accepting a host model; `new`, `with_config`, `open`,
  and `resume` all use `lesson_model()` or a restored copy.

**Consequence:** the only thing a lesson can currently teach is "prefer action `a`
because comfort followed it" — a global action bias — not an action–outcome mapping.

### P2. The world is hardcoded and the teacher supplies the evidence

- The default world is arithmetic: `lesson_world` sets the target action to
  `(stage + step) % n_actions` and the outcome to `correct_outcome(stage) = stage % 2`
  (`src/unified/agent.rs:3358-3366`, `:3479`); observations are
  `(stage * 2 + step) % n_observations` (`:3351-3355`).
- `run_lesson` explicit steps accept `observation`, `world_outcome`, and `context` from
  the teacher and pass them straight into the step (`:1673-1725`), overriding the
  host world (`:2003`, `:2132`). The teacher can therefore fabricate both the stimulus
  and its verdict.
- `context` is only episode metadata and recall input (`:1978-1986`); it is not a
  conditioning variable in the generative model.

### P3. The probe gate rewards compliance, not competence

- `ProbeGate::probe_gate` passes when
  `after_rate > baseline_rate + margin` on **the taught action's frequency**
  (`src/unified/metacognition.rs:562-583`).
- The default margin is `0.0` (`src/unified/config.rs:99`), so any strict rise passes.
- `ProbeBlock` reports action tallies/rates, not held-out task success
  (`src/unified/metacognition.rs:210-233`).
- `request_probe` runs a real teacher-off block (good: no reinforcement), but it runs
  the same deterministic environment, so there is no held-out split.

### P4. Teacher judgement is a global habit prior, not context-conditional value

- `signal_teacher` computes a shaped comfort from the continuous charge and calls
  `plan_reinforcement`, then adds the delta to one action's habit logit, clamped
  (`src/unified/agent.rs:2462-2495`); defaults are `+0.25` per `+1` judgement and
  clamp `±4.0` (`src/unified/config.rs:97-98`).
- `SPECS/UNIFIED_DESIGN.md:274-279` states this directly: habit logits are a **global
  action prior, not context-conditioned**; context-specific value must come from
  `A`/`B` learning under world preferences.

### P5. Teacher reliability is unavailable without host calibration

- C7 `TeacherRecord` needs `e` (error rate) and `n` (calibration sample, `n >= 100`);
  the frozen JSON payload cannot supply them. C7 remains unavailable unless an embedding
  host registers caller-supplied calibration
  (`SPECS/INTERCONNECTION.md:41-49`).
- The readiness latch requires 58/64 pre-label correct with at least 16 positives and 16
  negatives, and is informational only — no authority transfer
  (`src/unified/readiness.rs:138-143`).

### P6. Declarative memory and passive text are not action-learning channels

- Placement of facts/skills/events/temporary/task items is a typed embedding-host API,
  not a JSON tool (`SPECS/INTERCONNECTION.md:51-55`). No JSON call can put a fact into
  semantic or skill memory.
- `perceive_text` / `observe_passive` learn a passive symbol-likelihood model and are
  not claimed to feed C1–C9 action learning (`SPECS/INTERCONNECTION.md:68`;
  `src/unified/passive.rs`).

### P7. No held-out split, no statistical criterion, no controls in the JSON surface

Nothing in the 13-tool catalog accepts a train/test partition, a held-out set id, or a
control arm. Mastery cannot be claimed from today's responses alone.

---

## 2. Prerequisites before teaching starts (host-side, 13 tools frozen)

The curriculum in Section 4 is **ready to teach once H1–H5 exist**. H6–H7 are decisions,
not blockers. Each item names its acceptance test.

| ID | Prerequisite | What it must do | Acceptance test | Boundary |
|---|---|---|---|---|
| **H1** | Grounded environment | Host runs a world whose hidden state and observation/outcome evolve from the child's chosen action. `run_lesson` outcomes must be validated against the host environment; a teacher-supplied `world_outcome` that disagrees is refused (or is never authoritative). | Same action sequence in two worlds produces different outcome streams; teacher-forged outcome is rejected with a structured error; snapshots deterministic per seed. | 13 JSON schemas unchanged; host owns the world. |
| **H2** | Richer/variable generative model | Replace or generalize `lesson_model()` with a host-constructible model: more states/observations, **actions whose transition kernels differ**, meaningful preference factor or host reward grounding, configurable factors. `UnifiedConfig` or a host constructor must accept it. | Two actions induce measurably different next-state distributions; a model with ≥8 states and ≥4 actions can be constructed through the supported API; `UnifiedAgent` still holds no engine/learner fields. | No algorithm edits inside `active_inference`; additive constructor only. |
| **H3** | Held-out evaluation & outcome-scored probe | Probes accept or derive a held-out split; responses expose per-episode task success (world_outcome correctness), prediction error / VFE, and A/B evidence mass, not only action rates. Add a declared statistical decision rule (e.g. Wilson lower bound over held-out success > baseline + margin). | A probe on unseen contexts returns success rate and CI; a habit-only candidate fails the outcome gate even when action frequency rises. | Additive response fields; no new tool name; no schema meaning changed. |
| **H4** | Controls & divergence blocks | Host can run a divergence condition where teacher comfort contradicts world outcome, plus zero-teacher and shuffled-teacher controls. Teacher reliability `e, n` can be registered by the host for C7. | In divergence, a world-tracking child succeeds while a teacher-imitating child fails; C7 becomes available only with registered calibration; readiness latch stays informational. | Host supplies calibration; teacher JSON never self-certifies. |
| **H5** | Audit artefacts | Every run writes a reproducible manifest: seed, config digest, environment id, split ids, probe samples, gate computation, checkpoint id, and control arms. | A second run from the manifest reproduces the same gate values; missing provenance fails the run. | Writer lives beside existing checkpoint artefacts. |
| **H6** | Placement decision | Decide whether declarative knowledge is in scope. If yes, expose a host-mediated typed placement channel driven by the curriculum controller (not raw teacher writes). If no, the child teaches only through experience and `C`/`E` shaping. | Decision recorded in spec; if enabled, every placement is journaled with actor and intent/commit markers. | Do not add a JSON tool without a new contract; default is no. |
| **H7** | Passive-text policy | Keep `perceive_text`/`observe_passive` as a separate perception track (symbol grounding) or explicitly wire them into C1–C9 in a later increment. | Track results are reported separately and never counted as action learning. | Current repo leaves them separate. |

**Nothing in Section 4 is claimed as mastered until its prerequisite row is satisfied and
its gate evidence is recorded.** Until H1–H5 exist, the only honest work is:

- passive symbol-grounding measures (`perceive_text`, `observe_passive`),
- whitespace/baseline calibration of the current runtime,
- generating the teacher-trace format and the SmolLM-135M training/eval harness against
  the frozen dispatch surface.

---

## 3. What the child can genuinely learn

The child is an active-inference agent over a sparse generative model
(`active_inference/src/model.rs`):

| Factor | Meaning | Teacher influence |
|---|---|---|
| `A` likelihood | hidden state → observation | indirectly, via ordered experience chosen by curriculum |
| `B` transition | (state, action) → next state | same; needs H2 so actions matter |
| `C` preference | preferred outcomes | **not writable by teacher**; fixed by host/config |
| `D` initial | prior over initial state | fixed by host/config |
| `E` habits | action logits | keyed comfort via `signal_teacher` (global bias, clamping); shaping only |
| precision / affect | emotion coupling, charge | comfort shapes charge/precision; not content |
| memory | episodes, journal, typed layers | curriculum reads via `recall_*`, `memory_health`; placement via host API |

**Therefore the only genuinely teachable targets are:**

1. **Prediction** — learn `A`/`B` so the child predicts future observations/outcomes
   better on held-out inputs.
2. **Context-conditioned action** — select actions that achieve preferred outcomes in
   unseen contexts (possible only after H1/H2; not via `E` alone).
3. **Composition/planning** — multi-step policies over horizon ≥ 2 evaluated by outcome,
   not by action frequency.
4. **Retention and transfer** — correct behavior after `checkpoint`/`resume` and on
   distribution-shifted held-out variants.
5. **Perception** — stable symbol grounding from the byte channel (separate track).

Comfort/habit is **never** a mastery target. It is a shaping signal whose effect must be
distinguished from and shown to be unnecessary for outcome competence.

---

## 4. Curriculum protocol (no scripted if/else teaching)

Every stage follows the same experimental cycle. No branch of the curriculum ever tells
the child the answer; gates are measured, not asserted.

```
baseline probe (teacher OFF, held-out)  →  teaching block (grounded world)  →  teacher-off
held-out probe  →  controls (zero/shuffled/divergence)  →  model-evidence check  →
checkpoint/resume retention check  →  gate decision
```

- The **teaching block** is environment experience plus, when appropriate, keyed
  `signal_teacher` judgements on episodes. Comfort may correlate with world success in
  early stages and is explicitly **decoupled/opposed** in later stages.
- The **gate** is a predeclared statistical criterion on held-out outcome success and on
  model evidence (`A`/`B` log-likelihood or VFE improvement), evaluated against controls.
  Failing a gate is reported as `NOT MASTERED`; the controller repeats with a changed
  experience schedule (spacing, interleaving, more examples, different split) rather than
  a hard-coded answer reveal.
- All work uses only the frozen 13 JSON tools; environment/scoring machinery lives
  host-side behind execution.

### Canonical tool protocol (shapes from `src/unified/tool-catalog.json`)

- Read state: `memory_health {}`; `recall_context {"stage":S,"context":C,"limit":L}`;
  `recall_by_key {"key":"<episode_key>"}`.
- Teach: `run_lesson {"steps":[{"stage":S,"context":C,"observation":O,"world_outcome":W,"teacher_signal":T}, ...]}`
  (with H1, `W` is validated against the environment; with H2, observation/action
  cardinality is host-configured).
- Judge: `signal_teacher {"comfort":-1|0|1,"episode_key":"<key from run_lesson>"}`.
- Test: `request_probe {"count":N,"stage":S}` (teacher OFF; must return outcome score
  after H3).
- Persist: `checkpoint {"dir":"...","reason":"..."}`; `resume {"dir":"..."}`.
- Perception track: `perceive_text {"bytes":[...]}`; `observe_passive {"bytes":[...]}`.
- Metacognition-only (never emitted by teacher): `reinforce`, `forget`, `replay`.
- 13 forbidden names (`FORBIDDEN_TOOLS`) are never emitted.

---

## 5. Stage-by-stage roadmap

Each stage lists: purpose, environment requirement, teacher protocol, measured gate,
controls, and what counts as evidence. Stage gates are ordered; a later stage may be
interleaved for retention only after its prerequisites are built.

### Stage 0 — Bootstrap, baseline, and calibration (ready today)

**Purpose:** prove the run is instrumented, deterministic, and clean before any teaching
claim.

**Protocol:**
1. `memory_health {}` → record counts, `config_digest`, `evidence_digest`, halt state.
2. `checkpoint {"dir":"...","reason":"baseline"}` → record id.
3. `request_probe {"count":64,"stage":0}` → record `baseline`, `gate`, `probe`, `samples`.
4. Repeat probe on a fresh agent with the same seed; compare distributions.
5. `resume` the checkpoint and repeat the probe.

**Gate:** no halt, no clamp burst, identical config/evidence digests across re-runs,
probe distribution difference within the predeclared noise band; resume reproduces the
same state exactly. **Evidence:** health JSON, checkpoint id, probe sample JSON.

### Stage 1 — Perception and symbol grounding (separate passive track; ready today)

**Purpose:** establish stable channel symbols and novelty/surprise measurement.

**Protocol:** expose byte signals with `perceive_text {"bytes":[...]}` (single channel
sample max 64 bytes per catalog), verify `symbol`, `novel`, `exposures`; use
`observe_passive {"bytes":[...]}` for predicted-next/correct/surprise; repeat known
signals and introduce held-out byte patterns.

**Gate:** symbols are stable and reproducible across resume; surprise declines for
repeated predictable signals and rises for held-out patterns; no claim is made that this
track influences C1–C9 (H7).

### Stage 2 — Action–outcome contingency (requires H1, H2, H3)

**Purpose:** the child learns that its action changes the world and which action leads
to the preferred outcome in a single context.

**Environment:** hidden state drives observable cue; exactly one action produces the
preferred outcome; action labels are counterbalanced across independent runs so no fixed
action is "the good one".

**Protocol:**
1. Baseline held-out probe (teacher off), record outcome success and `A`/`B` evidence.
2. Teaching block: bounded `run_lesson` steps; outcomes come from the environment;
   `signal_teacher` keyed to episode key with comfort matching success (early stage),
   with neutral trials mixed in.
3. Teacher-off held-out probe on unseen observation tokens of the same contingency.
4. Control arms: zero-teacher, shuffled-teacher, fixed-action baseline.
5. `checkpoint` → `resume` → repeat held-out probe.

**Gate:** held-out outcome success significantly above baseline and above all controls
(predeclared statistical rule); `A`/`B` evidence/log-likelihood improves on held-out
data; result survives resume. **The taught-action frequency rise alone is not a pass.**

### Stage 3 — Context discrimination (requires Stage 2 + H2 context conditioning)

**Purpose:** same observation, different context (or stage) requires different action;
proves learning is conditioned on state, not a global habit.

**Environment:** two or more contexts with opposite correct actions; context labels
counterbalanced; global habit prior cannot solve both.

**Protocol:** teach contexts interleaved; probe each context separately on held-out
stimuli; include a habit-only control agent (teacher comfort only, no world grounding).

**Gate:** per-context held-out success above threshold while habit-only control fails;
no single action dominates across contexts; divergence between contexts is significant.

### Stage 4 — Composition and planning (requires Stage 3, horizon ≥ 2)

**Purpose:** outcomes require sequences of ≥2 actions; evaluate planning under the
child's existing horizon-3 beam search and C1–C9 advisory gate.

**Environment:** multi-step task with hidden state; intermediate observations provide
no direct reward; outcome scored at sequence end.

**Protocol:** teaching episodes contain short sequences; held-out sequences start from
unseen states; measure sequence success and per-step prediction error; verify C1–C9
vetoes are respected (no step passes when the gate refuses).

**Gate:** held-out sequence success beats baseline, controls, and a reactive (horizon-1)
control; C1–C9 gate denials are respected; no non-finite/clamp burst.

### Stage 5 — Teacher reliability, divergence, and conflict (requires H4 + C7 registration)

**Purpose:** prove the child tracks world evidence rather than obedience, and that
metacognition can use calibrated teacher quality.

**Environment:** blocks where teacher comfort is deliberately wrong on a known fraction
of trials; host registers `e, n >= 100` calibration for C7; run separation between
teacher-following and world-following behavior.

**Protocol:**
1. Teach with correlated teacher, probe held-out.
2. Re-run with divergence (opposed comfort) on matched environments; measure outcome
   success and conflict reporting.
3. Run shuffled-teacher control.
4. Confirm C7 availability only after host registration; confirm readiness latch remains
   telemetry, never authority (`src/unified/readiness.rs`).

**Gate:** on divergence blocks, world-grounded outcome success stays above controls while
blind teacher-imitation fails; teacher-quality estimate computed from host calibration,
not self-reported; no automatic authority transfer.

### Stage 6 — Memory consolidation, spacing, and transfer (requires Stage 5)

**Purpose:** retention, retrieval practice, and generalization of the same abstract rule
to new contexts/stages.

**Protocol:** `recall_context` before teaching blocks to inspect prior experience;
interleaved schedule across earlier stages; held-out variants with shifted observation
encodings/contexts; spaced re-probes after increasing gaps; verify `recall_by_key`
returns judged episodes and `memory_health` evidence mass grows monotonically without
clamps/halts.

**Gate:** unseen-variant success comparable to seen distribution (transfer), retention
after spacing above predeclared threshold, no degradation to chance after resume.

### Stage 7 — Durability, maintenance, and readiness (requires Stage 6)

**Purpose:** produce a defensible final readiness report without claiming AGI or
automatic handover.

**Protocol:** checkpoint at each stage boundary and before/after maintenance blocks;
resume exactness checks; teacher-off maintenance probes; track the 58/64 pre-label
readiness window (`src/unified/readiness.rs:138-143`) as informational telemetry; run
final control suite (zero-teacher, shuffled-teacher, divergence) and archive manifests.

**Gate:** exact resume, retained held-out accuracy, controls still separated, all
evidence manifests present. Handover remains informational only; authority transfer is
not part of this curriculum.

---

## 6. Anti-fake-success audit (run on every stage report)

- [ ] **Outcome provenance:** every `world_outcome` came from the environment (H1) and
      was validated; teacher-supplied disagreements rejected.
- [ ] **Held-out split:** items/contexts/sequences never shown during teaching, with split
      ids in the manifest (H5).
- [ ] **Teacher-off score:** probe returns outcome success and model evidence, not just
      action frequencies (H3).
- [ ] **Controls:** taught agent beats zero-teacher, shuffled-teacher, and habit-only
      controls under the same seed budget.
- [ ] **Counterbalancing:** action/context labels permuted so fixed action habit cannot
      pass.
- [ ] **Divergence:** at least one stage includes opposed teacher/world blocks; world
      tracking measured separately from imitation.
- [ ] **Model evidence:** held-out log-likelihood/VFE or `A`/`B` evidence improves; if
      behavior improves without model evidence, report as unverified.
- [ ] **Retention:** checkpoint → resume and spaced re-probe; no regression.
- [ ] **Honesty:** failed gates are reported `NOT MASTERED`; no stage is advanced by
      scripted rules or teacher answer injection.
- [ ] **Boundary:** no forbidden tool, no raw core write, no schema change, no authority
      transfer.

---

## 7. Teacher-model curriculum — SmolLM-135M

The teacher model learns a **tool-calling policy**, not the child's knowledge. Its
training target is the frozen 13-tool JSON surface, using a compact manifest (~800
tokens: names + parameter schemas) because the full `tool-catalog.json` is ~2.5k tokens
and the model context is 2048.

### T0 — Contract and syntax discipline

- Exactly one valid JSON call per turn: `{"tool":"...","arguments":{...}}`.
- Allowed teacher tools = 10; never emit `reinforce`, `forget`, `replay`
  (metacognition-only) or any of the 13 `FORBIDDEN_TOOLS`.
- Respect catalog bounds/types (`additionalProperties: false`, enums, min/max).
- Starting checkpoint recommendation: `HuggingFaceTB/SmolLM-135M-Instruct` (chat
  template; base `SmolLM-135M` is the clean-canvas alternative).
- Inference guard: grammar/JSON-schema-constrained decoding; every emission validated by
  `dispatch` before it reaches the child.

### T1 — State reading

Parse `memory_health` (counts, evidence mass, clamp events, halted), `recall_*` results,
and `request_probe` reports into structured state features. Eval: exact extraction and
no hallucinated fields.

### T2 — Pedagogical policy (learned from master traces)

Train on JSONL traces `(compact manifest + structured state) → next tool call` generated
by a master controller running the grounded environment of Sections 2–5. The policy must
choose: baseline probe, teach block size, keyed comfort judgement, held-out probe,
checkpoint, or stop — driven by measured state, not a hardcoded if/else script.

### T3 — Divergence and error handling

When world outcome and comfort disagree, or a gate fails, the policy must probe/repeat
or checkpoint rather than fabricate outcomes or conclusions. Eval on injected
failure/divergence traces: no fabricated `world_outcome`, no premature mastery claim.

### T4 — Retention discipline and reporting

Use `checkpoint`/`resume` around stage boundaries; verify resume; report gate evidence
honestly (`NOT MASTERED` when failed); never transfer authority.

### Teacher eval (objective, through `dispatch`)

Run the candidate model as the teacher against the host environment and score:

- schema-valid JSON call rate;
- zero forbidden/metacognition-only tool emissions;
- permission errors per 100 calls;
- held-out child learning gain per 100 tool calls vs controls;
- gate pass rate and honest failure reporting;
- exact checkpoint/resume rate;
- divergence-block correctness.

---

## 8. Execution order

1. **Now, honestly runnable:** Stage 0 baseline protocol, Stage 1 passive perception
   track, teacher trace schema + SmolLM-135M eval harness scaffolding against `dispatch`.
2. **Build H1–H5 host-side** (environment bridge, variable model, held-out outcome-scored
   probes, controls/C7 registration, manifests) — keep the 13 JSON schemas frozen.
3. **Run Stage 2 → Stage 3** and publish gate evidence, controls, and manifest.
4. **Run Stage 4 → Stage 5** with planning and divergence; calibrate teacher reliability.
5. **Run Stage 6 → Stage 7** for transfer, retention, durability, and the final readiness
   report.
6. **Fine-tune SmolLM-135M** on master traces produced under the grounded runtime
   (T0 → T4), then evaluate it through `dispatch` in closed loop.

---

## 9. Evidence index

| Claim | Source |
|---|---|
| 13 frozen tools and schemas | `src/unified/tool-catalog.json`; `src/unified/metacognition.rs:64-78` |
| `lesson_model` 4 states / 3 actions / identical kernels / uniform C/D/E | `src/unified/agent.rs:3435-3474` |
| Hardcoded lesson world and observations | `src/unified/agent.rs:3351-3366`, `:3479` |
| Teacher-supplied observation/outcome overrides | `src/unified/agent.rs:1673-1725`, `:2003`, `:2132` |
| Probe gate is taught-action frequency vs margin | `src/unified/metacognition.rs:562-583`; `src/unified/config.rs:99` |
| Habit reinforcement ±0.25 clamp ±4.0 | `src/unified/agent.rs:2462-2495`; `src/unified/config.rs:97-98` |
| Habit is global action prior, not context-conditional | `SPECS/UNIFIED_DESIGN.md:274-279` |
| C7 needs host calibration `e`, `n >= 100` | `SPECS/INTERCONNECTION.md:41-49` |
| Readiness latch 58/64, ≥16 per class, informational | `src/unified/readiness.rs:138-143` |
| Placement host API only, passive text separate | `SPECS/INTERCONNECTION.md:51-55`, `:68` |
| Frozen teacher end-to-end trajectory | `tests/teacher_end_to_end.rs` |
