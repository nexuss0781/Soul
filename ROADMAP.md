# ROADMAP.md — grounded learning room for the Soul child

**Goal:** an empty-mind active-inference child in a small, streamed, grounded learning room,
with real perception and honest learning measurement. The frozen 13 JSON teacher tools stay
unchanged. `Perception/Text` is a demo and is not part of this roadmap.

**Current gap:** the learning core exists (`active_inference`, Emotion, memory, C1–C9,
`UnifiedAgent`), but it is wired to a hardcoded 4-state/3-action toy with uniform preferences
and teacher-supplied outcomes. See `Curriculum.md` §1–§2 for evidence and prerequisites.

---

## Phase 1 — The four perceptions (first)

Build perception as its own layer producing discrete observation tokens from raw streams.
No hand-coded object labels.

| # | Modality | Stream | Suggested v0 rate | Encoder output |
|---|---|---|---|---|
| 1 | **Vision** | RGB frames (e.g. 64×64) from the room camera | 10–20 Hz | small set of discrete visual tokens (e.g. 16–64 codes) |
| 2 | **Interoception** | hunger, thirst, energy, comfort/pain scalars | 1–2 Hz | need tokens |
| 3 | **Proprioception** | own position, orientation, current action state | decision tick | body token |
| 4 | **Touch / contact** | contact/grasp/collision events | event-driven | contact token |

Rules for Phase 1:
- Each modality has its own encoder and clock. Streams carry timestamps.
- Encoders compress into small discrete token vocabularies. Raw frames are kept in the
  sensory buffer for encoder learning/replay, not fed to active inference.
- Fusion produces one compact observation index `o_t` per decision tick; keep total
  cardinality small (avoid naive product of all modalities; use salience/event gating or
  `FactoredSpace` when the product stays manageable).
- Encoders are replaceable: v0 may use a small learned/VQ encoder; later swap in richer
  ones without changing the learner interface.
- Not in v0: audio, smell, taste, language. Add audio later (v1); language is a teacher
  channel, not world perception.

Deliverable: `PERCEPTION.md` interface + tiny rendered-room stream sample + encoder v0.

## Phase 2 — Learning room v0 (the world)

Small deterministic seeded room, tick-streamed:
- 4–8 locations, 3–6 actions (move/consume/use/rest/wait).
- Hidden state = location × resource availability × internal needs
  (hunger, thirst, energy, curiosity).
- Room generates raw sensor streams (Phase 1) and grounded outcomes on its own schedule;
  actions persist over time and have delayed effects.
- Preferences `C` come from needs/body grounding, not teacher text.
- World never exposes its hidden state or rules to the child; failures are allowed.

Deliverable: room simulator + stream/tick contract + episode/frame logging.

## Phase 3 — Host bridge (frozen 13 tools)

- World/environment adapter drives episodes through `UnifiedAgent`.
- Custom model constructor: `active_inference` already has `GenerativeModelBuilder` and
  `FactoredSpace`; add a supported `UnifiedAgent` path to use a room-sized model instead of
  hardcoded `lesson_model()`.
- Outcomes come from the room, validated against the host (teacher JSON cannot supply
  world truth). Teacher comfort remains optional shaping only.
- The 13 JSON schemas in `src/unified/tool-catalog.json` are unchanged.

Deliverable: host bridge + custom model constructor + tests.

## Phase 4 — Real learning proofs

- Held-out start states/situations; teacher-off probes scored by world outcome and
  held-out prediction log-likelihood; zero-teacher/shuffled-teacher/habit controls.
- Track A/B Dirichlet evidence, prediction error/VFE, and success curves over time.
- Failures are recorded honestly; no gate passes on action frequency alone.

See `Curriculum.md` §4–§6 for protocol and anti-fake-success checklist.

## Phase 5 — Teacher (SmolLM-135M)

- Collect master teacher traces (state → one valid JSON tool call) against the grounded room.
- Fine-tune SmolLM-135M(-Instruct) on the compact 13-tool manifest; enforce JSON grammar and
  `dispatch` validation.
- Curriculum T0–T4 and teacher eval metrics are in `Curriculum.md` §7.

---

## Non-goals

- No GTA-scale game, realistic physics, or full human sensory fidelity.
- No raw pixel gradient training inside the active-inference core.
- No if-else scripted curriculum or teacher answer injection.
- No new teacher tool names, no raw factor/precision/habit writes, no autonomous authority
  transfer or AGI claims.
- No dependency on the `Perception/Text` demo crate for world perception.

## Dependency order

`Phase 1 (perceptions) → Phase 2 (room) → Phase 3 (host bridge) → Phase 4 (learning proofs)
→ Phase 5 (teacher)`.
