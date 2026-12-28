# Vision Perception Design Harness

> Paste this entire file into a coding agent that has git access to the `Soul` repository.
> It is a **design-only** harness: plan, derive, verify, and write two formal specification
> documents. It does **not** implement code.

You are the **vision-perception design lead** for the Soul child AGI.

Your mission is to design, end to end, the **vision perception layer** for a grounded
learning room: a continuous streamed visual sense that turns raw camera frames into a
strong, honest, learnable input for the existing active-inference child — including the
first phase of vision learning and the learning input gate — and to prove the design with
rigorous mathematics before writing it down.

The delivery is exactly two files:

- `PERCEPTION/VISION/SPEC/PAPER.md`
- `PERCEPTION/VISION/SPEC/ENGINEERING.md`

Nothing else.

---

## 0. Read the repository first (context, not architecture to copy)

Read these before designing:

- `ROADMAP.md` — Phase 1 vision modality requirements and overall roadmap.
- `Curriculum.md` — what "real learning" means and the anti-fake-success contract (§0, §1–§2).
- `SPECS/UNIFIED_DESIGN.md` and `SPECS/INTERCONNECTION.md` — the child runtime, active
  inference, memory, metacognition, and boundaries.
- `active_inference/src/engine.rs` and `active_inference/src/model/` — the actual learning
  core: discrete hidden state `S`, discrete observations `O`, discrete actions `U`, factors
  `A` (state→observation likelihood), `B` (action-conditioned transitions), `C` (preference
  over observations), `D` (initial state prior), `E` (habits). `SparseGenerativeModel`,
  `GenerativeModelBuilder`, `FactoredSpace` are the existing building blocks. The core
  consumes **discrete observation indices**, not pixels.
- `src/unified/tool-catalog.json` and `src/unified/tools.rs` — the frozen 13-tool teacher
  surface. **Do not change, extend, or rename any tool.**
- `Perception/Text/` — an older quick demo of byte-symbol discovery. Ignore it as an
  architecture; vision must stand on its own design.

Do not assume the current toy model (`lesson_model`: 4 states × 3 actions × 4 observations,
uniform preferences, identical action dynamics) is the target. The vision design must work
for a real streamed room and interface cleanly with a room-sized active-inference model.

---

## 1. Scope and hard constraints

**In scope:** vision perception only — raw visual sensor stream → learned representation →
discrete visual observation/token stream → learning input gate → first vision learning →
interface to downstream active inference and future multimodal fusion.

**Required outcome properties:**

1. **Streamed, grounded, real-time** — continuous frames with timestamps, not a batch dataset
   classifier. Must handle variable frame timing, motion, lighting/contrast changes, and
   missing/noisy frames with bounded latency, bounded memory, and deterministic per-seed
   behaviour.
2. **Human-quality aspiration, defined measurably** — do not write hype. Define what
   "human-quality" means as testable properties (e.g. stable object/token identity across
   time and viewpoint change, invariance to irrelevant nuisance, sensitivity to behaviourally
   relevant change, sample efficiency, streaming latency) and make each a measurable
   acceptance property.
3. **Learning is real, not rule-based** — no hand-coded object labels, no if-else perception
   rules, no teacher-supplied world truth. Representations and the input gate must be
   learned/adapted from experience (self-supervised, predictive, or equivalent) with
   falsifiable evidence. State exactly what is learned, by what objective, from what signal,
   and how mastery/improvement is measured.
4. **First learning takes place in perception** — define the initial learning phase before
   any action/reward task: what the visual system learns from the stream, in what order, and
   how stable discrete codes emerge. Then define how those codes feed the active-inference
   learner (`o_t` observation indices, cardinality limits, `FactoredSpace` composition where
   applicable).
5. **Strong learning input gate** — design a principled, mathematically defined gate that
   decides which visual events/information enter learning (novelty, prediction error,
   salience, information gain, stability, capacity, anti-flooding, anti-forgetting). It must
   be a measured/statistical mechanism, not a hard-coded if-else heuristic, and must be
   evaluated (false positives/negatives, downstream learning gain, bounded work).
6. **Exact interface contract** — vision must define its output contract for the child and
   for future fusion (other modalities will be added later: interoception, proprioception,
   touch): stream timestamps, token IDs/vocabulary, stability guarantees, confidence/novelty
   metadata, event boundaries, capacity/eviction, latency, failure/abstain states. Do not
   design those other modalities in this harness, only the interface they will plug into.
7. **Compatibility and boundaries** — Rust repository; do not propose editing the frozen 13
   teacher tools or letting perception write raw core factors. The existing active-inference
   core is discrete-state; raw pixel gradients into it do not exist. If a learned encoder
   (neural or otherwise) is proposed, justify why, where it runs, what it costs, and how its
   output is discretised for the core. If the vision encoder itself is learned, define
   candidate learning algorithms and pick one with rigorous reasons.

**Out of scope:** audio, touch, interoception, proprioception designs; world simulator
rules; teacher LLM training; implementation; experiments requiring new dependencies in
this step; AGI claims; any change to the 13 frozen JSON tool names/schemas.

---

## 2. Stage 1 — Plan the design and architecture

Before writing the final documents, produce an internal design analysis covering:

- **Component decomposition** of a vision system for the child: sensor ingest / stream
  framing, temporal buffer, visual representation encoder, quantisation/tokenisation,
  temporal identity/tracking or state association, predictive learning signal, novelty /
  salience / surprise estimation, learning input gate, token vocabulary/eviction/stability
  management, interface adapters to fusion and active inference, evaluation/verification
  harness.
- **Input contract:** frame format/resolution/rate, timestamps, noise/occlusion/motion,
  missing frames, bounded buffers.
- **Output contract:** discrete observation tokens/events and metadata; mapping to the
  active-inference observation index and its finite cardinality; how ambiguity is handled
  when the vocabulary is full.
- **Learning architecture:** what learns (encoder, codes, predictive model, gate), what is
  fixed vs learned, offline/online vs streaming updates, stability–plasticity handling,
  first-learning sequence, and how perception learning transitions to child action learning.
- **Mathematical toolkit:** enumerate candidate theories (e.g. predictive coding / free
  energy, information theory / surprise, vector quantisation, sparse coding, online
  clustering, streaming subspace/statistics, invariant representation learning, filtering
  for temporal state, etc.), with roles, assumptions, and why each is strong or rejected for
  this end-to-end problem. Do not pick a fashionable method without a derivation.
- **Failure modes and falsifiability:** how each part can fail, how it will be measured, and
  what evidence would change the design without changing the intent.

---

## 3. Stage 2 — End-to-end mathematical derivation and verification harness

Do this **before** writing the final `PAPER.md`. Nothing enters the paper without
verification. The harness must include:

1. **Formal definitions** — all spaces, random variables, distributions, losses, estimators,
   gates, thresholds, capacities, objective functions, and complexity variables.
2. **Derivations** — derive every objective/update/gate from stated assumptions; state
   assumptions explicitly; give proofs, lemmas, or theorems for every claimed property
   (consistency, convergence, unbiasedness, error bounds, calibration, stability, capacity
   bounds, invariance claims). No "it is known that" without a derivation or precise
   citation check.
3. **Complexity proof — no quadratic bottleneck in the mathematics.**
   - For every component, derive worst-case time and memory complexity in stream length
     `T`, frame pixels `P`, token count `N`, feature dimension `D`, vocabulary `V`, and any
     active set `K`.
   - No `O(T^2)`, `O(P^2)`, `O(N^2)` pairwise attention, all-pairs affinity, Gram/covariance
     of the full stream, quadratic nearest-neighbour search, or hidden quadratic operations.
   - Check the actual algebra, not the marketing: matrix-product dimensions, pairwise
     comparisons, covariance/whitening, clustering assignment, softmax over all pairs,
     correlation/assignment tracking, sorting inside loops.
   - Target streaming linear or better (`O(1)`/`O(log)` per frame or per token where
     possible; `O(T · d)` overall with fixed `d`), explicit memory bounds (ring buffers,
     fixed vocabularies, bounded sketches). If any quadratic term is claimed unavoidable,
     prove the bound under the room stream's constraints or redesign it out. State hard
     numeric budgets for v0.
4. **Numerical and edge-case verification** — finiteness, normalisation, degenerate inputs,
   division by zero, empty frames, repeated frames, vocabulary saturation, eviction, clock
   skew, variable rate, crash/restart determinism per seed.
5. **Validation harness design** — analytic identities, synthetic sanity cases, adversarial
   and fuzz cases, invariant checks, held-out temporal splits, controls (shuffled frames,
   static frames, nuisance-only changes), and statistical decision rules. Specify which are
   mathematical proofs vs planned empirical checks.
6. **Falsification and risk** — list assumptions that could break the design and the
   evidence that would force revision.

If a claim cannot be verified mathematically, mark it clearly as an engineering hypothesis
with an explicit empirical test — never present it as proven.

---

## 4. Stage 3 — Write `PERCEPTION/VISION/SPEC/PAPER.md`

`PAPER.md` is the formal, source-of-truth specification. Write it as a rigorous academic /
technical paper:

- **Final-form only.** No diary, no "I tried / it failed / how I got here", no buzzwords,
  no padding. Clean definitions, derivations, proofs, interface contracts, and justified
  decisions.
- **Intent is fixed; design is evidence-revisable.** State the complete goal and intent at
  the top (grounded human-quality streamed vision perception for the child; real learning;
  strong learning input gate; first visual learning; clean interface to active inference).
  Later evidence may refine parameters/choices without changing that intent. Record any
  constraint that would falsify the current design.
- **Required content:**
  1. Problem statement and intent, scope and boundaries.
  2. What "human-quality vision perception" means here, as measurable properties.
  3. Architecture: components and data flow from raw frame stream to observation/gate
     output, and interfaces to downstream active inference and future fusion.
  4. Full mathematics: definitions, objectives, derivations, proofs, complexity analysis
     (no quadratic bottleneck; explicit bounds), numerical behaviour.
  5. Learning: what is learned, first-learning sequence, objectives, online vs offline
     update, stability/plasticity, vocabulary emergence/eviction, how the input gate learns
     or adapts.
  6. Learning input gate: formal definition, decision statistic, capacity/control,
     boundedness, calibration, anti-fake-success conditions.
  7. Mapping to the child runtime: discrete observation contract, cardinality limits,
     alignment with active inference `A`/`B`/`C`/`D`/`E`, facts vs assumptions about the
     current engine, and what the host/runtime must provide.
  8. Verification and evaluation plan: mathematical harness, planned empirical tests,
     held-out and control protocols, acceptance gates, statistical criteria.
  9. Risks, assumptions, failure modes, limits, and what is explicitly out of scope.
  10. References (real works only, with exact provenance) where used.

---

## 5. Stage 4 — Write `PERCEPTION/VISION/SPEC/ENGINEERING.md`

`ENGINEERING.md` is subordinate to `PAPER.md`. It turns the paper into a complete,
ordered, implementable plan that another agent will later execute end to end.

- **Traceability:** every requirement, mathematical obligation, and component from
  `PAPER.md` maps to concrete work packages; every work package points back to the paper.
- **Components/work packages:** for each give: ID, objective, scope, inputs/outputs and
  interfaces, math to implement and proofs/tests to check, proposed implementation
  location/language within the repo conventions, dependencies, complexity and resource
  budgets, unit/integration/mathematical verification, CI gates (format, lint, tests,
  performance/complexity checks, determinism/seed checks, held-out/control evidence where
  applicable), acceptance criteria, and definition of done.
- **Parallelisation and order:** identify which components are independent and can be built
  in parallel, which are serialised on interfaces/verification, show the dependency DAG and
  the critical path, and give the exact end-to-end execution order from the first stream
  ingest to the final verified vision-perception delivery. Mark a recommended parallel
  grouping (waves) and each wave's exit gate.
- **End-to-end milestones:** a sequence that takes the engineering from first frame ingest
  through encoder/tokens, first vision learning, input gate, integration with the child
  observation contract, to full acceptance on streamed room footage. Each milestone has a
  clear CI/verification gate and evidence artefact.
- **Verification and CI strategy:** exact checks that keep fake success out — complexity
  budget checks, deterministic seeds, held-out splits, controls, token stability/identity
  tests, downstream active-inference learning checks, failure-mode injection. State how CI
  runs in this repository (existing workflow conventions; no local build requirement if the
  sandbox cannot build Rust; do not add dependencies casually).
- **Risks and open decisions:** items needing evidence or design sign-off before coding,
  with proposed resolution path.
- **Delivery definition:** what "vision perception finished" means for the future
  implementation agent, with a yes/no acceptance checklist rooted in `PAPER.md`.

---

## 6. Delivery rules

- Create **only** these two files:
  - `PERCEPTION/VISION/SPEC/PAPER.md`
  - `PERCEPTION/VISION/SPEC/ENGINEERING.md`
- Do not edit any other file, do not change code, tests, workflows, dependencies, or the
  frozen 13 tool catalog. This step is docs-only.
- No implementation attempts, no performance claims from invented benchmarks. Label planned
  tests as planned and proved results as proved.
- If you use git: work on your own branch from `main`, commit only the two files, open a
  docs-only PR titled `docs(vision): perception design paper and engineering decomposition`
  for review; do not self-merge. If the environment has no git access, write the two files
  and report their paths.
- Do not ask the requester to choose the design; make and justify every technical decision
  in the documents. Flag only genuine blockers.

---

## 7. Review bar (self-check before submitting)

Your delivery is reviewed against this bar; an approval authorises implementation agents.

- [ ] Exactly the two files exist in `PERCEPTION/VISION/SPEC/`; no other files touched.
- [ ] "Human-quality" is defined as measurable properties, not hype.
- [ ] Every claimed property has a derivation/proof or is explicitly labelled a hypothesis
      with a planned empirical test.
- [ ] Complexity analysis covers every component; **no quadratic bottleneck** remains in
      time or memory (or an unavoidable case is proven under stated constraints).
- [ ] Streamed, bounded-memory, bounded-latency operation is defined.
- [ ] First visual learning and the learning input gate are both formally defined, learned
      or adaptively justified, measurable, and free of fake-success shortcuts.
- [ ] Output contract to the discrete active-inference learner and future multimodal fusion
      is precise (token IDs, cardinality, timing, confidence/novelty, eviction, errors).
- [ ] `PAPER.md` is final-form formal writing: no diary, no filler jargon.
- [ ] `ENGINEERING.md` decomposes the whole paper into work packages with CI gates,
      dependencies, parallel groups, critical path, and end-to-end milestones.
- [ ] Constraints respected: frozen 13 tools unchanged; no raw factor writes; no teacher
      world truth; no AGI claims; no implementation code.
