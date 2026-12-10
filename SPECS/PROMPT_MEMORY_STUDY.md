# Prompt 3 of 3 — Memory: study and inventory for unified integration

Copy this whole file as the prompt.

---

You are studying **one subsystem only** in the `Soul` repository: **Memory**.
This is a READ-ONLY study. Do not modify any code. Do not build a design.
Do not run long builds or test suites. Read the code and report what exists.

## Why you are studying this

Later, the user will gather three inventories (Emotion, Active Inference,
Memory) and design **one unified model** connecting all three pillars, wrapped
by a metacognition component that sees every operation. A fine-tuned 135M
transformer will then act as teacher, calling a **clean, simple tool schema**
exposed by that unified model; it will teach both factual content and the
baby's own internal operations, rewarding and punishing through Emotion.

Your inventory is the input to that design. It must therefore be **exact about
what exists today**, not imaginative about what could exist.

## Study these files first

**Layer crates (the four-layer architecture):**

- `memory/Documentation/ARCHITECTURE.md` and `memory/README.md` — intended design.
- `memory/Sensory-Memory/crates/sensory-memory/src/` — `system.rs`, `store.rs`,
  `ring.rs`, `decay.rs`, `attention.rs`, `modality.rs`, `trace.rs`,
  `persist/{format,file,crc32c}.rs`, `time.rs`, `stats.rs`.
- `memory/Short-Term-Memory/src/` — `memory.rs`, `chunk.rs`, `config.rs`,
  `persistence.rs`.
- `memory/Working-Memory/src/` — `memory.rs`, `executive.rs`, `value.rs`,
  `persistence.rs`.
- `memory/Long-Term-Memory/src/` — `memory.rs`, `value.rs`, `persistence.rs`;
  note which long-term kinds exist (episodic / semantic / procedural?).

**The façade that unifies them:**

- `memory/facade/src/system.rs` — `MemorySystems`: `new()` vs `new_live()`
  clocks, `sense`, `attend`, `pulse`, `observe`, short-term queue
  (`enqueue`/`dequeue`/`rehearse`), working memory (`speak`, `bind`,
  `focus`, `coordinate`, `inhibit`, `promote_chunk`), `remember_episodic`.
- `memory/facade/src/{dto,loader,layer,catalog,config,call,error,render,openapi,json,time}.rs`
  and `src/bin/memctl.rs`.

**The root lesson memory (what `SoulModel` actually uses):**

- `src/memory/mod.rs`, `episode.rs` (`Episode`, `EP01`, schema v1, keys),
  `episodes.rs` (`EpisodeStore`, `LEP1`), `traces.rs` (`LTR1`),
  `evidence.rs` (`ALPH1`), `emotion.rs` (`EMST`), `manifest.rs`,
  `format.rs`, `sensory.rs`, `semantic.rs`, `error.rs`.
- `src/lib.rs` — `SoulModel`: clock advance, `decision()`, recall-before-act,
  memory on/off ablation, `replay`, `checkpoint` / `from_soul_checkpoint`,
  `export_knowledge`, stats/health reporting.
- `tests/memory_contract.rs`, `Todo.md` — what is contractually guaranteed.
- `SPECS/memory.md` §9 — per-store persistence rules (one format per store).
- `Perception/Text/src/` — `SYM1` symbol store: **boundary section only**
  (how a discovered-symbol store fits the memory picture); do not deep-dive it.

## Questions you must answer from code

1. **All memory architectures present.** List every layer/kind that actually
   exists in code (sensory, short-term, working, long-term episodic/semantic/
   procedural), its crate, its responsibility, and whether it is live code,
   façade-only, or dormant. Distinguish "documented" from "implemented".
2. **Two memory systems, one model.** The `memory/` workspace façade and the
   root `src/memory/` lesson stores overlap (sensory buffers, semantics,
   persistence). Map the overlap precisely: what does `SoulModel` actually
   call at runtime, what is unused, what is duplicated?
3. **What is saved where — today.** For every persistent data class: store,
   file, format magic/version, owner, atomicity, and what breaks if it is
   absent. Include `LEP1`/`EP01`, `LTR1`, `ALPH1`, `EMST`, `AIWM`,
   `MANIFEST.json`, `symbols.sym`, and the façade's `.smem`/`.ltm` if present.
4. **Time.** Manual vs live clocks, who advances time, step size, what happens
   to timestamps across resume, monotonicity guarantees.
5. **Read paths.** Exact-key, context, and recency recall; retention/review/
   forget; replay; semantic/procedural views — which are real queries over
   stored data and which are derived/report-only?
6. **Failure behaviour.** Corrupt store, truncated file, manifest disagreement,
   bounded recovery — what fails closed, what is silently dropped?
7. **The write path per decision step.** Trace one `decision()` in `src/lib.rs`:
   sense → recall → act → observe → teacher signal → episode write → commit.
   Note every field of `Episode` and where each value originates.

## Required output format

Use exactly these headings, in this order. Prefer tables over prose.
Every factual claim must cite `path` + symbol name. If documentation and code
disagree, code wins — flag the discrepancy. Write "not found" rather than guessing.

### 1. Executive summary (max 30 lines)
What this pillar is, how its layers fit, its core state, its main entry
points, what persists, and the **top 5 integration risks**.

### 2. Architecture inventory — all memory kinds present
Table: kind/layer | crate & key files | responsibility | live / façade-only /
dormant | persistence | read path. Then a short subsection: **documented but
not implemented**, if any.

### 3. The two systems — overlap map
Façade (`memory/`) vs root lesson memory (`src/memory/`): duplicated concepts,
which one `SoulModel` uses at runtime (with call-site evidence), and what a
unified model should keep, merge, or drop.

### 4. Persistence catalogue — what is saved where
Table: data class | store file | format & version | owner | written when |
atomicity | required or optional | consequence of absence/corruption.
Cover every store named in the questions above.

### 5. Time, identity, and keys
Clock modes and advancement, episode key format, stage/trial/step addressing,
trace ids, symbol-id stability — and how each survives restart.

### 6. Read paths and derived views
Exact/context/recency recall, retention, review, forget, replay, semantic and
procedural views, memory on/off ablation: real mechanism vs report-only,
with the proving test for each.

### 7. Couplings to the other two pillars
Exact interfaces to active inference (evidence export/restore, checkpoint
composition) and to Emotion (`EMST`, affect fields stored per episode).
Direction of dependency and circularity risks.

### 8. Metacognition visibility
Can an auditor reconstruct *who* did *what* (baby, teacher, metacognition,
replay) and *when* from stored data today? Which operations leave no trace?
What envelope fields would metacognition need that do not exist yet?

### 9. Candidate clean tools for the transformer teacher
Candidate tool operations only (not a final schema): e.g. record episode,
recall by key/context, list recent, review/forget, checkpoint, restore.
For each: purpose, inputs, outputs, side effects, exists today or must be
built. **Flag any candidate that would let the teacher write false memories
without metacognition seeing it.**

### 10. Only-if-needed external patterns
Name at most 5 external memory architectures or patterns, **only** where a
concrete gap above requires one (for example a memory kind the repo lacks
that the unified design demonstrably needs). For each: the gap it solves,
what it would replace or add, and its cost. If none are needed, write
"none needed". Do **not** catalogue memory theory in general.

### 11. Minimal first integration slice
The smallest safe seam connecting Memory into the future unified model
first, plus the acceptance test that would prove that seam.

### 12. Open questions
Decisions the unified-model designer must make about Memory. End with a
coverage checklist: files actually read, files not found, areas left unknown.
