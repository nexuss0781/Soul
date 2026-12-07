# Architecture and specification traceability

## Component boundaries

`value.rs` supplies fixed owned byte atoms and chunks. `memory.rs` owns the PL,
VSSP, and EB arrays. `executive.rs` supplies fixed task/control registers.
`persistence.rs` owns the checked codec, file lock, bank selection and transaction
commit protocol. `bin/wmem.rs` is an operational adapter, not a second engine.
`integration/` is an optional separate crate depending on the shipped STM API;
the engine itself has no upstream dependency. These components are implemented,
not stubbed interfaces awaiting research.

The host owns tokenization, perception, external LTM, task execution, policy,
clock selection, tenancy and scheduling. A visual object is one integrated opaque
feature bundle. A phonological chunk can contain up to four symbols/features;
its articulation duration describes the whole chunk. A binding is a reference
record, never a duplicate payload or an unbounded association graph.

## Fixed resources and work

| Resource | Bound |
|---|---|
| PL, VSSP, EB records | 4 each, 12 total |
| Atoms per PL/VSSP record | 1–4 |
| Bytes per atom | 0–256 |
| Resident raw payload bytes | at most 8 × 4 × 256 = 8,192 |
| Task registers | focus and optional disjoint-modality partner |
| Heap allocations in RAM operations | none |
| Persisted file | 64 + 2 × 16,384 = 32,832 bytes |
| Decoder allocation sizes | compile-time constants, never attacker lengths |

On local x86-64, `size_of::<Memory>()` is 9,264 bytes; Rust layout is not the wire
format and may vary by target. RAM work is bounded by four slots/atoms and 256
bytes, independent of lifetime admissions. Stable IDs use bounded four-slot
searches, not growing hash indexes. Some operations compact a four-slot array,
or invalidate four dependent EB entries; these are O(1) in history, not literally
one machine instruction. Control operations inspect at most two task registers.

The two store arrays have no shared payload budget or eviction policy. Filling
VSSP never evicts PL, refreshes it, or changes its retention clock. They share a
clock high-water mark, identity allocator and executive. The single engine is
not a lock-free parallel scheduler and does not promise zero CPU contention.

## Semantics and resolution of paper ambiguities

- **Admission:** PL and VSSP append oldest-to-newest. Full stores displace oldest.
  PL additionally displaces until sum of articulation durations ≤ 2s. Individual
  PL durations outside 1ns..2s reject. Both physical count and word budget hold.
- **Retention:** `exp(-(now-refreshed)/2e9)` for PL only. Underflow to zero is valid.
  Retention queries and inspection never mutate state or refresh timestamps.
  Paper prose saying unrehearsed items are “lost” at 2s is not a hard cutoff: its
  equation explicitly gives 0.3679 there. No arbitrary loss threshold is added.
- **Rehearsal:** explicit PL item refresh; no simulated timer, automatic cycle,
  fictitious downtime activation or wall-clock sleeping. Caller schedules work.
- **Manipulation:** reverse, rotate, swap atoms. Update replaces the whole bounded
  payload. Both retain identity/provenance/articulation and do not reset retention.
  Invalid indices reject before any mutation. Feature semantics belong to host.
- **Executive:** switch replaces focus and clears partner. Coordination atomically
  rejects same modality, duplicate/zero task identity or inhibited resources.
  Inhibition gates insertion, update, manipulation, rehearsal, removal and task
  scheduling into that modality. EB inhibition gates explicit bind/unbind.
  Inhibiting a scheduled modality clears both task registers. Reading is allowed.
  Incoming items do not require a scheduled focus: a substrate can admit passive
  inputs, and task ownership/routing is a host policy.
- **Binding:** optional PL/VSSP live references and optional nonzero LTM u128;
  at least one required. References are checked against the correct modality.
  Item replacement keeps a link live (it refers to identity, not immutable value).
  Source removal or displacement removes the entire dependent episode, even if
  EB is inhibited; structural safety outranks explicit-write inhibition.
  EB displacement/unbind never removes its sources. Host resolves LTM tokens.
- **Clear:** administrative explicit reset bypasses inhibition, retaining ID
  high-water marks and telemetry. Counters saturate; semantic identities do not.
- **Failures:** all public rejected RAM operations are atomic. No panic on hostile
  input is intentional; internal `expect`s follow private fixed-array invariants.

## Paper map

| Paper | Actual implementation/evidence |
|---|---|
| Def. 2.1, Thm. 4.1 | `Memory`, independent four-slot arrays, `full_architecture_is_twelve_chunks` |
| Axiom 3.2, Thm. 4.2 | `retention`, `rehearse`, exact exponential value tests |
| Axiom 3.3, Thm. 4.3 | `word_capacity`, `speak`, homogeneous/mixed articulation budget tests; explicit four-slot cap resolution |
| Def. 2.3, Axiom 3.4 | `observe`, four bounded feature-bundle records |
| Def. 2.4, Thm. 4.4 | `switch`, `inhibit`, `update`, `coordinate`; fixed metadata and checked effects |
| Def. 2.5, Thm. 4.5 | `bind`, validated stable identities, no payload copy in EB |
| Thm. 4.6 | bounded built-ins and checked update, transformation tests and real-code benchmark |
| Thm. 4.7 | separate array/budget invariants, disjoint coordination accepted and conflicts rejected |
| Thm. 4.8 | seeded million-admission model, fixed type/file size, no history container |

The original Python verifier remains unchanged as research provenance. Delivery
tests exercise the actual Rust engine, not that surrogate. The language verdict's
claim that Rust itself forbids superlinear algorithms is not technically true;
complexity here follows from explicit bounds, code structure and regression tests.
