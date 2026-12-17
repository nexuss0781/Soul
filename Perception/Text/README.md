# Opaque sample identity discovery

Standalone, dependency-free Rust crate. The location names its first intended
producer, not a restriction on the samples it accepts. No decoding, framing,
normalization, labels, or seeded inventory is performed here.

```rust
use text_perception::{Signal, TextPerception};

let mut inventory = TextPerception::new();
let sample = Signal::new(vec![195, 169])?;
let first = inventory.perceive(&sample, 10)?;
assert!(first.novel);
assert_eq!(inventory.perceive(&sample, 20)?.symbol, first.symbol);
Ok::<(), text_perception::TextError>(())
```

The producer supplies already-framed samples; the intended text producer emits
one complete Unicode scalar's UTF-8 bytes per sample and rejects invalid UTF-8
before this boundary. Arbitrary non-UTF-8 samples remain valid at this boundary.
An actual producer adapter, sequence learning, and engine wiring are not included.

## Bounds and clock policy

* Empty initial inventory, first-seen contiguous `u16` ids, no reserved handles.
* At most 65,536 distinct samples, each at most 64 bytes. Construction rejects
  oversized samples; `perceive` rejects inventory exhaustion without mutation.
  Existing samples still work when full. The caller must stop its stream on error.
* Empty samples are accepted. **Contract clarification:** §5.5 (any byte vector)
  and API totality conflict with §9.2's `1..=64` lengths. This implementation uses
  `0..=64` in SYM1 so every accepted sample can survive restart, without an
  undocumented third capacity/error condition.
* Exposure counters saturate at `u32::MAX` (the format cannot represent more).
  `first_ns` records first arrival; `last_ns` records most recent arrival, even
  if the caller's clock goes backwards. No temporal equivalences are inferred.

## SYM1 persistence

`to_bytes`/`from_bytes` implement the specified little-endian, padding-free
20-byte header and records (24 fixed bytes plus sample bytes). Decoder validates
header, flags, count, complete record lengths, contiguous ids, positive exposure
counts, unique sample bytes, and absence of trailing data. A validation pass
checks all lengths before inventory allocation. Corruption is never repaired.
Record order is id order, which is discovery order.

`save(path, at_ns)` uses a sibling `.tmp` file with exclusive creation, writes,
flushes and syncs it, then renames it over the destination. Existing temporary
files fail closed (including stale files after a crash); remove one only after
confirming no writer owns it. Concurrent mutation/writers need external
coordination. Parent directories must already exist. Atomic replacement assumes
a filesystem supporting same-directory replacement rename; directory metadata
is not fsynced, so this is not a claim of power-loss durability.

Use `<artifact-root>/memory/symbols.sym`. `created_ns` is set on the first
successful `save`, preserved thereafter, including across restart and when zero.
A pure in-memory `to_bytes` uses zero until a first save; decoded timestamps are
preserved verbatim. `load` caps bytes read at the maximum possible file size + 1.

This crate is a workspace member, **not wired into SoulModel**. There is no
symbols manifest entry yet: the specification makes that conditional on wiring.
`SPECS/TEXT_PERCEPTION.md` delegates the store contract to this document, which
records it without inventing an integration. No changes to affect, inference or memory.

## Verification

```sh
cargo test -p text-perception
cargo clippy -p text-perception --all-targets -- -D warnings
cargo fmt -p text-perception -- --check
```

Tests cover long seeded exposure with evaluator-only scalar framing, novelty,
identity, order-independent partitions, exact persistence, empty/invalid-UTF-8
samples, all 65,536 ids, timestamps, overflow, malformed files, and atomic saves.
An exhaustive struct destructure is the compile-time single-field check.
The lexical source tripwire and dependency check supplement manual inspection;
they are not a proof against every possible way to hide a prior. The SYM1 magic
is the only production byte literal, used solely for format identification.
