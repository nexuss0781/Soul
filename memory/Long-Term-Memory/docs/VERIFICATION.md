# Verification

All numbers below come from running the actual Rust artifacts in this
workspace (nightly 1.92 local toolchain for authoring; CI gates on official
stable Linux/macOS/Windows and official 1.89 MSRV). Nothing is asserted from
a surrogate model.

## Paper equations (tests/model.rs, 4 tests)

- Power-law forgetting `R=(1+t)^-0.5`: R(0)=1, R(1)=0.7071, R(10)=0.3015,
  R(100)=0.0995, R(1000)=0.0316 within 1e-4; strictly positive for the full
  u64 ns range.
- Spacing effect `R_30(k)=31^(-0.5·0.7^k)`: 0.1796, 0.3006, 0.4311, 0.5549,
  0.6622 for k=0..4 within 1e-4; monotone gains; exponent shrink verified.
- Power law of practice `T(n)=1+10·n^-0.4`: 11.0, 4.98, 2.58, 1.63, 1.25 s
  within 1e-2; strength monotone in [0,1) for n=0..999.
- Rescorla–Wagner closure `V_n=1-0.85^n` equals the simulated recurrence
  within 1e-12 for n=1,5,10,100; V10=0.8031 within 1e-4.

## Engine semantics (tests/engine.rs 10, consolidation.rs 5, implicit.rs 6)

- Store/retrieve/review/overwrite/forget on both explicit branches; overwrite
  preserves creation, reviews and stage; forget idempotent; re-store fresh.
- Branch independence (episodic vs semantic; procedural/priming/conditioning
  share only the clock high-water mark).
- Ordered iteration, half-open `[start,end)` ranges, prefix scans, empty and
  oversized prefix behavior, zero limits, byte ordering of non-UTF8 keys.
- Key/value bounds: empty and 257-byte keys rejected, 1024-byte values
  accepted, empty values valid, no mutation on rejection.
- Clock regressions: every mutator and stale read rejected with `Memory`
  snapshot equality (atomic rejection).
- Consolidation: seven-day gate, oldest-first, bounded passes, idempotence,
  zero-bound no-op, implicit stores and retention untouched by stage flips.
- Procedural/priming/conditioning progressions match the closed forms;
  lambda validation is atomic; strength stays in [0,1] over 1000 trials;
  latency saturates at zero for bases below 50 ms.

## Durability (src/persistence.rs unit tests 5, tests/persistence.rs 19)

- CRC-32/IEEE standard vector `123456789 -> 0xCBF43926`; header roundtrip and
  bit-flip rejection; batch roundtrip for all ten entry kinds; bit-flip and
  noncanonical-order rejection.
- Create/transaction/reopen roundtrips for all five subsystems; incremental
  reopens continue generations; review, consolidation, forgets, deletes and
  cleared-state tombstones persist exactly.
- No-change transactions commit nothing; rejected closures commit nothing.
- Wholesale candidate replacement: telemetry-shrinking replacement rejected;
  legitimate rebuild produces correct tombstones and roundtrips.
- Torn/uncertain commits injected at prefix lengths {0, 1, 7, 40, n-1, n}:
  incomplete tails recover degraded with the prior generation; the complete
  commit is durable with the handle poisoned; reopening is exact.
- Tail garbage appended after valid commits: truncated, `degraded=true`,
  `truncated_bytes` exact, store immediately writable.
- Mid-log corruption (bit flip with later valid data) refuses with `Corrupt`.
- Header damage and sub-header files refuse with `Corrupt`.
- Second handles: in-process open gets `Busy`; `create` on an existing path
  fails without overwriting.
- Checkpoint: generations continue (never rewind), file shrinks below half,
  state and telemetry preserved, appends continue, empty-store checkpoint
  works, everything roundtrips across reopen.
- Commit cost: one-record commit appends < 512 bytes on a 5,000-record store
  (`O(delta)`, not `O(state)`).

## Scale and health (tests/verify.rs 5)

- 1,000,000 mixed operations on the real engine (250k stores + 250k lookups
  + 250k practices + 250k conditioning trials) complete with exact final
  counts and distinct-key totals.
- Lookup cost is flat within a 3x factor across a 10x store growth
  (10k vs 100k records, 20k lookups each) — the O(log n) claim measured.
- Checkpoint shrinks a churned 2,667-commit log to under half its size.
- Recovery across two independent reopens is byte-for-byte identical
  (`Memory` equality), including implicit stores.

## CLI (tests/cli.rs 5)

End-to-end through the real `ltm` binary: full operation coverage (store,
retrieve, review, strength, latency, associative, prefix, range, inspect,
consolidate, verify, checkpoint, forget, clear), hex emission, retention
values at one day (0.70710678), exit codes 1 (usage/clock/model), 2
(corrupt), 3 (cross-process busy via a held lock), and `now` wall-clock
resolution.

## Integration (integration/src/lib.rs 4 + executable)

- WM items promote losslessly into LTM episodic records; provenance-derived
  keys make re-consolidation an update, never a duplicate; a full 4-atom WM
  payload (1,024 bytes) fits the LTM value bound exactly; clock regression
  leaves both sides unchanged; the durable store handoff roundtrips and
  retention after handoff matches `2^-0.5` at one day.
- `cargo run -p long-term-memory-integration -- FILE` recovers and prints the
  consolidated events and generation (executed in CI).

## Measurements (examples/benchmark.rs, release profile, Linux x64)

One observed run (non-gating; CI prints its own):

```
Memory bytes=232 (fixed); explicit key/value bytes=258/1026
records=    100 resident=100 lookups=100000 ns/op=16.2
records=  10000 resident=10000 lookups=100000 ns/op=45.6
records= 100000 resident=100000 lookups=100000 ns/op=75.4
mixed ops=1000000 ns/op=734.8 resident=212288
durable commits=2000 us/commit=603.4 generation=2000
checkpoint size=88181 bytes generation=2001
```

Lookup cost grows slowly with store size (log scaling), consistent with the
`BTreeMap` design; the durable path is fsync-bound as intended.

## Test inventory

`cargo test --workspace --all-targets --locked` and `--doc`:
5 lib unit + 4 model + 10 engine + 5 consolidation + 6 implicit + 19
persistence + 5 verify + 5 cli + 4 integration + 1 doctest = **64 tests**,
all green locally at authoring time; CI reruns them on official toolchains
with `-D warnings` for rustc, clippy, rustdoc and `cargo fmt --check`.
