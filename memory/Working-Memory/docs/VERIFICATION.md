# Verification and measurement record

## Scope

Verification exercises actual working-memory Rust code. Shipped sensory and STM
implementations and their test suites are not modified or rerun. Only the shipped
STM library is compiled/linked for the optional WM integration adapter.

## Local delivery verification

Environment: Linux x86-64, bootstrap `rustc 1.92.0-nightly (caccb4d03 2025-09-24)`
installed from the user-requested unofficial `@rusttonpm` component packages;
formatting via npm-packaged rustfmt 1.88. Toolchain artifacts are ignored and are
not dependencies of the product. Official-toolchain CI is authoritative for
current stable, cross-platform behavior, and the 1.89 minimum supported version.

Commands, from `Working-Memory/`:

```sh
cargo fmt --package working-memory --package working-memory-integration -- --check
RUSTFLAGS='-D warnings' cargo test --workspace --all-targets --locked
RUSTFLAGS='-D warnings' cargo test --workspace --all-targets --release --locked
RUSTFLAGS='-D warnings' cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo test --workspace --doc --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
cargo run --locked -p working-memory-integration -- NEW.wmem
cargo run --release --locked --example benchmark
```

Passed locally: debug/release tests, formatting, warnings-as-errors clippy,
rustdoc, executable documentation example, and persistent STM→WM→EB→host handoff.
The million-admission seeded test finishes in approximately 6.7s debug / 0.6s
release here. This is a workload observation, not a CI latency threshold.

## Test coverage

- Paper retention values at 0.5/1/2 seconds, actual rehearsal reset, extreme-time
  underflow and clock regression.
- Uncapped word-length examples, physical four-slot bound and mixed articulation
  budgets with multiple displacements; independent modality FIFO reference model.
- Twelve-record total architecture; bounded 1–4 atoms and 256 bytes per atom.
- Built-in manipulation, atom index validation, provenance/activation preservation.
- Executive scheduling, conflicting coordination, enforced inhibition, atomic errors.
- Correct-modality source checks, LTM token checks, EB FIFO eviction and automatic
  invalidation when a source leaves, including while EB is explicitly inhibited.
- One million actual admissions against a seeded independent `VecDeque` model;
  fixed engine footprint and telemetry. Shared-engine threaded mutation test.
- Maximum payload/metadata durable round trip, fixed file size over repeated commits,
  exclusive locks in-process and across real CLI processes, non-overwriting create.
- Closure rejection and unwind rollback, durable lineage rewind rejection.
- Fault-injected partial and complete-but-error commit, poisoned-handle behavior,
  reopening either old or complete new generation as appropriate.
- Torn writes at structural boundaries, newest-bank recovery and repair, both-bank
  failure, malformed lengths/versions, all header byte positions, seeded bit damage,
  valid-checksum semantic corruption and noncanonical padding.
- Real CLI subprocess sequence for admission, binding, rehearsal, manipulation,
  updating, executive controls, removal, inspection, clear, verify and exit codes.
- Actual shipped STM chunk promotion with provenance and byte preservation;
  oversize chunks reject without modifying either side.

Injected I/O faults model write/sync uncertainty; they are not physical power-loss
testing on every filesystem. CRC and semantic checks do not authenticate an adversary.
No “all possible bugs proved absent” or biological-validity claim is made.

## Actual optimized engine measurements

Command: `cargo run --release --locked --example benchmark`, local x86-64 sandbox.
The benchmark uses `std::hint::black_box`, real `Memory::manipulate` calls, and
100,000 measured operations per history size. No timing assertion gates CI.

| Prior admissions | Resident VSSP records | Reverse manipulation ns/op |
|---:|---:|---:|
| 100 | 4 | 53.4 |
| 10,000 | 4 | 51.5 |
| 1,000,000 | 4 | 49.4 |

PL admission: 1,000,000 operations, **582.5 ns/op**, four resident records at end.
Engine size: **9,264 bytes**, payload value: **1,034 bytes**, no per-operation RAM
heap allocation in the engine methods. Bank encoding and transaction snapshots
use bounded constant-sized work/buffers; disk timing is intentionally not mixed
with RAM manipulation timing. Results vary with CPU, compiler and scheduling.

## Official CI gate

`.github/workflows/working-memory.yml` checks official stable Linux/macOS/Windows,
official Rust 1.89.0 MSRV, warnings-as-errors, formatting, clippy, rustdoc, debug and
optimized tests, persistent integration execution, and non-gating measurements.
Final pull-request check status is reported with delivery, not inferred from local
bootstrap success. No changes to shipped component workflows are required.

### Recorded official result

Implementation commit `43f3554` passed all five jobs in
[GitHub Actions run 47342523891](https://github.com/nexuss0781/memory/actions/runs/47342523891):
stable Ubuntu, macOS and Windows, Rust 1.89.0 MSRV, and optimized tests/measurements.
The debug and release suites each contain 23 tests; the API documentation example
adds one rustdoc test. The optional external review check also reported success.
[PR #4](https://github.com/nexuss0781/memory/pull/4) is open; delivery does not imply
that it has been merged or deployed into a host AGI system. A test portability
follow-up keeps raw checkpoint reads outside held Windows byte-range locks.
