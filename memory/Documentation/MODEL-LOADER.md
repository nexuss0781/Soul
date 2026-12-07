# Multi-model loader

`MemoryLoader` is the lifecycle layer for applications that need several
independent persisted memory systems (for example, one per agent, simulation,
experiment, or model fork). It groups the four existing engines; it does **not**
add a fifth memory model or a new serialized format.

## Store layout

The loader owns a root directory and one subdirectory per model ID:

```text
/var/lib/agents/
├── .memory-loader.lock
├── alpha/
│   ├── memory.smem     # sensory format
│   ├── memory.stmem    # short-term format
│   ├── memory.wmem     # working-memory format
│   └── memory.ltm      # long-term format
└── alpha-experiment/
    ├── memory.smem
    ├── memory.stmem
    ├── memory.wmem
    └── memory.ltm
```

Each file is opened and decoded by its owning engine, using the native formats
and recovery policies documented in the [architecture](ARCHITECTURE.md) and in
each engine's `docs/FORMAT.md`. The loader adds only directory management,
portable IDs, root-level coordination, staging, and multi-instance ownership.

## Quick start

```no_run
use memory_systems::{ClockMode, MemoryLoader};

let mut loader = MemoryLoader::new("/var/lib/agents")?;
{
    let model = loader.create("alpha", ClockMode::system())?;
    model.remember_semantic(b"agent/name", b"atlas", None)?;
    model.commit()?; // flush sensory / short-term cached state too
}

// Make an independently writable fork. The source is committed before its
// four native files are copied into a separate directory.
let fork = loader.duplicate("alpha", "alpha-experiment", ClockMode::system())?;
fork.remember_semantic(b"experiment/flag", b"on", None)?;
loader.unload("alpha-experiment")?; // commit and release the four file locks
# Ok::<(), Box<dyn std::error::Error>>(())
```

The crate-root exports are `MemoryLoader`, `ModelId`, and `LoaderError`; the
full API is also available under `memory_systems::loader`.

## Lifecycle contract

- `MemoryLoader::new(root)` creates the root if necessary and uses the default
  memory configuration. `MemoryLoader::open(root, config)` uses `config` as a
  template. Its persistence directory is ignored; each model gets its own
  child directory. The configured durability policy is retained for each
  model.
- IDs are portable, case-stable path components: 1–64 lower-case ASCII
  letters/digits, with `-` or `_` allowed after the first character. Empty
  names, separators, dots, uppercase, whitespace, traversal and reserved Windows
  device names (such as `con` or `com1`) are rejected.
- `models()` discovers real, validly named directories. It does not inspect
  store contents. `load(id, clock)` performs the actual validation and
  recovery. Repeated `load` calls for an already-loaded ID return the same
  resident instance rather than opening a second set of locks.
- `load` requires all four native files to exist and be regular files. Missing
  stores produce `LoaderError::Incomplete`; they are **not** silently created.
  The native readers then validate versions, lengths, checksums, canonical
  encodings, semantic invariants and each format's recovery rules.
- `create` builds all four files in a private staging directory, syncs their
  durable state, releases the staging handles, and atomically renames the
  complete directory into place. It refuses to overwrite any existing path.
  A process crash before publication can leave a hidden
  `.memory-loader-stage-*` directory; model discovery ignores it. Remove such a
  stale staging directory only after confirming no loader is running. If the
  final parent-directory sync fails after rename, the new model may already be
  visible; inspect `models()` and attempt `load()` before retrying `create()`.
- `unload(id)` commits the model and releases its store locks. On commit error,
  the model remains loaded so the host can inspect health or explicitly drop
  and reopen it. `commit_all()` is fail-fast and **not** a transaction across
  model IDs: models before a failure may be committed while later models have
  not yet been visited. Dropping the loader releases locks but does not hide
  commit failures by attempting I/O from `Drop`.

## Forking and independence

`duplicate(source, target, clock)` can fork either a loaded model or one it
loads from disk first. If it must load the source, that load applies the native
recovery rules and cross-layer clock handshake. It commits the source's sensory
writes and short-term bank, holds the source's native locks while streaming all
four files into a separate staging directory, syncs the copies, validates and
recovers the staged copies through the native readers, then publishes and loads
the fork. Long-term and working-memory writes are already durable when their
operations return. Large `.ltm` files are streamed; the loader does not read an
entire store into RAM.

A fork preserves the source's durable memory content in independent native
stores. Staged recovery and the final short-term commit may normalize damaged
tails/slots or advance store generations, so the fork is not promised to be
byte-identical. Per-layer IDs, provenance and the sensory store identifier are
preserved. The forks are independent after publication, but their identity
namespaces overlap; hosts must namespace IDs/provenance before merging data from
separate forks. There is no cross-layer transaction in the four native formats,
so this is a consistent, quiescent application snapshot, not a promise of
atomic commit across all four formats. If copying or staged validation fails,
the target is not published and the source remains loaded; its commit may
already have advanced the short-term generation or flushed sensory writes. If
the final parent-directory sync fails after rename, the target may already be
visible and should be inspected before retrying.

## Concurrency and operational safety

- One `MemoryLoader` owns an exclusive non-blocking lock on
  `.memory-loader.lock` for the lifetime of the manager. A second loader for
  that root receives `LoaderError::Busy` (`retryable() == true`). Load any
  number of distinct IDs through the one manager.
- Every loaded `MemorySystems` holds the native engine locks for its own four
  files. A model cannot be opened a second time by another cooperating writer.
  `MemorySystems` is mutable and serial by design; guard cross-thread sharing
  with a host `Mutex`.
- On Unix, newly created roots/model directories use mode `0700`; new lock
  files and copied files use `0600`. On Windows, directory ACLs are inherited. Existing
  roots keep their existing permissions. Store the root on a trusted local
  filesystem with permissions appropriate for the sensitivity of its contents.
  The lock is advisory; it does not protect against non-cooperating processes,
  malicious filesystem changes, device failure, or unsupported network-FS lock
  semantics.
- Symlinked model directories and symlink/non-regular store files are refused.
  The implementation assumes no adversarial replacement of paths while a
  loader is operating; filesystem permissions on the root remain part of the
  security boundary.
- Loader-specific failures have stable `loader.*` codes. Errors from an engine
  retain that engine's `MemoryError::code()` and retry policy through
  `LoaderError`.

Use separate model IDs for independent instances. If only one architecture is
needed, `MemorySystems::open` remains the simpler direct lifecycle API.
