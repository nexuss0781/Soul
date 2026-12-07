# Short-term memory: engineering contract

This component implements Vol. II, not an AGI by itself. The primary object is a
single-owner RAM `Memory`; use `Arc<Mutex<Memory>>` for serialized shared access.
`Store` owns a locked file and a RAM `Memory`. There are no threads, dependencies,
network calls, background rehearsal, implicit promotion, or hidden auto-commits.
The sensory library remains unchanged; an optional separate integration crate
implements its existing `TransferSink` using the actual STM library.

## Model and resource limits

- Capacity is configurable 3–9, covering Cowan 3–5 and Miller 5–9. Defaults are
  Miller 7; `Config::core()` selects 4. This is one FIFO, not two competing stores.
- Fixed ring slots; enqueue evicts oldest and reports its owned chunk. Reading
  and rehearsal never reorder entries. Stable nonzero u64 IDs never wrap/reuse
  within a store lineage (including clear). Independent stores may share IDs.
- Each chunk is 1–256 ordered opaque raw items, each length-prefixed in an owned
  byte buffer. Configurable encoded bytes/chunk is 4–65,536 (default 4,096).
  Empty individual items are valid. One slot always represents one chunk.
- RAM content is bounded by C*B plus metadata, independent of input history.
  Copying/encoding costs O(B+k); FIFO pointer work is O(1). Iteration, ID lookup,
  rehearsal-all, snapshots cost O(C) or O(C*B); C and B have enforced hard bounds.
  Returned chunks/snapshots retained by callers are not part of the store bound.
- Peterson: exp(-lambda*t), lambda=0.10/s. Combined: exp(-a*t-b*I), a=0.05/s,
  b=0.08/exposure. Models are alternatives, not silently multiplied together.
  Custom finite nonnegative coefficients are allowed, including zero.
- Each accepted chunk is one intervening exposure for older chunks; rejected
  inputs, reads, dequeue, commit and rehearsal do not add exposure. Hosts may add
  external distractors explicitly. Raw items bound in one chunk are one exposure.
- Retention is a deterministic score in [0,1], not a random event or TTL. Decayed
  chunks remain until dequeue, clear, or FIFO displacement. Hosts choose recall
  thresholds themselves. Underflow to zero is legitimate.
- Rehearsal resets both the temporal clock and interference baseline for the
  selected chunk; FIFO insertion order and identity remain unchanged. This is an
  explicit engineering extension of the paper's temporal reset. All-item rehearsal
  models an actual completed host action, not free automatic cognition. A host
  can use `due_for_rehearsal` to schedule work; missed rehearsals are NOT replayed.
  For one item and period D, temporal retention >= exp(-lambda*D), NOT constant 1.
  Servicing C entries every D seconds requires at least C/D real item rehearsals/s.

## Time, mutation and errors

Times are explicit u64 nanoseconds in a shared epoch. Production callers use Unix
nanoseconds (`unix_now`); simulations can start at zero. Queries/mutations reject
now < last successful mutation, and updates advance that floor. Queries do not
advance it. Persisted timestamps include downtime: reopen does not refresh items.
Wall-clock rollback fails visibly; the host must reconcile its clock or wait.
No conversion through f64 absolute timestamps (only elapsed intervals).
Validation and checked semantic-counter arithmetic precede mutation. Invalid
configuration, bad time, unknown IDs, bounds and counter exhaustion leave state
unchanged. Operational telemetry saturates instead of wrapping.

## Durability and concurrency

`Store::create` uses create-new (never truncates an existing path). `Store::open`
requires an exclusive OS advisory file lock for the handle's lifetime; a second
cooperating opener fails with Busy. No stale lockfiles. Symlink/path permissions
and defense against noncooperating writers are host responsibilities. Do not
replace/unlink an open store; locks follow the inode. Local regular files only;
network filesystems are not supported.

RAM mutations are deliberately NOT durable until `commit()` returns success.
A commit writes only the inactive fixed-size bank, then `sync_all()`. Generation
and checksum select the most recent valid bank on reopen. A torn/corrupt bank
falls back to its predecessor and reports degraded recovery; no valid bank is an
error. There is no per-operation journal or unbounded history. A commit I/O error
has an unknown durable outcome: the handle is poisoned for further commits and
must be dropped/reopened. Never retry an uncertain application transaction blindly.
A crash before the first successful commit/create may leave an invalid file that
must be explicitly removed by the operator. `create` syncs the parent directory
on Unix; moving/deleting files later requires host directory-sync discipline.
CRC32 detects accidental corruption, not malicious rewriting or authentication.
See FORMAT.md for the exact wire layout. Disk bytes are bounded at creation.
