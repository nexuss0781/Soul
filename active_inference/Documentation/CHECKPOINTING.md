# CHECKPOINTING — `AIWM` v1

AIMEE checkpoints the **world model** deterministically. The format is
`AIWM` version 1: explicit little-endian, `O(n)` bytes, CRC-32-trailed,
fully revalidated on load.

```rust
use active_inference::facade::{checkpoint_model, restore_model};

let bytes = checkpoint_model(agent.model());          // Vec<u8>
let model = restore_model(&bytes)?;                   // fully validated
```

Streaming (no intermediate `Vec`):

```rust
use std::fs::File;
use std::io::BufReader;
use active_inference::facade::{checkpoint_model_to, restore_model_from};

let mut f = File::create("model.aiwm")?;
checkpoint_model_to(agent.model(), &mut f)?;

let g = BufReader::new(File::open("model.aiwm")?);
let model = restore_model_from(g)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

On `SparseGenerativeModel` directly: `to_bytes`, `from_bytes`, `write_to`,
`read_from`.

---

## 1. What is in the checkpoint

| Saved | Not saved |
|-------|-----------|
| factor $A$ rows (support + masses) | learner concentrations $\alpha^{(A)}$, $\alpha^{(B)}$ |
| factor $B_u$ rows for every action | pending deferred counts |
| factor $C$ logits | affective state ($\bar\gamma$, continuous $X_t$, $P_t$) |
| factor $D$ support + masses | episode counters, current belief $q_t$ |
| factor $E$ policy + action logits | RNG position / `ActionRule` seed |
| header dims, degree bounds, $N_\Pi$ | configuration (`AimeeConfig`) |
| CRC-32 trailer | history/telemetry |

This is deliberate: the model is the durable artifact. Everything else is either
configuration (rebuild it) or episode state (recompute it by filtering). If you
need exact resume, serialize belief + counters yourself alongside the checkpoint:

```rust
let belief = agent.belief().clone();       // SparseVec: support + mass
let steps  = agent.steps();
let cfg    = *agent.config();              // Copy
```

---

## 2. Wire format

```text
offset  size  field
0       4     magic  = b"AIWM"
4       4     version = 1 (u32 LE)
8       8     n_states          (u64 LE)
16      8     n_observations
24      8     n_actions
32      8     n_policies
40      8     max_degree_a
48      8     max_degree_b
56      …     factor A: n_states rows, each (u64 nnz + nnz × (u64 target, f64 mass))
 …      …     factor B: n_actions kernels, each encoded like A (n_states rows)
 …      …     factor C: n_observations × f64 logits
 …      …     factor D: u64 nnz + nnz × (u64 state, f64 mass)
 …      …     factor E: n_policies × f64 policy logits, then n_actions × f64 action logits
len-4   4     CRC-32 (IEEE 802.3) over all preceding bytes
```

Minimum frame: `4 + 4 + 6·8 + 4 = 60` bytes. Floats are IEEE-754 `f64` LE.
There is no padding, no alignment requirement, and no platform dependence: the
same bytes decode identically on any little-endian or big-endian host (the codec
writes and reads explicit LE).

---

## 3. Validation on load

`from_bytes` rejects — in this order, cheap checks first — before any large
allocation:

1. **Length.** Shorter than the minimum frame ⇒ `CodecError`.
2. **CRC.** Mismatch ⇒ `CodecError` (payload never inspected).
3. **Magic.** Not `b"AIWM"` ⇒ `CodecError`.
4. **Version.** Not `1` ⇒ `CodecError` (forward-incompatible frames are refused,
   not guessed at).
5. **Bounds.** Every declared `nnz`/count is checked against remaining bytes
   *before* `Vec::with_capacity` — malformed input cannot trigger OOM.
6. **Trailing bytes.** Any leftover ⇒ `CodecError`.
7. **Mathematical invariants.** Each row finite, non-negative, unit-sum within
   `DEFAULT_SIMPLEX_TOLERANCE`; row degree within the declared bound; support
   canonical; cross-factor dimensions consistent. Violations ⇒ the specific
   `ModelError` (e.g. `SimplexViolation`, `DegreeBoundExceeded`,
   `DimensionMismatch`).

So a successful `restore_model` yields a model that satisfies exactly the same
invariants as one built by `SparseGenerativeModel::new`. There is no "trusted
fast path" that skips validation.

---

## 4. Determinism

`to_bytes` is a pure function of the model: same model ⇒ byte-identical output.
Consequences you may rely on:

- Checkpoints are diffable and hashable (use the CRC or your own SHA-256).
- Two agents that learned the same events produce identical checkpoints.
- `restore_model(bytes).to_bytes() == bytes` (verified in `tests/c1_generative_model.rs`
  and `tests/facade.rs`).
- `checkpoint_model_to(model, sink)` equals `checkpoint_model(model)` byte for byte.

---

## 5. Versioning policy

| Field | Rule |
|-------|------|
| magic `AIWM` | never changes |
| version `1` | bumped for any layout change, including field reordering or added factors |
| unknown version | rejected with `CodecError`, never best-effort parsed |

A future version 2 will ship with a documented migration (`v1 → v2` reader in the
new code) rather than silent reinterpretation. Because the version is checked
before the payload, an old binary always fails cleanly on a new frame.

**Recommendation for hosts:** store the checkpoint plus a small manifest
(`n_states`, `n_actions`, crate version, action-mapping table version, config
hash). The checkpoint alone does not identify the semantics of action index 0.

---

## 6. Operational pattern

```text
boot ──▶ load last good checkpoint ──▶ Aimee::new(&mut model, cfg)
                                          │
episode start ──▶ Aimee::with_belief(..., prior)   (or reset())
   per step  ──▶ step(o)
episode end ──▶ agent.flush()  ──▶ checkpoint_model(agent.model()) ──▶ atomic write
```

Atomic write recipe (crash-safe): write to `model.aiwm.tmp`, `fsync`, then
`rename` over `model.aiwm`. Keep the previous generation as `model.aiwm.bak`.
Because checkpoints are deterministic and small ($O(n)$ bytes), keeping the last
$k$ generations is cheap.

---

## 7. Size estimate

Bytes ≈

```
60
+ (N_S + N_U·N_S) · 8                              // row nnz prefixes
+ (nnz(A) + nnz(B) + nnz(D)) · 16                  // support + mass pairs
+ (N_O + N_Π + N_U) · 8                            // C, E policy, E action
```

i.e. linear in the sparse support. A 1,000-state, 2-action world with degree 3
is on the order of tens of kilobytes. `ModelFootprint` gives you $\mathrm{nnz}(A)$,
$\mathrm{nnz}(B)$, $\mathrm{nnz}(D)$ exactly, so you can compute the size before
writing.

---

## 8. Checklist

- [ ] Checkpoint at episode boundaries, after `flush()`.
- [ ] Validate on load; on `CodecError`, fall back to the previous generation, do
      not attempt repair.
- [ ] Version the action/observation mapping table *with* the checkpoint.
- [ ] Store configuration and crate version beside the bytes.
- [ ] Verify `restore_model(bytes).to_bytes() == bytes` once in CI (round-trip
      guard against codec drift).
- [ ] If exact resume matters, persist belief + counters + seed separately.
