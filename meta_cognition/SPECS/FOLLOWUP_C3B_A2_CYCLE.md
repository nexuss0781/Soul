# Follow-up — C3b: break the `mps ↔ kernel` module cycle (Stage 8 A2 is waiting on you)

Paste this whole file into the **C3b agent** (the owner of `src/meta_cognition/tensor/**`).
Stage 8 cannot proceed until this lands.

---

Stage 8 reported **BLOCKED on A2** and named your component as the cause. It is.
The report is correct, and it was right not to work around it — you are being asked
to fix it because you own the files, not because anyone doubts them.

## 1. The cycle, exactly

```text
src/meta_cognition/tensor/mps.rs:3:     use super::kernel;
src/meta_cognition/tensor/kernel.rs:4:  use super::mps::{MEMORY_BUDGET_BYTES, SiteTensor};
```

Two edges, one strongly-connected component. I enumerated every `use` and `pub use`
edge under `src/meta_cognition/**` — **25 edges, and this is the only cycle in the
graph.** No self-loops, nothing else.

It is legal Rust, it compiles, and it is behaviourally inert: neither file writes the
tempo, and Stage 8's A3 and A4 prove that independently. **The block is not that
anything misbehaves.** The block is that `META_COGNITION_HARNESS_ACCEPTANCE.md` §4.1
requires the module graph to be a DAG, and Stage 8 correctly refused to report a
pass from a test that had contracted your two files into one node first.

## 2. The decision: fix the graph, do not shrink the test

Three options were put to me. **Option 1 is chosen — keep the literal module-DAG
gate, route the cycle to its owner.** Reasons, so you can defend them:

- §4.1 says *"these are text criteria, not behavioural ones, and that is
  deliberate."* A stricter proxy that the current code fails is a code problem.
- Contracting `tensor::mps` and `tensor::kernel` into a single node deletes two
  edges from the graph under test. The test would then pass **by construction** on
  precisely the files that contain the cycle — a weaker assertion wearing the same
  name.
- `Engineering.md` §3's stated rationale is intra-epoch tempo feedback, and A3/A4
  already forbid that mechanically. So relaxing §4.1 would buy **no safety at all**,
  only a smaller test. There is nothing to gain and a real guarantee to lose.
- Letting Stage 8 edit your files was rejected outright: §2 exists so the
  measurement stays independent.

## 3. The fix — extraction, not deletion

Create **`src/meta_cognition/tensor/layout.rs`** owning `SiteTensor` and
`MEMORY_BUDGET_BYTES`. It imports only `crate::meta_cognition::types::MetaError`.

Then:

| file | after |
|---|---|
| `layout.rs` | → `types` |
| `kernel.rs` | `use super::layout::{MEMORY_BUDGET_BYTES, SiteTensor};` — **drop** `use super::mps::…` |
| `mps.rs` | `use super::kernel;` **and** `use super::layout::{…}` |

Resulting edges, which I checked by exhaustive SCC search — **no cycle, with or
without `pub use` edges counted**:

```text
root::tensor::mps     -> root::tensor::kernel, root::tensor::layout, root::types
root::tensor::kernel  -> root::tensor::layout, root::types
root::tensor::layout  -> root::types
```

**Re-export so nothing else moves.** In `mps.rs` add:

```rust
pub use super::layout::{MEMORY_BUDGET_BYTES, SiteTensor};
```

`tests/meta_cognition_c3b_tensor.rs:9` and `tests/meta_cognition_stage8_acceptance.rs:10`
both import `tensor::mps::{MEMORY_BUDGET_BYTES, SiteTensor}`. Those paths **must keep
resolving**. Do not edit either test to accommodate this, and do not edit any file
outside `src/meta_cognition/tensor/**` plus your own spec/test.

Field visibility is unaffected: `pub(super)` on a struct defined anywhere under
`tensor/` still resolves to `tensor`, which `tensor::mps` and `tensor::kernel` can
both see.

Carry `mps.rs`'s opening comment — *"Safe MPS boundary: dimensions, ranks,
finiteness, and memory are checked here"* — across to `layout.rs` for the part that
now lives there. Do not leave a comment describing a file that no longer contains
what it describes.

## 4. New gate: G4.12

`META_COGNITION_C3B_TENSOR.md` now carries **G4.12** — the `tensor/**` module graph
is a DAG, parsed over `use` **and** `pub use`, with a synthetic cycle rejected. The
Paths section lists `layout.rs`.

This is a **strengthening**: the property is now enforced where the files live, so
Stage 8's A2 becomes a confirmation rather than the first place anyone looks. Add
the test to `tests/meta_cognition_c3b_tensor.rs`.

## 5. What to do

1. Re-read `META_COGNITION_C3B_TENSOR.md` §2 and the gate table.
2. Extract `layout.rs`, re-export from `mps.rs`, drop `kernel.rs`'s `super::mps` import.
3. Add the G4.12 test.
4. Re-run **every** G4.x gate plus `cargo fmt --check` and
   `cargo clippy --all-targets -- -D warnings`. Paste each measured result.
5. Confirm the three greps of **G4.5** still pass — extraction must not move a line
   of `unsafe` or either attribute:

```text
(a) grep -rn "deny(unsafe_code)" src/meta_cognition/          -> src/meta_cognition/mod.rs only
(b) grep -rn "allow(unsafe_code)" src/meta_cognition/         -> src/meta_cognition/tensor/kernel.rs only
(c) grep -rn "unsafe" … | grep -vE "deny|allow\(unsafe_code\)" -> src/meta_cognition/tensor/kernel.rs only
```

6. Open `fix(meta-cognition): C3b break the mps<->kernel module cycle`, six sections,
   sign off **CONFORMANT**.

## 6. Standing rules

- **Never shrink a test to fit the code.** If a structural gate fails, change the
  structure.
- **A shared type has no natural single owner** — that is why it gets its own module,
  not why it stays where it was first written.
- If anything else in the tree turns out to block you, escalate with the exact edges
  and a reproducer. Do not work around it.
