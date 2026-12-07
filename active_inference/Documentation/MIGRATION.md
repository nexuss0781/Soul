# MIGRATION — versioning and stability

---

## 1. Current version

| Crate | Version | Edition |
|-------|---------|---------|
| `active-inference` | 0.1.0 | 2024 |
| `emotion-engine` | 0.2.0 | 2024 |

Pre-1.0: minor versions may change API. This page states exactly what is
guaranteed and how to upgrade safely.

---

## 2. Stability tiers

| Tier | Surface | Guarantee |
|------|---------|-----------|
| **Stable** | component modules (`model`, `perceive`, `predict`, `efe`, `select`, `affect`, `emotion_coupling`, `learn`, `candidates`, `engine`, `work`), crate-root re-exports, `prelude` | additive-only within a minor version; removals/renames require a minor bump and a deprecation cycle |
| **Stable** | `AIWM` v1 wire format | byte layout frozen; version bump for any change |
| **Stable** | error enums | variants may be **added** (non-exhaustive in spirit — match with `_ =>`); existing variants do not change meaning |
| **Evolving** | `facade` | new wrappers may be added each minor; existing wrapper *names and semantics* are stable |
| **Internal** | anything not `pub` | no guarantee |

Practical rule for hosts: match errors with a catch-all arm, depend on the facade
for the loop and on component modules for everything else, and pin the minor
version.

```toml
[dependencies]
active-inference = "0.1"     # accepts 0.1.x, not 0.2.0
```

---

## 3. What changed in this release (facade introduction)

The crate previously exposed the nine components plus verification, with a
partially flattened root. This release:

1. **Added `active_inference::facade`** — `Aimee`, `AimeeConfig`, `AimeeError`,
   `AimeeResult`, and 17 stateless wrappers.
2. **Added `active_inference::prelude`**.
3. **Added `active_inference::continuous`** — re-export of `emotion-engine`, so a
   host needs one dependency edge.
4. **Completed the flat root re-exports** — the 42 items that were public in
   modules but not at the root (perception/prediction/EFE/selection free
   functions, math primitives, presets, `charge_bound`, `child_step_bound`,
   `default_affective_params`, `crc32_ieee`, `kronecker_sparse_mats`, …) are now
   root-visible.
5. **Filled three introspection gaps** — `Learner::model_mut`,
   `Engine::learner_mut`, `Engine::coupling`, `Engine::set_belief`.
6. **Added `tests/facade.rs`** — 13 integration tests covering exports, wrapper
   parity, error unification, learning, belief injection, checkpoints, prelude,
   and the continuous namespace.

**Nothing was removed and no signature changed.** Existing component-level code
continues to compile unchanged; the previous flat names are a subset of the
current ones.

### If you previously worked around missing exports

| Old workaround | Now |
|----------------|-----|
| `use active_inference::perceive::filter;` | `use active_inference::filter;` (module path still valid) |
| `use active_inference::model::presets::line_world;` (via module re-export) | `use active_inference::line_world;` |
| Writing your own loop because no agent existed | `Aimee::new(&mut model, cfg)` |
| Matching 12 error types | `AimeeError` + `source()` |
| `Engine` + manual `learner.model()` juggling to edit factors | `Aimee::model_mut()` |
| Copying `emotion-engine` as a second dependency | `active_inference::continuous` |

---

## 4. Upgrading to the facade (from component code)

The facade is additive, so migration is opt-in and reversible.

**Before** (hand-rolled loop):

```rust
let mut belief = model.initial();
let mut engine = /* your own orchestration */;
```

**After**:

```rust
use active_inference::facade::{Aimee, AimeeConfig};
let mut agent = Aimee::new(&mut model, AimeeConfig::default())?;
let step = agent.step(observation)?;
```

**Keep the components when** you need a different phase order, a custom
evaluator instance in a hot loop, or streaming (`rollout_iter`, `EfeAccumulator`)
that the closed loop does not expose. `Aimee::into_engine()` converts at any time.

Behavioural equivalence: for the canonical configuration, `Aimee::step` is
`Engine::step` is Algorithm 1. `tests/c9_engine.rs` asserts the engine matches an
explicit component composition; `tests/facade.rs` asserts the facade matches the
components.

---

## 5. Checkpoint compatibility

- `AIWM` v1 bytes are stable across 0.1.x patch releases.
- A checkpoint written by 0.1.x loads in any later 0.1.y.
- If a future release adds a factor, the version becomes 2; v1 frames are still
  readable by the new code (documented migration), and a v2 frame is rejected by
  an old binary with `CodecError` rather than misparsed.
- **Always keep a manifest** next to the bytes: crate version, `n_states`,
  `n_actions`, action-mapping table version. The codec validates structure, not
  semantics.

---

## 6. Deprecation policy

Within 0.1.x: additions only. For 0.2.0:

1. Rename/removal lands with `#[deprecated]` on the old item, pointing at the new
   one, for at least one minor release.
2. The deprecation note states the mechanical replacement.
3. `cargo doc` warnings are errors in CI, so deprecated items must carry a clear
   `#[doc = ...]`.

There are no deprecated items today.

---

## 7. Semver corners worth knowing

| Change | Version bump | Why |
|--------|--------------|-----|
| new facade wrapper | minor | additive |
| new error variant | minor | exhaustive matches break — use a catch-all |
| new field on a public struct | **minor** | struct literals break — prefer constructors/builders |
| tightened validation (rejects input previously accepted) | minor | behaviour change |
| relaxed validation | patch | strictly more inputs accepted |
| numeric result change beyond documented tolerance | minor | a §-gate changed |
| `AIWM` version bump | minor | format change |
| doc-only change | patch | — |

The crate's CI (`clippy -D warnings`, `RUSTDOCFLAGS=-D warnings`, the §A–§M gate)
means a release that changes numbers without updating its gate cannot ship.

---

## 8. Pinning advice for a shipped AGI product

```toml
active-inference = { version = "0.1.4", features = [] }
```

- Pin to the exact minor (or exact version in a lockfile) and upgrade deliberately.
- Run the §A–§M gate in *your* CI against the pinned version
  (`cargo test --locked --test verify`) so a toolchain change cannot silently move
  your numerics.
- Re-run your own checkpoint round-trip test after every upgrade.
- Treat a change in `step.work.total_entries()` as a signal, not a failure: it
  means work accounting moved, which is worth understanding before deploying.
