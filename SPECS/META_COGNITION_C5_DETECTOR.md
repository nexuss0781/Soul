# Prompt — C5 Change Detector (stage 3 of 8)

Copy this whole file as the prompt. Read `SPECS/META_COGNITION_HARNESS.md` first.

---

You are the agent for **C5, the Change Detector**. C5 is **layer 2 — monitoring**
and it is the most algorithmically demanding component in the engine: it must
answer three questions *exactly* — has a change occurred, what is the maximum
statistic, and when did it happen — at `O(log² T)` per epoch, with **no window**.

You are stage 3, blocked on C1. C4 runs in parallel with you.

Base: `main`. PR title `feat(meta-cognition): C5 exact change detector`.

## Read first

1. `SPECS/META_COGNITION_HARNESS.md`.
2. `meta_cognition/Verifications/Engineering.md` **§2.6** — your specification, and
   the table of four admissible modes.
3. `meta_cognition/Verifications/Engineering.md` **§9.3** — why no window is needed.
4. `Papers.md` §6 — Thm 6.3, Prop 6.6, Prop 6.8, Cor 6.9, **Thm 6.10**, **Thm 6.11**,
   Rem 6.11, Rem 6.12.
5. `meta_cognition/Verifications/instruments/SPEC_04_DETECTION.py` and
   `instruments/SPEC_06_INDEPENDENT.py` — the executable forms, including the independent
   re-derivation.

## What you own

```
src/meta_cognition/detector/mod.rs      (NEW)
src/meta_cognition/detector/lichao.rs   (NEW — segment tree of Li Chao trees)
src/meta_cognition/detector/blocktree.rs(NEW — segment tree of prefix extremes)
src/meta_cognition/detector/windowed.rs (NEW — the memory-constrained mode)
tests/meta_cognition_c5_detector.rs     (NEW)
mod.rs — your module line only
```

## Theorems you discharge

| ID | Statement |
|---|---|
| Thm 6.3 | The GLR reduces to a suffix-minimum of lines |
| **Thm 6.10** | The alarm is **exact**: `S_t ≥ h ⟺ Q_t ≥ min_τ L_τ(P_t)`, `O(log² T)` per epoch |
| **Thm 6.11** | The **maximum** statistic and the change-point **localiser** are exact at the same cost |
| Prop 6.8 / Cor 6.9 | The windowed mode is exact *inside* its window; `W` sizing `W ≥ 2·16/δ²_min` |
| Prop 6.6 | Watch residuals, never errors |

## The two exact queries you must implement

**Branch A — `P_τ ≤ P_t`** (a **minimum** query over lines):

```
Q_A = P_t² − 2ht
L_A,τ(x) = 2·P_τ·x − P_τ² − 2hτ
alarm  ⟺  Q_A ≥ min_τ L_A,τ(P_t)
```

**Branch B — `P_τ > P_t`** (a **maximum** query over lines):

```
Q_B = 2ht − P_t²
L_B,τ(x) = −2·P_τ·x + P_τ² + 2hτ
alarm  ⟺  max_τ L_B,τ(P_t) ≥ Q_B
```

Both branches are required. Testing only branch A is the single most common error
in implementing this: the identity `L_A,τ(P_t) − Q_A = −((P_t−P_τ)² − 2h(t−τ))`
is symmetric, so it is tempting to conclude one branch suffices — it does not,
because the *line orientation* differs and a single structure cannot serve both.

**The maximum and the localiser (Thm 6.11)** use a **different** device, and
`Rem 6.12` explains why the alarm's structure cannot be reused: the alarm's lines
carry `−2hτ` *inside each line*, so no reparameterisation moves `h` into the query
constants, and bisecting on `h` would rebuild the structure at every step. Instead,
bound each `τ`-block from its two prefix extremes:

```
for a node covering τ ∈ [lo, hi), with t > hi:
    S_t(τ) ≤ max((P_t − minP)², (P_t − maxP)²) / (2·(t − hi))
```

This bound is rigorous, so a best-bound-first descent **prunes exactly** rather
than approximately. That is the distinction between this and every approximate
variant: a bound that is merely heuristic makes the answer heuristic.

## Implementation constraints, each one learned the hard way

1. **The Li Chao tree must be iterative.** A recursive implementation hits
   `RecursionError` at realistic `T`. Use the iterative form with the
   relative-width guard.
2. **A dedicated `mode = Max` Li Chao tree.** Wrapping a `Min` tree with a `Neg`
   adapter produces mismatches (measured `92/2880`). Do not share code between the
   two orientations.
3. **Segment-tree insertion must use the canonical-cover stack.** A non-canonical
   insertion is subtly wrong and passes small tests.
4. **The branch test is `Q_A ≥ min L_A` and `max L_B ≥ Q_B`** — written exactly
   that way. Writing it as `L ≥ Q` transposes a comparison and passes roughly half
   the cases.
5. **Do not try to restrict the query to a hull.** Measured: the argmax lies on the
   corresponding hull only **17.7%** of the time.
6. **Do not claim `Θ(T)` for the exact maximum.** It is `O(log² T)`; measured
   `1.15×` over a 16× range in `T`. A linear-scan reference exists only as the
   correctness oracle.

## Mode selection

| Mode | Use when |
|---|---|
| Li Chao segment tree (Thm 6.10) | **default** — exact alarm, unbounded |
| Prefix-extreme block tree (Thm 6.11) | **default when the statistic is reported** — exact maximum and localiser |
| Windowed (`W` fixed) | memory-constrained platform only; exact inside the window |
| Suffix-minimum stack | reference oracle for `T ≤ 10⁴`, `Θ(T²)` work |

Default is **no window**. `W` is a *memory* parameter and its default is "absent";
it is never an exactness parameter. If the caller sets `W` below `16/δ²` for the
smallest change they must catch, return `Err(MetaError::WindowTooSmall)` — refuse
to claim exactness you do not have.

## Gate

| # | Assertion | Required |
|---|---|---|
| **G5.1** | alarm decisions vs the `Θ(T²)` oracle, 9 generators × 4 thresholds | `0` mismatches; reference `0/17280` |
| **G5.2** | maximum statistic vs oracle | `≤ 1e-15`; reference `7.4e-16` |
| **G5.3** | localiser: true change point lies in `{τ : S_t(τ) ≥ h}` on every alarm | `120/120` |
| **G5.4** | per-epoch cost, `T` from `1e3` to `1.6e4` | alarm `≤ 3×`, maximum `≤ 2×` over the `16×` range; reference `2.46×`, `1.15×` |
| **G5.5** | branch B implemented | a test where branch A alone would miss the alarm fails without B |
| **G5.6** | no window: change at `t = 1000` detected near `t = 1013`; and still detectable at `t = 20000` | both hold |
| **G5.7** | windowed mode agreement inside the window, `W = 400`, 200 trials | capture `≥ 99%` |
| **G5.8** | independent re-derivation agreement | `0` bound violations and `0` pruning errors over `≥ 4000` epochs |
| **G5.9** | `WindowTooSmall` fires below the delay law | `W = 8` with `δ_min = 0.1` returns `Err` |

G5.5 and G5.8 are the load-bearing ones. G5.5 catches the single-branch error;
G5.8 catches any shared abstraction between the implementation and its oracle,
which would make the test circular.

## What is deliberately absent

No window by default. No approximate bound. No `Neg` adapter. No recursion. No
hull restriction. No `Θ(T)` claim. State all six.

Sign off **CONFORMANT / NON-CONFORMANT / BLOCKED**.
