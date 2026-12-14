# Prompt — C5 Change Detector (stage 3, parallel with C4)

Paste this whole file. `META_COGNITION_HARNESS.md` binds you.

---

You are the agent for **C5, the Change Detector**. C5 is the most algorithmically
demanding component in the engine: it must answer three questions **exactly** — has
a change occurred, what is the maximum statistic, and when did it happen — at
`O(log² T)` per epoch, with **no window**.

**Depends on C1.** C4 runs in parallel. You do not open a PR until every gate
passes.

---

## 1. Read before you write

1. `META_COGNITION_HARNESS.md`
2. `Engineering.md` **§2.6** — your specification and the four-mode table
3. `Engineering.md` **§9.3** — why no window is needed
4. `Papers.md` §6 — Thm 6.3, Prop 6.6, 6.8, Cor 6.9, **Thm 6.10**, **Thm 6.11**,
   Rem 6.11, Rem 6.12
5. `instruments/SPEC_04_DETECTION.py` and `instruments/SPEC_06_INDEPENDENT.py`

```sh
python3 ../Verifications/instruments/SPEC_04_DETECTION.py
python3 ../Verifications/instruments/SPEC_06_INDEPENDENT.py
```

## 2. Paths

```
src/meta_cognition/detector/mod.rs        (create)
src/meta_cognition/detector/lichao.rs     (create — segment tree of Li Chao trees)
src/meta_cognition/detector/blocktree.rs  (create — segment tree of prefix extremes)
src/meta_cognition/detector/windowed.rs   (create — memory-constrained mode)
tests/meta_cognition_c5_detector.rs       (create)
src/meta_cognition/mod.rs                 (add one line)
```

## 3. Theorems

| ID | Statement |
|---|---|
| Thm 6.3 | The GLR reduces to a suffix-minimum of lines |
| **Thm 6.10** | The alarm is **exact**: `S_t ≥ h ⟺ Q_t ≥ min_τ L_τ(P_t)`, `O(log² T)`/epoch |
| **Thm 6.11** | The **maximum** and the **localiser** are exact at the same cost |
| Prop 6.8 / Cor 6.9 | Windowed mode is exact *inside* its window; `W ≥ 2·16/δ²_min` |
| Prop 6.6 | Watch residuals, never errors |

## 4. The two exact queries

**Branch A — `P_τ ≤ P_t`** (a **minimum** of lines):

```
Q_A = P_t² − 2ht          L_A,τ(x) =  2·P_τ·x − P_τ² − 2hτ
alarm  ⟺  Q_A ≥ min_τ L_A,τ(P_t)
```

**Branch B — `P_τ > P_t`** (a **maximum** of lines):

```
Q_B = 2ht − P_t²          L_B,τ(x) = −2·P_τ·x + P_τ² + 2hτ
alarm  ⟺  max_τ L_B,τ(P_t) ≥ Q_B
```

Both branches are required. The identity
`L_A,τ(P_t) − Q_A = −((P_t−P_τ)² − 2h(t−τ))` is symmetric, so it is tempting to
conclude one branch suffices. It does not: the *line orientation* differs and a
single structure cannot serve both.

**The maximum and localiser (Thm 6.11)** need a **different** device — Rem 6.12:
the alarm's lines carry `−2hτ` inside each line, so no reparameterisation moves `h`
into the query constants. Bound each `τ`-block from its two prefix extremes:

```
node covering τ ∈ [lo, hi), t > hi:
    S_t(τ) ≤ max((P_t − minP)², (P_t − maxP)²) / (2·(t − hi))
```

This bound is rigorous, so best-bound-first descent prunes **exactly**.

## 5. Six constraints, each learned the hard way

1. **Li Chao must be iterative.** Recursive hits stack overflow at realistic `T`.
2. **Dedicated `Max` Li Chao.** Wrapping `Min` with a `Neg` adapter gives `92/2880`
   mismatches. Do not share code between orientations.
3. **Canonical-cover stack for segment-tree insertion.** Non-canonical insertion is
   subtly wrong and passes small tests.
4. **Branch test written `Q_A ≥ min L_A` and `max L_B ≥ Q_B`** — exactly that way.
   Writing `L ≥ Q` transposes a comparison and passes about half the cases.
5. **Do not restrict the query to a hull.** The argmax lies on the hull only
   **17.7%** of the time.
6. **The exact maximum is `O(log² T)` typical and `Θ(T)` worst case, and the worst
   case is attained.** Thm 6.11(i′) is that statement: on `P_i = √T − √(T−i)` every
   `S_T(τ)` equals `1/2`, every block bound equals `1/2·(1 + width/(T−hi))`, so
   nothing prunes and the query visits `T+1` nodes. Do **not** claim `O(log² T)`
   as a worst case, and do **not** "fix" it by tightening the bound — the bound is
   already the exact supremum over the node's `(min P, max P)` box, so no rule
   using only those two numbers can do better. Implement the **cost cap** from
   `Engineering.md` §2.6 instead: a typed `Capped` return carrying an attained
   lower bound. A linear-scan reference exists **only** as the correctness oracle.

## 6. Modes

| Mode | Use |
|---|---|
| Li Chao segment tree (Thm 6.10) | **default** — exact alarm, unbounded |
| Prefix-extreme block tree (Thm 6.11) | **default when the statistic is reported** |
| Windowed `W` | memory-constrained only; exact inside the window |
| Suffix-minimum stack | oracle for `T ≤ 10⁴`, `Θ(T²)` |

Default is **no window**. `W` is a *memory* parameter and never an exactness one.
Below `16/δ²` for the smallest change to catch, return `Err(WindowTooSmall)`.

## 7. Refusals

`WindowTooSmall` · `NotMonotonePrefix` (non-finite cumulative sum) · `EmptySeries` ·
`ThresholdInvalid` (`h ≤ 0` or NaN) · and the **non-error** outcome
`ExactMaximum::Capped { bound, ops }`, which is a stated limit of the query rather
than an error: `bound` is an attained statistic and therefore a valid lower bound
on the maximum.

## 8. Gate — every item before the PR

| # | Assertion | Required |
|---|---|---|
| **G5.1** | alarm vs the `Θ(T²)` oracle, 9 generators × 4 thresholds | `0` mismatches; reference `0/17280` |
| **G5.2** | maximum vs oracle | `≤ 1e-15`; reference `7.4e-16` |
| **G5.3** | localiser: true change point in `{τ : S_t(τ) ≥ h}` on every alarm | `120/120` |
| **G5.4** | per-epoch cost on **non-degenerate** streams, counted node visits, `T` 1e3→1.6e4 | alarm `≤ 3×`, max `≤ 2×`; reference `37.88→53.90`, `54.8→75.4` |
| **G5.11** | **adversarial maximum cost** on the Thm 6.11(i′) family `P_i = √T − √(T−i)`, counted visits | reproduces `T+1` exactly (`1025/2049/4097/8193/16385`) — this is a **required** result, not a failure |
| **G5.12** | cost cap engages on that family and returns `Capped` with a valid bound | `Capped.bound ≤ true max`, and `ops ≤ cap` |
| **G5.13** | **the alarm is never capped** on the same family | alarm fires at the same epochs with and without the cap |
| **G5.5** | branch B implemented | a case where branch A alone misses the alarm fails without B |
| **G5.6** | no window: change at `t=1000` detected near `t=1013`; still detectable at `t=20000` | both |
| **G5.7** | windowed agreement inside the window, `W=400`, 200 trials | capture `≥ 99%` |
| **G5.8** | agreement with the independent re-derivation | `0` bound violations, `0` pruning errors |
| **G5.9** | `WindowTooSmall` below the delay law (`W=8`, `δ_min=0.1`) | `Err` |
| **G5.10** | all four `Err` variants reachable | each triggered |

**G5.4 must be a counted operation count, not a stopwatch.** Timing is not
reproducible and the suite's own standard forbids it; the reference instrument
counts nodes visited per query. Do the same.

**G5.11 is the gate that would have caught the over-claim, and it is the reason this
prompt was revised.** The original G5.4 measured only non-degenerate streams and
reported `1.15×`, which was read as "the maximum is `O(log² T)`". It is not: the
degenerate family is admissible, its statistic is exactly flat, and its cost is
exactly `T+1`. Your gate now asserts the adversarial number, so the specification's
claim and the code's behaviour agree by test rather than by coincidence. Failing
G5.11 is impossible if you implement the bound as specified — it is a *required
result*.

**G5.5 and G5.8 are load-bearing.** G5.5 catches the single-branch error. G5.8
catches any shared abstraction between the implementation and its oracle, which
would make the whole test circular.

## 9. If a gate item will not pass

`HARNESS.md` §2. Most likely: G5.1 with a handful of mismatches, which is almost
always a boundary condition at `τ = t−1` where `t − τ = 1`, or a `≥` vs `>`
inconsistency between the branch predicates and the oracle. G5.8 with pruning
errors means the bound in §4 is being applied to a node whose `hi ≥ t`; the guard
`t > hi` is required.

Neither is a reason to reduce the test scope. Fix the implementation.

## 10. Pre-PR

`HARNESS.md` §4. PR title `feat(meta-cognition): C5 exact change detector`. Six
sections. Sign off **CONFORMANT**.
