# Verification Suite

The mathematical content is stated in `Verifications/Papers.md`; the build specification is `Verifications/Engineering.md`. This directory holds the record of how each claim is checked.

Every instrument is runnable, self-contained, and named after the object it verifies rather than the order in which it was written. Each prints a per-check verdict and writes a JSON transcript that the integrity audit reads back.

## The instruments

| Instrument | Verifies | Record |
|---|---|---|
| `SPEC_01_REQUIREMENTS.py` | The nine contract clauses of `Papers.md` §9.3, checked against the stated requirements rather than against the paper's own theorems | `spec_01_requirements.json` |
| `SPEC_02_TEMPO.py` | Tempo averaging: the modulus identity `∏(1−λ_t) = (1−λ̄_T)^T`, the floor invariant under arbitrary tempo sequences, and the log-space accumulation rule (`Thm 2.14`, `Cor 2.16`) | `spec_02_tempo.json` |
| `SPEC_03_CALIBRATION.py` | The calibration temperature `τ* = (2−λ)/λ`, its independence of the evidence contrast, the drift ceiling, and the admission test (`Lemma 7.11`, `Thm 7.12`, `Cor 7.14`) | `spec_03_calibration.json` |
| `SPEC_04_DETECTION.py` | Exact detection: the alarm, the maximum statistic and the change-point localiser, all in `O(log² T)` per epoch with no window (`Thm 6.10`, `Thm 6.11`) | `spec_04_detection.json` |
| `SPEC_05_TENSOR_TEMPO.py` | The general matrix modulus `ρ_⋆ = ½·max_{i,j}‖Λ_i − Λ_j‖₁`, its submultiplicativity in exact rational arithmetic, and the `O(K²)` admission rule (`Thm 8.7`, `Cor 8.8`) | `spec_05_tensor_tempo.json` |
| `SPEC_06_INDEPENDENT.py` | A second implementation of `Thm 6.10`, `Thm 6.11` and `Thm 7.12` that shares no code with `SPEC_03` or `SPEC_04`, so a shared bug cannot pass unnoticed | — |
| `FINAL_AUDIT.py` | 26 composite claims over the whole system | `audit.json` |
| `STRESS.py` | 10 adversarial stresses: numerical extremes, underflow, model-aware adversary, ablation, `2·10⁶` epochs, maximally-wrong inputs, estimator breakdown, opportunistic alarms, degenerate inputs, shock epochs | — |
| `COMPLEXITY2.py` | Complexity counted in elementary operations rather than wall clock | — |
| `END_TO_END.py` | The nine contract clauses verified jointly in a single closed-loop run | `end_to_end.json` |
| `verify_paper.py` | Document integrity: numbering, proof presence, and traceability of every quoted number | — |

## Standards these instruments hold to

1. **A number in the paper is traceable to a check.** `verify_paper.py` reads the transcripts back and fails if a quoted value has no record.
2. **An instrument is self-tested before it is trusted.** Each begins with a case it must *fail*, so a pass is not vacuous.
3. **Exact arithmetic where the claim is exact.** Submultiplicativity and saturation margins are checked in rationals, not floats, because those claims are statements about exact quantities. Where float and exact disagree, the report names the float as the artefact.
4. **Independence where the claim is central.** The three theorems that carry the architecture are re-derived by a second implementation.
5. **Complexity is counted, not timed.** Wall clock is reported only where the claim is about wall clock.
6. **No claim is left unlabelled.** Every statement in `Papers.md` is proved, derived, or empirically established with a finite-precision bound. `§10` states which is which.

## Running everything

```
cd meta_cognition/Verifications
for f in SPEC_0*.py FINAL_AUDIT.py STRESS.py COMPLEXITY2.py END_TO_END.py verify_paper.py; do
    python3 "$f"
done
```

Each instrument exits non-zero if any check fails, so the sequence can be used directly as an acceptance gate.
