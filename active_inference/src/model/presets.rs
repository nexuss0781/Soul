//! Canonical verified world-model presets (`verify/verify_engine.py` §A–§K).
//!
//! Provides exact Rust constructors for the canonical active-inference environments
//! proven in `paper.md` (1D line world, epistemic foraging world, and 2D Von Neumann
//! grid world), all strictly adhering to bounded row-degree $d = \mathcal{O}(1)$ and
//! $\mathcal{O}(n)$ storage.

use super::SparseGenerativeModel;
use super::error::{ModelError, ModelResult};
use super::factor_a::LikelihoodFactor;
use super::factor_b::TransitionFactor;
use super::factor_c::PreferenceFactor;
use super::factor_d::InitialStateFactor;
use super::factor_e::HabitFactor;
use super::factored::FactoredSpace;
use super::sparse_vec::SparseVec;
use super::types::{Observation, Prob, State};

/// Constructs the 1D clamped line world from `verify/verify_engine.py` `build_line_world`
/// (`paper.md` §3, §6, §8, §10, §11; verified in §C, §D, §F, §H, §I, §J).
///
/// - States: `0..n_states`
/// - Observations: `0..n_states` with local classification `noise` $\in [0.0, 1.0)$ (`max_degree <= 3`)
/// - Actions: `0` = move left (clamped at `0`), `1` = move right (clamped at `n_states - 1`)
/// - Preferences $C$: `10.0` at `goal_state`, `-10.0` elsewhere
/// - Initial prior $D$: Dirac delta at `start_state`
/// - Habits $E$: `[0.0, 0.0]`
pub fn line_world(
    n_states: usize,
    goal_state: State,
    noise: Prob,
    start_state: State,
) -> ModelResult<SparseGenerativeModel> {
    if n_states == 0 {
        return Err(ModelError::ZeroDimension {
            context: "presets::line_world(n_states)",
        });
    }
    if goal_state >= n_states {
        return Err(ModelError::IndexOutOfBounds {
            context: "presets::line_world(goal_state)",
            index: goal_state,
            bound: n_states,
        });
    }
    if start_state >= n_states {
        return Err(ModelError::IndexOutOfBounds {
            context: "presets::line_world(start_state)",
            index: start_state,
            bound: n_states,
        });
    }
    if !noise.is_finite() || !(0.0..1.0).contains(&noise) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::line_world(noise_in_0_1)",
            index: 0,
            value: noise,
        });
    }

    let mut a_rows = Vec::with_capacity(n_states);
    for s in 0..n_states {
        let mut weights: Vec<(usize, Prob)> = Vec::with_capacity(3);
        if s > 0 && noise > 0.0 {
            weights.push((s - 1, noise * 0.5));
        }
        weights.push((s, 1.0 - noise));
        if s + 1 < n_states && noise > 0.0 {
            weights.push((s + 1, noise * 0.5));
        }
        let sum: Prob = weights.iter().map(|&(_, w)| w).sum();
        for entry in &mut weights {
            entry.1 /= sum;
        }
        a_rows.push(weights);
    }
    let max_deg_a = if n_states == 1 || noise == 0.0 {
        1
    } else if n_states == 2 {
        2
    } else {
        3
    };
    let a = LikelihoodFactor::from_rows(n_states, n_states, max_deg_a, a_rows)?;

    let left_rows: Vec<Vec<(State, Prob)>> = (0..n_states)
        .map(|s| vec![(s.saturating_sub(1), 1.0)])
        .collect();
    let right_rows: Vec<Vec<(State, Prob)>> = (0..n_states)
        .map(|s| vec![((s + 1).min(n_states - 1), 1.0)])
        .collect();
    let b = TransitionFactor::from_action_rows(n_states, 1, vec![left_rows, right_rows])?;

    let c = PreferenceFactor::goal_seeking(n_states, goal_state, 10.0, -10.0)?;
    let d = InitialStateFactor::point_mass(n_states, start_state)?;
    let e = HabitFactor::uniform(2, 2)?;

    SparseGenerativeModel::new(a, b, c, d, e)
}

/// Constructs the 4-state epistemic foraging world from `verify/verify_engine.py` §K
/// (`paper.md` §11).
///
/// State encoding (`FactoredSpace [2, 2]` over `(modality m, hidden_cause h)`):
/// - `0 = (m0, h0)`, `1 = (m0, h1)` — ambiguous measurement modality ($p(o \mid s) = [0.5, 0.5]$)
/// - `2 = (m1, h0)`, `3 = (m1, h1)` — informative measurement modality with accuracy `accuracy` $\in (0.5, 1.0)$
/// - Action `0` selects modality `m0` while preserving $h$; Action `1` selects modality `m1` while preserving $h$.
pub fn epistemic_foraging_world(accuracy: Prob) -> ModelResult<SparseGenerativeModel> {
    if !accuracy.is_finite() || !(0.5..1.0).contains(&accuracy) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::epistemic_foraging_world(accuracy_in_0.5_1.0)",
            index: 0,
            value: accuracy,
        });
    }
    let err = 1.0 - accuracy;
    let a = LikelihoodFactor::from_rows(
        4,
        2,
        2,
        vec![
            vec![(0, 0.5), (1, 0.5)],
            vec![(0, 0.5), (1, 0.5)],
            vec![(0, accuracy), (1, err)],
            vec![(0, err), (1, accuracy)],
        ],
    )?;
    let b = TransitionFactor::from_action_rows(
        4,
        1,
        vec![
            vec![
                vec![(0, 1.0)],
                vec![(1, 1.0)],
                vec![(0, 1.0)],
                vec![(1, 1.0)],
            ],
            vec![
                vec![(2, 1.0)],
                vec![(3, 1.0)],
                vec![(2, 1.0)],
                vec![(3, 1.0)],
            ],
        ],
    )?;
    let c = PreferenceFactor::uniform(2)?;
    let d = InitialStateFactor::new(SparseVec::from_pairs(4, [(0, 0.5), (1, 0.5)])?);
    let e = HabitFactor::uniform(2, 2)?;
    SparseGenerativeModel::new(a, b, c, d, e)
}

/// Constructs a 2D Von Neumann grid world (`rows x cols`) with bounded degree $d_A \le 5, d_B = 1$.
///
/// Actions: `0 = up`, `1 = down`, `2 = left`, `3 = right`, `4 = stay`.
pub fn grid_2d_world(
    rows: usize,
    cols: usize,
    goal: (usize, usize),
    start: (usize, usize),
    obs_noise: Prob,
) -> ModelResult<(FactoredSpace, SparseGenerativeModel)> {
    let space = FactoredSpace::new(vec![rows, cols])?;
    let goal_idx = space.encode(&[goal.0, goal.1])?;
    let start_idx = space.encode(&[start.0, start.1])?;
    if !obs_noise.is_finite() || !(0.0..1.0).contains(&obs_noise) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::grid_2d_world(obs_noise)",
            index: 0,
            value: obs_noise,
        });
    }

    let n_s = space.total_cardinality();
    let mut a_rows = Vec::with_capacity(n_s);
    for flat in 0..n_s {
        let coords = space.decode(flat)?;
        let (r, c) = (coords[0], coords[1]);
        let mut neighbors = Vec::with_capacity(4);
        if r > 0 {
            neighbors.push(space.encode(&[r - 1, c])?);
        }
        if r + 1 < rows {
            neighbors.push(space.encode(&[r + 1, c])?);
        }
        if c > 0 {
            neighbors.push(space.encode(&[r, c - 1])?);
        }
        if c + 1 < cols {
            neighbors.push(space.encode(&[r, c + 1])?);
        }

        let mut row = Vec::with_capacity(1 + neighbors.len());
        if neighbors.is_empty() || obs_noise == 0.0 {
            row.push((flat, 1.0));
        } else {
            let share = obs_noise / (neighbors.len() as Prob);
            row.push((flat, 1.0 - obs_noise));
            for n_idx in neighbors {
                row.push((n_idx, share));
            }
        }
        a_rows.push(row);
    }

    let a = LikelihoodFactor::from_rows(n_s, n_s, 5, a_rows)?;

    let mut action_tables: Vec<Vec<Vec<(State, Prob)>>> =
        (0..5).map(|_| Vec::with_capacity(n_s)).collect();
    for flat in 0..n_s {
        let coords = space.decode(flat)?;
        let (r, c) = (coords[0], coords[1]);
        let up = space.encode(&[r.saturating_sub(1), c])?;
        let down = space.encode(&[(r + 1).min(rows - 1), c])?;
        let left = space.encode(&[r, c.saturating_sub(1)])?;
        let right = space.encode(&[r, (c + 1).min(cols - 1)])?;
        action_tables[0].push(vec![(up, 1.0)]);
        action_tables[1].push(vec![(down, 1.0)]);
        action_tables[2].push(vec![(left, 1.0)]);
        action_tables[3].push(vec![(right, 1.0)]);
        action_tables[4].push(vec![(flat, 1.0)]);
    }
    let b = TransitionFactor::from_action_rows(n_s, 1, action_tables)?;
    let c = PreferenceFactor::goal_seeking(n_s, goal_idx, 10.0, -10.0)?;
    let d = InitialStateFactor::point_mass(n_s, start_idx)?;
    let e = HabitFactor::uniform(5, 5)?;

    let model = SparseGenerativeModel::new(a, b, c, d, e)?;
    Ok((space, model))
}

/// Constructs a stochastic ring/chain world of size `n_states` where:
/// - Observation $A$ emits the current state with probability `emission_accuracy` and splits
///   `1 - emission_accuracy` across `(s - 1) mod N` and `(s + 1) mod N` (`max_degree <= 3`),
/// - Action `0` drifts counter-clockwise with probability `drift_prob` (`1 - drift_prob` stay),
/// - Action `1` drifts clockwise with probability `drift_prob` (`1 - drift_prob` stay).
///
/// Every transition kernel is irreducible and aperiodic (ergodic) for `0.0 < drift_prob < 1.0`.
pub fn ergodic_chain_world(
    n_states: usize,
    drift_prob: Prob,
    emission_accuracy: Prob,
) -> ModelResult<SparseGenerativeModel> {
    if n_states == 0 {
        return Err(ModelError::ZeroDimension {
            context: "presets::ergodic_chain_world(n_states)",
        });
    }
    if !drift_prob.is_finite() || !(0.0..=1.0).contains(&drift_prob) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::ergodic_chain_world(drift_prob)",
            index: 0,
            value: drift_prob,
        });
    }
    if !emission_accuracy.is_finite() || !(0.0..=1.0).contains(&emission_accuracy) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::ergodic_chain_world(emission_accuracy)",
            index: 0,
            value: emission_accuracy,
        });
    }

    let max_deg_a = n_states.min(3);
    let mut a_rows = Vec::with_capacity(n_states);
    for s in 0..n_states {
        if n_states == 1 || emission_accuracy == 1.0 {
            a_rows.push(vec![(s, 1.0)]);
        } else {
            let prev = (s + n_states - 1) % n_states;
            let next = (s + 1) % n_states;
            let rem = (1.0 - emission_accuracy) * 0.5;
            a_rows.push(vec![(prev, rem), (s, emission_accuracy), (next, rem)]);
        }
    }
    let a = LikelihoodFactor::from_rows(n_states, n_states, max_deg_a, a_rows)?;

    let max_deg_b = n_states.min(2);
    let ccw_rows: Vec<Vec<(State, Prob)>> = (0..n_states)
        .map(|s| {
            let prev = (s + n_states - 1) % n_states;
            vec![(s, 1.0 - drift_prob), (prev, drift_prob)]
        })
        .collect();
    let cw_rows: Vec<Vec<(State, Prob)>> = (0..n_states)
        .map(|s| {
            let next = (s + 1) % n_states;
            vec![(s, 1.0 - drift_prob), (next, drift_prob)]
        })
        .collect();
    let b = TransitionFactor::from_action_rows(n_states, max_deg_b, vec![ccw_rows, cw_rows])?;

    let c = PreferenceFactor::uniform(n_states)?;
    let d = InitialStateFactor::uniform(n_states)?;
    let e = HabitFactor::uniform(2, 2)?;
    SparseGenerativeModel::new(a, b, c, d, e)
}

/// Constructs the **passive text model** of the unified design (§4.1): a
/// one-action, stationary, symbol-identity world used by the unified agent to
/// observe a text stream without acting.
///
/// - States = observations = `0..n_symbols` (symbol ids discovered by
///   `Perception/Text`; the preset invents no geometry between them).
/// - `A`: near-identity with **uniform leakage** — `p(o = s | s) = 1 − noise`
///   and `p(o ≠ s | s) = noise / (n_symbols − 1)`; with `n_symbols == 1` there
///   is no leakage destination and `A = [1]`.
/// - `B`: one action (`N_U = 1`), stationary identity kernel.
/// - `C`: uniform (nothing is good or bad yet). `D`: uniform.
/// - `E`: `HabitFactor::uniform(1, 1)`.
///
/// Additive preset: no existing preset or default changes.
///
/// # Errors
///
/// [`ModelError::ZeroDimension`] for `n_symbols == 0`,
/// [`ModelError::NonFiniteValue`] for a `noise` outside `[0, 1)`, and the
/// factor constructors' own degree/dimension errors for an `n_symbols` whose
/// leakage row exceeds the representable degree (one destination for a single
/// symbol; `n_symbols` otherwise).
pub fn passive_text_model(n_symbols: usize, noise: Prob) -> ModelResult<SparseGenerativeModel> {
    if n_symbols == 0 {
        return Err(ModelError::ZeroDimension {
            context: "presets::passive_text_model(n_symbols)",
        });
    }
    if !noise.is_finite() || !(0.0..1.0).contains(&noise) {
        return Err(ModelError::NonFiniteValue {
            context: "presets::passive_text_model(noise_in_0_1)",
            index: 0,
            value: noise,
        });
    }
    let mut a_rows: Vec<Vec<(Observation, Prob)>> = Vec::with_capacity(n_symbols);
    for s in 0..n_symbols {
        if n_symbols == 1 {
            // A single symbol has no other observation to leak into.
            a_rows.push(vec![(s, 1.0)]);
            continue;
        }
        let share = noise / (n_symbols - 1) as Prob;
        let mut row: Vec<(Observation, Prob)> = Vec::with_capacity(n_symbols);
        for o in 0..n_symbols {
            let p = if o == s { 1.0 - noise } else { share };
            if p > 0.0 {
                row.push((o, p));
            }
        }
        a_rows.push(row);
    }
    let max_degree_a = a_rows.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let a = LikelihoodFactor::from_rows(n_symbols, n_symbols, max_degree_a, a_rows)?;

    // One action: the stationary identity kernel keeps every state where it is.
    let b = TransitionFactor::stationary_identity(n_symbols, 1)?;
    let c = PreferenceFactor::uniform(n_symbols)?;
    let d = InitialStateFactor::uniform(n_symbols)?;
    let e = HabitFactor::uniform(1, 1)?;
    SparseGenerativeModel::new(a, b, c, d, e)
}

#[cfg(test)]
mod passive_text_tests {
    use super::*;
    use crate::model::GenerativeModel;

    #[test]
    fn passive_text_model_has_symbol_shaped_dimensions_and_one_action() {
        let model = passive_text_model(6, 0.1).unwrap();
        assert_eq!(model.n_states(), 6);
        assert_eq!(model.n_observations(), 6);
        assert_eq!(model.n_actions(), 1);
        assert_eq!(model.factor_b().max_degree(), 1);
    }

    #[test]
    fn passive_text_model_rows_are_identity_plus_uniform_leakage() {
        let n = 5usize;
        let noise = 0.2;
        let model = passive_text_model(n, noise).unwrap();
        for s in 0..n {
            let row = &model.likelihood().rows()[s];
            let total: Prob = row.iter().map(|(_, p)| p).sum();
            assert!((total - 1.0).abs() < 1e-12, "row {s} sums to {total}");
            for &(o, p) in row.iter() {
                let expected = if o == s {
                    1.0 - noise
                } else {
                    noise / (n - 1) as Prob
                };
                assert!((p - expected).abs() < 1e-12, "A[{s}][{o}] = {p}");
            }
            assert_eq!(row.len(), n);
        }
    }

    #[test]
    fn passive_text_model_is_uniform_in_c_d_and_e() {
        let n = 4usize;
        let model = passive_text_model(n, 0.05).unwrap();
        let c = model.preference();
        for o in 0..n {
            assert!((c.prob(o) - 1.0 / n as Prob).abs() < 1e-12);
        }
        for s in 0..n {
            assert!((model.initial_ref().prob(s) - 1.0 / n as Prob).abs() < 1e-12);
        }
        assert_eq!(model.factor_e().n_policies(), 1);
        assert_eq!(model.factor_e().n_actions(), 1);
        assert_eq!(model.factor_e().action_logits(), &[0.0]);
    }

    #[test]
    fn passive_text_model_rejects_bad_arguments() {
        assert!(matches!(
            passive_text_model(0, 0.1),
            Err(ModelError::ZeroDimension { .. })
        ));
        assert!(matches!(
            passive_text_model(4, 1.0),
            Err(ModelError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            passive_text_model(4, f64::NAN),
            Err(ModelError::NonFiniteValue { .. })
        ));
        // One symbol has no leakage destination: exact identity.
        let single = passive_text_model(1, 0.3).unwrap();
        assert_eq!(single.likelihood().rows()[0], vec![(0, 1.0)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_world_matches_python_section_i_exact_nnz_formula() {
        let s_big = 1000usize;
        let m = line_world(s_big, s_big - 1, 0.15, 0).unwrap();
        let fp = m.footprint();
        assert_eq!(fp.nnz_a, 3 * s_big - 2);
        assert_eq!(fp.nnz_b, 2 * s_big);
        assert_eq!(fp.nnz_d, 1);
    }
}
