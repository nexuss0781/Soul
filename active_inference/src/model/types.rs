//! Core scalar and policy data contracts (`ENGINEERING.md` §2, `paper.md` §2).

use std::ops::Index;

use super::error::{ModelError, ModelResult};

/// Scalar probability, log-probability, entropy, or variational energy (`f64`).
pub type Prob = f64;

/// Discrete control action identifier $u \in \{0, \dots, N_U - 1\}$.
pub type Action = usize;

/// Discrete hidden state identifier $s \in \{0, \dots, N_S - 1\}$.
pub type State = usize;

/// Discrete observation identifier $o \in \{0, \dots, N_O - 1\}$.
pub type Observation = usize;

/// Candidate plan $\pi = (a_1, \dots, a_H)$: a finite $H$-tuple of discrete actions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Policy {
    /// Ordered sequence of actions $(a_1, \dots, a_H)$ across the planning horizon $H$.
    pub steps: Vec<Action>,
}

impl Policy {
    /// Constructs a non-empty policy $\pi = (a_1, \dots, a_H)$ with $H \ge 1$.
    pub fn new(steps: Vec<Action>) -> ModelResult<Self> {
        if steps.is_empty() {
            return Err(ModelError::EmptyPolicy);
        }
        Ok(Self { steps })
    }

    /// Constructs a non-empty policy and verifies every action satisfies $a_\tau < n\_actions$.
    pub fn new_checked(steps: Vec<Action>, n_actions: usize) -> ModelResult<Self> {
        if n_actions == 0 {
            return Err(ModelError::ZeroDimension { context: "Policy" });
        }
        let policy = Self::new(steps)?;
        policy.validate(n_actions)?;
        Ok(policy)
    }

    /// Validates that the policy is non-empty and every action lies in `0..n_actions`.
    pub fn validate(&self, n_actions: usize) -> ModelResult<()> {
        if self.steps.is_empty() {
            return Err(ModelError::EmptyPolicy);
        }
        for &u in &self.steps {
            if u >= n_actions {
                return Err(ModelError::IndexOutOfBounds {
                    context: "Policy::steps",
                    index: u,
                    bound: n_actions,
                });
            }
        }
        Ok(())
    }

    /// Borrows the ordered action steps $(a_1, \dots, a_H)$.
    #[inline]
    pub fn steps(&self) -> &[Action] {
        &self.steps
    }

    /// Returns the planning horizon $H = |\pi|$.
    #[inline]
    pub fn horizon(&self) -> usize {
        self.steps.len()
    }

    /// Returns `true` if the policy contains zero steps.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Returns the immediate first-step action $a_1$ if non-empty.
    #[inline]
    pub fn first_action(&self) -> Option<Action> {
        self.steps.first().copied()
    }
}

impl AsRef<[Action]> for Policy {
    #[inline]
    fn as_ref(&self) -> &[Action] {
        &self.steps
    }
}

impl Index<usize> for Policy {
    type Output = Action;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.steps[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_validates_non_empty_and_action_bounds() {
        assert_eq!(Policy::new(vec![]), Err(ModelError::EmptyPolicy));
        assert_eq!(
            Policy::new_checked(vec![0, 3], 2),
            Err(ModelError::IndexOutOfBounds {
                context: "Policy::steps",
                index: 3,
                bound: 2,
            })
        );
        let p = Policy::new_checked(vec![1, 0, 1], 2).unwrap();
        assert_eq!(p.horizon(), 3);
        assert_eq!(p.first_action(), Some(1));
        assert_eq!(p[2], 1);
    }
}
