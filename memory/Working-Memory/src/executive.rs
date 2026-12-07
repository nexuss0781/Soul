use crate::{Error, Result};

/// Independent input modality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    /// Phonological loop.
    Phonological,
    /// Visuospatial sketchpad.
    Visual,
}
impl Modality {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Phonological => 0,
            Self::Visual => 1,
        }
    }
}
/// Host-defined nonzero task identity and its resource requirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Task {
    /// Nonzero task identity; not a payload or task history.
    pub id: u64,
    /// Required independent store.
    pub modality: Modality,
}
impl Task {
    pub(crate) fn validate(self) -> Result<()> {
        if self.id == 0 {
            Err(Error::Invalid("task identity must be nonzero"))
        } else {
            Ok(())
        }
    }
}
/// Fixed control registers only. At most one focus plus one coordinated task;
/// no item payloads, task queue, execution history, or hidden fourth store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Executive {
    pub(crate) focus: Option<Task>,
    pub(crate) partner: Option<Task>,
    pub(crate) inhibited: u8,
}
impl Executive {
    /// Single current attentional focus.
    pub fn focus(&self) -> Option<Task> {
        self.focus
    }
    /// Concurrent task admitted only when its resource differs from focus.
    pub fn partner(&self) -> Option<Task> {
        self.partner
    }
    /// Whether writes into this modality are blocked.
    pub fn is_inhibited(&self, modality: Modality) -> bool {
        self.inhibited & (1 << modality.index()) != 0
    }
    /// Whether episodic binding/removal is blocked.
    pub fn binding_inhibited(&self) -> bool {
        self.inhibited & 4 != 0
    }
    pub(crate) fn permit(&self, modality: Modality) -> Result<()> {
        if self.is_inhibited(modality) {
            Err(Error::Inhibited)
        } else {
            Ok(())
        }
    }
    pub(crate) fn permit_binding(&self) -> Result<()> {
        if self.binding_inhibited() {
            Err(Error::Inhibited)
        } else {
            Ok(())
        }
    }
}
