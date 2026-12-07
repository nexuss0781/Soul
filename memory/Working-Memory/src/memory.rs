use crate::{Error, Executive, Modality, Payload, Result, Task, CAPACITY, WINDOW_NS};

/// Stable nonzero item identity within one memory lineage. Copying/forking a
/// checkpoint also forks its identity namespace; hosts must namespace lineages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemId(pub u64);
/// Stable nonzero episodic identity, in a separate namespace from item IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingId(pub u64);

/// One resident chunk with explicit provenance and activation times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub(crate) id: ItemId,
    pub(crate) source: u128,
    pub(crate) created: u64,
    pub(crate) refreshed: u64,
    pub(crate) articulation: u64,
    pub(crate) payload: Payload,
}
impl Item {
    /// Identity, unchanged by rehearsal or manipulation.
    pub fn id(&self) -> ItemId {
        self.id
    }
    /// Host-owned provenance token.
    pub fn source(&self) -> u128 {
        self.source
    }
    /// Original insertion time in nanoseconds.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Last actual rehearsal/insertion time in nanoseconds.
    pub fn refreshed_at(&self) -> u64 {
        self.refreshed
    }
    /// Articulation duration; zero for visual items.
    pub fn articulation_ns(&self) -> u64 {
        self.articulation
    }
    /// Integrated bounded payload.
    pub fn payload(&self) -> &Payload {
        &self.payload
    }
}
/// Direct multimodal references. At least one reference is present. Evicting or
/// deleting a source invalidates the entire binding, never silently retargets it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub(crate) id: BindingId,
    pub(crate) created: u64,
    pub(crate) phonological: Option<ItemId>,
    pub(crate) visual: Option<ItemId>,
    pub(crate) ltm: Option<u128>,
}
impl Binding {
    /// Binding identity.
    pub fn id(&self) -> BindingId {
        self.id
    }
    /// Creation time.
    pub fn created_at(&self) -> u64 {
        self.created
    }
    /// Live phonological source, if any.
    pub fn phonological(&self) -> Option<ItemId> {
        self.phonological
    }
    /// Live visual source, if any.
    pub fn visual(&self) -> Option<ItemId> {
        self.visual
    }
    /// Opaque nonzero host LTM token; WM does not resolve or own external memory.
    pub fn ltm(&self) -> Option<u128> {
        self.ltm
    }
}
/// Successful admission with up to four FIFO displacements (word budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    /// New resident identity.
    pub id: ItemId,
    /// Displaced identities, in oldest-first order; remaining entries are None.
    pub evicted: [Option<ItemId>; CAPACITY],
}
/// Built-in bounded, allocation-free transformations. They do not rehearse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manipulation {
    /// Reverse atom order.
    Reverse,
    /// Rotate atoms left (amount is reduced modulo atom count).
    RotateLeft(usize),
    /// Swap two checked atom positions.
    Swap(usize, usize),
}
/// Saturating telemetry, never used as semantic identity counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Successful input admissions.
    pub admissions: u64,
    /// Items displaced by capacity/articulation budget.
    pub evictions: u64,
    /// Actual item rehearsals.
    pub rehearsals: u64,
    /// Successful manipulations or replacements.
    pub updates: u64,
    /// Bindings invalidated when source items leave.
    pub invalidations: u64,
}
/// Complete bounded RAM engine. Arrays and payload bytes are fixed-size; no
/// allocation or accumulation proportional to history. Share using a host Mutex
/// when needed; independent instances require no global lock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Memory {
    pub(crate) stores: [[Option<Item>; CAPACITY]; 2],
    pub(crate) bindings: [Option<Binding>; CAPACITY],
    pub(crate) executive: Executive,
    pub(crate) next_item: u64,
    pub(crate) next_binding: u64,
    pub(crate) now: u64,
    pub(crate) stats: Stats,
}
impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}
impl Memory {
    /// Empty memory at logical time zero.
    pub fn new() -> Self {
        Self {
            stores: [[None; CAPACITY]; 2],
            bindings: [None; CAPACITY],
            executive: Executive::default(),
            next_item: 1,
            next_binding: 1,
            now: 0,
            stats: Stats::default(),
        }
    }
    /// Last accepted mutation time; read operations never advance it.
    pub fn last_mutation_ns(&self) -> u64 {
        self.now
    }
    /// Advances the record of the latest accepted mutation instant to `at_ns`
    /// (nanoseconds) when that is later.
    ///
    /// Content, identities, telemetry and all activation times are untouched:
    /// this only moves the clock high-water mark that guards against
    /// regression — the one piece of state a host must be able to restore when
    /// several durable layers are re-opened on one timeline.
    ///
    /// # Errors
    ///
    /// Never fails today; the `Result` keeps the signature uniform with the
    /// other mutation methods of this engine.
    pub fn advance_clock(&mut self, at_ns: u64) -> Result<()> {
        if at_ns > self.now {
            self.now = at_ns;
        }
        Ok(())
    }
    /// Fixed control state.
    pub fn executive(&self) -> &Executive {
        &self.executive
    }
    /// Snapshot of saturating operational counters.
    pub fn stats(&self) -> Stats {
        self.stats
    }
    /// Oldest-to-newest records in an independent modality.
    pub fn items(&self, modality: Modality) -> impl Iterator<Item = &Item> {
        self.stores[modality.index()].iter().flatten()
    }
    /// Oldest-to-newest episodic records.
    pub fn bindings(&self) -> impl Iterator<Item = &Binding> {
        self.bindings.iter().flatten()
    }
    /// Total resident chunks, at most twelve.
    pub fn len(&self) -> usize {
        self.stores.iter().flatten().filter(|x| x.is_some()).count() + self.bindings().count()
    }
    /// Whether all three storage subsystems are empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Resolve a stable item identity without confusing slot reuse.
    pub fn get(&self, modality: Modality, id: ItemId) -> Option<&Item> {
        self.items(modality).find(|x| x.id == id)
    }
    /// Resolve a live episodic identity.
    pub fn binding(&self, id: BindingId) -> Option<&Binding> {
        self.bindings().find(|x| x.id == id)
    }
    fn time(&self, now: u64) -> Result<()> {
        if now < self.now {
            Err(Error::ClockRegression)
        } else {
            Ok(())
        }
    }
    /// Phonological retention exp(-elapsed / 2s). No deletion threshold is
    /// invented: after two seconds the score is e^-1, not zero.
    pub fn retention(&self, id: ItemId, now: u64) -> Result<f64> {
        self.time(now)?;
        let item = self
            .get(Modality::Phonological, id)
            .ok_or(Error::NotFound)?;
        Ok((-((now - item.refreshed) as f64) / WINDOW_NS as f64).exp())
    }
    /// Admit one phonological chunk. FIFO eviction enforces both four slots and
    /// a two-second sum of articulation durations (mixed-word generalization).
    pub fn speak(
        &mut self,
        payload: Payload,
        articulation_ns: u64,
        source: u128,
        now: u64,
    ) -> Result<Admission> {
        if articulation_ns == 0 || articulation_ns > WINDOW_NS {
            return Err(Error::Invalid("articulation must be in 1..=2000000000 ns"));
        }
        self.admit(
            Modality::Phonological,
            payload,
            articulation_ns,
            source,
            now,
        )
    }
    /// Admit one visual integrated feature bundle, displacing oldest if full.
    pub fn observe(&mut self, payload: Payload, source: u128, now: u64) -> Result<Admission> {
        self.admit(Modality::Visual, payload, 0, source, now)
    }
    fn admit(
        &mut self,
        modality: Modality,
        payload: Payload,
        articulation: u64,
        source: u128,
        now: u64,
    ) -> Result<Admission> {
        self.time(now)?;
        self.executive.permit(modality)?;
        let next = self.next_item.checked_add(1).ok_or(Error::Exhausted)?;
        let id = ItemId(self.next_item);
        let mut evicted = [None; CAPACITY];
        let index = modality.index();
        for entry in &mut evicted {
            let full = self.stores[index][CAPACITY - 1].is_some();
            let budget: u64 = self.items(modality).map(|x| x.articulation).sum();
            if !full && budget + articulation <= WINDOW_NS {
                break;
            }
            let old = self.stores[index][0]
                .expect("nonempty store when full or over budget")
                .id;
            self.delete_item(modality, old);
            *entry = Some(old);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        let slot = self.stores[index]
            .iter_mut()
            .find(|x| x.is_none())
            .expect("space after bounded eviction");
        *slot = Some(Item {
            id,
            source,
            created: now,
            refreshed: now,
            articulation,
            payload,
        });
        self.next_item = next;
        self.now = now;
        self.stats.admissions = self.stats.admissions.saturating_add(1);
        Ok(Admission { id, evicted })
    }
    fn invalidate(&mut self, id: ItemId) {
        let before = self.bindings().count();
        self.bindings = compact(
            self.bindings
                .map(|x| x.filter(|b| b.phonological != Some(id) && b.visual != Some(id))),
        );
        self.stats.invalidations = self
            .stats
            .invalidations
            .saturating_add((before - self.bindings().count()) as u64);
    }
    fn delete_item(&mut self, modality: Modality, id: ItemId) {
        let index = modality.index();
        self.stores[index] = compact(self.stores[index].map(|x| x.filter(|i| i.id != id)));
        self.invalidate(id);
    }
    /// Remove an item and any dependent episodic records. Safety invalidation
    /// still runs when EB is inhibited; inhibition must never create stale links.
    pub fn remove(&mut self, modality: Modality, id: ItemId, now: u64) -> Result<()> {
        self.time(now)?;
        self.executive.permit(modality)?;
        self.get(modality, id).ok_or(Error::NotFound)?;
        self.delete_item(modality, id);
        self.now = now;
        Ok(())
    }
    /// Actual articulatory rehearsal of a resident item. No background work.
    pub fn rehearse(&mut self, id: ItemId, now: u64) -> Result<()> {
        self.time(now)?;
        self.executive.permit(Modality::Phonological)?;
        let item = self.stores[0]
            .iter_mut()
            .flatten()
            .find(|x| x.id == id)
            .ok_or(Error::NotFound)?;
        item.refreshed = now;
        self.now = now;
        self.stats.rehearsals = self.stats.rehearsals.saturating_add(1);
        Ok(())
    }
    /// Bounded manipulation without changing identity, articulation or activation.
    pub fn manipulate(
        &mut self,
        modality: Modality,
        id: ItemId,
        op: Manipulation,
        now: u64,
    ) -> Result<()> {
        self.time(now)?;
        self.executive.permit(modality)?;
        let item = self.get(modality, id).ok_or(Error::NotFound)?;
        let mut payload = item.payload;
        let atoms = &mut payload.atoms[..usize::from(payload.count)];
        match op {
            Manipulation::Reverse => atoms.reverse(),
            Manipulation::RotateLeft(n) => {
                let len = atoms.len();
                atoms.rotate_left(n % len);
            }
            Manipulation::Swap(a, b) => {
                if a >= atoms.len() || b >= atoms.len() {
                    return Err(Error::Invalid("atom index"));
                }
                atoms.swap(a, b);
            }
        }
        self.update(modality, id, payload, now)
    }
    /// Executive updating: replace a bounded chunk in place, retaining identity,
    /// provenance, links and activation clock. Call rehearse separately if desired.
    pub fn update(
        &mut self,
        modality: Modality,
        id: ItemId,
        payload: Payload,
        now: u64,
    ) -> Result<()> {
        self.time(now)?;
        self.executive.permit(modality)?;
        let item = self.stores[modality.index()]
            .iter_mut()
            .flatten()
            .find(|x| x.id == id)
            .ok_or(Error::NotFound)?;
        item.payload = payload;
        self.now = now;
        self.stats.updates = self.stats.updates.saturating_add(1);
        Ok(())
    }
    /// Bind live modality references and/or an opaque nonzero LTM reference.
    /// Oldest EB record is displaced at four; binding never copies source payloads.
    pub fn bind(
        &mut self,
        phonological: Option<ItemId>,
        visual: Option<ItemId>,
        ltm: Option<u128>,
        now: u64,
    ) -> Result<BindingId> {
        self.time(now)?;
        self.executive.permit_binding()?;
        if phonological.is_none() && visual.is_none() && ltm.is_none() {
            return Err(Error::Invalid("empty binding"));
        }
        if ltm == Some(0) {
            return Err(Error::Invalid("zero LTM token"));
        }
        for (m, id) in [
            (Modality::Phonological, phonological),
            (Modality::Visual, visual),
        ] {
            if let Some(id) = id {
                self.get(m, id).ok_or(Error::NotFound)?;
            }
        }
        let next = self.next_binding.checked_add(1).ok_or(Error::Exhausted)?;
        let id = BindingId(self.next_binding);
        if self.bindings[CAPACITY - 1].is_some() {
            self.bindings.rotate_left(1);
            self.bindings[CAPACITY - 1] = None;
        }
        *self
            .bindings
            .iter_mut()
            .find(|x| x.is_none())
            .expect("bounded binding slot") = Some(Binding {
            id,
            created: now,
            phonological,
            visual,
            ltm,
        });
        self.next_binding = next;
        self.now = now;
        Ok(id)
    }
    /// Remove one episodic record without affecting sources.
    pub fn unbind(&mut self, id: BindingId, now: u64) -> Result<()> {
        self.time(now)?;
        self.executive.permit_binding()?;
        self.binding(id).ok_or(Error::NotFound)?;
        self.bindings = compact(self.bindings.map(|x| x.filter(|b| b.id != id)));
        self.now = now;
        Ok(())
    }
    /// Switch single focus, clearing any coordinated partner. No history retained.
    pub fn switch(&mut self, task: Task, now: u64) -> Result<()> {
        self.time(now)?;
        task.validate()?;
        self.executive.permit(task.modality)?;
        self.executive.focus = Some(task);
        self.executive.partner = None;
        self.now = now;
        Ok(())
    }
    /// Coordinate disjoint modalities. Same-modality resource conflict is rejected
    /// atomically; this is scheduling policy, not a measured cognitive slowdown.
    pub fn coordinate(&mut self, focus: Task, partner: Task, now: u64) -> Result<()> {
        self.time(now)?;
        focus.validate()?;
        partner.validate()?;
        if focus.modality == partner.modality || focus.id == partner.id {
            return Err(Error::Conflict);
        }
        self.executive.permit(focus.modality)?;
        self.executive.permit(partner.modality)?;
        self.executive.focus = Some(focus);
        self.executive.partner = Some(partner);
        self.now = now;
        Ok(())
    }
    /// Enable/disable writes in one modality. Inhibiting a scheduled modality
    /// clears both scheduling registers, without deleting any stored chunks.
    pub fn inhibit(&mut self, modality: Modality, blocked: bool, now: u64) -> Result<()> {
        self.time(now)?;
        let mask = 1 << modality.index();
        if blocked {
            self.executive.inhibited |= mask;
            if [self.executive.focus, self.executive.partner]
                .iter()
                .flatten()
                .any(|t| t.modality == modality)
            {
                self.executive.focus = None;
                self.executive.partner = None;
            }
        } else {
            self.executive.inhibited &= !mask;
        }
        self.now = now;
        Ok(())
    }
    /// Enable/disable explicit EB changes (source-safety invalidations still run).
    pub fn inhibit_binding(&mut self, blocked: bool, now: u64) -> Result<()> {
        self.time(now)?;
        if blocked {
            self.executive.inhibited |= 4;
        } else {
            self.executive.inhibited &= !4;
        }
        self.now = now;
        Ok(())
    }
    /// Explicit administrative reset. Clears all resident/control state but keeps
    /// identity high-water marks and telemetry so stale references cannot revive.
    pub fn clear(&mut self, now: u64) -> Result<()> {
        self.time(now)?;
        self.stores = [[None; CAPACITY]; 2];
        self.bindings = [None; CAPACITY];
        self.executive = Executive::default();
        self.now = now;
        Ok(())
    }
}
fn compact<T: Copy>(values: [Option<T>; CAPACITY]) -> [Option<T>; CAPACITY] {
    let mut result = [None; CAPACITY];
    for (index, value) in values.into_iter().flatten().enumerate() {
        result[index] = Some(value);
    }
    result
}
