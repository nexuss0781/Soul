//! Explicit, lossless WM episodic-buffer consolidation into LTM episodic
//! memory. Oversized or conflict content is rejected, never silently
//! truncated; the caller decides how to summarize. Only shipped public APIs
//! of both crates are used.
#![forbid(unsafe_code)]
use long_term_memory::{Error, Key, Kind, Memory as LtmMemory, Result, Value};
use working_memory::{Atom, Memory as WmMemory, ATOM_BYTES};

/// Provenance prefix length in the derived event key (u128 big-endian).
const SOURCE_BYTES: usize = 16;
/// First-atom bytes carried into the 256-byte key after the source prefix.
const KEY_ATOM_BYTES: usize = 240;

/// Deterministic episodic key: 16-byte big-endian WM source provenance plus
/// the first 240 bytes of the first atom. The same source and leading content
/// consolidate onto the same LTM record (update, never duplicate); different
/// provenance never collides through the source prefix.
pub fn event_key(source: u128, first_atom: &Atom) -> Result<Key> {
    let atom = first_atom.bytes();
    let mut bytes = Vec::with_capacity(SOURCE_BYTES + KEY_ATOM_BYTES);
    bytes.extend_from_slice(&source.to_be_bytes());
    let take = atom.len().min(KEY_ATOM_BYTES);
    bytes.extend_from_slice(&atom[..take]);
    Key::new(&bytes)
}

/// Lossless value bytes: every WM atom concatenated in order (at most
/// 4 x 256 = 1024 bytes, exactly the LTM value bound).
pub fn event_value(atoms: &[&Atom]) -> Result<Value> {
    let mut bytes = Vec::with_capacity(atoms.len() * ATOM_BYTES);
    for atom in atoms {
        bytes.extend_from_slice(atom.bytes());
    }
    Value::new(&bytes)
}

/// Promote one borrowed WM item into LTM episodic memory. The key is derived
/// from provenance and leading content; the value carries the whole payload.
/// Failure leaves both source and destination unchanged.
pub fn promote(ltm: &mut LtmMemory, item: &working_memory::Item, now: u64) -> Result<()> {
    let atoms = item.payload().atoms();
    let first = atoms.first().ok_or(Error::Invalid("WM payload is empty"))?;
    let key = event_key(item.source(), first)?;
    let refs: Vec<&Atom> = atoms.iter().collect();
    let value = event_value(&refs)?;
    ltm.store_episodic(key, value, now)
}

/// Consolidate every WM item (both modalities) into LTM episodic memory in
/// item order. Returns the number of records written. Non-destructive to WM.
/// The caller owns clock discipline: `now` must not regress LTM.
pub fn consolidate_episodic(ltm: &mut LtmMemory, wm: &WmMemory, now: u64) -> Result<usize> {
    let mut written = 0;
    for modality in [
        working_memory::Modality::Phonological,
        working_memory::Modality::Visual,
    ] {
        for item in wm.items(modality) {
            promote(ltm, item, now)?;
            written += 1;
        }
    }
    Ok(written)
}

/// One-step durable handoff inside a [`long_term_memory::Store`] transaction:
/// consolidate the WM snapshot into the candidate and report the count.
pub fn consolidate_episodic_transaction(
    store: &mut long_term_memory::Store,
    wm: &WmMemory,
    now: u64,
) -> Result<usize> {
    store.transaction(|candidate| consolidate_episodic(candidate, wm, now))
}

/// Convenience for hosts that already know the target branch.
pub fn promote_explicit(
    ltm: &mut LtmMemory,
    kind: Kind,
    item: &working_memory::Item,
    now: u64,
) -> Result<()> {
    let atoms = item.payload().atoms();
    let first = atoms.first().ok_or(Error::Invalid("WM payload is empty"))?;
    let key = event_key(item.source(), first)?;
    let refs: Vec<&Atom> = atoms.iter().collect();
    let value = event_value(&refs)?;
    ltm.store_explicit(kind, key, value, now)
}

#[cfg(test)]
mod tests {
    use super::*;
    use long_term_memory::DAY_NS;
    use working_memory::{Payload, CAPACITY};

    fn wm_with_items() -> WmMemory {
        let mut wm = WmMemory::new();
        wm.speak(Payload::single(b"move left").unwrap(), 500_000_000, 42, 0)
            .unwrap();
        wm.observe(Payload::single(b"target:17").unwrap(), 99, 0)
            .unwrap();
        wm
    }

    #[test]
    fn consolidation_is_lossless_and_provenance_stable() {
        let wm = wm_with_items();
        let mut ltm = LtmMemory::new();
        let written = consolidate_episodic(&mut ltm, &wm, 1000).unwrap();
        assert_eq!(written, 2);
        assert_eq!(ltm.episodic_len(), 2);
        // The phonological record carries its whole payload and provenance.
        let record = ltm
            .episodic_prefix(&42u128.to_be_bytes(), 10)
            .pop()
            .expect("source-prefixed key");
        assert_eq!(record.value().bytes(), b"move left".to_vec());
        assert_eq!(record.created_at(), 1000);
        // Re-consolidation at a later time updates the same record.
        let before = ltm.episodic_len();
        let written = consolidate_episodic(&mut ltm, &wm, 2000).unwrap();
        assert_eq!(written, 2);
        assert_eq!(
            ltm.episodic_len(),
            before,
            "same provenance+content, same key"
        );
        // Different provenance yields a different record.
        let mut wm2 = WmMemory::new();
        wm2.speak(Payload::single(b"move left").unwrap(), 500_000_000, 43, 0)
            .unwrap();
        consolidate_episodic(&mut ltm, &wm2, 3000).unwrap();
        assert_eq!(ltm.episodic_len(), before + 1);
    }

    #[test]
    fn full_payload_fits_exactly() {
        let mut wm = WmMemory::new();
        let atoms: Vec<Vec<u8>> = (0..CAPACITY)
            .map(|i| vec![b'a' + i as u8; ATOM_BYTES])
            .collect();
        let built: Vec<Atom> = atoms.iter().map(|v| Atom::new(v).unwrap()).collect();
        wm.speak(Payload::new(&built).unwrap(), 500_000_000, 7, 0)
            .unwrap();
        let mut ltm = LtmMemory::new();
        consolidate_episodic(&mut ltm, &wm, 0).unwrap();
        let record = ltm.episodic_prefix(&7u128.to_be_bytes(), 10).pop().unwrap();
        assert_eq!(record.value().bytes().len(), 4 * ATOM_BYTES);
        assert_eq!(record.value().bytes()[256], b'b');
    }

    #[test]
    fn clock_regression_leaves_both_unchanged() {
        let wm = wm_with_items();
        let mut ltm = LtmMemory::new();
        consolidate_episodic(&mut ltm, &wm, 1000).unwrap();
        let before = ltm.clone();
        assert!(consolidate_episodic(&mut ltm, &wm, 500).is_err());
        assert_eq!(before, ltm);
        assert_eq!(wm.len(), 2, "WM is non-destructive");
    }

    #[test]
    fn durable_store_handoff_roundtrip() {
        let wm = wm_with_items();
        let path = std::env::temp_dir().join(format!(
            "ltm-int-{}-{}.ltm",
            std::process::id(),
            long_term_memory::unix_now().unwrap()
        ));
        let mut store = long_term_memory::Store::create(&path).unwrap();
        let written = consolidate_episodic_transaction(&mut store, &wm, 10).unwrap();
        assert_eq!(written, 2);
        drop(store);
        let store = long_term_memory::Store::open(&path).unwrap();
        assert_eq!(store.memory().episodic_len(), 2);
        let record = store
            .memory()
            .episodic_prefix(&99u128.to_be_bytes(), 10)
            .pop()
            .unwrap();
        assert_eq!(record.value().bytes(), b"target:17".to_vec());
        // Retention still follows the paper's law after the handoff.
        let r = store
            .memory()
            .retention_episodic(record.key(), 10 + DAY_NS)
            .unwrap();
        assert!((r - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
        drop(store);
        std::fs::remove_file(path).unwrap();
    }
}
