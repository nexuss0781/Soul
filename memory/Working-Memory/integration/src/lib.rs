//! Explicit, lossless STM-to-WM admission. Oversized upstream chunks are rejected,
//! never silently truncated; the caller decides whether to rechunk or summarize.
#![forbid(unsafe_code)]
use working_memory::{Admission, Atom, Error, Memory, Modality, Payload, Result};

/// Promote one borrowed STM chunk through its shipped public API. `articulation_ns`
/// is required for PL; visual promotion requires zero. The source provenance is
/// retained, but identities belong to separate STM/WM namespaces. This copies at
/// most four 256-byte atoms. Failure leaves both source and destination unchanged.
pub fn promote(
    memory: &mut Memory,
    chunk: &short_term_memory::Chunk,
    modality: Modality,
    articulation_ns: u64,
    now: u64,
) -> Result<Admission> {
    if chunk.raw_count() > 4 {
        return Err(Error::Invalid("STM chunk exceeds WM atom bound"));
    }
    let mut atoms = [Atom::default(); 4];
    for (target, item) in atoms.iter_mut().zip(chunk.items()) {
        *target = Atom::new(item)?;
    }
    let payload = Payload::new(&atoms[..chunk.raw_count()])?;
    match modality {
        Modality::Phonological => memory.speak(payload, articulation_ns, chunk.source(), now),
        Modality::Visual if articulation_ns == 0 => memory.observe(payload, chunk.source(), now),
        _ => Err(Error::Invalid("visual articulation must be zero")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shipped_stm_promotes_losslessly_and_rejects_oversize() {
        let mut stm = short_term_memory::Memory::new(short_term_memory::Config::default());
        stm.enqueue(&[b"red".as_slice(), b"circle".as_slice()], 77, 1)
            .unwrap();
        let chunk = stm.peek().unwrap();
        let mut wm = Memory::new();
        let id = promote(&mut wm, chunk, Modality::Visual, 0, 1).unwrap().id;
        assert_eq!(wm.get(Modality::Visual, id).unwrap().source(), 77);
        assert_eq!(
            wm.get(Modality::Visual, id).unwrap().payload().atoms()[1].bytes(),
            b"circle"
        );
        assert_eq!(stm.len(), 1); // promotion is non-destructive
        stm.enqueue(&[b"x"; 5], 0, 2).unwrap();
        let before = wm.clone();
        assert!(promote(&mut wm, stm.peek_newest().unwrap(), Modality::Visual, 0, 2).is_err());
        assert_eq!(before, wm);
        stm.enqueue(&[vec![0; 257]], 0, 3).unwrap();
        assert!(promote(&mut wm, stm.peek_newest().unwrap(), Modality::Visual, 0, 3).is_err());
        assert_eq!(before, wm);
    }
}
