//! Forensic, lock-free inspection of `.smem` files (`inspect`, `verify`).
//!
//! Reads the raw format through `sensory_memory::persist::format`, so it
//! shows *every* slot — including decayed, tombstoned and corrupt ones — and
//! never takes the store lock or modifies the file. A slot being written by a
//! live writer at the instant it is read may transiently appear corrupt.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use sensory_memory::persist::format::{SlotHeader, SlotState, Superblock, SLOT_HEADER_SIZE, SUPERBLOCK_SIZE};
use sensory_memory::{DecayLaw, Modality, SystemClock, Clock, Timestamp};

use crate::util::{bytes, hex, iso8601, json_f64, json_str};

pub enum SlotReport {
    Empty,
    Tombstone,
    Corrupt(&'static str),
    Trace {
        header: SlotHeader,
        activation: f64,
        retrievable: bool,
        preview: Vec<u8>,
    },
}

pub struct RegionReport {
    pub modality: Modality,
    pub slots: Vec<SlotReport>,
}

pub struct FileReport {
    pub superblock: Superblock,
    pub physical_len: u64,
    pub at: Timestamp,
    pub regions: Vec<RegionReport>,
}

impl FileReport {
    pub fn corrupt(&self) -> usize {
        self.regions
            .iter()
            .flat_map(|r| &r.slots)
            .filter(|s| matches!(s, SlotReport::Corrupt(_)))
            .count()
    }

    fn count(&self, m: Modality, f: impl Fn(&SlotReport) -> bool) -> usize {
        self.regions[m.index()].slots.iter().filter(|s| f(s)).count()
    }
}

pub fn analyse(path: &Path, at: Option<Timestamp>) -> Result<FileReport, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let physical_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut data = Vec::new();
    file.read_to_end(&mut data).map_err(|e| format!("read failed: {e}"))?;
    if data.len() < SUPERBLOCK_SIZE {
        return Err(format!("{} is not a .smem store (too short)", path.display()));
    }
    let superblock = Superblock::decode(&data[..SUPERBLOCK_SIZE]).map_err(|e| e.to_string())?;
    let at = at.unwrap_or_else(|| SystemClock::new().now());
    let mut regions = Vec::new();
    for m in Modality::ALL {
        let r = superblock.region(m);
        let law = DecayLaw::new(r.tau, r.epsilon).map_err(|e| e.to_string())?;
        let mut slots = Vec::with_capacity(r.capacity as usize);
        for idx in 0..r.capacity as usize {
            let off = r.slot_offset(idx) as usize;
            let stride = r.slot_stride as usize;
            let mut slot = vec![0u8; stride];
            if off < data.len() {
                let end = (off + stride).min(data.len());
                slot[..end - off].copy_from_slice(&data[off..end]);
            }
            let rep = match SlotHeader::decode(&slot, m, r.max_payload as usize) {
                SlotState::Empty => SlotReport::Empty,
                SlotState::Tombstone => SlotReport::Tombstone,
                SlotState::Corrupt => SlotReport::Corrupt("header checksum/fields"),
                SlotState::Occupied(h) => {
                    let payload = &slot[SLOT_HEADER_SIZE..SLOT_HEADER_SIZE + h.payload_len as usize];
                    if !h.payload_matches(payload) {
                        SlotReport::Corrupt("payload checksum")
                    } else {
                        let onset = Timestamp::from_nanos(h.onset);
                        let retrievable = at >= onset && at.as_nanos() <= h.deadline;
                        SlotReport::Trace {
                            header: h,
                            activation: law.activation_ns(f64::from(h.intensity), at.nanos_since(onset)),
                            retrievable,
                            preview: payload[..payload.len().min(16)].to_vec(),
                        }
                    }
                }
            };
            slots.push(rep);
        }
        regions.push(RegionReport { modality: m, slots });
    }
    Ok(FileReport {
        superblock,
        physical_len,
        at,
        regions,
    })
}

pub fn render_text(r: &FileReport, show_empty: bool) -> String {
    let sb = &r.superblock;
    let mut o = String::new();
    let _ = writeln!(o, "store       {}", sb.uuid_string());
    let _ = writeln!(o, "format      .smem v1.{}", sb.version_minor);
    let _ = writeln!(o, "created     {}", iso8601(sb.created_unix_ns));
    let _ = writeln!(
        o,
        "size        {} ({} bytes declared, {} physical)",
        bytes(sb.file_size),
        sb.file_size,
        r.physical_len
    );
    let _ = writeln!(o, "evaluated   {}", iso8601(r.at.as_nanos()));
    for reg in &r.regions {
        let d = sb.region(reg.modality);
        let law = DecayLaw::new(d.tau, d.epsilon).expect("validated by decode");
        let m = reg.modality;
        let _ = writeln!(
            o,
            "\n[{m}] C={} τ={}s ε={} t½={:.4}s T(ε)={:.4}s slot={} payload≤{}  occupied={} retrievable={} corrupt={}",
            d.capacity,
            d.tau,
            d.epsilon,
            law.half_life(),
            law.persistence(),
            bytes(u64::from(d.slot_stride)),
            bytes(u64::from(d.max_payload)),
            r.count(m, |s| matches!(s, SlotReport::Trace { .. })),
            r.count(m, |s| matches!(s, SlotReport::Trace { retrievable: true, .. })),
            r.count(m, |s| matches!(s, SlotReport::Corrupt(_))),
        );
        let _ = writeln!(
            o,
            "  {:>4}  {:>10}  {:>8}  {:>5}  {:>5}  {:>9}  {:>10}  {:>8}  {:>5}  {:<26}  payload",
            "slot", "id", "channel", "kind", "A0", "age(s)", "A(t)", "state", "flags", "onset"
        );
        for (idx, s) in reg.slots.iter().enumerate() {
            match s {
                SlotReport::Empty | SlotReport::Tombstone if !show_empty => {}
                SlotReport::Empty => {
                    let _ = writeln!(o, "  {idx:>4}  (empty)");
                }
                SlotReport::Tombstone => {
                    let _ = writeln!(o, "  {idx:>4}  (forgotten)");
                }
                SlotReport::Corrupt(why) => {
                    let _ = writeln!(o, "  {idx:>4}  CORRUPT ({why})");
                }
                SlotReport::Trace {
                    header: h,
                    activation,
                    retrievable,
                    preview,
                } => {
                    let age = r.at.nanos_since(Timestamp::from_nanos(h.onset)) as f64 * 1e-9;
                    let _ = writeln!(
                        o,
                        "  {idx:>4}  {:>10}  {:>8}  {:>5}  {:>5.3}  {age:>9.3}  {activation:>10.3e}  {:>8}  {:>5}  {:<26}  {}B {}{}",
                        h.seq,
                        h.channel,
                        h.kind,
                        h.intensity,
                        if *retrievable { "live" } else { "decayed" },
                        if h.flags & 1 != 0 { "A" } else { "-" },
                        iso8601(h.onset),
                        h.payload_len,
                        hex(preview),
                        if h.payload_len as usize > preview.len() { "…" } else { "" },
                    );
                }
            }
        }
    }
    o
}

pub fn render_json(r: &FileReport) -> String {
    let sb = &r.superblock;
    let mut o = String::new();
    let _ = write!(
        o,
        "{{\"store\":{},\"version\":\"1.{}\",\"created_unix_ns\":{},\"file_size\":{},\"physical_size\":{},\"evaluated_unix_ns\":{},\"corrupt\":{},\"regions\":[",
        json_str(&sb.uuid_string()),
        sb.version_minor,
        sb.created_unix_ns,
        sb.file_size,
        r.physical_len,
        r.at.as_nanos(),
        r.corrupt()
    );
    for (i, reg) in r.regions.iter().enumerate() {
        let d = sb.region(reg.modality);
        if i > 0 {
            o.push(',');
        }
        let _ = write!(
            o,
            "{{\"modality\":{},\"capacity\":{},\"tau\":{},\"epsilon\":{},\"max_payload\":{},\"slot_stride\":{},\"slots\":[",
            json_str(reg.modality.name()),
            d.capacity,
            json_f64(d.tau),
            json_f64(d.epsilon),
            d.max_payload,
            d.slot_stride
        );
        for (j, s) in reg.slots.iter().enumerate() {
            if j > 0 {
                o.push(',');
            }
            match s {
                SlotReport::Empty => o.push_str("{\"state\":\"empty\"}"),
                SlotReport::Tombstone => o.push_str("{\"state\":\"forgotten\"}"),
                SlotReport::Corrupt(why) => {
                    let _ = write!(o, "{{\"state\":\"corrupt\",\"reason\":{}}}", json_str(why));
                }
                SlotReport::Trace {
                    header: h,
                    activation,
                    retrievable,
                    ..
                } => {
                    let _ = write!(
                        o,
                        "{{\"state\":{},\"id\":{},\"onset_unix_ns\":{},\"deadline_unix_ns\":{},\"channel\":{},\"kind\":{},\"intensity\":{},\"activation\":{},\"attended\":{},\"payload_len\":{}}}",
                        json_str(if *retrievable { "live" } else { "decayed" }),
                        h.seq,
                        h.onset,
                        h.deadline,
                        h.channel,
                        h.kind,
                        json_f64(f64::from(h.intensity)),
                        json_f64(*activation),
                        h.flags & 1 != 0,
                        h.payload_len
                    );
                }
            }
        }
        o.push_str("]}");
    }
    o.push_str("]}");
    o
}
