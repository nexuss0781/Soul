//! Production bridge connecting Vol. I [`sensory_memory`] to Vol. II [`short_term_memory`].
//!
//! Keeps `Sensory-Memory` unchanged by implementing [`sensory_memory::TransferSink`]
//! to admit attended sensory traces (individually or bound in chunks of `k` raw items)
//! into [`short_term_memory::Memory`] or [`short_term_memory::Store`].
#![forbid(unsafe_code)]

use sensory_memory::{Modality, TraceId, TraceView, TransferSink};
use short_term_memory::{Admission, Error, Memory, Result};

const PROVENANCE_TAG: u8 = b'S';

/// Lossless 128-bit provenance metadata linking an STM [`short_term_memory::Chunk`]
/// back to its originating Vol. I sensory trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryProvenance {
    /// Originating sensory `TraceId` (first trace when `k > 1` traces are chunked).
    pub trace_id: TraceId,
    /// Originating sensory modality (`Iconic`, `Echoic`, `Haptic`).
    pub modality: Modality,
    /// Sensory channel identifier.
    pub channel: u32,
    /// Producer-defined payload kind.
    pub kind: u16,
}

impl SensoryProvenance {
    /// Pack sensory trace metadata into a 128-bit STM `source` token.
    pub const fn encode(self) -> u128 {
        (self.trace_id.get() as u128)
            | ((self.channel as u128) << 64)
            | ((self.kind as u128) << 96)
            | ((self.modality.id() as u128) << 112)
            | ((PROVENANCE_TAG as u128) << 120)
    }

    /// Decode a 128-bit STM `source` token if it carries the sensory provenance tag.
    pub fn decode(raw: u128) -> Option<Self> {
        let tag = ((raw >> 120) & 0xff) as u8;
        if tag != PROVENANCE_TAG {
            return None;
        }
        let modality_id = ((raw >> 112) & 0xff) as u8;
        let modality = match modality_id {
            0 => Modality::Iconic,
            1 => Modality::Echoic,
            2 => Modality::Haptic,
            _ => return None,
        };
        let kind = ((raw >> 96) & 0xffff) as u16;
        let channel = ((raw >> 64) & 0xffff_ffff) as u32;
        let trace_id = TraceId::new(raw as u64)?;
        Some(Self {
            trace_id,
            modality,
            channel,
            kind,
        })
    }
}

/// [`TransferSink`] adapter admitting attended Vol. I sensory traces into Vol. II STM.
///
/// Supports `chunk_size = 1` (one STM chunk per attended trace) and `chunk_size = k > 1`
/// (binding `k` attended traces into a single STM slot per Theorem 4.4).
pub struct SensoryToStm<'a> {
    memory: &'a mut Memory,
    transfer_now_ns: u64,
    chunk_size: usize,
    pending_items: Vec<Vec<u8>>,
    pending_source: Option<u128>,
    admissions: Vec<Admission>,
    last_error: Option<Error>,
}

impl<'a> SensoryToStm<'a> {
    /// Create a sink transferring attended traces into `memory` at timestamp `now_ns`
    /// (`chunk_size` raw traces bound per STM chunk).
    pub fn new(memory: &'a mut Memory, now_ns: u64, chunk_size: usize) -> Result<Self> {
        if chunk_size == 0 || chunk_size > memory.config().max_items() {
            return Err(Error::Config("chunk_size must be within 1..=max_items"));
        }
        let transfer_now_ns = now_ns.max(memory.last_mutation_at());
        Ok(Self {
            memory,
            transfer_now_ns,
            chunk_size,
            pending_items: Vec::with_capacity(chunk_size),
            pending_source: None,
            admissions: Vec::new(),
            last_error: None,
        })
    }

    /// Flush any partial (`< chunk_size`) buffered sensory items as a single STM chunk
    /// and return all admissions produced during this transfer session.
    pub fn finish(mut self) -> Result<Vec<Admission>> {
        if let Some(err) = self.last_error {
            return Err(err);
        }
        if !self.pending_items.is_empty() {
            let src = self.pending_source.unwrap_or(0);
            let adm = self
                .memory
                .enqueue(&self.pending_items, src, self.transfer_now_ns)?;
            self.admissions.push(adm);
        }
        Ok(self.admissions)
    }
}

impl TransferSink for SensoryToStm<'_> {
    fn accept(&mut self, trace: &TraceView<'_>) -> bool {
        if self.last_error.is_some() {
            return false;
        }
        let prov = SensoryProvenance {
            trace_id: trace.meta.id,
            modality: trace.meta.modality,
            channel: trace.meta.channel,
            kind: trace.meta.kind,
        };
        let trace_ns = trace.meta.onset.as_nanos();
        if trace_ns > self.transfer_now_ns {
            self.transfer_now_ns = trace_ns;
        }

        if self.chunk_size == 1 {
            match self
                .memory
                .enqueue_single(trace.payload, prov.encode(), self.transfer_now_ns)
            {
                Ok(adm) => {
                    self.admissions.push(adm);
                    true
                }
                Err(err) => {
                    self.last_error = Some(err);
                    false
                }
            }
        } else {
            if self.pending_source.is_none() {
                self.pending_source = Some(prov.encode());
            }
            self.pending_items.push(trace.payload.to_vec());
            if self.pending_items.len() == self.chunk_size {
                let src = self.pending_source.take().unwrap_or(0);
                let batch = std::mem::take(&mut self.pending_items);
                match self.memory.enqueue(&batch, src, self.transfer_now_ns) {
                    Ok(adm) => {
                        self.admissions.push(adm);
                        true
                    }
                    Err(err) => {
                        self.last_error = Some(err);
                        false
                    }
                }
            } else {
                true
            }
        }
    }
}
