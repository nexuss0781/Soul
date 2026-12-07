//! JSON projections of the façade's DTOs and reports.
//!
//! These are the shapes documented in `Documentation/API-REFERENCE.md` and used
//! by every non-Rust surface (HTTP hosts, the `memctl --json` CLI, log
//! pipelines). They are written by hand next to the DTO definitions so a change
//! to a field cannot silently skip a transport.
//!
//! Encoding conventions:
//!
//! * opaque bytes are emitted as **lower-case hex strings**, never as lossy
//!   UTF-8 — hosts must be able to round-trip arbitrary percepts and values;
//! * times are `u64` nanoseconds since the Unix epoch;
//! * scores are plain JSON numbers;
//! * fields whose value is absent are emitted as `null`, not omitted, so the
//!   shape is stable for schema-driven clients.

use crate::dto::*;
use crate::json::Json;
use crate::layer::Layer;
use crate::system::{CommitReport, ScanQuery, ShortTermStats, StatsReport};

/// Lower-case hex encoding, used for every opaque byte string.
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

fn optional<T>(value: Option<T>, render: impl FnOnce(T) -> Json) -> Json {
    value.map_or(Json::Null, render)
}

/// A sensory trace.
pub fn trace(report: &TraceReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        ("modality", Json::string(report.modality.name())),
        ("onset_ns", Json::Integer(report.onset_ns as i64)),
        ("deadline_ns", Json::Integer(report.deadline_ns as i64)),
        ("channel", Json::Integer(i64::from(report.channel))),
        ("kind", Json::Integer(i64::from(report.kind))),
        ("activation", Json::Float(report.activation)),
        ("age_ns", Json::Integer(report.age_ns as i64)),
        ("attended", Json::Bool(report.attended)),
        ("payload_hex", Json::string(hex(&report.payload))),
        ("payload_len", Json::Integer(report.payload.len() as i64)),
    ])
}

/// A stimulus as received (echoed back for auditability).
pub fn stimulus(stimulus: &Stimulus<'_>) -> Json {
    Json::object([
        ("modality", Json::string(stimulus.modality.name())),
        ("channel", Json::Integer(i64::from(stimulus.channel))),
        ("kind", Json::Integer(i64::from(stimulus.kind))),
        ("intensity", Json::Float(f64::from(stimulus.intensity))),
        ("payload_hex", Json::string(hex(stimulus.payload))),
        ("payload_len", Json::Integer(stimulus.payload.len() as i64)),
    ])
}

/// Receipt of a sensory registration.
pub fn registration(report: &RegistrationReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        ("modality", Json::string(report.modality.name())),
        ("onset_ns", Json::Integer(report.onset_ns as i64)),
        ("deadline_ns", Json::Integer(report.deadline_ns as i64)),
        ("evicted", optional(report.evicted, |id| Json::Integer(id as i64))),
    ])
}

/// Result of an attentional selection.
pub fn attention(report: &AttentionReport) -> Json {
    Json::object([
        ("at_ns", Json::Integer(report.at_ns as i64)),
        ("considered", Json::Integer(report.considered as i64)),
        ("transferred", Json::array(report.transferred.iter().map(trace))),
    ])
}

/// A short-term chunk.
pub fn chunk(report: &ChunkReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        ("fifo_index", Json::Integer(report.fifo_index as i64)),
        ("source", Json::string(format!("{:032x}", report.source))),
        ("inserted_ns", Json::Integer(report.inserted_ns as i64)),
        ("rehearsed_ns", Json::Integer(report.rehearsed_ns as i64)),
        ("age_ns", Json::Integer(report.age_ns as i64)),
        ("elapsed_ns", Json::Integer(report.elapsed_ns as i64)),
        ("intervening_exposures", Json::Integer(report.intervening_exposures as i64)),
        ("retention", Json::Float(report.retention)),
        ("items", Json::Array(report.items.iter().map(|item| Json::string(hex(item))).collect())),
        ("item_count", Json::Integer(report.items.len() as i64)),
    ])
}

/// A resident working-memory item.
pub fn working_item(report: &WorkingItemReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        ("modality", Json::string(report.modality.name())),
        ("source", Json::string(format!("{:032x}", report.source))),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("refreshed_ns", Json::Integer(report.refreshed_ns as i64)),
        ("articulation_ns", Json::Integer(report.articulation_ns as i64)),
        ("atoms", Json::Array(report.atoms.iter().map(|atom| Json::string(hex(atom))).collect())),
        ("atom_count", Json::Integer(report.atoms.len() as i64)),
    ])
}

/// An episodic binding.
pub fn binding(report: &BindingReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("phonological", optional(report.phonological, |id| Json::Integer(id as i64))),
        ("visual", optional(report.visual, |id| Json::Integer(id as i64))),
        ("long_term", optional(report.long_term, |token| Json::string(format!("{token:032x}")))),
    ])
}

/// The executive registers.
pub fn executive(report: &ExecutiveReport) -> Json {
    Json::object([
        ("focus", optional(report.focus, |id| Json::Integer(id as i64))),
        ("focus_modality", optional(report.focus_modality, |m| Json::string(m.name()))),
        ("partner", optional(report.partner, |id| Json::Integer(id as i64))),
        ("partner_modality", optional(report.partner_modality, |m| Json::string(m.name()))),
        ("phonological_inhibited", Json::Bool(report.phonological_inhibited)),
        ("visual_inhibited", Json::Bool(report.visual_inhibited)),
        ("binding_inhibited", Json::Bool(report.binding_inhibited)),
    ])
}

/// One explicit long-term record.
pub fn record(report: &RecordReport) -> Json {
    Json::object([
        ("key_hex", Json::string(hex(&report.key))),
        ("value_hex", Json::string(hex(&report.value))),
        ("kind", Json::string(report.kind.name())),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("last_review_ns", Json::Integer(report.last_review_ns as i64)),
        ("reviews", Json::Integer(report.reviews as i64)),
        ("consolidated", Json::Bool(report.consolidated)),
        ("retention", Json::Float(report.retention)),
        ("elapsed_ns", Json::Integer(report.elapsed_ns as i64)),
    ])
}

/// A procedural record.
pub fn procedure(report: &ProcedureReport) -> Json {
    Json::object([
        ("key_hex", Json::string(hex(&report.key))),
        ("practices", Json::Integer(report.practices as i64)),
        ("strength", Json::Float(report.strength)),
        ("predicted_time_secs", Json::Float(report.predicted_time_secs)),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("last_practice_ns", Json::Integer(report.last_practice_ns as i64)),
    ])
}

/// A priming record.
pub fn priming(report: &PrimingReport) -> Json {
    Json::object([
        ("key_hex", Json::string(hex(&report.key))),
        ("exposures", Json::Integer(report.exposures as i64)),
        ("primed", Json::Bool(report.primed)),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("last_prime_ns", Json::Integer(report.last_prime_ns as i64)),
    ])
}

/// A conditioning record.
pub fn conditioning(report: &ConditioningReport) -> Json {
    Json::object([
        ("key_hex", Json::string(hex(&report.key))),
        ("strength", Json::Float(report.strength)),
        ("trials", Json::Integer(report.trials as i64)),
        ("created_ns", Json::Integer(report.created_ns as i64)),
        ("last_trial_ns", Json::Integer(report.last_trial_ns as i64)),
    ])
}

/// A working-memory admission.
pub fn admission(report: &AdmissionReport) -> Json {
    Json::object([
        ("id", Json::Integer(report.id as i64)),
        (
            "evicted",
            Json::array(
                report.evicted.iter().map(|id| Json::Integer(*id as i64)).collect::<Vec<_>>(),
            ),
        ),
    ])
}

/// A pipeline pulse.
pub fn pulse(report: &PulseReport) -> Json {
    Json::object([
        ("at_ns", Json::Integer(report.at_ns as i64)),
        ("attended", Json::array(report.attended.iter().map(trace))),
        (
            "admitted_chunks",
            Json::array(
                report
                    .admitted_chunks
                    .iter()
                    .map(|id| Json::Integer(*id as i64))
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "evicted_chunks",
            Json::array(
                report
                    .evicted_chunks
                    .iter()
                    .map(|id| Json::Integer(*id as i64))
                    .collect::<Vec<_>>(),
            ),
        ),
    ])
}

/// A pipeline consolidation.
pub fn consolidation(report: &ConsolidationReport) -> Json {
    Json::object([
        ("at_ns", Json::Integer(report.at_ns as i64)),
        ("promoted", Json::Integer(report.promoted as i64)),
        ("generation", optional(report.generation, |g| Json::Integer(g as i64))),
    ])
}

/// A one-call ingestion receipt.
pub fn observe(report: &ObserveReport) -> Json {
    Json::object([
        ("registered", optional(report.registered.as_ref(), registration)),
        ("attention", attention(&report.attention)),
        (
            "admitted_chunks",
            Json::array(
                report
                    .admitted_chunks
                    .iter()
                    .map(|id| Json::Integer(*id as i64))
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "admitted_items",
            Json::array(
                report
                    .admitted_items
                    .iter()
                    .map(|id| Json::Integer(*id as i64))
                    .collect::<Vec<_>>(),
            ),
        ),
    ])
}

/// A durability commit.
pub fn commit(report: &CommitReport) -> Json {
    Json::object([
        (
            "short_term_generation",
            optional(report.short_term_generation, |g| Json::Integer(g as i64)),
        ),
        ("working_generation", optional(report.working_generation, |g| Json::Integer(g as i64))),
        (
            "long_term_generation",
            optional(report.long_term_generation, |g| Json::Integer(g as i64)),
        ),
    ])
}

/// Short-term occupancy and counters.
pub fn short_term_stats(stats: &ShortTermStats) -> Json {
    Json::object([
        ("len", Json::Integer(stats.len as i64)),
        ("capacity", Json::Integer(stats.capacity as i64)),
        ("full", Json::Bool(stats.full)),
        ("encoded_bytes", Json::Integer(stats.encoded_bytes as i64)),
        ("raw_items", Json::Integer(stats.raw_items as i64)),
        (
            "counters",
            Json::object([
                ("admissions", Json::Integer(stats.counters.admissions as i64)),
                ("evictions", Json::Integer(stats.counters.evictions as i64)),
                ("dequeues", Json::Integer(stats.counters.dequeues as i64)),
                ("rehearsals", Json::Integer(stats.counters.rehearsals as i64)),
                ("external_exposures", Json::Integer(stats.counters.external_exposures as i64)),
                ("clears", Json::Integer(stats.counters.clears as i64)),
            ]),
        ),
    ])
}

/// The full statistics snapshot.
pub fn stats(report: &StatsReport) -> Json {
    let sensory: Vec<Json> = report
        .sensory
        .modalities
        .iter()
        .map(|m| {
            Json::object([
                ("modality", Json::string(m.modality.name())),
                ("capacity", Json::Integer(m.capacity as i64)),
                ("occupied", Json::Integer(m.occupied as i64)),
                ("retrievable", Json::Integer(m.retrievable as i64)),
                (
                    "counters",
                    Json::object([
                        ("registered", Json::Integer(m.counters.registered as i64)),
                        ("rejected", Json::Integer(m.counters.rejected as i64)),
                        ("payload_bytes", Json::Integer(m.counters.payload_bytes as i64)),
                        ("displaced", Json::Integer(m.counters.displaced as i64)),
                        ("decayed_evictions", Json::Integer(m.counters.decayed_evictions as i64)),
                        ("reads", Json::Integer(m.counters.reads as i64)),
                        ("hits", Json::Integer(m.counters.hits as i64)),
                        ("misses", Json::Integer(m.counters.misses as i64)),
                        ("attended", Json::Integer(m.counters.attended as i64)),
                        ("forgotten", Json::Integer(m.counters.forgotten as i64)),
                        ("write_errors", Json::Integer(m.counters.write_errors as i64)),
                    ]),
                ),
            ])
        })
        .collect();
    Json::object([
        ("now_ns", Json::Integer(report.now_ns as i64)),
        (
            "high_water",
            Json::object(Layer::ALL.map(|layer| {
                (layer.name().to_owned(), Json::Integer(report.high_water.get(layer) as i64))
            })),
        ),
        (
            "sensory",
            Json::object([
                ("modalities", Json::Array(sensory)),
                ("total_registered", Json::Integer(report.sensory.total_registered() as i64)),
                ("total_retrievable", Json::Integer(report.sensory.total_retrievable() as i64)),
            ]),
        ),
        ("short_term", short_term_stats(&report.short_term)),
        (
            "working",
            Json::object([
                ("admissions", Json::Integer(report.working.admissions as i64)),
                ("evictions", Json::Integer(report.working.evictions as i64)),
                ("rehearsals", Json::Integer(report.working.rehearsals as i64)),
                ("updates", Json::Integer(report.working.updates as i64)),
                ("invalidations", Json::Integer(report.working.invalidations as i64)),
            ]),
        ),
        (
            "long_term",
            Json::object([
                ("explicit_stores", Json::Integer(report.long_term.explicit_stores as i64)),
                ("reviews", Json::Integer(report.long_term.reviews as i64)),
                ("consolidations", Json::Integer(report.long_term.consolidations as i64)),
                ("forgets", Json::Integer(report.long_term.forgets as i64)),
                ("practices", Json::Integer(report.long_term.practices as i64)),
                ("primes", Json::Integer(report.long_term.primes as i64)),
                ("trials", Json::Integer(report.long_term.trials as i64)),
            ]),
        ),
        (
            "generations",
            Json::object([
                ("short_term", optional(report.short_term_generation, |g| Json::Integer(g as i64))),
                ("working", optional(report.working_generation, |g| Json::Integer(g as i64))),
                ("long_term", optional(report.long_term_generation, |g| Json::Integer(g as i64))),
            ]),
        ),
    ])
}

/// Liveness and identity of the system.
pub fn health(report: &HealthReport) -> Json {
    Json::object([
        ("version", Json::string(report.version.clone())),
        ("status", Json::string("ok")),
        ("storage", Json::string(report.storage.clone())),
        (
            "paths",
            Json::object(
                report
                    .paths
                    .iter()
                    .map(|(layer, path)| (layer.clone(), Json::string(path.clone())))
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "recovery",
            Json::object([
                ("sensory", optional(report.sensory_recovery.clone(), Json::string)),
                ("short_term", optional(report.short_term_recovery.clone(), Json::string)),
                ("working", optional(report.working_recovery.clone(), Json::string)),
                ("long_term", optional(report.long_term_recovery.clone(), Json::string)),
            ]),
        ),
        ("durable_handles_usable", Json::Bool(report.durable_handles_usable)),
        (
            "engines",
            Json::object([(
                "sensory",
                Json::object([("version", Json::string(report.sensory_version.clone()))]),
            )]),
        ),
    ])
}

/// A scan query, echoed in results so a client can correlate.
pub fn scan_query(query: &ScanQuery) -> Json {
    Json::object([
        ("start_hex", optional(query.start.as_ref(), |bytes| Json::string(hex(bytes)))),
        ("end_hex", optional(query.end.as_ref(), |bytes| Json::string(hex(bytes)))),
        ("prefix_hex", optional(query.prefix.as_ref(), |bytes| Json::string(hex(bytes)))),
        ("limit", Json::Integer(query.limit as i64)),
    ])
}

/// An error, as every transport should report it.
pub fn error(error: &crate::MemoryError) -> Json {
    Json::object([
        ("code", Json::string(error.code())),
        ("layer", Json::string(error.layer().name())),
        ("layer_code", Json::Integer(i64::from(error.layer_code()))),
        ("retryable", Json::Bool(error.retryable())),
        ("message", Json::string(error.raw_message())),
    ])
}

/// The capability registry, as data.
pub fn catalog() -> Json {
    Json::array(crate::catalog::OPERATIONS.iter().map(|op| {
        Json::object([
            ("id", Json::string(op.id)),
            ("layer", Json::string(op.layer.name())),
            ("summary", Json::string(op.summary)),
            ("kind", Json::string(op.kind.name())),
            ("durability", Json::string(op.durability.name())),
            ("cost", Json::string(op.cost.name())),
            (
                "surfaces",
                Json::object([
                    ("rust", optional(op.surfaces.rust, Json::string)),
                    ("ffi", Json::strings(op.surfaces.ffi.iter().copied())),
                    ("cli", optional(op.surfaces.cli, Json::string)),
                    (
                        "http",
                        optional(op.surfaces.http, |(method, path)| {
                            Json::object([
                                ("method", Json::string(method.to_ascii_uppercase())),
                                ("path", Json::string(path)),
                            ])
                        }),
                    ),
                ]),
            ),
        ])
    }))
}
