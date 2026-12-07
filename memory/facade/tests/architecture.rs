//! End-to-end behaviour of the façade over the four shipped engines.
//!
//! Deterministic by construction: every test uses [`ClockMode::manual`], so no
//! assertion depends on the wall clock. The persistence tests use a unique
//! temporary directory per test and remove it afterwards.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use memory_systems::engines::{long_term_memory, sensory_memory, working_memory};
use memory_systems::{
    AttentionPolicy, ClockMode, ExplicitKind, Layer, MemoryConfig, MemoryError, MemorySystems,
    Persistence, ScanQuery, Sense, Stimulus, StoreDurability, WorkingModality,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("memory-systems-test-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn volatile() -> MemorySystems {
    MemorySystems::new().expect("volatile system")
}

// ---------------------------------------------------------------- lifecycle

#[test]
fn volatile_system_starts_empty_and_writes_nothing() {
    let mut system = volatile();
    let stats = system.stats();
    assert_eq!(stats.sensory.total_registered(), 0);
    assert_eq!(stats.short_term.len, 0);
    assert!(system.working_items(WorkingModality::Phonological).is_empty());
    assert!(system.records(ExplicitKind::Episodic, 10).is_empty());
    assert!(!system.is_persistent());
    let commit = system.commit().expect("volatile commit is a no-op");
    assert_eq!(commit.short_term_generation, None);
    assert_eq!(commit.long_term_generation, None);
}

// ---------------------------------------------------------------- sensory

#[test]
fn sensory_decay_makes_a_trace_expire() {
    let mut system = volatile();
    let receipt =
        system.sense(&Stimulus::new(Sense::Iconic, b"frame", 7).kind(3)).expect("register");
    assert_eq!(receipt.modality, Sense::Iconic);
    let trace = system.last_trace(Sense::Iconic, 0).expect("retrievable");
    assert_eq!(trace.id, receipt.id);
    assert_eq!(trace.channel, 7);
    assert_eq!(trace.kind, 3);
    assert_eq!(trace.payload, b"frame");
    assert!(trace.activation > 0.99);

    // Iconic τ = 0.25 s: after one second, A = e^-4 ≈ 0.018 > ε = 0.01 — still
    // retrievable. After 1.2 s it is below ε and the slot reads as empty.
    system.advance_ns(1_000_000_000);
    let trace = system.last_trace(Sense::Iconic, 0).expect("still above ε");
    assert!((trace.activation - (-4.0f64).exp()).abs() < 1e-6);
    assert_eq!(system.retrievable(Sense::Iconic).len(), 1);

    system.advance_ns(200_000_000);
    assert!(system.last_trace(Sense::Iconic, 0).is_none());
    assert!(system.retrievable(Sense::Iconic).is_empty());
}

#[test]
fn sensory_ring_is_bounded_and_reports_eviction() {
    let mut system = volatile();
    // Canonical iconic capacity is 12.
    for index in 0..12u32 {
        system.sense(&Stimulus::new(Sense::Iconic, b"x", index)).expect("register");
    }
    assert_eq!(system.retrievable(Sense::Iconic).len(), 12);
    let receipt =
        system.sense(&Stimulus::new(Sense::Iconic, b"y", 99)).expect("register into a full ring");
    assert!(receipt.evicted.is_some(), "capacity displacement is reported");
    assert_eq!(system.retrievable(Sense::Iconic).len(), 12);
}

#[test]
fn stimulus_validation_is_reported_with_a_stable_code() {
    let mut system = volatile();
    let error = system
        .sense(&Stimulus::new(Sense::Iconic, b"x", 0).intensity(0.0))
        .expect_err("intensity 0 is below ε");
    assert_eq!(error.code(), "sensory.invalid_intensity");
    assert_eq!(error.layer(), Layer::Sensory);
    assert!(!error.retryable());

    let oversized = vec![0u8; 64 * 1024 + 1];
    let error = system
        .sense(&Stimulus::new(Sense::Iconic, &oversized, 0))
        .expect_err("payload above the slot size");
    assert_eq!(error.code(), "sensory.payload_too_large");
}

// ---------------------------------------------------------------- pipeline

#[test]
fn pulse_moves_attended_traces_into_short_term_memory() {
    let mut system = volatile();
    system.sense(&Stimulus::new(Sense::Echoic, b"pcm", 1)).expect("register");
    let pulse = system.pulse().expect("pulse");
    assert_eq!(pulse.attended.len(), 1);
    assert_eq!(pulse.admitted_chunks.len(), 1);
    assert!(pulse.evicted_chunks.is_empty());

    let chunks = system.short_term_chunks().expect("chunks");
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].items, vec![b"pcm".to_vec()]);
    assert_eq!(chunks[0].id, pulse.admitted_chunks[0]);

    // Provenance survives the hop: the chunk's 128-bit source token decodes to
    // the originating trace, modality, channel and kind.
    let provenance = short_term_memory_integration::SensoryProvenance::decode(chunks[0].source)
        .expect("sensory provenance tag");
    assert_eq!(provenance.trace_id.get(), pulse.attended[0].id);
    assert_eq!(provenance.modality, sensory_memory::Modality::Echoic);
    assert_eq!(provenance.channel, 1);

    // The pulse is not repeated: attended traces are excluded next time.
    let second = system.pulse().expect("second pulse");
    assert!(second.attended.is_empty());
    assert!(second.admitted_chunks.is_empty());
}

#[test]
fn chunk_size_groups_several_traces_per_chunk() {
    let mut system = MemorySystems::open(
        MemoryConfig {
            attention: AttentionPolicy { chunk_size: 2, ..AttentionPolicy::default() },
            ..MemoryConfig::default()
        },
        ClockMode::manual(),
    )
    .expect("system");
    system.sense(&Stimulus::new(Sense::Haptic, b"a", 1)).expect("register a");
    system.sense(&Stimulus::new(Sense::Haptic, b"b", 1)).expect("register b");
    let pulse = system.pulse().expect("pulse");
    assert_eq!(pulse.admitted_chunks.len(), 1);
    let chunks = system.short_term_chunks().expect("chunks");
    // One chunk, two items. The order is the attention order, not registration
    // order: equal activation ties break on newest onset, so `b` is offered
    // first and lands in the chunk first.
    assert_eq!(chunks[0].items, vec![b"b".to_vec(), b"a".to_vec()]);
}

#[test]
fn one_call_observe_runs_the_whole_documented_pipeline() {
    let mut system = volatile();
    let report =
        system.observe(&Stimulus::new(Sense::Iconic, b"scene", 2), 300_000_000).expect("observe");
    assert!(report.registered.is_some());
    assert_eq!(report.attention.considered, 1);
    assert_eq!(report.admitted_chunks.len(), 1);
    assert_eq!(report.admitted_items.len(), 1, "promoted into working memory");

    let items = system.working_items(WorkingModality::Phonological);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].atoms, vec![b"scene".to_vec()]);
    assert_eq!(items[0].articulation_ns, 300_000_000);
    // Promotion is non-destructive: the chunk is still resident.
    assert_eq!(system.short_term_chunks().expect("chunks").len(), 1);
}

#[test]
fn transfer_to_short_term_can_be_disabled_per_edge() {
    let mut system = MemorySystems::open(
        MemoryConfig {
            attention: AttentionPolicy {
                transfer_to_short_term: false,
                ..AttentionPolicy::default()
            },
            ..MemoryConfig::default()
        },
        ClockMode::manual(),
    )
    .expect("system");
    system.sense(&Stimulus::new(Sense::Iconic, b"x", 1)).expect("register");
    let pulse = system.pulse().expect("pulse");
    assert_eq!(pulse.attended.len(), 1);
    assert!(pulse.admitted_chunks.is_empty());
    assert_eq!(system.short_term_chunks().expect("chunks").len(), 0);
}

// ---------------------------------------------------------------- short-term

#[test]
fn short_term_fifo_capacity_is_enforced_and_reported() {
    let mut system = volatile();
    let capacity = system.stats().short_term.capacity;
    assert_eq!(capacity, 7, "canonical Miller configuration");
    for index in 0..capacity {
        system.enqueue(&[&[index as u8]], index as u128).expect("enqueue");
    }
    assert!(system.stats().short_term.full);
    system.enqueue(&[b"overflow"], 99).expect("enqueue");
    let chunks = system.short_term_chunks().expect("chunks");
    assert_eq!(chunks.len(), capacity);
    assert_eq!(chunks.last().expect("newest").items, vec![b"overflow".to_vec()]);
    assert_eq!(chunks.first().expect("oldest").fifo_index, 0);
}

#[test]
fn rehearsal_resets_decay_without_reordering() {
    let mut system = volatile();
    system.advance_ns(1_000_000_000);
    let id = system.enqueue(&[b"kept"], 1).expect("enqueue");
    system.advance_ns(1_000_000_000);
    let before = system.short_term_chunks().expect("chunks")[0].retention;
    system.rehearse(id).expect("rehearse");
    let after = system.short_term_chunks().expect("chunks")[0].retention;
    assert!(after > before, "{after} should exceed {before}");
    assert_eq!(system.short_term_chunks().expect("chunks")[0].id, id);
}

#[test]
fn distractors_add_interference_and_reduce_retention() {
    // Interference is the Waugh–Norman `combined` model; the canonical Miller
    // configuration uses pure Peterson temporal decay, in which distractors
    // deliberately have no effect.
    let mut system = MemorySystems::open(
        MemoryConfig {
            short_term: short_term_memory::Config::new(
                7,
                4096,
                256,
                short_term_memory::Decay::combined(),
            )
            .expect("combined configuration"),
            ..MemoryConfig::default()
        },
        ClockMode::manual(),
    )
    .expect("system");
    system.enqueue(&[b"fragile"], 1).expect("enqueue");
    let before = system.short_term_chunks().expect("chunks")[0].retention;
    system.record_distractors(4).expect("distractors");
    let after = system.short_term_chunks().expect("chunks")[0].retention;
    assert!(after < before);
}

#[test]
fn recall_respects_the_retention_threshold() {
    let mut system = volatile();
    system.enqueue(&[b"fresh"], 1).expect("enqueue");
    assert_eq!(system.recall_short_term(0.9).expect("recall").len(), 1);
    system.advance_ns(60_000_000_000);
    assert_eq!(system.recall_short_term(0.9).expect("recall").len(), 0);
    assert_eq!(system.recall_short_term(0.0).expect("recall").len(), 1);
}

// ---------------------------------------------------------------- working

#[test]
fn phonological_loop_applies_the_articulation_budget() {
    let mut system = volatile();
    let first = system.speak(&[b"one"], 600_000_000, 1).expect("speak");
    let second = system.speak(&[b"two"], 600_000_000, 2).expect("speak");
    let third = system.speak(&[b"three"], 600_000_000, 3).expect("speak");
    // 0.6 s + 0.6 s + 0.6 s = 1.8 s; a fourth 0.6 s word exceeds the 2 s window.
    let fourth = system.speak(&[b"four"], 600_000_000, 4).expect("speak");
    assert_eq!(fourth.evicted, vec![first.id]);
    assert_eq!(system.working_items(WorkingModality::Phonological).len(), 3);
    assert_eq!(system.working_items(WorkingModality::Phonological)[0].id, second.id);
    assert_eq!(system.working_items(WorkingModality::Phonological)[2].id, fourth.id);
    let _ = third;
}

#[test]
fn articulation_must_be_within_the_two_second_window() {
    let mut system = volatile();
    let error =
        system.speak(&[b"too long"], 2_000_000_001, 1).expect_err("articulation above the window");
    assert_eq!(error.code(), "wm.invalid");
}

#[test]
fn working_episodes_bind_and_require_a_reference() {
    let mut system = volatile();
    let item = system.speak(&[b"word"], 400_000_000, 7).expect("speak");
    let binding = system.bind(Some(item.id), None, None).expect("bind phonological");
    assert_eq!(system.bindings().len(), 1);
    assert_eq!(system.bindings()[0].id, binding);

    // A binding needs at least one reference.
    let error = system.bind(None, None, None).expect_err("empty binding");
    assert_eq!(error.code(), "wm.invalid");
    let error = system.bind(None, None, Some(0)).expect_err("zero LTM token");
    assert_eq!(error.code(), "wm.invalid");

    // Anti-inhibition is independent of the executive.
    system.inhibit(Some(WorkingModality::Phonological), true).expect("inhibit");
    let error = system.speak(&[b"blocked"], 100_000_000, 8).expect_err("writes are inhibited");
    assert_eq!(error.code(), "wm.inhibited");
    system.inhibit(Some(WorkingModality::Phonological), false).expect("release");
    system.speak(&[b"allowed"], 100_000_000, 9).expect("speak");
}

#[test]
fn executive_coordinates_only_disjoint_modalities() {
    let mut system = volatile();
    system.focus(1, WorkingModality::Phonological).expect("focus");
    assert_eq!(system.executive().focus, Some(1));
    system
        .coordinate((1, WorkingModality::Phonological), (2, WorkingModality::Visual))
        .expect("coordinate");
    let executive = system.executive();
    assert_eq!(executive.partner, Some(2));
    assert_eq!(executive.partner_modality, Some(WorkingModality::Visual));

    let error = system
        .coordinate((1, WorkingModality::Phonological), (2, WorkingModality::Phonological))
        .expect_err("same modality conflicts");
    assert_eq!(error.code(), "wm.conflict");
}

#[test]
fn manipulation_reverses_atoms_without_rehearsing() {
    let mut system = volatile();
    let item = system.observe_visual(&[b"left", b"right"], 5).expect("observe");
    system
        .manipulate(WorkingModality::Visual, item.id, memory_systems::Manipulation::Reverse)
        .expect("reverse");
    let report = system.working_item(WorkingModality::Visual, item.id).expect("item");
    assert_eq!(report.atoms, vec![b"right".to_vec(), b"left".to_vec()]);
    assert_eq!(report.refreshed_ns, 0, "manipulation is not rehearsal");
}

// ---------------------------------------------------------------- long-term

#[test]
fn explicit_memory_round_trips_with_retention() {
    let mut system = volatile();
    system.remember_semantic(b"agent/language", b"rust", None).expect("store");
    let record =
        system.recall(ExplicitKind::Semantic, b"agent/language").expect("recall").expect("present");
    assert_eq!(record.value, b"rust");
    assert_eq!(record.kind, ExplicitKind::Semantic);
    assert_eq!(record.reviews, 0);
    assert!(record.retention > 0.99);

    // Power-law forgetting over a year of elapsed time.
    system.advance_ns(365 * long_term_memory::DAY_NS);
    let aged =
        system.recall(ExplicitKind::Semantic, b"agent/language").expect("recall").expect("present");
    assert!(aged.retention < record.retention);
    // R = (1 + elapsed_days)^-c with c = 0.5 and one year elapsed.
    assert!((aged.retention - 366f64.powf(-0.5)).abs() < 1e-9);

    // Reviewing resets the clock and shrinks the exponent (spacing effect).
    system.review(ExplicitKind::Semantic, b"agent/language", None).expect("review");
    let reviewed =
        system.recall(ExplicitKind::Semantic, b"agent/language").expect("recall").expect("present");
    assert_eq!(reviewed.reviews, 1);
    assert!(reviewed.retention > aged.retention);
}

#[test]
fn explicit_keys_and_values_are_bounded() {
    let mut system = volatile();
    let error = system.remember_semantic(b"", b"value", None).expect_err("empty key");
    assert_eq!(error.code(), "ltm.invalid");
    let oversized = vec![0u8; 257];
    let error =
        system.remember_semantic(&oversized, b"value", None).expect_err("key above 256 bytes");
    assert_eq!(error.code(), "ltm.invalid");
    let error =
        system.remember_semantic(b"k", &vec![0u8; 1025], None).expect_err("value above 1024 bytes");
    assert_eq!(error.code(), "ltm.invalid");
}

#[test]
fn scans_return_ordered_ranges_and_prefixes() {
    let mut system = volatile();
    for key in ["agent/a", "agent/b", "agent/c", "other/z"] {
        system.remember_semantic(key.as_bytes(), b"v", None).expect("store");
    }
    let prefixed = system
        .scan(ExplicitKind::Semantic, &ScanQuery::prefix(b"agent/".to_vec(), 10))
        .expect("prefix scan");
    assert_eq!(
        prefixed.iter().map(|r| r.key.clone()).collect::<Vec<_>>(),
        vec![b"agent/a".to_vec(), b"agent/b".to_vec(), b"agent/c".to_vec()]
    );
    let bounded = system
        .scan(
            ExplicitKind::Semantic,
            &ScanQuery::range(b"agent/b".to_vec(), b"other/z".to_vec(), 10),
        )
        .expect("range scan");
    assert_eq!(bounded.len(), 2);
    let capped = system
        .scan(ExplicitKind::Semantic, &ScanQuery::prefix(b"agent/".to_vec(), 2))
        .expect("prefix scan");
    assert_eq!(capped.len(), 2);
}

#[test]
fn forget_is_idempotent_and_restore_starts_fresh() {
    let mut system = volatile();
    system.remember_episodic(b"event", b"data", None).expect("store");
    assert!(system.forget(ExplicitKind::Episodic, b"event", None).expect("forget"));
    assert!(!system.forget(ExplicitKind::Episodic, b"event", None).expect("forget again"));
    assert!(system.recall(ExplicitKind::Episodic, b"event").expect("recall").is_none());
}

#[test]
fn implicit_memory_follows_its_three_laws() {
    let mut system = volatile();
    // Procedural: 1 - (1+n)^-0.4
    system.practice(b"skill", None).expect("practice");
    let procedure = system.procedure(b"skill").expect("read").expect("present");
    assert_eq!(procedure.practices, 1);
    assert!((procedure.strength - (1.0 - 2f64.powf(-0.4))).abs() < 1e-9);
    assert!(procedure.predicted_time_secs > 1.0);

    // Priming: a fixed 50 ms facilitation after one exposure.
    assert_eq!(system.prime_latency(b"cue", 500).expect("latency"), 500);
    system.expose(b"cue", None).expect("expose");
    assert_eq!(system.prime_latency(b"cue", 500).expect("latency"), 450);
    assert_eq!(
        system.prime_latency(b"cue", 20).expect("latency"),
        0,
        "facilitation saturates at zero latency"
    );

    // Conditioning: V += 0.15 (λ - V)
    system.condition(b"cs", 1.0, None).expect("trial");
    let conditioning = system.conditioning(b"cs").expect("read").expect("present");
    assert!((conditioning.strength - 0.15).abs() < 1e-9);
    for _ in 0..50 {
        system.condition(b"cs", 1.0, None).expect("trial");
        system.advance_ns(1);
    }
    let saturated = system.conditioning(b"cs").expect("read").expect("present");
    assert!(saturated.strength > 0.99);
    let error = system.condition(b"cs", 1.5, None).expect_err("lambda outside [0,1]");
    assert_eq!(error.code(), "ltm.invalid");
}

#[test]
fn consolidation_promotes_only_mature_records() {
    let mut system = volatile();
    system.remember_episodic(b"old", b"v", None).expect("store");
    system.advance_ns(long_term_memory::CONSOLIDATION_NS);
    system.remember_episodic(b"young", b"v", None).expect("store");
    let promoted = system.consolidate(10).expect("consolidate");
    assert_eq!(promoted, 1);
    let records = system.records(ExplicitKind::Episodic, 10);
    let old = records.iter().find(|r| r.key == b"old").expect("old");
    let young = records.iter().find(|r| r.key == b"young").expect("young");
    assert!(old.consolidated);
    assert!(!young.consolidated);
    // Idempotent: a second pass has nothing to do.
    assert_eq!(system.consolidate(10).expect("consolidate"), 0);
}

#[test]
fn working_memory_consolidates_into_long_term_episodic() {
    let mut system = volatile();
    system.speak(&[b"move", b"left"], 500_000_000, 42).expect("speak");
    system.observe_visual(&[b"target:17"], 99).expect("observe");
    let report = system.consolidate_episodes().expect("consolidate");
    assert_eq!(report.promoted, 2);
    assert_eq!(system.records(ExplicitKind::Episodic, 10).len(), 2);
    // Non-destructive: working memory keeps both items.
    assert_eq!(system.working_items(WorkingModality::Phonological).len(), 1);
    assert_eq!(system.working_items(WorkingModality::Visual).len(), 1);
}

// ---------------------------------------------------------------- clock

#[test]
fn one_timeline_never_regresses_per_layer() {
    let mut system = volatile();
    // An explicit instant far in the future raises every high-water mark.
    system.remember_semantic(b"k", b"v", Some(10_000)).expect("store at explicit time");
    let stats = system.stats();
    assert!(stats.high_water.get(Layer::LongTerm) >= 10_000);

    // A later façade call must not try to use an earlier instant.
    system.remember_semantic(b"k2", b"v", None).expect("store after explicit time");
    assert!(system.stats().high_water.get(Layer::LongTerm) >= 10_000);
}

#[test]
fn manual_clock_advances_and_system_clock_refuses() {
    let system = volatile();
    assert!(system.advance_ns(5));
    assert_eq!(system.now_ns(), 5);

    let live = MemorySystems::new_live().expect("live system");
    assert!(!live.advance_ns(5), "a system clock is not host-driven");
    assert!(live.now_ns() > 1_600_000_000_000_000_000);
}

// ---------------------------------------------------------------- persistence

fn persistent(dir: &TempDir, clock: ClockMode) -> MemorySystems {
    MemorySystems::open(
        MemoryConfig { persistence: Persistence::dir(dir.path()), ..MemoryConfig::default() },
        clock,
    )
    .expect("persistent system")
}

#[test]
fn persistent_system_survives_a_restart() {
    let dir = TempDir::new();
    {
        let mut system = persistent(&dir, ClockMode::manual_at(1_000));
        system.sense(&Stimulus::new(Sense::Echoic, b"pcm", 3)).expect("register");
        system.pulse().expect("pulse");
        system.speak(&[b"word"], 400_000_000, 9).expect("speak");
        system.remember_semantic(b"fact", b"durable", None).expect("store");
        system.practice(b"skill", None).expect("practice");
        system.commit().expect("commit");
        assert!(system.is_persistent());
        assert_eq!(system.store_paths().len(), 4);
    } // handles dropped, locks released

    let reopened = persistent(&dir, ClockMode::manual_at(1_001));
    assert_eq!(reopened.retrievable(Sense::Echoic).len(), 1);
    assert_eq!(reopened.short_term_chunks().expect("chunks").len(), 1);
    assert_eq!(reopened.working_items(WorkingModality::Phonological).len(), 1);
    let record =
        reopened.recall(ExplicitKind::Semantic, b"fact").expect("recall").expect("present");
    assert_eq!(record.value, b"durable");
    assert!(reopened.procedure(b"skill").expect("read").is_some());
    let health = reopened.health();
    assert!(health.durable_handles_usable);
    assert!(health.short_term_recovery.is_some());
    assert!(health.long_term_recovery.is_some());
}

#[test]
fn reopening_with_an_earlier_clock_still_makes_progress() {
    // Leave the working store one second behind the long-term store, then
    // reopen with a clock behind both. Without the recovery handshake the next
    // working-memory write would fail with `wm.clock_regression`.
    let dir = TempDir::new();
    {
        let mut system = persistent(&dir, ClockMode::manual_at(1_000));
        system.speak(&[b"word"], 400_000_000, 1).expect("speak");
        system.remember_semantic(b"early", b"v", Some(2_000)).expect("store at a later instant");
    }
    let mut reopened = persistent(&dir, ClockMode::manual_at(1_000));
    reopened
        .remember_semantic(b"late", b"v", None)
        .expect("store after restart with a smaller clock");
    reopened
        .speak(&[b"another"], 400_000_000, 2)
        .expect("speak after restart with a smaller clock");
    let records = reopened.records(ExplicitKind::Semantic, 10);
    assert_eq!(records.len(), 2);
    // The recovered long-term high-water mark (2 µs) wins over the regressed
    // wall clock (1 µs): nothing is stamped in the past.
    assert!(records.iter().all(|r| r.created_ns >= 2_000));
}

#[test]
fn every_write_durability_selects_a_strict_policy() {
    let dir = TempDir::new();
    let mut system = MemorySystems::open(
        MemoryConfig {
            persistence: Persistence::Persistent {
                dir: dir.path().to_path_buf(),
                durability: StoreDurability::EveryWrite,
            },
            ..MemoryConfig::default()
        },
        ClockMode::manual_at(1),
    )
    .expect("system");
    system.sense(&Stimulus::new(Sense::Iconic, b"x", 1)).expect("register");
    system.flush().expect("flush");
    let commit = system.commit().expect("commit");
    assert!(commit.short_term_generation.is_some());
}

#[test]
fn checkpoint_compacts_the_long_term_log() {
    let dir = TempDir::new();
    let mut system = persistent(&dir, ClockMode::manual_at(1));
    for index in 0..200u32 {
        system.remember_semantic(format!("key/{index}").as_bytes(), b"v", None).expect("store");
    }
    let before = std::fs::metadata(dir.path().join("memory.ltm")).expect("log exists").len();
    assert!(system.checkpoint().expect("checkpoint"));
    let after = std::fs::metadata(dir.path().join("memory.ltm")).expect("log exists").len();
    assert!(after < before, "compaction shrinks the log ({before} -> {after})");
    for index in 0..200u32 {
        assert!(system
            .recall(ExplicitKind::Semantic, format!("key/{index}").as_bytes())
            .expect("recall")
            .is_some());
    }
}

#[test]
fn a_locked_store_is_reported_not_ignored() {
    let dir = TempDir::new();
    let _first = persistent(&dir, ClockMode::manual_at(1));
    let error = MemorySystems::open(
        MemoryConfig { persistence: Persistence::dir(dir.path()), ..MemoryConfig::default() },
        ClockMode::manual_at(2),
    )
    .expect_err("a second handle must not open the same stores");
    assert!(error.retryable(), "lock contention is transient: {}", error.code());
}

#[test]
fn read_only_short_term_store_rejects_mutation() {
    let dir = TempDir::new();
    {
        let mut system = persistent(&dir, ClockMode::manual_at(1));
        system.enqueue(&[b"resident"], 1).expect("enqueue");
        system.commit().expect("commit");
    }
    let mut read_only = MemorySystems::open(
        MemoryConfig {
            persistence: Persistence::dir(dir.path()),
            short_term_read_only: true,
            ..MemoryConfig::default()
        },
        ClockMode::manual_at(2),
    )
    .expect("read-only open");
    assert_eq!(read_only.short_term_chunks().expect("chunks").len(), 1);
    let error = read_only.enqueue(&[b"nope"], 2).expect_err("read-only");
    assert_eq!(error.code(), "facade.invalid");
    assert_eq!(error.layer(), Layer::ShortTerm);
}

// ---------------------------------------------------------------- observability

#[test]
fn health_reports_storage_and_recovery() {
    let volatile = volatile();
    let health = volatile.health();
    assert_eq!(health.storage, "volatile");
    assert!(health.durable_handles_usable);
    assert!(!health.version.is_empty());
    assert!(health.paths.is_empty());
    let json = memory_systems::render::health(&health).render();
    assert!(json.contains("\"status\":\"ok\""));
}

#[test]
fn stats_agree_across_layers() {
    let mut system = volatile();
    system.sense(&Stimulus::new(Sense::Iconic, b"x", 1)).expect("register");
    system.pulse().expect("pulse");
    system.speak(&[b"w"], 100_000_000, 1).expect("speak");
    system.remember_semantic(b"k", b"v", None).expect("store");
    let stats = system.stats();
    assert_eq!(stats.sensory.total_registered(), 1);
    assert_eq!(stats.short_term.len, 1);
    assert_eq!(stats.working.admissions, 1);
    assert_eq!(stats.long_term.explicit_stores, 1);
    let json = memory_systems::render::stats(&stats).render();
    assert!(json.contains("\"short_term\":{"));
}

#[test]
fn engine_errors_are_normalised() {
    let mut system = volatile();
    // Short-term: unknown identity.
    let error = system.rehearse(9_999).expect_err("unknown chunk");
    assert_eq!(error.code(), "stm.not_found");
    assert_eq!(error.layer(), Layer::ShortTerm);

    // Working memory: unknown identity.
    let error = system.rehearse_item(9_999).expect_err("unknown item");
    assert_eq!(error.code(), "wm.not_found");
    assert_eq!(error.layer(), Layer::Working);

    // Long-term: review of an absent record.
    let error = system.review(ExplicitKind::Semantic, b"absent", None).expect_err("absent record");
    assert_eq!(error.code(), "ltm.not_found");
    assert_eq!(error.layer(), Layer::LongTerm);

    // Façade: unknown short-term chunk promotion target.
    let error = system.promote_chunk(1, WorkingModality::Visual, 0).expect_err("absent chunk");
    assert!(matches!(error, MemoryError::NotFound { .. }));
}

#[test]
fn layer_names_and_file_extensions_round_trip() {
    for layer in Layer::ALL {
        assert_eq!(Layer::from_name(layer.name()), Some(layer));
        assert_eq!(layer.name().parse::<Layer>().expect("parse"), layer);
        let extension = layer.file_extension().expect("every layer has a format");
        assert!(!extension.is_empty());
        assert_eq!(layer.index(), Layer::ALL.iter().position(|other| *other == layer).unwrap());
    }
    assert_eq!(Layer::from_name("nope"), None);
    assert!(matches!("nope".parse::<Layer>(), Err(memory_systems::ParseLayerError(_))));
}

#[test]
fn zero_argument_accessors_answer_without_opening_a_store() {
    let mut system = volatile();
    system.sense(&Stimulus::new(Sense::Echoic, b"tone", 1)).expect("register");
    system.pulse().expect("pulse");
    system.speak(&[b"word"], 100_000_000, 0).expect("speak");
    system.remember_semantic(b"fact", b"1", None).expect("store");

    // read-only engine handles: below the DTOs, above the format
    assert!(system.sensory_engine().now().as_nanos() <= system.now_ns());
    assert_eq!(system.short_term_engine().len(), 1);
    assert_eq!(system.working_engine().items(working_memory::Modality::Phonological).count(), 1);
    assert!(system.long_term_engine().explicit_len() >= 1);

    // byte-exact reads that the reports do not carry
    let item = system.working_items(WorkingModality::Phonological)[0].id;
    assert_eq!(
        system.working_item(WorkingModality::Phonological, item).map(|i| i.atoms),
        Some(vec![b"word".to_vec()])
    );
    assert!(system.working_item(WorkingModality::Visual, item).is_none());
    assert_eq!(system.bindings().len(), 0);
    assert!(system.executive().focus.is_none());
    assert!(system
        .working_engine()
        .retention(working_memory::ItemId(item), system.now_ns())
        .is_ok());

    // procedural / priming / conditioning records exist only after use
    assert!(system.procedure(b"never").expect("read").is_none());
    assert!(system.priming(b"never").expect("read").is_none());
    assert!(system.conditioning(b"never").expect("read").is_none());

    // scan queries are inspectable before and after execution
    let query = ScanQuery::range(b"a".to_vec(), b"zzz".to_vec(), 10);
    let rendered = memory_systems::render::scan_query(&query).render();
    assert!(rendered.contains("\"start_hex\":\"61\""));
    assert_eq!(system.scan(ExplicitKind::Semantic, &query).expect("scan").len(), 1);
    assert_eq!(system.records(ExplicitKind::Semantic, 10).len(), 1);

    // introspection of the open configuration
    assert!(!system.is_persistent());
    assert!(system.store_paths().is_empty());
    assert!(system.persistence().dir_path().is_none());
    assert!(system.attention().transfer_to_short_term);
    assert_eq!(system.clock().now_ns(), system.now_ns());
}

#[test]
fn inspect_helpers_reach_engine_detail_without_mutation() {
    let mut system = volatile();
    system.remember_semantic(b"agent/lang", b"rust", Some(1_000)).expect("store");
    let records = system.inspect_long_term(|memory| memory.explicit_len());
    assert!(records >= 1);
    let bindings = system.inspect_working(|memory| memory.bindings().count());
    assert_eq!(bindings, 0);
}

#[test]
fn call_bookkeeping_is_monotone_per_layer() {
    use memory_systems::HighWater;
    let mut marks = HighWater::default();
    assert_eq!(marks.latest(), 0);
    marks.advance(Layer::Sensory, 500);
    marks.advance(Layer::LongTerm, 900);
    assert_eq!(marks.get(Layer::Sensory), 500);
    assert_eq!(marks.get(Layer::LongTerm), 900);
    assert_eq!(marks.latest(), 900);
    marks.advance(Layer::Sensory, 100); // never rewinds
    assert_eq!(marks.get(Layer::Sensory), 500);
    marks.advance(Layer::Working, 100);
    assert_eq!(marks.get(Layer::Working), 100);
    let call = memory_systems::Call::at(400);
    assert_eq!(call.now_ns(), 400);
    assert_eq!(call.for_layer(Layer::Sensory, &marks.0), 500);
    assert_eq!(call.for_layer(Layer::Working, &marks.0), 400);
}

#[test]
fn persistence_policies_name_their_paths_and_durability() {
    use memory_systems::{Persistence, StoreDurability};

    let volatile = Persistence::Volatile;
    assert!(!volatile.is_persistent());
    assert!(volatile.dir_path().is_none());
    assert!(volatile.path(Layer::Sensory).is_none());
    assert_eq!(volatile.durability(), StoreDurability::Cached);

    let cached = Persistence::dir("/tmp/agent");
    assert!(cached.is_persistent());
    assert_eq!(cached.dir_path().map(|p| p.to_str().unwrap()), Some("/tmp/agent"));
    assert_eq!(cached.durability(), StoreDurability::Cached);
    assert!(cached.path(Layer::LongTerm).unwrap().ends_with("memory.ltm"));
    assert!(cached.path(Layer::Sensory).unwrap().ends_with("memory.smem"));
    assert!(cached.path(Layer::ShortTerm).unwrap().ends_with("memory.stmem"));
    assert!(cached.path(Layer::Working).unwrap().ends_with("memory.wmem"));

    let strict = Persistence::dir_every_write("/tmp/agent");
    assert_eq!(strict.durability(), StoreDurability::EveryWrite);
    assert_eq!(
        strict.sensory_durability(),
        sensory_memory::Durability::EveryWrite,
        "the strict policy maps onto the engine's sync-per-write mode"
    );
    assert_eq!(cached.sensory_durability(), sensory_memory::Durability::Buffered);
}

#[test]
fn the_fifo_head_can_be_inspected_without_being_removed() {
    let mut system = volatile();
    assert!(system.short_term_peek().expect("peek").is_none());
    let first = system.enqueue(&[b"one"], 0).expect("enqueue");
    let second = system.enqueue(&[b"two"], 1).expect("enqueue");
    let head = system.short_term_peek().expect("peek").expect("head");
    assert_eq!(head.id, first);
    assert_eq!(head.fifo_index, 0);
    // Peeking neither removes nor advances anything.
    assert_eq!(system.short_term_chunks().expect("chunks").len(), 2);
    assert_eq!(system.dequeue().expect("dequeue").map(|c| c.id), Some(first));
    assert_eq!(system.short_term_peek().expect("peek").map(|c| c.id), Some(second));
}
