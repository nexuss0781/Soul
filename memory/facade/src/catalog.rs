//! The capability manifest: the single, machine-readable map of the API space.
//!
//! Every capability the façade exposes is described here by a stable
//! [`Operation`] identifier, the [`Layer`] it belongs to, its kind
//! (constructor / read / write / durable / admin), the full surface it can be
//! reached through (Rust method, C ABI symbol, CLI subcommand), its cost class
//! and its durability semantics.
//!
//! This is not decoration. It is the registry from which the following are
//! generated, so that they can never drift apart:
//!
//! * `Documentation/openapi.json` — an OpenAPI 3.1 description of the same
//!   operations (feature `api-docs`), for hosts that speak HTTP/JSON;
//! * `memctl catalog` — the CLI's own listing and its `--json` form;
//! * the integration tests, which assert that the registry, the Rust surface
//!   and the CLI surface agree.
//!
//! If an operation is missing, it does not exist; if it exists, it is here.

use crate::layer::Layer;

/// What an operation does to state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationKind {
    /// Creates or opens memory. Never mutates cognitive content.
    Lifecycle,
    /// Pure observation; never mutates and never advances a clock.
    Read,
    /// Mutates volatile state (RAM) only.
    Write,
    /// Mutates and durably commits (working and long-term layers).
    DurableWrite,
    /// Maintenance: commit, checkpoint, flush, consolidation.
    Maintenance,
    /// Destructive administration (forget, clear, reset).
    Admin,
}

impl OperationKind {
    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lifecycle => "lifecycle",
            Self::Read => "read",
            Self::Write => "write",
            Self::DurableWrite => "durable_write",
            Self::Maintenance => "maintenance",
            Self::Admin => "admin",
        }
    }

    /// Whether the operation can change bytes on disk.
    pub const fn touches_disk(self) -> bool {
        matches!(self, Self::DurableWrite | Self::Maintenance)
    }
}

/// How far an operation's effect survives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Effect exists only while the process lives.
    Volatile,
    /// Effect reaches the operating system and survives a process crash.
    ProcessCrash,
    /// Effect survives power loss (the subsystem synced it before returning).
    PowerLoss,
}

impl Durability {
    /// Stable lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Volatile => "volatile",
            Self::ProcessCrash => "process-crash",
            Self::PowerLoss => "power-loss",
        }
    }
}

/// Cost class of an operation on the shipped engines.
///
/// These are the guarantees the papers prove and the implementations measure;
/// the façade never adds asymptotic cost of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cost {
    /// `O(1)` — bounded work independent of history.
    Constant,
    /// `O(log n)` — ordered lookup in a balanced tree.
    Logarithmic,
    /// `O(C)` over one bounded capacity (`C` is a constant of the model).
    BoundedCapacity,
    /// Proportional to the caller's own request (bytes or item count).
    RequestSized,
}

impl Cost {
    /// Stable short name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Constant => "O(1)",
            Self::Logarithmic => "O(log n)",
            Self::BoundedCapacity => "O(C)",
            Self::RequestSized => "O(request)",
        }
    }
}

/// Where an operation can be reached from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Surfaces {
    /// Name of the Rust method on [`crate::MemorySystems`], when exposed there.
    pub rust: Option<&'static str>,
    /// Names of the shipped C ABI functions, when the subsystem ships one.
    pub ffi: &'static [&'static str],
    /// `memctl` subcommand, when one exists.
    pub cli: Option<&'static str>,
    /// HTTP method and path in the generated OpenAPI description.
    pub http: Option<(&'static str, &'static str)>,
}

/// One capability of the API space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operation {
    /// Stable dotted identifier, e.g. `long_term.retrieve`.
    pub id: &'static str,
    /// Owning layer.
    pub layer: Layer,
    /// One-line description, also used as the OpenAPI summary.
    pub summary: &'static str,
    /// Kind of effect.
    pub kind: OperationKind,
    /// Durability of the effect.
    pub durability: Durability,
    /// Cost class.
    pub cost: Cost,
    /// Reachable surfaces.
    pub surfaces: Surfaces,
}

const NO_FFI: &[&str] = &[];

macro_rules! op {
    ($id:literal, $layer:ident, $summary:literal, $kind:ident, $dur:ident, $cost:ident, $rust:expr, $ffi:expr, $cli:expr, $http:expr) => {
        Operation {
            id: $id,
            layer: Layer::$layer,
            summary: $summary,
            kind: OperationKind::$kind,
            durability: Durability::$dur,
            cost: Cost::$cost,
            surfaces: Surfaces { rust: $rust, ffi: $ffi, cli: $cli, http: $http },
        }
    };
}

/// The complete registry. Order is the pipeline order of `Documentation/`.
pub const OPERATIONS: &[Operation] = &[
    // ------------------------------------------------------------ sensory
    op!(
        "sensory.open",
        Sensory,
        "Open or create a .smem sensory system (volatile, cached-durability or fully durable)",
        Lifecycle,
        PowerLoss,
        Constant,
        Some("open"),
        NO_FFI,
        Some("inspect"),
        Some(("post", "/sensory/open"))
    ),
    op!(
        "sensory.register",
        Sensory,
        "Register one stimulus in a modality (O(1) ring write with exponential decay)",
        Write,
        ProcessCrash,
        Constant,
        Some("sense"),
        NO_FFI,
        Some("sense"),
        Some(("post", "/sensory/register"))
    ),
    op!(
        "sensory.get",
        Sensory,
        "Read the k-th most recent retrievable trace of a modality, O(1)",
        Read,
        Volatile,
        Constant,
        Some("last_trace"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/sensory/traces/{modality}/{index}"))
    ),
    op!(
        "sensory.retrievable",
        Sensory,
        "List all currently retrievable traces of a modality, newest first",
        Read,
        Volatile,
        BoundedCapacity,
        Some("retrievable"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/sensory/traces/{modality}"))
    ),
    op!(
        "sensory.snapshot",
        Sensory,
        "Whole-system report: every retrievable trace of every modality at one instant",
        Read,
        Volatile,
        BoundedCapacity,
        Some("snapshot"),
        NO_FFI,
        None,
        Some(("get", "/sensory/snapshot"))
    ),
    op!(
        "sensory.attend",
        Sensory,
        "Attentional selection of the most salient traces, optionally marking them attended",
        Write,
        ProcessCrash,
        BoundedCapacity,
        Some("attend"),
        NO_FFI,
        Some("attend"),
        Some(("post", "/sensory/attend"))
    ),
    op!(
        "sensory.forget",
        Sensory,
        "Erase one trace by id, or every decayed trace",
        Admin,
        ProcessCrash,
        Constant,
        Some("forget_trace"),
        NO_FFI,
        None,
        Some(("delete", "/sensory/traces/{modality}"))
    ),
    op!(
        "sensory.stats",
        Sensory,
        "Operational counters and per-modality occupancy",
        Read,
        Volatile,
        BoundedCapacity,
        Some("stats"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/sensory/stats"))
    ),
    op!(
        "sensory.flush",
        Sensory,
        "Force all written traces to stable storage",
        Maintenance,
        PowerLoss,
        RequestSized,
        Some("flush"),
        NO_FFI,
        None,
        Some(("post", "/sensory/flush"))
    ),
    // ------------------------------------------------------------ short-term
    op!(
        "short_term.open",
        ShortTerm,
        "Open or create a .stmem short-term store (single-bank cache or double-bank committed)",
        Lifecycle,
        PowerLoss,
        Constant,
        Some("open"),
        NO_FFI,
        Some("inspect"),
        Some(("post", "/short-term/open"))
    ),
    op!(
        "short_term.enqueue",
        ShortTerm,
        "Bind 1..=max_items raw items into one chunk and enqueue it (O(1) FIFO)",
        Write,
        ProcessCrash,
        Constant,
        Some("enqueue"),
        NO_FFI,
        Some("enqueue"),
        Some(("post", "/short-term/chunks"))
    ),
    op!(
        "short_term.dequeue",
        ShortTerm,
        "Remove and return the oldest chunk (FIFO head)",
        Admin,
        ProcessCrash,
        Constant,
        Some("dequeue"),
        NO_FFI,
        None,
        Some(("delete", "/short-term/chunks/head"))
    ),
    op!(
        "short_term.peek",
        ShortTerm,
        "Peek at the oldest or newest chunk, or at one FIFO index, without removing it",
        Read,
        Volatile,
        Constant,
        Some("short_term_peek"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/short-term/chunks"))
    ),
    op!(
        "short_term.inspect",
        ShortTerm,
        "Full timing, interference and retention status of resident chunks",
        Read,
        Volatile,
        BoundedCapacity,
        Some("short_term_chunks"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/short-term/status"))
    ),
    op!(
        "short_term.rehearse",
        ShortTerm,
        "Explicit maintenance rehearsal: reset the decay clock and interference baseline",
        Write,
        ProcessCrash,
        Constant,
        Some("rehearse"),
        NO_FFI,
        Some("rehearse"),
        Some(("post", "/short-term/rehearse"))
    ),
    op!(
        "short_term.distract",
        ShortTerm,
        "Record external distractor exposures without enqueuing chunks (interference)",
        Write,
        ProcessCrash,
        Constant,
        Some("record_distractors"),
        NO_FFI,
        None,
        Some(("post", "/short-term/distractors"))
    ),
    op!(
        "short_term.recall",
        ShortTerm,
        "Recall every resident chunk whose retention is at or above a threshold",
        Read,
        Volatile,
        BoundedCapacity,
        Some("recall_short_term"),
        NO_FFI,
        Some("recall-chunks"),
        Some(("get", "/short-term/recall"))
    ),
    op!(
        "short_term.transfer",
        ShortTerm,
        "Threshold-gated, non-destructive readout into a downstream sink",
        Read,
        Volatile,
        BoundedCapacity,
        Some("transfer_recall"),
        NO_FFI,
        None,
        Some(("post", "/short-term/transfer"))
    ),
    op!(
        "short_term.commit",
        ShortTerm,
        "Commit the RAM state as the next .stmem generation (alternating bank + sync)",
        DurableWrite,
        PowerLoss,
        RequestSized,
        Some("commit"),
        NO_FFI,
        Some("commit"),
        Some(("post", "/short-term/commit"))
    ),
    op!(
        "short_term.stats",
        ShortTerm,
        "Telemetry counters, occupancy and encoded bytes",
        Read,
        Volatile,
        BoundedCapacity,
        Some("stats"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/short-term/stats"))
    ),
    op!(
        "short_term.clear",
        ShortTerm,
        "Remove every resident chunk while preserving identity lineage",
        Admin,
        ProcessCrash,
        Constant,
        Some("clear_short_term"),
        NO_FFI,
        None,
        Some(("delete", "/short-term/chunks"))
    ),
    // ------------------------------------------------------------ working
    op!(
        "working.open",
        Working,
        "Open or create a .wmem working-memory store (or work in RAM only)",
        Lifecycle,
        PowerLoss,
        Constant,
        Some("open"),
        NO_FFI,
        Some("inspect"),
        Some(("post", "/working/open"))
    ),
    op!(
        "working.speak",
        Working,
        "Admit one phonological chunk with an articulation budget (two-second window)",
        Write,
        ProcessCrash,
        Constant,
        Some("speak"),
        NO_FFI,
        Some("speak"),
        Some(("post", "/working/phonological"))
    ),
    op!(
        "working.observe",
        Working,
        "Admit one visual integrated feature bundle",
        Write,
        ProcessCrash,
        Constant,
        Some("observe_visual"),
        NO_FFI,
        Some("observe-visual"),
        Some(("post", "/working/visual"))
    ),
    op!(
        "working.rehearse",
        Working,
        "Rehearse a resident phonological item, resetting its two-second window",
        Write,
        ProcessCrash,
        Constant,
        Some("rehearse"),
        NO_FFI,
        Some("rehearse"),
        Some(("post", "/working/rehearse"))
    ),
    op!(
        "working.manipulate",
        Working,
        "Bounded, allocation-free transformation (reverse, rotate, swap) without rehearsal",
        Write,
        ProcessCrash,
        Constant,
        Some("manipulate"),
        NO_FFI,
        None,
        Some(("post", "/working/manipulate"))
    ),
    op!(
        "working.bind",
        Working,
        "Bind live phonological/visual items and/or an opaque long-term token into an episode",
        Write,
        ProcessCrash,
        Constant,
        Some("bind"),
        NO_FFI,
        Some("bind"),
        Some(("post", "/working/bindings"))
    ),
    op!(
        "working.unbind",
        Working,
        "Remove an episodic record without touching its sources",
        Write,
        ProcessCrash,
        Constant,
        Some("unbind"),
        NO_FFI,
        None,
        Some(("delete", "/working/bindings/{id}"))
    ),
    op!(
        "working.focus",
        Working,
        "Switch the executive focus, or coordinate two disjoint modalities",
        Write,
        ProcessCrash,
        Constant,
        Some("focus"),
        NO_FFI,
        Some("focus"),
        Some(("post", "/working/focus"))
    ),
    op!(
        "working.inhibit",
        Working,
        "Inhibit or release writes in a modality (the episodic buffer can be inhibited too)",
        Write,
        ProcessCrash,
        Constant,
        Some("inhibit"),
        NO_FFI,
        None,
        Some(("post", "/working/inhibit"))
    ),
    op!(
        "working.items",
        Working,
        "List resident items of a modality, or one item by id, with retained content and provenance",
        Read,
        Volatile,
        BoundedCapacity,
        Some("working_items"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/working/items"))
    ),
    op!(
        "working.executive",
        Working,
        "Read the executive registers: focus, coordinated partner and inhibition masks",
        Read,
        Volatile,
        Constant,
        Some("executive"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/working/executive"))
    ),
    op!(
        "working.retention",
        Working,
        "Phonological retention exp(-elapsed / 2s) of a resident item",
        Read,
        Volatile,
        Constant,
        Some("retention"),
        NO_FFI,
        None,
        Some(("get", "/working/retention/{id}"))
    ),
    op!(
        "working.commit",
        Working,
        "Every working-memory mutation is one durable .wmem transaction (private candidate + bank swap); commit reports the generation",
        DurableWrite,
        PowerLoss,
        RequestSized,
        Some("commit"),
        NO_FFI,
        Some("commit"),
        Some(("post", "/working/commit"))
    ),
    op!(
        "working.stats",
        Working,
        "Telemetry counters of the working-memory engine",
        Read,
        Volatile,
        BoundedCapacity,
        Some("stats"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/working/stats"))
    ),
    // ------------------------------------------------------------ long-term
    op!(
        "long_term.open",
        LongTerm,
        "Open or create a .ltm long-term store (append log with torn-tail recovery)",
        Lifecycle,
        PowerLoss,
        Constant,
        Some("open"),
        NO_FFI,
        Some("inspect"),
        Some(("post", "/long-term/open"))
    ),
    op!(
        "long_term.store_episodic",
        LongTerm,
        "Store an episodic record (personal event bound to time and context)",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("remember_episodic"),
        NO_FFI,
        Some("remember"),
        Some(("put", "/long-term/episodic/{key}"))
    ),
    op!(
        "long_term.store_semantic",
        LongTerm,
        "Store a semantic record (general fact, context-free)",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("remember_semantic"),
        NO_FFI,
        Some("remember"),
        Some(("put", "/long-term/semantic/{key}"))
    ),
    op!(
        "long_term.retrieve",
        LongTerm,
        "Retrieve one explicit record by key, with its power-law retention score",
        Read,
        Volatile,
        Logarithmic,
        Some("recall"),
        NO_FFI,
        Some("recall"),
        Some(("get", "/long-term/{kind}/{key}"))
    ),
    op!(
        "long_term.review",
        LongTerm,
        "Review a record: reset the forgetting clock and shrink the decay exponent (spacing effect)",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("review"),
        NO_FFI,
        Some("review"),
        Some(("post", "/long-term/{kind}/{key}/review"))
    ),
    op!(
        "long_term.forget",
        LongTerm,
        "Forget one explicit record (idempotent); re-storing the key starts fresh",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("forget"),
        NO_FFI,
        Some("forget"),
        Some(("delete", "/long-term/{kind}/{key}"))
    ),
    op!(
        "long_term.range",
        LongTerm,
        "Ordered key-range or prefix scan over an explicit store (contiguous BTree range)",
        Read,
        Volatile,
        Logarithmic,
        Some("scan"),
        NO_FFI,
        Some("scan"),
        Some(("get", "/long-term/{kind}"))
    ),
    op!(
        "long_term.consolidate",
        LongTerm,
        "Bounded systems consolidation: promote labile records older than seven days",
        Maintenance,
        PowerLoss,
        BoundedCapacity,
        Some("consolidate"),
        NO_FFI,
        Some("consolidate"),
        Some(("post", "/long-term/consolidate"))
    ),
    op!(
        "long_term.practice",
        LongTerm,
        "One procedural practice repetition (power law of practice)",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("practice"),
        NO_FFI,
        Some("practice"),
        Some(("post", "/long-term/procedural/{key}/practice"))
    ),
    op!(
        "long_term.expose",
        LongTerm,
        "One priming exposure: facilitation that later subtracts 50 ms from retrieval",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("expose"),
        NO_FFI,
        Some("expose"),
        Some(("post", "/long-term/priming/{key}/expose"))
    ),
    op!(
        "long_term.condition",
        LongTerm,
        "One Rescorla–Wagner conditioning trial on a conditioned stimulus",
        DurableWrite,
        PowerLoss,
        Logarithmic,
        Some("condition"),
        NO_FFI,
        Some("condition"),
        Some(("post", "/long-term/conditioning/{key}/trial"))
    ),
    op!(
        "long_term.implicit",
        LongTerm,
        "Read procedural, priming or conditioning records, including facilitated latency",
        Read,
        Volatile,
        Logarithmic,
        Some("procedure"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/long-term/implicit/{kind}/{key}"))
    ),
    op!(
        "long_term.retention",
        LongTerm,
        "Power-law retention score R=(1+elapsed_days)^-c of one record without reading it",
        Read,
        Volatile,
        Logarithmic,
        Some("retention_long_term"),
        NO_FFI,
        None,
        Some(("get", "/long-term/{kind}/{key}/retention"))
    ),
    op!(
        "long_term.commit",
        LongTerm,
        "Every long-term mutation is one durable .ltm transaction (a checksummed delta batch); commit reports the generation",
        DurableWrite,
        PowerLoss,
        RequestSized,
        Some("commit"),
        NO_FFI,
        Some("commit"),
        Some(("post", "/long-term/commit"))
    ),
    op!(
        "long_term.checkpoint",
        LongTerm,
        "Compact the append log into a snapshot via temp file and atomic rename",
        Maintenance,
        PowerLoss,
        RequestSized,
        Some("checkpoint"),
        NO_FFI,
        Some("checkpoint"),
        Some(("post", "/long-term/checkpoint"))
    ),
    op!(
        "long_term.stats",
        LongTerm,
        "Counters per subsystem, store sizes and the durable generation",
        Read,
        Volatile,
        BoundedCapacity,
        Some("stats"),
        NO_FFI,
        Some("inspect"),
        Some(("get", "/long-term/stats"))
    ),
    // ------------------------------------------------------------ pipeline (façade only)
    op!(
        "pipeline.promote_chunk",
        Working,
        "Promote one resident short-term chunk into working memory (short-term → working bridge)",
        Write,
        ProcessCrash,
        Constant,
        Some("promote_chunk"),
        NO_FFI,
        None,
        Some(("post", "/pipeline/promote-chunk"))
    ),
    op!(
        "pipeline.promote",
        Working,
        "Advance the perceptual pipeline one step (sensory attention → STM → working memory)",
        Write,
        ProcessCrash,
        BoundedCapacity,
        Some("pulse"),
        NO_FFI,
        Some("pulse"),
        Some(("post", "/pipeline/promote"))
    ),
    op!(
        "pipeline.consolidate",
        LongTerm,
        "Consolidate working-memory episodes into durable long-term episodic memory",
        DurableWrite,
        PowerLoss,
        RequestSized,
        Some("consolidate_episodes"),
        NO_FFI,
        Some("consolidate"),
        Some(("post", "/pipeline/consolidate"))
    ),
    op!(
        "pipeline.observe",
        Sensory,
        "One-call ingestion: sense → attend → short-term → working memory",
        Write,
        ProcessCrash,
        BoundedCapacity,
        Some("observe"),
        NO_FFI,
        Some("observe"),
        Some(("post", "/pipeline/observe"))
    ),
    op!(
        "system.health",
        Sensory,
        "Version, store paths, recovery reports, durability and per-layer counters for monitoring",
        Read,
        Volatile,
        BoundedCapacity,
        Some("health"),
        NO_FFI,
        Some("health"),
        Some(("get", "/health"))
    ),
    op!(
        "system.catalog",
        Sensory,
        "This registry, as data: every operation, layer, cost and reachable surface",
        Read,
        Volatile,
        BoundedCapacity,
        Some("catalog"),
        NO_FFI,
        Some("catalog"),
        Some(("get", "/catalog"))
    ),
];

/// Looks up an operation by its stable id.
pub fn operation(id: &str) -> Option<&'static Operation> {
    OPERATIONS.iter().find(|op| op.id == id)
}

/// Every operation of one layer, in registry order.
pub fn operations_of(layer: Layer) -> impl Iterator<Item = &'static Operation> {
    OPERATIONS.iter().filter(move |op| op.layer == layer)
}
