//! Frozen teacher tool-schema dispatch. The catalog is a checked-in training
//! target; this adapter is the only JSON-facing route into `UnifiedAgent`.

use std::path::Path;

use crate::memory::{Actor, Episode, FLAG_PASSIVE, FLAG_PROBE, hex_decode, hex_encode};

use super::agent::{LessonToolStep, StepReport, UnifiedAgent};
use super::error::{AgentError, AgentResult};
use super::metacognition::Metacognition;

/// The JSON schema catalog shipped to structured-tool callers.
pub const TOOL_CATALOG: &str = include_str!("tool-catalog.json");

/// Invoke one catalogued tool as `actor`. Arguments and result use JSON text;
/// all calls pass the runtime permission check before arguments are interpreted.
pub fn dispatch(agent: &mut UnifiedAgent, actor: Actor, tool: &str, arguments: &str) -> String {
    match agent.authorize(actor, tool) {
        Ok(()) => {}
        Err(error) => {
            if matches!(error, AgentError::Permission { .. }) {
                let _ = agent.journal_denial(actor, tool, &error);
            }
            return error_json(&error, actor, tool, last_op_id(agent));
        }
    }
    let args = match JsonParser::new(arguments).parse() {
        Ok(Json::Object(fields)) => Json::Object(fields),
        _ => {
            return error_json(
                &AgentError::Model("invalid tool arguments".into()),
                actor,
                tool,
                last_op_id(agent),
            );
        }
    };
    if validate_argument_keys(tool, &args).is_err() {
        let error = if matches!(tool, "perceive_text" | "observe_passive")
            && args
                .get("bytes")
                .and_then(Json::array)
                .is_some_and(|bytes| bytes.len() > 64)
        {
            AgentError::Model("text perception: sample exceeds capacity".into())
        } else {
            AgentError::Model("invalid tool arguments".into())
        };
        return error_json(&error, actor, tool, last_op_id(agent));
    }
    match dispatch_inner(agent, actor, tool, &args) {
        Ok(value) => value.render(),
        Err(error) => error_json(&error, actor, tool, last_op_id(agent)),
    }
}

fn validate_argument_keys(tool: &str, args: &Json) -> Result<(), ()> {
    let catalog = JsonParser::new(TOOL_CATALOG).parse()?;
    let entry = catalog
        .array()
        .ok_or(())?
        .iter()
        .find(|entry| entry.get("name").and_then(Json::as_str) == Some(tool))
        .ok_or(())?;
    validate_schema(args, entry.get("parameters").ok_or(())?)
}

fn validate_schema(value: &Json, schema: &Json) -> Result<(), ()> {
    let matches_type = |kind: &str| match kind {
        "object" => matches!(value, Json::Object(_)),
        "array" => matches!(value, Json::Array(_)),
        "string" => matches!(value, Json::String(_)),
        "integer" => matches!(value, Json::Integer(_)),
        "number" => matches!(value, Json::Integer(_) | Json::Float(_)),
        "boolean" => matches!(value, Json::Bool(_)),
        "null" => matches!(value, Json::Null),
        _ => false,
    };
    if let Some(kind) = schema.get("type") {
        let valid = if let Some(kind) = kind.as_str() {
            matches_type(kind)
        } else if let Some(kinds) = kind.array() {
            kinds.iter().filter_map(Json::as_str).any(matches_type)
        } else {
            false
        };
        if !valid {
            return Err(());
        }
    }
    if schema
        .get("enum")
        .and_then(Json::array)
        .is_some_and(|values| !values.contains(value))
    {
        return Err(());
    }
    if let Json::Object(fields) = value {
        let properties = schema.get("properties").and_then(Json::object);
        if schema.get("additionalProperties").and_then(Json::as_bool) == Some(false) {
            let properties = properties.ok_or(())?;
            if fields
                .iter()
                .any(|(key, _)| !properties.iter().any(|(name, _)| name == key))
            {
                return Err(());
            }
        }
        if let Some(required) = schema.get("required").and_then(Json::array)
            && required
                .iter()
                .filter_map(Json::as_str)
                .any(|key| value.get(key).is_none())
        {
            return Err(());
        }
        if let Some(properties) = properties {
            for (key, field) in fields {
                let child = properties
                    .iter()
                    .find(|(name, _)| name == key)
                    .map(|(_, schema)| schema)
                    .ok_or(())?;
                validate_schema(field, child)?;
            }
        }
    }
    if let Json::Array(values) = value {
        if schema
            .get("minItems")
            .and_then(Json::as_u64)
            .is_some_and(|n| values.len() < n as usize)
            || schema
                .get("maxItems")
                .and_then(Json::as_u64)
                .is_some_and(|n| values.len() > n as usize)
        {
            return Err(());
        }
        if let Some(item_schema) = schema.get("items") {
            for item in values {
                validate_schema(item, item_schema)?;
            }
        }
    }
    if let Some(number) = value.as_i64()
        && (schema
            .get("minimum")
            .and_then(Json::as_i64)
            .is_some_and(|n| number < n)
            || schema
                .get("maximum")
                .and_then(Json::as_i64)
                .is_some_and(|n| number > n))
    {
        return Err(());
    }
    if let Some(text) = value.as_str()
        && schema
            .get("maxLength")
            .and_then(Json::as_u64)
            .is_some_and(|n| text.chars().count() > n as usize)
    {
        return Err(());
    }
    Ok(())
}

fn dispatch_inner(
    agent: &mut UnifiedAgent,
    actor: Actor,
    tool: &str,
    args: &Json,
) -> AgentResult<Json> {
    let get = |key: &str| args.get(key);
    match tool {
        "perceive_text" => {
            let bytes = bytes(get("bytes"))?;
            let p = agent.perceive_text(&bytes, actor)?;
            Ok(object([
                ("symbol", num(p.symbol as i64)),
                ("novel", Json::Bool(p.novel)),
                ("exposures", num(p.exposures as i64)),
            ]))
        }
        "observe_passive" => {
            let bytes = bytes(get("bytes"))?;
            let p = agent.observe_passive(&bytes, actor)?;
            Ok(object([
                ("symbol", num(p.symbol as i64)),
                ("novel", Json::Bool(p.novel)),
                ("surprise", float(p.surprise)),
                ("predicted_next", num(p.predicted_next as i64)),
                ("correct", Json::Bool(p.correct)),
            ]))
        }
        "run_lesson" => {
            let inputs = get("steps")
                .and_then(Json::array)
                .ok_or_else(invalid_arguments)?;
            if inputs.len() > 256 {
                return Err(invalid_arguments());
            }
            let mut steps = Vec::with_capacity(inputs.len());
            for input in inputs {
                let stage = integer(input.get("stage"))?;
                let context = integer(input.get("context"))?;
                let observation = integer(input.get("observation"))?;
                let world_outcome = integer(input.get("world_outcome"))?;
                let teacher_signal = integer(input.get("teacher_signal"))?;
                steps.push(LessonToolStep {
                    stage: u8::try_from(stage).map_err(|_| invalid_arguments())?,
                    context: u32::try_from(context).map_err(|_| invalid_arguments())?,
                    observation: u16::try_from(observation).map_err(|_| invalid_arguments())?,
                    world_outcome: u16::try_from(world_outcome).map_err(|_| invalid_arguments())?,
                    teacher_signal: i16::try_from(teacher_signal)
                        .map_err(|_| invalid_arguments())?,
                });
            }
            let outcome = agent.run_lesson_steps(&steps, actor)?;
            let keys = outcome
                .episodes
                .iter()
                .map(|key| Json::String(hex_encode(key)))
                .collect();
            Ok(object([
                ("episode_keys", Json::Array(keys)),
                (
                    "affect_summary",
                    object([
                        ("expected_precision", float(agent.affect().expected)),
                        ("inferred_precision", float(agent.affect().inferred)),
                    ]),
                ),
                (
                    "trial",
                    num(outcome.steps.last().map_or(0, |s| s.trial) as i64),
                ),
            ]))
        }
        "signal_teacher" => {
            let comfort = integer(get("comfort"))? as i16;
            let episode = if let Some(key) = get("episode_key").and_then(Json::as_str) {
                agent
                    .recall_by_key(&resolve_key(key)?, actor)?
                    .ok_or_else(|| AgentError::RestoreMismatch {
                        detail: "unknown episode".into(),
                    })?
            } else {
                let mut candidates = Vec::new();
                for stage in 0..=1 {
                    candidates.extend(agent.recall_recent(stage, 256, Actor::Baby)?);
                }
                candidates
                    .into_iter()
                    .filter(|episode| episode.flags & (FLAG_PASSIVE | FLAG_PROBE) == 0)
                    .max_by_key(|episode| episode.at_ns)
                    .ok_or_else(|| AgentError::RestoreMismatch {
                        detail: "no pending step".into(),
                    })?
            };
            let report = report_from_episode(&episode);
            let applied = agent.signal_teacher(comfort, &report)?;
            let _ = applied;
            Ok(object([
                ("accepted", Json::Bool(true)),
                ("op_id", num(last_op_id(agent) as i64)),
            ]))
        }
        "request_probe" => {
            let count = integer(get("count"))?.clamp(1, 256) as u32;
            let stage = integer(get("stage"))?.clamp(0, 255) as u8;
            let baseline_rates = agent.probe_reference_profile();
            if baseline_rates.iter().sum::<f64>() <= 0.0 {
                return Err(AgentError::RestoreMismatch {
                    detail: "no baseline probe block".into(),
                });
            }
            let taught_action = agent
                .memory()
                .all_episodes()
                .into_iter()
                .filter(|episode| episode.teacher_signal == 1)
                .max_by_key(|episode| episode.at_ns)
                .map(|episode| episode.action)
                .ok_or_else(|| AgentError::RestoreMismatch {
                    detail: "no baseline comforted action".into(),
                })?;
            let probe = agent.request_probe(stage, count, actor)?;
            let gate = Metacognition::probe_gate(
                taught_action,
                &baseline_rates,
                &probe.rates,
                agent.config().probe_gate_margin,
            );
            let sample_count = probe.steps;
            Ok(object([
                (
                    "gate",
                    Json::String(if gate.passed { "pass" } else { "fail" }.into()),
                ),
                (
                    "baseline",
                    object([
                        ("rates", floats(&baseline_rates)),
                        ("comforted_action_rate", float(gate.baseline_rate)),
                    ]),
                ),
                (
                    "probe",
                    object([
                        ("rates", floats(&probe.rates)),
                        ("comforted_action_rate", float(gate.after_rate)),
                        (
                            "tally",
                            Json::Array(probe.tally.iter().map(|n| num(*n as i64)).collect()),
                        ),
                    ]),
                ),
                ("samples", num(sample_count as i64)),
            ]))
        }
        "recall_context" => {
            let stage = integer(get("stage"))?.clamp(0, 255) as u8;
            let context = integer(get("context"))?.to_be_bytes();
            let limit = integer(get("limit"))?.clamp(1, 256) as usize;
            let episodes = agent.recall_context(stage, &context, limit, actor)?;
            Ok(object([(
                "episodes",
                Json::Array(episodes.iter().map(episode_json).collect()),
            )]))
        }
        "recall_by_key" => {
            let key = get("key")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let bytes = resolve_key(key)?;
            let episode = agent.recall_by_key(&bytes, actor)?;
            Ok(object([(
                "episode",
                episode.as_ref().map_or(Json::Null, episode_json),
            )]))
        }
        "memory_health" => {
            let h = agent.memory_health(actor)?;
            Ok(object([
                (
                    "counts",
                    object([
                        ("episodes", num(h.episodes as i64)),
                        ("journal_entries", num(h.journal_entries as i64)),
                        ("tombstones", num(h.tombstones as i64)),
                        ("symbols", num(h.symbols as i64)),
                    ]),
                ),
                ("clock_ns", num(h.at_ns as i64)),
                (
                    "stores",
                    object([
                        ("persistent", Json::Bool(h.persistent)),
                        ("exact_open", Json::Bool(h.exact_open)),
                    ]),
                ),
                ("clamp_events", num(h.clamp_events as i64)),
                (
                    "config_digest",
                    Json::String(format!("{:016x}", h.config_digest)),
                ),
                (
                    "evidence_digest",
                    object([
                        ("total_mass", float(h.evidence_mass)),
                        ("rows", num(h.evidence_rows as i64)),
                        ("nnz", num(h.evidence_nnz as i64)),
                    ]),
                ),
            ]))
        }
        "checkpoint" => {
            let dir = get("dir")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let cp = agent.checkpoint(Path::new(dir), actor)?;
            let mut artifacts = vec![
                "soul-model.aiwm",
                "soul-model.config",
                "soul-model.emotion",
                "soul-model.snapshot",
                "memory/MANIFEST.json",
                "memory/episodes.lep",
                "memory/journal.jrn",
            ];
            if cp.evidence.is_some() {
                artifacts.push("soul-model.alpha");
            }
            if agent.layers().is_persistent() {
                artifacts.extend([
                    "layers/memory.smem",
                    "layers/memory.stmem",
                    "layers/memory.wmem",
                    "layers/memory.ltm",
                ]);
            }
            if agent.text().symbol_count() > 0 {
                artifacts.push("symbols.sym");
            }
            Ok(object([
                (
                    "checkpoint_id",
                    Json::String(format!("{:016x}", agent.config().digest())),
                ),
                (
                    "artifacts",
                    Json::Array(
                        artifacts
                            .into_iter()
                            .map(|s| Json::String(s.into()))
                            .collect(),
                    ),
                ),
                ("exact", Json::Bool(cp.is_exact())),
            ]))
        }
        "resume" => {
            let dir = get("dir")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let allow = get("allow_config_change")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let report = agent.resume_in_place(Path::new(dir), allow, actor)?;
            Ok(object([
                ("exact", Json::Bool(report)),
                (
                    "open_report",
                    object([
                        ("exact", Json::Bool(agent.open_report().exact)),
                        ("epoch", num(agent.open_report().epoch as i64)),
                        ("next_trial", num(agent.open_report().next_trial as i64)),
                        (
                            "notes",
                            Json::Array(
                                agent
                                    .open_report()
                                    .notes
                                    .iter()
                                    .cloned()
                                    .map(Json::String)
                                    .collect(),
                            ),
                        ),
                    ]),
                ),
            ]))
        }
        "reinforce" => {
            let key = get("episode_key")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let delta =
                agent.reinforce(&resolve_key(key)?, integer(get("comfort"))? as i16, actor)?;
            Ok(object([
                ("habit_delta_applied", float(delta)),
                ("op_id", num(last_op_id(agent) as i64)),
            ]))
        }
        "forget" => {
            let key = get("key")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let reason = get("reason")
                .and_then(Json::as_str)
                .ok_or_else(invalid_arguments)?;
            let removed = agent.forget_with_reason(&resolve_key(key)?, reason, actor)?;
            Ok(object([
                ("tombstoned", Json::Bool(removed)),
                ("op_id", num(last_op_id(agent) as i64)),
            ]))
        }
        "replay" => {
            let replayed = agent.replay(actor)?;
            Ok(object([
                ("replayed", num(replayed as i64)),
                ("op_id", num(last_op_id(agent) as i64)),
            ]))
        }
        _ => Err(AgentError::UnknownTool { tool: tool.into() }),
    }
}

fn resolve_key(key: &str) -> AgentResult<Vec<u8>> {
    hex_decode(key).ok_or_else(invalid_arguments)
}
fn report_from_episode(e: &Episode) -> StepReport {
    StepReport {
        stage: e.stage,
        trial: e.trial,
        step: e.step,
        at_ns: e.at_ns,
        observation: e.observation.first().copied().unwrap_or(0) as u16,
        action: e.action,
        world_outcome: e.world_outcome.first().copied().unwrap_or(0) as u16,
        rewarded: e.success,
        teacher: None,
        reinforcement: None,
        expected_precision: e.expected_precision,
        inferred_precision: e.inferred_precision,
        valence: e.valence,
        charge: e.charge,
        log_evidence: 0.0,
        episode_key: e.key(),
    }
}
fn episode_json(e: &Episode) -> Json {
    object([
        ("key", Json::String(hex_encode(&e.key()))),
        ("stage", num(e.stage as i64)),
        ("trial", num(e.trial as i64)),
        ("step", num(e.step as i64)),
        ("at_ns", num(e.at_ns as i64)),
        ("action", num(e.action as i64)),
        ("teacher_signal", num(e.teacher_signal as i64)),
        (
            "world_outcome",
            Json::String(String::from_utf8_lossy(&e.world_outcome).into_owned()),
        ),
        ("success", Json::Bool(e.success)),
        ("actor", Json::String(e.actor.name().into())),
    ])
}
fn last_op_id(agent: &UnifiedAgent) -> u64 {
    agent.envelopes().last().map_or(0, |e| e.op_id)
}
fn invalid_arguments() -> AgentError {
    AgentError::Model("invalid tool arguments".into())
}
fn bytes(v: Option<&Json>) -> AgentResult<Vec<u8>> {
    v.and_then(Json::array)
        .ok_or_else(invalid_arguments)?
        .iter()
        .map(|v| {
            v.as_i64()
                .filter(|n| (0..=255).contains(n))
                .map(|n| n as u8)
                .ok_or_else(invalid_arguments)
        })
        .collect()
}
fn integer(v: Option<&Json>) -> AgentResult<i64> {
    v.and_then(Json::as_i64).ok_or_else(invalid_arguments)
}
fn num(n: i64) -> Json {
    Json::Integer(n)
}
fn float(n: f64) -> Json {
    Json::Float(n)
}
fn floats(values: &[f64]) -> Json {
    Json::Array(values.iter().copied().map(Json::Float).collect())
}
fn object<const N: usize>(fields: [(&str, Json); N]) -> Json {
    Json::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}
fn error_json(error: &AgentError, actor: Actor, operation: &str, op_id: u64) -> String {
    let code = match error.code() {
        "agent.permission" => "PERMISSION_DENIED",
        "agent.unknown_tool" => "UNKNOWN_TOOL",
        "agent.text_capacity" => "TEXT_CAPACITY",
        "agent.text_disabled" => "BELIEF_DIMENSION",
        "agent.invalid_teacher_signal" => "INVALID_ARGUMENTS",
        "agent.action_gated" => "ACTION_GATED",
        "agent.config_mismatch" => "CONFIG_MISMATCH",
        "agent.halt.corruption" => "STORE_CORRUPT",
        "agent.halt.clamp_burst" => "CLAMP_SATURATION",
        "agent.halt.non_finite" => "NON_FINITE_TELEMETRY",
        "agent.restore_mismatch" => match error {
            AgentError::RestoreMismatch { detail } if detail.contains("no pending") => {
                "NO_PENDING_STEP"
            }
            AgentError::RestoreMismatch { detail } if detail.contains("baseline") => "NO_BASELINE",
            AgentError::RestoreMismatch { detail }
                if detail.contains("unknown episode") || detail.contains("no live episode") =>
            {
                "UNKNOWN_EPISODE"
            }
            _ => "ARTIFACT_MISSING",
        },
        "agent.model" => match error {
            AgentError::Model(detail) if detail.contains("sample exceeds capacity") => {
                "SAMPLE_TOO_LARGE"
            }
            _ => "INVALID_ARGUMENTS",
        },
        _ => "STORE_CORRUPT",
    };
    let message = if code == "PERMISSION_DENIED" {
        format!("actor {} may not call {operation}", actor.name())
    } else if code == "UNKNOWN_TOOL" {
        format!("tool {operation} is not in the catalog")
    } else {
        format!("tool {operation} failed with {code}")
    };
    object([(
        "error",
        object([
            ("code", Json::String(code.into())),
            ("message", Json::String(message)),
            ("op_id", num(op_id as i64)),
            ("actor", Json::String(actor.name().into())),
            ("operation", Json::String(operation.into())),
            ("cause", Json::Null),
        ]),
    )])
    .render()
}

/// Small dependency-free JSON value and parser used only at the teacher boundary.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}
impl Json {
    fn object(&self) -> Option<&[(String, Json)]> {
        if let Self::Object(value) = self {
            Some(value)
        } else {
            None
        }
    }
    fn get(&self, k: &str) -> Option<&Json> {
        if let Self::Object(v) = self {
            v.iter().find(|(n, _)| n == k).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn array(&self) -> Option<&[Json]> {
        if let Self::Array(v) = self {
            Some(v)
        } else {
            None
        }
    }
    fn as_i64(&self) -> Option<i64> {
        if let Self::Integer(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|n| u64::try_from(n).ok())
    }
    fn as_str(&self) -> Option<&str> {
        if let Self::String(v) = self {
            Some(v)
        } else {
            None
        }
    }
    fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    fn render(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(v) => v.to_string(),
            Self::Integer(v) => v.to_string(),
            Self::Float(v) if v.is_finite() => v.to_string(),
            Self::Float(_) => "null".into(),
            Self::String(v) => format!("\"{}\"", escape(v)),
            Self::Array(v) => format!(
                "[{}]",
                v.iter().map(Self::render).collect::<Vec<_>>().join(",")
            ),
            Self::Object(v) => format!(
                "{{{}}}",
                v.iter()
                    .map(|(k, v)| format!("\"{}\":{}", escape(k), v.render()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }
}
fn escape(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' => "\\\"".chars().collect::<Vec<_>>(),
            '\\' => "\\\\".chars().collect(),
            '\n' => "\\n".chars().collect(),
            '\r' => "\\r".chars().collect(),
            '\t' => "\\t".chars().collect(),
            c if c < ' ' => format!("\\u{:04x}", c as u32).chars().collect(),
            c => vec![c],
        })
        .collect()
}
struct JsonParser<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            at: 0,
        }
    }
    fn parse(mut self) -> Result<Json, ()> {
        let v = self.value()?;
        self.ws();
        if self.at == self.bytes.len() {
            Ok(v)
        } else {
            Err(())
        }
    }
    fn ws(&mut self) {
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1
        }
    }
    fn value(&mut self) -> Result<Json, ()> {
        self.ws();
        match self.bytes.get(self.at).copied() {
            Some(b'{') => self.obj(),
            Some(b'[') => self.arr(),
            Some(b'"') => self.string().map(Json::String),
            Some(b't') => {
                self.word(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.word(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.word(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(()),
        }
    }
    fn word(&mut self, w: &[u8]) -> Result<(), ()> {
        if self.bytes.get(self.at..self.at + w.len()) == Some(w) {
            self.at += w.len();
            Ok(())
        } else {
            Err(())
        }
    }
    fn obj(&mut self) -> Result<Json, ()> {
        self.at += 1;
        self.ws();
        let mut v = Vec::new();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(Json::Object(v));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.bytes.get(self.at) != Some(&b':') {
                return Err(());
            }
            self.at += 1;
            v.push((k, self.value()?));
            self.ws();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    break;
                }
                _ => return Err(()),
            }
        }
        Ok(Json::Object(v))
    }
    fn arr(&mut self) -> Result<Json, ()> {
        self.at += 1;
        self.ws();
        let mut v = Vec::new();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(Json::Array(v));
        }
        loop {
            v.push(self.value()?);
            self.ws();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    break;
                }
                _ => return Err(()),
            }
        }
        Ok(Json::Array(v))
    }
    fn string(&mut self) -> Result<String, ()> {
        if self.bytes.get(self.at) != Some(&b'"') {
            return Err(());
        }
        self.at += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.at) {
            self.at += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.bytes.get(self.at).ok_or(())?;
                    self.at += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'u' => {
                            let first = self.hex_quad()?;
                            let scalar = if (0xD800..=0xDBFF).contains(&first) {
                                if self.bytes.get(self.at..self.at + 2) != Some(b"\\u") {
                                    return Err(());
                                }
                                self.at += 2;
                                let second = self.hex_quad()?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(());
                                }
                                0x10000
                                    + ((u32::from(first) - 0xD800) << 10)
                                    + (u32::from(second) - 0xDC00)
                            } else if (0xDC00..=0xDFFF).contains(&first) {
                                return Err(());
                            } else {
                                u32::from(first)
                            };
                            out.push(char::from_u32(scalar).ok_or(())?);
                        }
                        _ => return Err(()),
                    }
                }
                0..=31 => return Err(()),
                _ => {
                    self.at -= 1;
                    let tail = std::str::from_utf8(&self.bytes[self.at..]).map_err(|_| ())?;
                    let c = tail.chars().next().ok_or(())?;
                    out.push(c);
                    self.at += c.len_utf8()
                }
            }
        }
        Err(())
    }
    fn hex_quad(&mut self) -> Result<u16, ()> {
        let end = self.at.checked_add(4).ok_or(())?;
        let digits = self.bytes.get(self.at..end).ok_or(())?;
        self.at = end;
        let mut value = 0u16;
        for &digit in digits {
            value = value.checked_mul(16).ok_or(())?
                + match digit {
                    b'0'..=b'9' => u16::from(digit - b'0'),
                    b'a'..=b'f' => u16::from(digit - b'a' + 10),
                    b'A'..=b'F' => u16::from(digit - b'A' + 10),
                    _ => return Err(()),
                };
        }
        Ok(value)
    }
    fn number(&mut self) -> Result<Json, ()> {
        let start = self.at;
        while self
            .bytes
            .get(self.at)
            .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'-' | b'.' | b'e' | b'E' | b'+'))
        {
            self.at += 1
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at]).map_err(|_| ())?;
        if text.contains(['.', 'e', 'E']) {
            text.parse::<f64>().map(Json::Float).map_err(|_| ())
        } else {
            text.parse::<i64>().map(Json::Integer).map_err(|_| ())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::metacognition::{
        Effect, FORBIDDEN_TOOLS, Permission, TOOL_NAMES, effect_of, permission_of,
    };
    use super::*;

    #[test]
    fn tool_catalog_has_frozen_names_and_permission_effect_mapping() {
        let parsed = JsonParser::new(TOOL_CATALOG).parse().unwrap();
        assert_eq!(
            JsonParser::new(r#"{"value":"\uD83D\uDE00"}"#)
                .parse()
                .unwrap()
                .get("value")
                .and_then(Json::as_str),
            Some("😀")
        );
        assert_eq!(
            JsonParser::new(r#"{"value":"\u0008\u000c"}"#)
                .parse()
                .unwrap()
                .get("value")
                .and_then(Json::as_str),
            Some("\u{0008}\u{000c}")
        );
        assert!(JsonParser::new(r#"{"value":"\uD800"}"#).parse().is_err());
        let entries = parsed.array().unwrap();
        assert_eq!(entries.len(), TOOL_NAMES.len());
        for (entry, name) in entries.iter().zip(TOOL_NAMES) {
            assert_eq!(entry.get("name").and_then(Json::as_str), Some(name));
            let actors = entry.get("actor").and_then(Json::array).unwrap();
            let actor_names: Vec<_> = actors.iter().filter_map(Json::as_str).collect();
            match permission_of(name).unwrap() {
                Permission::Anyone => assert!(
                    actor_names.contains(&"anyone"),
                    "permission schema drift for {name}"
                ),
                Permission::TeacherOrBaby => assert_eq!(
                    actor_names,
                    ["teacher", "baby"],
                    "permission schema drift for {name}"
                ),
                Permission::TeacherOrMetacognition => assert_eq!(
                    actor_names,
                    ["teacher", "metacognition"],
                    "permission schema drift for {name}"
                ),
                Permission::MetacognitionOnly => assert_eq!(
                    actor_names,
                    ["metacognition"],
                    "permission schema drift for {name}"
                ),
            }
            let expected_effect =
                if matches!(name, "recall_context" | "recall_by_key" | "memory_health") {
                    Effect::Read
                } else {
                    Effect::Mutate
                };
            assert_eq!(
                effect_of(name),
                Some(expected_effect),
                "effect drift for {name}"
            );
            let params = entry.get("parameters").unwrap();
            assert_eq!(
                params.get("additionalProperties").and_then(Json::as_bool),
                Some(false)
            );
            let properties = params.get("properties").and_then(Json::object).unwrap();
            let keys: Vec<_> = properties.iter().map(|(key, _)| key.as_str()).collect();
            let expected: &[&str] = match name {
                "perceive_text" | "observe_passive" => &["bytes", "at_ns"],
                "run_lesson" => &["steps"],
                "signal_teacher" => &["comfort", "episode_key"],
                "request_probe" => &["count", "stage"],
                "recall_context" => &["stage", "context", "limit"],
                "recall_by_key" => &["key"],
                "memory_health" | "replay" => &[],
                "checkpoint" => &["dir", "reason"],
                "resume" => &["dir", "allow_config_change"],
                "reinforce" => &["episode_key", "comfort"],
                "forget" => &["key", "reason"],
                _ => unreachable!(),
            };
            assert_eq!(keys, expected, "parameter schema drift for {name}");
        }
        assert_eq!(FORBIDDEN_TOOLS.len(), 13);
        for forbidden in FORBIDDEN_TOOLS {
            assert!(permission_of(forbidden).is_none());
        }
    }
}
