//! `Documentation/openapi.json` generator.
//!
//! The OpenAPI document is **derived from [`crate::catalog::OPERATIONS`]**, not
//! written by hand: the registry is the single source of truth for the API
//! space, and this module projects it into an OpenAPI 3.1 description with one
//! operation per registered capability, its tags (layers), its parameters, its
//! request/response bodies and a shared error envelope.
//!
//! It describes the *contract*, not a running server: the workspace ships no
//! HTTP listener (no async runtime, standard library only). A host that exposes
//! the façade over HTTP — or an LLM tool-calling layer, or a gRPC gateway —
//! implements the generated paths and is then consistent with the Rust API by
//! construction.
//!
//! Regenerate with:
//!
//! ```console
//! cargo run -p memory-systems --features api-docs --bin memctl -- openapi --write
//! ```

use crate::json::Json;
use crate::layer::Layer;

/// The OpenAPI 3.1 description of the façade's API space.
pub fn document() -> Json {
    let mut paths: Vec<(String, Json)> = Vec::new();
    for operation in crate::catalog::OPERATIONS {
        let Some((method, path)) = operation.surfaces.http else {
            continue;
        };
        let item = operation_item(operation);
        let method_key = method.to_ascii_lowercase();
        match paths.iter_mut().find(|(existing, _)| existing == path) {
            Some((_, Json::Object(members))) => members.push((method_key, item)),
            Some(_) => unreachable!("path items are objects"),
            None => paths.push((path.to_owned(), Json::object([(method_key, item)]))),
        }
    }
    Json::object([
        ("openapi", Json::string("3.1.0")),
        ("x-memory-operations", Json::Integer(crate::catalog::OPERATIONS.len() as i64)),
        ("info", info()),
        ("servers", servers()),
        (
            "tags",
            Json::array(Layer::ALL.iter().map(|layer| {
                Json::object([
                    ("name", Json::string(layer.name())),
                    ("description", Json::string(layer_description(*layer))),
                ])
            })),
        ),
        ("paths", Json::Object(paths)),
        ("components", components()),
    ])
}

fn info() -> Json {
    Json::object([
        ("title", Json::string("Memory Systems API")),
        ("version", Json::string(env!("CARGO_PKG_VERSION"))),
        (
            "description",
            Json::string(
                "One API space over the four shipped memory subsystems of the \
                 `nexuss0781/memory` architecture: sensory (Vol. I), short-term \
                 (Vol. II), working (Vol. III) and long-term (Vol. IV) memory. \
                 Generated from the façade's capability registry; see \
                 Documentation/API-REFERENCE.md for the normative description and \
                 Documentation/AGI-INTEGRATION.md for the integration guide. \
                 Keys and values are opaque byte strings, transported as lower-case \
                 hex; time is u64 nanoseconds on one monotonic timeline.",
            ),
        ),
        ("license", Json::object([("name", Json::string("MIT OR Apache-2.0"))])),
        ("contact", Json::object([("url", Json::string("https://github.com/nexuss0781/memory"))])),
    ])
}

fn servers() -> Json {
    Json::array([Json::object([
        ("url", Json::string("http://localhost:8080")),
        (
            "description",
            Json::string(
                "Reference mapping implemented by a host adapter; the workspace \
                 itself ships no HTTP listener by design.",
            ),
        ),
    ])])
}

fn layer_description(layer: Layer) -> &'static str {
    match layer {
        Layer::Sensory => {
            "Vol. I — iconic, echoic and haptic ring buffers with exponential decay, O(1)."
        }
        Layer::ShortTerm => {
            "Vol. II — bounded FIFO with decay, interference and explicit rehearsal, O(1)."
        }
        Layer::Working => {
            "Vol. III — Baddeley working memory: phonological loop, sketchpad, executive, episodic buffer."
        }
        Layer::LongTerm => {
            "Vol. IV — explicit (episodic, semantic) and implicit (procedural, priming, conditioning) stores, O(log n)."
        }
    }
}

fn operation_item(operation: &crate::Operation) -> Json {
    let mut tags = vec![Json::string(operation.layer.name())];
    if operation.id.starts_with("pipeline.") || operation.id.starts_with("system.") {
        tags.push(Json::string("pipeline"));
    }
    let mut members: Vec<(String, Json)> = vec![
        ("operationId".to_owned(), Json::string(operation.id)),
        ("summary".to_owned(), Json::string(operation.summary)),
        ("tags".to_owned(), Json::Array(tags)),
        ("x-memory-layer".to_owned(), Json::string(operation.layer.name())),
        ("x-memory-kind".to_owned(), Json::string(operation.kind.name())),
        ("x-memory-durability".to_owned(), Json::string(operation.durability.name())),
        ("x-memory-cost".to_owned(), Json::string(operation.cost.name())),
        ("parameters".to_owned(), parameters(operation)),
    ];
    if let Some(body) = request_body(operation) {
        members.push(("requestBody".to_owned(), body));
    }
    members.push(("responses".to_owned(), responses(operation)));
    Json::Object(members)
}

fn parameters(operation: &crate::Operation) -> Json {
    let mut params = Vec::new();
    if let Some((_, path)) = operation.surfaces.http {
        for name in path_parameters(path) {
            params.push(Json::object([
                ("name", Json::string(name)),
                ("in", Json::string("path")),
                ("required", Json::Bool(true)),
                ("schema", Json::object([("type", Json::string("string"))])),
            ]));
        }
    }
    if operation.id.contains("recall") && operation.id.starts_with("short_term") {
        params.push(query_parameter(
            "min_retention",
            "number",
            "Minimum retention score in [0, 1].",
        ));
    }
    if operation.id.ends_with(".scan") || operation.id == "long_term.range" {
        params.push(query_parameter("prefix_hex", "string", "Key prefix, hex encoded."));
        params.push(query_parameter("start_hex", "string", "Inclusive lower bound, hex encoded."));
        params.push(query_parameter("end_hex", "string", "Exclusive upper bound, hex encoded."));
        params.push(query_parameter("limit", "integer", "Maximum records returned."));
    }
    if operation.id == "long_term.consolidate" {
        params.push(query_parameter(
            "max_items",
            "integer",
            "Upper bound on records touched by this consolidation pass.",
        ));
    }
    Json::Array(params)
}

fn query_parameter(name: &str, kind: &str, description: &str) -> Json {
    Json::object([
        ("name", Json::string(name)),
        ("in", Json::string("query")),
        ("required", Json::Bool(false)),
        ("description", Json::string(description)),
        ("schema", Json::object([("type", Json::string(kind))])),
    ])
}

fn path_parameters(path: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = path;
    while let Some(start) = rest.find('{') {
        let Some(end) = rest[start..].find('}') else {
            break;
        };
        out.push(rest[start + 1..start + end].to_owned());
        rest = &rest[start + end + 1..];
    }
    out
}

fn request_body(operation: &crate::Operation) -> Option<Json> {
    let schema = match operation.id {
        "sensory.register" => Some(schema_ref("Stimulus")),
        "sensory.attend" => Some(schema_ref("AttentionRequest")),
        "short_term.enqueue" => Some(schema_ref("EnqueueRequest")),
        "short_term.rehearse" => Some(schema_ref("RehearseRequest")),
        "short_term.distract" => Some(schema_ref("DistractorRequest")),
        "short_term.transfer" => Some(schema_ref("TransferRequest")),
        "working.speak" | "working.observe" => Some(schema_ref("PayloadRequest")),
        "working.rehearse" => Some(schema_ref("RehearseRequest")),
        "working.manipulate" => Some(schema_ref("ManipulateRequest")),
        "working.bind" => Some(schema_ref("BindRequest")),
        "working.focus" => Some(schema_ref("FocusRequest")),
        "working.inhibit" => Some(schema_ref("InhibitRequest")),
        "long_term.store_episodic" | "long_term.store_semantic" => {
            Some(schema_ref("RecordRequest"))
        }
        "long_term.condition" => Some(schema_ref("ConditionRequest")),
        "long_term.consolidate" => Some(schema_ref("ConsolidateRequest")),
        "pipeline.observe" => Some(schema_ref("ObserveRequest")),
        "pipeline.promote" => Some(schema_ref("PromoteRequest")),
        _ => None,
    }?;
    Some(Json::object([
        ("required", Json::Bool(true)),
        ("content", Json::object([("application/json", Json::object([("schema", schema)]))])),
    ]))
}

fn schema_ref(name: &str) -> Json {
    Json::object([("$ref", Json::string(format!("#/components/schemas/{name}")))])
}

fn responses(operation: &crate::Operation) -> Json {
    let success = match operation.surfaces.http.as_ref().map(|(m, _)| *m) {
        Some("post") | Some("put") => "201",
        Some("delete") => "204",
        _ => "200",
    };
    Json::object([
        (
            success,
            Json::object([
                ("description", Json::string("Success.")),
                (
                    "content",
                    Json::object([(
                        "application/json",
                        Json::object([(
                            "schema",
                            Json::object([
                                ("type", Json::string("object")),
                                (
                                    "properties",
                                    Json::object([
                                        (
                                            "data",
                                            Json::object([
                                                ("description", Json::string(operation.summary)),
                                            ]),
                                        ),
                                        ("error", Json::Null),
                                    ]),
                                ),
                            ]),
                        )]),
                    )]),
                ),
            ]),
        ),
        (
            "400",
            error_response("Invalid request: a façade or engine validation failed."),
        ),
        (
            "404",
            error_response("The addressed record does not exist."),
        ),
        (
            "409",
            error_response(
                "The store is locked by another handle, or a durable handle is poisoned and must be reopened.",
            ),
        ),
        (
            "500",
            error_response("A durable write failed; reopen the store before retrying."),
        ),
    ])
}

fn error_response(description: &str) -> Json {
    Json::object([
        ("description", Json::string(description)),
        (
            "content",
            Json::object([("application/json", Json::object([("schema", schema_ref("Error"))]))]),
        ),
    ])
}

fn components() -> Json {
    Json::object([("schemas", schemas())])
}

fn schemas() -> Json {
    let atom = Json::object([
        ("type", Json::string("string")),
        ("description", Json::string("Opaque atom, at most 256 bytes, lower-case hex encoded.")),
    ]);
    Json::object([
        (
            "Error",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["code", "layer", "message"]),
                ),
                (
                    "properties",
                    Json::object([
                        (
                            "code",
                            Json::object([
                                ("type", Json::string("string")),
                                (
                                    "description",
                                    Json::string(
                                        "Stable machine-readable code, for example `ltm.not_found`.",
                                    ),
                                ),
                            ]),
                        ),
                        ("layer", Json::object([("type", Json::string("string"))])),
                        ("layer_code", Json::object([("type", Json::string("integer"))])),
                        ("retryable", Json::object([("type", Json::string("boolean"))])),
                        ("message", Json::object([("type", Json::string("string"))])),
                    ]),
                ),
            ]),
        ),
        (
            "Stimulus",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["modality", "payload_hex"]),
                ),
                (
                    "properties",
                    Json::object([
                        (
                            "modality",
                            Json::object([
                                ("type", Json::string("string")),
                                (
                                    "enum",
                                    Json::strings(["iconic", "echoic", "haptic"]),
                                ),
                            ]),
                        ),
                        ("payload_hex", Json::object([("type", Json::string("string"))])),
                        ("channel", Json::object([("type", Json::string("integer"))])),
                        ("kind", Json::object([("type", Json::string("integer"))])),
                        ("intensity", Json::object([("type", Json::string("number"))])),
                    ]),
                ),
            ]),
        ),
        (
            "AttentionRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "properties",
                    Json::object([
                        (
                            "modalities",
                            Json::object([
                                ("type", Json::string("array")),
                                ("items", Json::object([("type", Json::string("string"))])),
                            ]),
                        ),
                        ("limit", Json::object([("type", Json::string("integer"))])),
                        (
                            "priority",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["salience", "recency"])),
                            ]),
                        ),
                        ("channel", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "EnqueueRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["items_hex"]),
                ),
                (
                    "properties",
                    Json::object([
                        (
                            "items_hex",
                            Json::object([
                                ("type", Json::string("array")),
                                ("items", Json::object([("type", Json::string("string"))])),
                                (
                                    "description",
                                    Json::string("1..=max_items opaque items, hex encoded."),
                                ),
                            ]),
                        ),
                        ("source", Json::object([("type", Json::string("string"))])),
                    ]),
                ),
            ]),
        ),
        (
            "PayloadRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["atoms_hex"]),
                ),
                (
                    "properties",
                    Json::object([
                        (
                            "atoms_hex",
                            Json::object([
                                ("type", Json::string("array")),
                                ("items", atom),
                                ("minItems", Json::Integer(1)),
                                ("maxItems", Json::Integer(4)),
                            ]),
                        ),
                        ("articulation_ns", Json::object([("type", Json::string("integer"))])),
                        ("source", Json::object([("type", Json::string("string"))])),
                    ]),
                ),
            ]),
        ),
        (
            "RehearseRequest",
            Json::object([
                ("type", Json::string("object")),
                ("required", Json::strings(["id"])),
                (
                    "properties",
                    Json::object([("id", Json::object([("type", Json::string("integer"))]))]),
                ),
            ]),
        ),
        (
            "DistractorRequest",
            Json::object([
                ("type", Json::string("object")),
                ("required", Json::strings(["exposures"])),
                (
                    "properties",
                    Json::object([(
                        "exposures",
                        Json::object([("type", Json::string("integer"))]),
                    )]),
                ),
            ]),
        ),
        (
            "TransferRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "properties",
                    Json::object([
                        (
                            "min_retention",
                            Json::object([("type", Json::string("number"))]),
                        ),
                        ("limit", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "ManipulateRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["id", "op"]),
                ),
                (
                    "properties",
                    Json::object([
                        ("id", Json::object([("type", Json::string("integer"))])),
                        (
                            "op",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["reverse", "rotate_left", "swap"])),
                            ]),
                        ),
                        ("a", Json::object([("type", Json::string("integer"))])),
                        ("b", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "BindRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "properties",
                    Json::object([
                        ("phonological", Json::object([("type", Json::string("integer"))])),
                        ("visual", Json::object([("type", Json::string("integer"))])),
                        ("long_term", Json::object([("type", Json::string("string"))])),
                    ]),
                ),
            ]),
        ),
        (
            "FocusRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["task_id", "modality"]),
                ),
                (
                    "properties",
                    Json::object([
                        ("task_id", Json::object([("type", Json::string("integer"))])),
                        (
                            "modality",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["phonological", "visual"])),
                            ]),
                        ),
                        ("partner_task_id", Json::object([("type", Json::string("integer"))])),
                        (
                            "partner_modality",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["phonological", "visual"])),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
        (
            "InhibitRequest",
            Json::object([
                ("type", Json::string("object")),
                ("required", Json::strings(["blocked"])),
                (
                    "properties",
                    Json::object([
                        (
                            "modality",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["phonological", "visual", "binding"])),
                            ]),
                        ),
                        ("blocked", Json::object([("type", Json::string("boolean"))])),
                    ]),
                ),
            ]),
        ),
        (
            "RecordRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["value_hex"]),
                ),
                (
                    "properties",
                    Json::object([
                        ("value_hex", Json::object([("type", Json::string("string"))])),
                        ("at_ns", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "ConditionRequest",
            Json::object([
                ("type", Json::string("object")),
                ("required", Json::strings(["lambda"])),
                (
                    "properties",
                    Json::object([
                        (
                            "lambda",
                            Json::object([
                                ("type", Json::string("number")),
                                ("minimum", Json::Integer(0)),
                                ("maximum", Json::Integer(1)),
                            ]),
                        ),
                        ("at_ns", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "ConsolidateRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "properties",
                    Json::object([(
                        "max_items",
                        Json::object([("type", Json::string("integer"))]),
                    )]),
                ),
            ]),
        ),
        (
            "ObserveRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["stimulus"]),
                ),
                (
                    "properties",
                    Json::object([
                        ("stimulus", schema_ref("Stimulus")),
                        ("articulation_ns", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "PromoteRequest",
            Json::object([
                ("type", Json::string("object")),
                (
                    "required",
                    Json::strings(["chunk_id"]),
                ),
                (
                    "properties",
                    Json::object([
                        ("chunk_id", Json::object([("type", Json::string("integer"))])),
                        (
                            "modality",
                            Json::object([
                                ("type", Json::string("string")),
                                ("enum", Json::strings(["phonological", "visual"])),
                            ]),
                        ),
                        ("articulation_ns", Json::object([("type", Json::string("integer"))])),
                    ]),
                ),
            ]),
        ),
        (
            "Trace",
            Json::object([
                ("type", Json::string("object")),
                (
                    "description",
                    Json::string(
                        "A retrievable sensory trace: identity, onset, deadline, activation, payload hex.",
                    ),
                ),
            ]),
        ),
        (
            "Chunk",
            Json::object([
                ("type", Json::string("object")),
                (
                    "description",
                    Json::string(
                        "A short-term chunk: identity, FIFO index, provenance, timing, retention, items.",
                    ),
                ),
            ]),
        ),
        (
            "WorkingItem",
            Json::object([
                ("type", Json::string("object")),
                (
                    "description",
                    Json::string(
                        "A working-memory item: identity, modality, provenance, articulation, atoms.",
                    ),
                ),
            ]),
        ),
        (
            "Record",
            Json::object([
                ("type", Json::string("object")),
                (
                    "description",
                    Json::string(
                        "An explicit long-term record: key, value, kind, review history, retention.",
                    ),
                ),
            ]),
        ),
    ])
}
