//! The API-space registry and the documents generated from it.
//!
//! These tests are the contract that keeps the three surfaces (Rust, `memctl`,
//! OpenAPI) from drifting apart: every registered operation must name its
//! surfaces, identifiers must be unique and stable, JSON must stay valid, and —
//! when the toolchain is present — `Documentation/openapi.json` must be byte-for-byte
//! what the generator produces.

use memory_systems::{catalog, render, Layer, OperationKind, OPERATIONS};

#[test]
fn registry_covers_every_layer_and_has_unique_ids() {
    let mut ids: Vec<&str> = OPERATIONS.iter().map(|op| op.id).collect();
    ids.sort_unstable();
    let unique = ids.len();
    ids.dedup();
    assert_eq!(unique, ids.len(), "operation ids must be unique");

    for layer in Layer::ALL {
        let count = OPERATIONS.iter().filter(|op| op.layer == layer).count();
        assert!(count > 0, "layer {layer} must expose operations");
    }
    assert_eq!(
        OPERATIONS.len(),
        57,
        "the registry must describe the whole API space (57 operations)"
    );
}

#[test]
fn every_operation_names_a_reachable_surface() {
    for op in OPERATIONS {
        assert!(
            op.surfaces.rust.is_some() || op.surfaces.cli.is_some() || !op.surfaces.ffi.is_empty(),
            "{} has no reachable surface",
            op.id
        );
        assert!(!op.summary.is_empty(), "{} must describe itself", op.id);
        let prefix = match op.layer {
            Layer::Sensory => "sensory.",
            Layer::ShortTerm => "short_term.",
            Layer::Working => "working.",
            Layer::LongTerm => "long_term.",
        };
        assert!(
            op.id.starts_with(prefix)
                || op.id.starts_with("pipeline.")
                || op.id.starts_with("system."),
            "{} must be namespaced by its layer ({prefix})",
            op.id
        );
    }
}

#[test]
fn every_operation_has_documented_http_and_cli_surfaces() {
    for op in OPERATIONS {
        assert!(op.surfaces.http.is_some(), "{} needs an OpenAPI operation", op.id);
        let (method, path) = op.surfaces.http.unwrap();
        assert!(path.starts_with('/'), "{} path must be absolute", op.id);
        assert!(
            matches!(method, "get" | "post" | "put" | "delete" | "patch"),
            "{} uses an unexpected method {method}",
            op.id
        );
    }
}

#[test]
fn lookup_helpers_agree_with_the_registry() {
    for op in OPERATIONS {
        assert_eq!(catalog::operation(op.id).map(|o| o.id), Some(op.id));
    }
    assert!(catalog::operation("sensory.nonexistent").is_none());
    let sensory = catalog::operations_of(Layer::Sensory).count();
    assert!(sensory > 0);
}

#[test]
fn every_layer_exposes_durable_and_read_operations() {
    for layer in Layer::ALL {
        let ops: Vec<&memory_systems::Operation> = catalog::operations_of(layer).collect();
        assert!(
            ops.iter().any(|op| op.kind == OperationKind::Read),
            "{layer} must expose a read operation"
        );
        assert!(
            ops.iter().any(|op| op.kind == OperationKind::Write
                || op.kind == OperationKind::DurableWrite),
            "{layer} must expose a write operation"
        );
    }
}

#[test]
fn catalog_json_is_parseable_and_complete() {
    let json = render::catalog().render_pretty();
    assert!(json.starts_with('['), "catalog is a JSON array");
    assert_eq!(json.matches("\"id\":").count(), OPERATIONS.len());
    for op in OPERATIONS {
        assert!(json.contains(op.id), "{} missing from JSON", op.id);
    }
}

#[test]
fn openapi_document_is_structurally_valid() {
    let document = memory_systems::openapi::document().render_pretty();
    assert!(document.contains("\"openapi\": \"3.1.0\""));
    assert!(document.contains("\"paths\":"));
    assert!(document.contains("\"components\":"));
    for op in OPERATIONS {
        assert!(document.contains(op.id), "{} is missing from the OpenAPI document", op.id);
    }
    // One path item per distinct path.
    let mut paths: Vec<&str> =
        OPERATIONS.iter().filter_map(|op| op.surfaces.http.map(|(_, path)| path)).collect();
    paths.sort_unstable();
    paths.dedup();
    assert_eq!(document.matches("\n    \"/").count(), paths.len());
}

/// Whitespace outside string literals is insignificant in JSON, so the committed
/// document is compared on its canonical form: this catches any drift in keys,
/// values or ordering without failing on indentation preferences.
fn canonical(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in json.chars() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                out.push(ch);
            }
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

#[test]
fn committed_openapi_document_matches_the_generator() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../Documentation/openapi.json");
    let committed = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => panic!(
            "Documentation/openapi.json is missing ({error}); regenerate with `memctl openapi --write`"
        ),
    };
    let generated = memory_systems::openapi::document().render_pretty();
    assert_eq!(
        canonical(&committed),
        canonical(&generated),
        "Documentation/openapi.json is stale: run `cargo run -p memory-systems --bin memctl -- openapi --write`"
    );
}

#[test]
fn error_codes_are_stable_and_structured() {
    let error = memory_systems::MemoryError::NotFound { layer: Layer::LongTerm };
    assert_eq!(error.code(), "facade.not_found");
    assert_eq!(error.layer(), Layer::LongTerm);
    let json = render::error(&error).render();
    assert!(json.contains("\"code\":\"facade.not_found\""));
    assert!(json.contains("\"retryable\":false"));
    assert!(!error.retryable());

    let locked = memory_systems::MemoryError::Locked { layer: Layer::ShortTerm };
    assert!(locked.retryable(), "lock contention is transient");
}
