//! A minimal, allocation-honest JSON writer.
//!
//! The workspace has a hard "standard library only" discipline, and the façade
//! respects it: no `serde`, no derive macros. Hosts that want a JSON binding get
//! two things instead: DTOs whose shape is documented field by field, and this
//! writer, which is enough to emit the OpenAPI description, the `memctl --json`
//! output and a health probe without a dependency tree.
//!
//! Values are built as a tree and rendered once, so escaping is applied in one
//! place and cannot be forgotten at a call site.

use std::fmt::Write as _;

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    /// `null`
    Null,
    /// `true` / `false`
    Bool(bool),
    /// A number, rendered from `i64` when integral and `f64` otherwise.
    Integer(i64),
    /// A floating-point number. Non-finite values are rendered as `null`,
    /// because JSON has no representation for them.
    Float(f64),
    /// A string, escaped on render.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object; member order is preserved as inserted.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// A string value from anything displayable as text.
    pub fn string(value: impl Into<String>) -> Self {
        Self::String(value.into())
    }

    /// An object from an ordered list of members.
    pub fn object(members: impl IntoIterator<Item = (impl Into<String>, Json)>) -> Self {
        Self::Object(members.into_iter().map(|(key, value)| (key.into(), value)).collect())
    }

    /// An array from anything iterable of `Json`.
    pub fn array(values: impl IntoIterator<Item = Json>) -> Self {
        Self::Array(values.into_iter().collect())
    }

    /// An array of strings.
    pub fn strings<I, S>(values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Array(values.into_iter().map(|v| Self::String(v.into())).collect())
    }

    /// Attaches a member to an object value. Panics if `self` is not an object —
    /// the writer is used to build documents, where that is a programming error.
    #[must_use]
    pub fn with(self, key: impl Into<String>, value: Json) -> Self {
        match self {
            Self::Object(mut members) => {
                members.push((key.into(), value));
                Self::Object(members)
            }
            _ => panic!("only objects can take members"),
        }
    }

    /// Renders the value as compact JSON.
    pub fn render(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    /// Renders the value as indented JSON (two spaces).
    pub fn render_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out.push('\n');
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Integer(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(f) => {
                if f.is_finite() {
                    let _ = write!(out, "{f}");
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_string(out, s),
            Self::Array(values) => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    value.write(out);
                }
                out.push(']');
            }
            Self::Object(members) => {
                out.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_string(out, key);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, depth: usize) {
        match self {
            Self::Array(values) if !values.is_empty() => {
                out.push_str("[\n");
                for (index, value) in values.iter().enumerate() {
                    indent(out, depth + 1);
                    value.write_pretty(out, depth + 1);
                    if index + 1 < values.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                indent(out, depth);
                out.push(']');
            }
            Self::Object(members) if !members.is_empty() => {
                out.push_str("{\n");
                for (index, (key, value)) in members.iter().enumerate() {
                    indent(out, depth + 1);
                    write_string(out, key);
                    out.push_str(": ");
                    value.write_pretty(out, depth + 1);
                    if index + 1 < members.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                indent(out, depth);
                out.push('}');
            }
            other => other.write(out),
        }
    }
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn write_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
