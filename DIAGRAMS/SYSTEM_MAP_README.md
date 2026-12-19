# System map — implementation, boundaries, and deferred edges

A plain-language view of the current codebase. Solid edges are implemented in
the runtime; dashed edges are absent or deferred. The map does not claim AGI,
permanent memory, an external teacher LLM, or automatic authority transfer.

## View

- `agi-system.html` — unified runtime and current boundaries
- `system-map.html` — all nine panels
- `system-panel-1.html` … `system-panel-9.html` — standalone panels
- `build_system_map.py` — generator (Python standard library only)

| Panel | What it shows |
|---|---|
| 1 | One production runtime and the external teacher LLM boundary |
| 2 | Active inference and its parts |
| 3 | Emotion and its active-inference connection |
| 4 | Memory layers and their bounded retention semantics |
| 5 | Rule supervisor vs connected C1–C9 engine and readiness-only latch |
| 6 | Implemented API connections vs absent/deferred paths |
| 7 | Frozen 13-tool contract and balanced readiness-only status |
| 8 | Current lesson/probe runtime flow and host-only placement |
| 9 | Typed host placement and layer-specific retention |

The production CLI and frozen dispatcher use `UnifiedAgent`. `SoulModel` remains
a legacy/source-compatible library API. Typed placement is an embedding-host API,
not a JSON tool. Configured C7 requires explicit caller-supplied calibration and
provenance; the default remains unavailable. A bounded pre-label predictor may
latch readiness only and never authorizes takeover. No learned placement policy
or external teacher LLM is implemented. Short-term and working-memory contents
can be evicted.

## Regenerate

```sh
python3 DIAGRAMS/build_system_map.py
```

The generator updates `system-map.html`, the nine panel pages, and
`agi-system.html`. The PNG previews are derived renderings; regenerate them only
with the repository's approved renderer. The older `integration.html` set is a
separate detailed chart and must not be read as proof of the deferred edges.
