# Integration chart — what is actually on `main`

Self-contained HTML/SVG chart of the integration merged in PR #10 (`b745b2e`).
Every box is a field, function, store or permission read from the source tree;
nothing here is aspirational. The teacher model, its system prompt, a curriculum
runner, body/vision and long-run autonomy are deliberately absent.

## View

- `integration.html` — all six panels in one page
- `integration-overview.png` — full-page render (1620 × 5700)
- `integration-panel-1.png` … `integration-panel-6.png` — individual panels

| Panel | Subject | Source |
|---|---|---|
| 1 | Ownership map | `src/unified/agent.rs`, `src/unified/metacognition.rs` |
| 2 | Passive text path | `agent.rs::perceive_text` / `observe_passive`, `passive.rs::observe` |
| 3 | Active lesson, probes, reward | `agent.rs::run_lesson_with` / `prepare_step` / `signal_teacher` / `run_probe_block` |
| 4 | Memory, all layer kinds | `src/memory/mod.rs`, `layers.rs`, `journal.rs` |
| 5 | Whole-mind checkpoint | `src/unified/checkpoint.rs`, `src/memory/{emotion,snapshot}.rs` |
| 6 | Frozen 13 tools and permissions | `metacognition.rs::TOOL_NAMES / permission_of / effect_of / FORBIDDEN_TOOLS` |

## Regenerate

```sh
python3 DIAGRAMS/build_chart.py
# then, for each HTML file:
google-chrome --headless --no-sandbox --disable-gpu --disable-dev-shm-usage \
  --hide-scrollbars --virtual-time-budget=3000 \
  --screenshot=DIAGRAMS/integration-overview.png \
  --window-size=1620,5700 \
  file:///absolute/path/Soul/DIAGRAMS/integration.html
```

No CDN, no JavaScript, no external assets. The generator is plain Python
standard library; the PNGs are produced by headless Chrome.
