# System map — subsystems, parts, connections, teacher map

A plain-language map of what is actually in the codebase. Every name is a real
subsystem or a real part of one, read from source. Solid edges exist in code;
dashed edges are not built or not wired. Charcoal on white, no gradients or
glows; the SVGs scale with the desktop window.

## View

- `agi-system.html` — **the one unified AGI system diagram** (standalone)
- `agi-system.png` — its rendered image
- `system-map.html` — all nine panels
- `system-panel-1.html` … `system-panel-9.html` — one panel each
- `system-*.png` — rendered images
- `build_system_map.py` — generator (Python standard library only)

| Panel | What it shows |
|---|---|
| 1 | The child in one picture: teacher (not built), one runtime, four subsystems, text input door |
| 2 | Active inference and its parts |
| 3 | Emotion and its parts, and how it attaches to active inference |
| 4 | Memory: sensory, short-term, working, long-term (episodic/semantic/procedural/priming/conditioning), lesson memory |
| 5 | Meta-cognition: rule supervisor vs C1–C9 engine; teacher feedback is an interface only |
| 6 | API connections: solid = wired today, dashed = full interconnection still to do |
| 7 | The 13 teacher tools and the staged growth path |
| 8 | Target flow: teacher → Emotion → active inference → metacognition |
| 9 | Hierarchical memory placement: teacher now, metacognition later |

The unified diagram (`agi-system.html`) is separate from this panel set. It shows
the whole child as **one system**: external teacher → the single Emotion engine →
automatic active inference → metacognition, plus hierarchical memory, the text
input door, the handover latch at 90–100% accuracy, and the one delayed
teacher↔metacognition edge. Solid = designed chain; dashed = gated / later.

## Regenerate

```sh
python3 DIAGRAMS/build_system_map.py
google-chrome --headless --no-sandbox --disable-gpu --disable-dev-shm-usage \
  --hide-scrollbars --virtual-time-budget=1200 \
  --screenshot=DIAGRAMS/system-map-overview.png --window-size=1660,5900 \
  file:///absolute/path/Soul/DIAGRAMS/system-map.html
google-chrome --headless --no-sandbox --disable-gpu --disable-dev-shm-usage \
  --hide-scrollbars --virtual-time-budget=1200 \
  --screenshot=DIAGRAMS/agi-system.png --window-size=1660,1540 \
  file:///absolute/path/Soul/DIAGRAMS/agi-system.html
```

The old `integration.html` set is the detailed, source-line chart. This set is
the plain-language overview; neither is a claim about unbuilt components.
