#!/usr/bin/env python3
"""Generate an HTML/SVG chart of the integration actually merged on main.

Every label is taken from the source tree at b745b2e. No external assets,
no CDN, no JavaScript. Run: python3 DIAGRAMS/build_chart.py
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = 1560

C = {
    "bg": "#0b1020",
    "paper": "#101830",
    "grid": "#1b2a4a",
    "ink": "#e8eef8",
    "muted": "#9fb3d9",
    "agent": ("#17325c", "#5b9cff"),
    "meta": ("#3a2350", "#c792ea"),
    "ai": ("#0f3b3b", "#4fd1c5"),
    "emo": ("#4a2a12", "#f6ad55"),
    "mem": ("#123a2a", "#68d391"),
    "ghost": ("#1a1f2e", "#6b7690"),
    "data": ("#22293a", "#a0aec0"),
    "gate": ("#4a1d24", "#fc8181"),
    "arrow": "#7fa8e0",
    "arrow_dim": "#6b7690",
    "bad": "#fc8181",
}


def e(s):
    return escape(str(s))


def fill(kind):
    return C[kind][0] if kind in C else kind


def stroke(kind):
    return C[kind][1] if kind in C else (kind if isinstance(kind, str) and kind.startswith("#") else C["arrow"])


def defs():
    parts = []
    for name, col in [
        ("a", C["arrow"]), ("dim", C["arrow_dim"]), ("bad", C["bad"]),
        ("ai", C["ai"][1]), ("emo", C["emo"][1]), ("mem", C["mem"][1]),
        ("meta", C["meta"][1]), ("agent", C["agent"][1]), ("gate", C["gate"][1]),
    ]:
        parts.append(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>'
        )
    return "<defs>" + "".join(parts) + "</defs>"


def text(x, y, s, size=15, color=None, mono=False, anchor="start", weight="normal", spacing=None):
    color = color or C["ink"]
    fam = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" if mono else "Inter, Segoe UI, Roboto, sans-serif"
    sp = f' letter-spacing="{spacing}"' if spacing else ""
    return (
        f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" '
        f'fill="{color}" text-anchor="{anchor}" font-weight="{weight}"{sp}>{e(s)}</text>'
    )


def box(x, y, w, h, title, lines=(), kind="agent", title_size=16, line_size=13.5,
        dash=False, title_color=None, pad=16, lh=20):
    f, s = fill(kind), stroke(kind)
    d = ' stroke-dasharray="7 5"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{s}" stroke-width="1.6"{d}/>']
    tc = title_color or C["ink"]
    out.append(text(x + pad, y + 27, title, title_size, tc, mono=False, weight="700"))
    ly = y + 52
    for ln in lines:
        out.append(text(x + pad, ly, ln, line_size, C["muted"], mono=True))
        ly += lh
    return "".join(out)


def arrow(x1, y1, x2, y2, marker="a", label=None, color=None, width=2, dash=False, label_dy=-9):
    col = color or C["arrow"]
    d = ' stroke-dasharray="6 5"' if dash else ""
    out = [
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" '
        f'stroke-width="{width}" marker-end="url(#{marker})"{d}/>'
    ]
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(text(mx, my + label_dy, label, 12.5, C["muted"], mono=True, anchor="middle"))
    return "".join(out)


def poly(points, marker="a", color=None, width=2, dash=False):
    col = color or C["arrow"]
    pts = " ".join(f"{x},{y}" for x, y in points)
    d = ' stroke-dasharray="6 5"' if dash else ""
    return (
        f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{width}" '
        f'marker-end="url(#{marker})"{d}/>'
    )


def panel(title, subtitle, body, height, num):
    out = [
        f'<section class="panel" id="p{num}">',
        f'<div class="panel-head"><span class="pnum">{num}</span><div>'
        f'<div class="ptitle">{e(title)}</div><div class="psub">{e(subtitle)}</div></div></div>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}">',
        defs(),
        f'<rect width="{W}" height="{height}" fill="{C["paper"]}" rx="14"/>',
        body,
        "</svg></section>",
    ]
    return "".join(out), height


def p1():
    b = []
    b.append(box(560, 18, 440, 74, "135M TEACHER — NOT BUILT",
                 ["future caller of the 13 frozen tool names"], "ghost", dash=True, title_size=17))
    b.append(arrow(780, 92, 780, 116, "meta", "tool calls"))
    b.append(box(520, 116, 520, 122, "METACOGNITION  ·  field of UnifiedAgent", [
        "authorize(actor, tool) → allow / deny",
        "OpEnvelope(op_id, actor, op, at_ns, cause, key, detail)",
        "teacher-off probes · strict ProbeGate · structured halt",
        "teacher → reinforce / forget / replay = Permission error",
    ], "meta", line_size=13.5, lh=19))
    b.append(arrow(780, 238, 780, 268, "agent"))
    b.append(box(250, 268, 1060, 250, "UnifiedAgent  ·  the only long-lived owner", [], "agent", title_size=19))
    cols = [
        (285, ["config", "model  (factors A–E)", "evidence  (Dirichlet counts)", "memory  (LessonMemory)", "layers  (MemoryLayers)"]),
        (655, ["affect  (γ̄, γ̂, continuous)", "text  (TextChannel / SYM1)", "metacognition", "passive  (belief, previous)", "pending_snapshot"]),
        (1025, ["restore_pending", "env_rng", "next_trial", "opened_from", "report"]),
    ]
    for x, lines in cols:
        for i, ln in enumerate(lines):
            b.append(text(x, 320 + i * 25, ln, 14, C["muted"], mono=True))
    b.append(text(280, 492, "NO Engine field  ·  NO Learner field — both are created and dropped inside each call", 14.5, C["gate"], mono=True, weight="700"))
    paths = [
        (40, 300, "PATH A · passive text", "perceive_text → observe_passive\nA learned, B untouched", "ai"),
        (375, 350, "PATH B · active lesson", "run_lesson_with → prepare_step\nsnapshot carries continuity", "emo"),
        (760, 300, "PATH C · memory", "LessonMemory + MemoryLayers\nevery layer kind reachable", "mem"),
        (1105, 390, "PATH D · checkpoint", "AIWM · ALPH1 · EMST v2 · ESNP\nmemory dir + config", "data"),
    ]
    for x, w, t, lines, k in paths:
        b.append(arrow(780, 518, x + w / 2, 556, "dim", dash=True))
        b.append(box(x, 556, w, 116, t, lines.split("\n"), k, title_size=14, line_size=12.5, lh=18))
    return panel("THE INTEGRATION — OWNERSHIP MAP", "source: src/unified/agent.rs · src/unified/metacognition.rs · b745b2e", "".join(b), 700, 1)


def p2():
    b = []
    b.append(box(40, 40, 360, 96, "CALL 1 · perceive_text(bytes, actor)",
                 ["authorize → TextChannel.perceive", "one scalar's UTF-8 bytes → symbol (SYM1)"], "ai", title_size=14.5))
    b.append(arrow(400, 88, 470, 88, "a", "framed scalar"))
    b.append(box(470, 30, 430, 118, "CALL 2 · observe_passive(bytes, actor)",
                 ["perceive_text first, then passive::observe(", "model, PassiveState, evidence, config, symbol)"], "ai", title_size=14.5))
    steps = [
        "1   Learner over &mut model, seeded from owned evidence",
        "2   filter_initial_step / filter_step(belief, action 0, symbol)",
        "3   predict_observation BEFORE conditioning → surprise = −ln p(o)",
        "4   update_likelihood   → learns A; B deliberately untouched",
        "5   export_evidence   → agent owns the counts again",
        "6   drop Learner; PassiveState.belief / previous updated",
    ]
    b.append(arrow(900, 88, 960, 88, "a"))
    for i, s in enumerate(steps):
        y = 30 + i * 94
        b.append(box(960, y, 550, 76, s, [], "data", title_size=13.5))
        if i:
            b.append(arrow(1235, y - 18, 1235, y, "dim"))
    b.append(box(470, 200, 430, 110, "WRITTEN EPISODE  ·  EP02", [
        "stage 2 · FLAG_PASSIVE · action 0", "teacher_signal 0 · neutral affect fields", "context = previous symbol id",
    ], "mem", title_size=14.5, line_size=13, lh=19))
    b.append(box(40, 200, 360, 110, "AFFECT LOOP DOES NOT RUN", [
        "it needs candidate G values", "test: affect snapshot bit-identical", "before / after the passive stream",
    ], "emo", title_size=14.5, line_size=13, lh=19))
    b.append(box(40, 600, 1470, 140, "OWNERSHIP IN MOTION", [
        "Long-lived in UnifiedAgent:  model · evidence · PassiveState.belief · config",
        "Short-lived inside the call:  Learner (borrows &mut model)  →  created, used, exported, dropped",
        "Surprise comes from the predictive marginal BEFORE the observation is conditioned in.",
        "Symbol identity is total: the same scalar bytes always resolve to the same discovered id.",
    ], "agent", title_size=15, line_size=14, lh=24))
    return panel("PATH A — PASSIVE TEXT (NO ACTION, NO TEACHER)", "source: src/unified/agent.rs::perceive_text / observe_passive · src/unified/passive.rs::observe", "".join(b), 760, 2)


def p3():
    b = []
    b.append(box(40, 24, 480, 70, "run_lesson_with(stage, trials, steps, teacher)", [], "emo", title_size=15))
    blocks = [
        (40, 130, 360, "BASELINE PROBE BLOCK", ["run_probe_block(stage, 24)", "FLAG_PROBE | FLAG_NO_TEACHER", "no callback · no reinforcement"], "data"),
        (440, 130, 640, "TEACHING TRIALS", ["trial = memory.next_trial() (durable cursor)", "teacher judges each step; metacognition reinforces", "signal_teacher → habit delta on factor E"], "emo"),
        (1120, 130, 390, "POST PROBE BLOCK", ["same 24-step teacher-off block", "no callback · no reinforcement", "rate of taught action measured again"], "data"),
    ]
    for x, y, w, t, lines, k in blocks:
        b.append(box(x, y, w, 116, t, lines, k, title_size=14, line_size=12.5, lh=18))
    b.append(arrow(400, 188, 440, 188, "a"))
    b.append(arrow(1080, 188, 1120, 188, "a"))
    b.append(arrow(1315, 246, 1315, 290, "gate"))
    b.append(box(760, 290, 750, 82, "ProbeGate  (strict)", [
        "passed = after_rate > baseline_rate + margin",
    ], "gate", title_size=15, line_size=13.5))
    b.append(text(760, 412, "ONE STEP INSIDE A TEACHING TRIAL — Engine exists only inside this block", 15, C["ink"], weight="700"))
    inner = [
        ("prepare_step", "Engine::new(&mut model) → restore_snapshot(pending_snapshot) → restore_evidence(owned)"),
        ("engine.step(o)", "C2 filter → C8 beam → C4 EFE → C6 EmotionCoupling.step → C5 select → C7 learn → work"),
        ("publish", "flush · export_evidence · engine.snapshot() → affect fields copied from snapshot"),
        ("drop Engine", "continuity is DATA: pending_snapshot + evidence + env_rng; no stored Engine/Learner"),
        ("write", "EP02 episode + review + long-term episodic layer mirror + trace"),
        ("teacher", "teacher(&memory, &pending, &Metacognition) — read-only supervisor, returns Some(±1) or None"),
        ("signal_teacher", "habit E delta +0.25 / 0 / −0.25, clamp [−4,+4], journal OpMarker/Reinforcement"),
    ]
    for i, (tag, desc) in enumerate(inner):
        y = 440 + i * 74
        b.append(box(40, y, 145, 60, tag, [], "agent", title_size=13.5))
        b.append(box(195, y, 1315, 60, desc, [], "data", title_size=12.5))
        if i:
            b.append(arrow(110, y - 14, 110, y, "dim"))
    b.append(box(40, 970, 1470, 76, "WHY IT LOOKS LIKE THIS", [
        "The per-step snapshot is taken before the engine is dropped and restored at the next step — that is how a lesson stays deterministic without storing an Engine.",
    ], "agent", title_size=14, line_size=13.5))
    return panel("PATH B — ACTIVE LESSON, PROBES, AND REWARD", "source: src/unified/agent.rs::run_lesson_with / prepare_step / signal_teacher / run_probe_block", "".join(b), 1070, 3)


def p4():
    b = []
    b.append(box(40, 40, 430, 330, "LessonMemory  ·  the lesson front desk", [
        "tick / now_ns / step_ns", "sense → trace id", "record → episode key", "recall_by_key / context / recent / latest", "review → retention", "forget → tombstone", "enforce_stage_cap", "commit → stores + manifest", "journal: Review, Tombstone, OpMarker",
    ], "mem", title_size=15, line_size=13, lh=27))
    b.append(box(510, 40, 470, 330, "MemoryLayers  ·  door to every kind", [
        "sensory ring (iconic / echoic / haptic)", "short-term: hold, rehearse", "working: speak, bind, focus, inhibit", "long-term episodic", "long-term semantic facts", "long-term procedural skills", "priming · conditioning", "facade() → all 57 façade operations", "multi-model loader reachable at crate door",
    ], "mem", title_size=15, line_size=13, lh=27))
    b.append(box(1020, 40, 490, 330, "SAVED FORMS  ·  what survives a restart", [
        "LEP1 / EP02   episode log", "JRN1          journal", "LTR1          raw trace mirror", "MANIFEST.json index + clock + epoch", "ALPH1         Dirichlet evidence", "EMST v2       affect state + config", "ESNP          episode snapshot", "SYM1          discovered symbols", ".smem/.stmem/.wmem/.ltm when persisted",
    ], "data", title_size=15, line_size=13, lh=27))
    b.append(arrow(470, 200, 510, 200, "mem"))
    b.append(arrow(980, 200, 1020, 200, "mem"))
    b.append(poly([(1250, 400), (1250, 430), (250, 430), (250, 372)], "mem", dash=True))
    b.append(text(750, 422, "recall from any layer → agent context for the next step", 13.5, C["muted"], mono=True, anchor="middle"))
    b.append(box(40, 460, 1470, 100, "TEACHER STORAGE ROUTES THROUGH PERMISSION", [
        "facts → semantic  |  skills → procedural  |  events → episodic / lesson  |  temporary → short-term  |  current task → working",
        "off the everyday path does NOT mean unwired — every kind has a named door on MemoryLayers.",
    ], "agent", title_size=14.5, line_size=13.5, lh=24))
    return panel("PATH C — MEMORY, EVERY KIND BEHIND ONE DOOR", "source: src/memory/mod.rs · src/memory/layers.rs · src/memory/journal.rs", "".join(b), 590, 4)


def p5():
    b = []
    b.append(box(40, 30, 360, 80, "checkpoint(dir, actor)", [], "meta", title_size=16))
    arts = [
        (40, 150, 220, "AIWM", ["factors A–E"]),
        (285, 150, 220, "ALPH1", ["Dirichlet counts"]),
        (530, 150, 220, "EMST v2", ["t,u,m,P,ℓ · γ̄ · γ̂", "config · params · eta"]),
        (775, 150, 220, "ESNP", ["belief · prev action", "steps · RNGs · eta"]),
        (1020, 150, 220, "memory dir", ["episodes · journal", "manifest · traces"]),
        (1265, 150, 245, "config text", ["+ digest", "resume refuses mismatch"]),
    ]
    for x, y, w, t, lines in arts:
        b.append(box(x, y, w, 110, t, lines, "data", title_size=15, line_size=12.5, lh=19))
    b.append(f'<line x1="220" y1="110" x2="220" y2="130" stroke="{C["arrow"]}" stroke-width="2"/>')
    b.append(f'<line x1="150" y1="130" x2="1387" y2="130" stroke="{C["arrow"]}" stroke-width="2"/>')
    for cx in (150, 395, 640, 885, 1130, 1387):
        b.append(arrow(cx, 130, cx, 150, "a"))
    b.append(box(40, 320, 1470, 80, "resume(dir, config, allow_config_change = false)", [], "meta", title_size=16))
    steps = ["parse all artifacts", "config equality check", "open memory (verify before sync)", "build UnifiedAgent", "install evidence", "apply snapshot at first step"]
    for i, s in enumerate(steps):
        x = 40 + i * 248
        b.append(box(x, 440, 230, 74, s, [], "agent", title_size=12.5))
        if i:
            b.append(arrow(x - 18, 477, x, 477, "a"))
    b.append(box(40, 550, 1470, 84, "NO FABRICATED FIELDS ON THE V2 PATH", [
        "legacy v1 checkpoint without ESNP opens with exact = false (old behaviour, now labelled instead of silent).",
    ], "gate", title_size=14, line_size=13.5))
    return panel("PATH D — WHOLE-MIND CHECKPOINT", "source: src/unified/checkpoint.rs · src/memory/{emotion,snapshot}.rs", "".join(b), 660, 5)


def p6():
    b = []
    cols = [
        (40, 330, "ANYONE", ["run_lesson", "signal_teacher", "request_probe", "memory_health"], "agent"),
        (400, 330, "TEACHER OR BABY", ["perceive_text", "observe_passive"], "ai"),
        (760, 330, "TEACHER OR METACOGNITION", ["recall_context", "recall_by_key", "checkpoint", "resume"], "mem"),
        (1120, 390, "METACOGNITION ONLY", ["reinforce", "forget", "replay"], "gate"),
    ]
    for x, w, t, tools, k in cols:
        b.append(box(x, 40, w, 300, t, [], k, title_size=14.5))
        for i, tool in enumerate(tools):
            b.append(box(x + 18, 88 + i * 48, w - 36, 40, tool, [], "data", title_size=13))
    b.append(box(40, 380, 1470, 96, "FORBIDDEN TOOL NAMES  (schema test pins this)", [
        "set_preference  ·  set_precision  ·  query_belief",
        "teacher calling reinforce / forget / replay → AgentError::Permission AND a journaled denial attempt",
    ], "gate", title_size=14.5, line_size=13.5, lh=24))
    b.append(box(40, 510, 1470, 88, "EFFECTS", [
        "Read: recall_context, recall_by_key, memory_health    |    Mutate: every other tool (always enveloped, journaled)",
        "The 13 names are frozen — they are the training target for the 135M teacher that does not exist yet.",
    ], "agent", title_size=14.5, line_size=13.5, lh=24))
    return panel("THE FROZEN 13-TOOL SURFACE AND ITS PERMISSIONS", "source: src/unified/metacognition.rs::TOOL_NAMES / permission_of / effect_of / FORBIDDEN_TOOLS", "".join(b), 620, 6)


PANELS = [p1(), p2(), p3(), p4(), p5(), p6()]

CSS = f"""
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:28px; background:{C['bg']}; color:{C['ink']};
       font-family:Inter,'Segoe UI',Roboto,sans-serif; }}
header {{ max-width:{W}px; margin:0 auto 26px; }}
h1 {{ font-size:30px; margin:0 0 6px; letter-spacing:-.5px; }}
.meta {{ color:{C['muted']}; font-size:14px; font-family:ui-monospace,Menlo,monospace; }}
.legend {{ display:flex; gap:18px; flex-wrap:wrap; margin-top:14px; font-size:13px; color:{C['muted']}; }}
.legend span {{ display:inline-flex; align-items:center; gap:7px; }}
.dot {{ width:11px; height:11px; border-radius:3px; display:inline-block; }}
.panel {{ max-width:{W}px; margin:0 auto 30px; }}
.panel-head {{ display:flex; gap:14px; align-items:center; margin:0 0 10px 4px; }}
.pnum {{ width:34px; height:34px; border-radius:9px; background:{C['agent'][0]};
        border:1px solid {C['agent'][1]}; display:grid; place-items:center; font-weight:700; color:{C['ink']}; }}
.ptitle {{ font-size:19px; font-weight:700; }}
.psub {{ font-family:ui-monospace,Menlo,monospace; font-size:12.5px; color:{C['muted']}; margin-top:3px; }}
svg {{ display:block; border-radius:14px; }}
footer {{ max-width:{W}px; margin:8px auto 0; color:{C['muted']}; font-size:13px; line-height:1.7; }}
"""

LEGEND = "".join(
    f'<span><i class="dot" style="background:{fill(k)};border:1px solid {stroke(k)}"></i>{name}</span>'
    for name, k in [
        ("UnifiedAgent", "agent"), ("Metacognition", "meta"), ("Active inference", "ai"),
        ("Emotion", "emo"), ("Memory", "mem"), ("Stored / data", "data"),
        ("not built (teacher)", "ghost"), ("gate / forbidden", "gate"),
    ]
)


def page(panels, standalone=False):
    body = "".join(p[0] for p in panels)
    total = sum(p[1] for p in panels) + 120 * len(panels)
    head = ""
    if not standalone:
        head = (
            "<header><h1>Soul — the integration as it exists on main</h1>"
            '<div class="meta">commit b745b2e · drawn from merged source, not from the design document'
            " · generated by DIAGRAMS/build_chart.py</div>"
            f'<div class="legend">{LEGEND}</div></header>'
        )
    foot = (
        "<footer>Nothing in these panels is aspirational: every box is a field, function, store or permission"
        " present in src/unified/, src/memory/ and the three pillar crates. The teacher model, its system prompt,"
        " a curriculum runner, body/vision and long-run autonomy are deliberately absent — they do not exist in the code.</footer>"
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>Soul integration chart</title><style>{CSS}</style></head><body>{head}{body}{foot}</body></html>"
    )


def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT / "integration.html").write_text(page(PANELS), encoding="utf-8")
    for i, p in enumerate(PANELS, 1):
        (ROOT / f"panel-{i}.html").write_text(page([p], standalone=True), encoding="utf-8")
    print(f"wrote integration.html and {len(PANELS)} panel files to {ROOT}")


if __name__ == "__main__":
    main()
