#!/usr/bin/env python3
"""Plain-language system map of the Soul codebase, drawn from source.

No jargon-first labels: each box names a subsystem or one of its real parts.
Solid edge = wired in code. Dashed edge = not wired / not built.
Charcoal on white. No gradients, glows or decoration. SVG scales with the window.
Run: python3 DIAGRAMS/build_system_map.py
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = 1600

# fill, stroke, title ink, line ink
C = {
    "bg": "#ffffff", "paper": "#ffffff", "ink": "#000000", "muted": "#444444",
    "runtime": ("#202426", "#000000", "#ffffff", "#d6d8d9"),
    "teacher": ("#ffffff", "#000000", "#000000", "#444444"),
    "active": ("#ffffff", "#555555", "#000000", "#444444"),
    "emotion": ("#f6f6f4", "#555555", "#000000", "#444444"),
    "memory": ("#ffffff", "#555555", "#000000", "#444444"),
    "meta": ("#ffffff", "#000000", "#000000", "#444444"),
    "text": ("#ffffff", "#777777", "#000000", "#444444"),
    "missing": ("#ffffff", "#000000", "#000000", "#444444"),
    "data": ("#ffffff", "#aaaaaa", "#000000", "#555555"),
    "arrow": "#222222", "dim": "#777777", "bad": "#222222",
}


def e(s):
    return escape(str(s))


def fill(k):
    return C[k][0] if k in C else k


def stroke(k):
    if k in C:
        return C[k][1]
    return k if isinstance(k, str) and k.startswith("#") else C["arrow"]


def title_ink(k):
    return C[k][2] if k in C else C["ink"]


def line_ink(k):
    return C[k][3] if k in C else C["muted"]


def defs():
    parts = []
    for name, col in [("a", C["arrow"]), ("dim", C["dim"]), ("bad", C["bad"]),
                      ("active", C["active"][1]), ("emotion", C["emotion"][1]),
                      ("memory", C["memory"][1]), ("meta", C["meta"][1]),
                      ("runtime", C["runtime"][1]), ("teacher", C["teacher"][1]),
                      ("text", C["text"][1])]:  # noqa: E501
        parts.append(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>')
    return "<defs>" + "".join(parts) + "</defs>"


def text(x, y, s, size=16, color=None, mono=False, anchor="start", weight="normal"):
    color = color or C["ink"]
    fam = ("ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" if mono
           else "Inter, Segoe UI, Roboto, sans-serif")
    return (f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" '
            f'fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{e(s)}</text>')


def box(x, y, w, h, title, lines=(), kind="runtime", ts=17, ls=15, pad=18,
        lh=25, dash=False, title_color=None):
    f, s = fill(kind), stroke(kind)
    d = ' stroke-dasharray="7 5"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{f}" '
           f'stroke="{s}" stroke-width="1.5"{d}/>']
    out.append(text(x + pad, y + 32, title, ts, title_color or title_ink(kind), weight="700"))
    ly = y + 62
    for ln in lines:
        out.append(text(x + pad, ly, ln, ls, line_ink(kind), mono=True))
        ly += lh
    return "".join(out)


def arrow(x1, y1, x2, y2, marker="a", label=None, color=None, width=1.8,
          dash=False, ldy=-12, size=14):
    col = color or C["arrow"]
    d = ' stroke-dasharray="7 5"' if dash else ""
    out = [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" '
           f'stroke-width="{width}" marker-end="url(#{marker})"{d}/>']
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(text(mx, my + ldy, label, size, C["muted"], mono=True, anchor="middle"))
    return "".join(out)


def poly(points, marker="a", color=None, width=1.8, dash=False):
    pts = " ".join(f"{x},{y}" for x, y in points)
    d = ' stroke-dasharray="7 5"' if dash else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{color or C["arrow"]}" '
            f'stroke-width="{width}" marker-end="url(#{marker})"{d}/>')


def panel(title, subtitle, body, height, num):
    return (f'<section class="panel" id="p{num}"><div class="panel-head">'
            f'<span class="pnum">{num}</span><div><div class="ptitle">{e(title)}</div>'
            f'<div class="psub">{e(subtitle)}</div></div></div>'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
            f'preserveAspectRatio="xMidYMin meet">{defs()}'
            f'<rect width="{W}" height="{height}" fill="{C["paper"]}" '
            f'stroke="#dddddd" stroke-width="1"/>'
            f'{body}</svg></section>', height)


# ---------------------------------------------------------------- panel 1
def p1():
    b = []
    b.append(box(560, 22, 480, 96, "TEACHER  ·  external LLM  ·  NOT BUILT",
                 ["future caller of the 13 tool names"], "teacher", dash=True, ts=18))
    b.append(arrow(800, 118, 800, 156, "bad", "not connected yet", C["bad"]))
    b.append(box(540, 156, 520, 92, "ONE RUNTIME  ·  UnifiedAgent",
                 ["owns the model, memory, affect, text, rules", "engines are made and dropped per call"],
                 "runtime", ts=18))
    b.append(arrow(800, 248, 800, 292, "a"))
    b.append(box(40, 292, 1520, 58, "FOUR SUBSYSTEMS UNDER IT  ·  and one input door", [], "data", ts=18))
    cards = [
        (40, "ACTIVE INFERENCE", ["World model", "Belief filter", "Planner", "Plan scoring",
                                  "Action choice", "Learner", "Engine loop"], "active"),
        (430, "EMOTION", ["Model settings", "State & forecast", "Time step", "Observation update",
                          "Streaming engine", "Calibration"], "emotion"),
        (820, "MEMORY", ["Sensory", "Short-term", "Working", "Long-term",
                         "Lesson memory", "Journal"], "memory"),
        (1210, "META-COGNITION", ["Rule supervisor", "Belief", "Estimate", "Alarm",
                                  "Teacher feedback", "Effort control"], "meta"),
    ]
    for x, title, lines, kind in cards:
        b.append(box(x, 372, 370, 260, title, lines, kind, ts=16, ls=15, lh=25))
    b.append(box(40, 660, 1520, 80, "INPUT DOOR  ·  text perception",
                 ["opaque bytes → permanent symbol id (SYM1).  No tokenizer, no alphabet, no images."],
                 "text", ts=16, ls=15))
    return panel("THE CHILD IN ONE PICTURE", "plain names from the source · dashed = not built or not wired",
                 "".join(b), 780, 1)


# ---------------------------------------------------------------- panel 2
def p2():
    b = []
    b.append(box(40, 26, 1520, 70, "ACTIVE INFERENCE  ·  decides what to do next", [], "active", ts=19))
    parts = [
        ("WORLD MODEL", "what observations come from which hidden state; how actions change state; what is preferred", "model.rs", 0),
        ("BELIEF FILTER", "updates the current belief from the last belief, the action and the new observation", "perceive.rs", 1),
        ("CANDIDATES", "builds a small, bounded set of possible action plans", "candidates.rs", 2),
        ("PLANNER", "rolls each plan forward to predict future states and observations", "predict.rs", 3),
        ("PLAN SCORING", "scores each plan by risk and uncertainty", "efe.rs", 4),
        ("ACTION CHOICE", "turns scores and effort into an action probability", "select.rs", 5),
        ("LEARNER", "updates the world model from what happened", "learn.rs", 6),
        ("ENGINE LOOP", "runs the whole cycle and returns the step result", "engine.rs", 7),
    ]
    for title, desc, src, i in parts:
        y = 118 + i * 76
        b.append(box(40, y, 220, 62, title, [], "active", ts=15))
        b.append(box(280, y, 1120, 62, desc, [], "data", ts=14, ls=14))
        b.append(text(1420, y + 38, src, 14, C["muted"], mono=True))
        if i:
            b.append(arrow(150, y - 14, 150, y, "active"))
    b.append(box(40, 736, 1520, 80, "MAIN API", ["Engine::new(model, config)   Engine::step(observation)   Engine::snapshot()    Learner::update_likelihood()"],
                 "runtime", ts=16, ls=15))
    return panel("PART 1 — ACTIVE INFERENCE", "the part that perceives, plans, acts and learns",
                 "".join(b), 850, 2)


# ---------------------------------------------------------------- panel 3
def p3():
    b = []
    b.append(box(40, 26, 1520, 70, "EMOTION  ·  one continuous-state affect engine (not many separate emotions)",
                 [], "emotion", ts=19))
    left = [
        ("MODEL SETTINGS", "the fixed numbers that govern the dynamics"),
        ("STATE & FORECAST", "a 2-value belief about the current feeling state"),
        ("TIME STEP", "moves that state forward exactly over a time gap"),
        ("OBSERVATION UPDATE", "takes in a scalar observation and corrects the state"),
    ]
    right = [
        ("STREAMING ENGINE", "the main engine that processes a stream of records"),
        ("SQUARE-ROOT ENGINE", "the same engine with better numerical behaviour"),
        ("SENSOR ADAPTERS", "remove known offsets and whiten two channels"),
        ("NUMERICAL HEALTH", "watches covariance and prediction quality"),
        ("CALIBRATION", "fits the model settings from recorded data"),
    ]
    for i, (t, d) in enumerate(left):
        y = 122 + i * 112
        b.append(box(40, y, 700, 92, t, [d], "emotion", ts=16, ls=14, lh=22))
    for i, (t, d) in enumerate(right):
        y = 122 + i * 90
        b.append(box(820, y, 740, 78, t, [d], "emotion", ts=15, ls=14, lh=22))
    b.append(box(40, 590, 1520, 96, "HOW IT ATTACHES TO ACTIVE INFERENCE",
                 ["discrete valence → forcing and measurement into Emotion",
                  "Emotion's felt precision → back into the discrete affect, which changes how strongly the agent commits"],
                 "runtime", ts=16, ls=15, lh=26))
    b.append(box(40, 708, 1520, 80, "MAIN API", ["Engine::process(record)   Engine::predict(...)   ModelParams::validate()   calibrate(...)"],
                 "data", ts=15, ls=15))
    return panel("PART 2 — EMOTION", "one engine, with the parts that make it run",
                 "".join(b), 820, 3)


# ---------------------------------------------------------------- panel 4
def p4():
    b = []
    left = [
        (130, "SENSORY MEMORY", ["iconic · echoic · haptic", "very recent percepts, fading with time"], "text"),
        (256, "SHORT-TERM MEMORY", ["a few recent items", "hold · rehearse · recall by decay"], "memory"),
        (382, "WORKING MEMORY", ["the active workspace", "speak · bind · focus · inhibit"], "memory"),
        (508, "LONG-TERM MEMORY", ["durable, with retention scores", "events · facts · skills · priming · conditioning"], "memory"),
    ]
    for y, t, lines, k in left:
        b.append(box(40, y, 700, 110, t, lines, k, ts=17, ls=15, lh=26))
    kinds = [
        ("EPISODIC", "what happened, with time and context"),
        ("SEMANTIC", "facts and contingencies"),
        ("PROCEDURAL", "skills, by practice and strength"),
        ("PRIMING", "faster response after exposure"),
        ("CONDITIONING", "association strength from outcomes"),
    ]
    b.append(box(820, 130, 740, 60, "INSIDE LONG-TERM MEMORY", [], "memory", ts=17))
    for i, (t, d) in enumerate(kinds):
        y = 206 + i * 74
        b.append(box(840, y, 230, 60, t, [], "data", ts=14))
        b.append(box(1080, y, 460, 60, d, [], "data", ts=14))
    b.append(box(820, 590, 740, 110, "LESSON MEMORY  ·  the notebook",
                 ["typed episodes · journal · manifest", "review · retention · forget (keeps audit trail)"],
                 "runtime", ts=17, ls=15, lh=26))
    b.append(box(40, 660, 700, 90, "MAIN API", ["LessonMemory::record / recall / review / forget",
                                                "MemoryLayers::sense / speak / remember / prime / condition"],
                 "data", ts=14, ls=14, lh=24))
    b.append(box(40, 762, 1520, 62, "TEXT IS THE INPUT DOOR  ·  opaque bytes get a permanent symbol id (SYM1); no tokenizer, no alphabet",
                 [], "text", ts=15))
    return panel("PART 3 — MEMORY", "the layer kinds, named plainly · every kind reachable through one door",
                 "".join(b), 850, 4)


# ---------------------------------------------------------------- panel 5
def p5():
    b = []
    b.append(box(40, 26, 720, 300, "RULE SUPERVISOR  ·  built",
                 ["permissions: who may call which tool", "envelopes: who did what and why",
                  "probes: measure before and after teaching", "halts: stop on corruption or bad numbers",
                  "reward journal: comfort → small habit change"], "meta", ts=18, ls=15, lh=28))
    b.append(box(880, 26, 680, 300, "META-COGNITION ENGINE  ·  connected to lesson/probe path",
                 ["belief", "speed of change", "robust estimate", "alarm", "change detector",
                  "confidence calibration", "teacher feedback (interface)", "self-report", "effort control"],
                 "meta", ts=18, ls=15, lh=28))
    b.append(arrow(760, 176, 880, 176, "bad", "NO LINK", C["bad"]))
    b.append(box(40, 360, 1520, 110, "THE TWO THINGS BOTH CALLED 'METACOGNITION'",
                 ["The rule supervisor governs operations; C1–C9 is connected on lesson and probe paths.",
                  "The readiness predictor is only a modest measurement; it never transfers authority."],
                 "missing", ts=17, ls=15, lh=26))
    b.append(box(40, 500, 1520, 110, "TEACHER FEEDBACK IS ONLY AN INTERFACE",
                 ["TeacherRecord carries agreement, caller-supplied reliability, timing and confidence capability.",
                  "The embedding host registers calibration; frozen JSON still carries only polarity."],
                 "missing", ts=17, ls=15, lh=26))
    b.append(box(40, 640, 1520, 80, "MAIN API", ["Engine::new(belief, config)   Engine::step(StepInput) → StepOutput { action, telemetry }"],
                 "data", ts=15, ls=15))
    return panel("PART 4 — META-COGNITION", "what exists, and what is deliberately still open",
                 "".join(b), 750, 5)


# ---------------------------------------------------------------- panel 6
def p6():
    b = []
    b.append(box(40, 30, 330, 100, "TEACHER (external LLM)", ["not part of the architecture"],
                 "teacher", dash=True, ts=16, ls=14))
    b.append(box(460, 30, 500, 100, "UNIFIED RUNTIME", ["UnifiedAgent + the 13 tool names"],
                 "runtime", ts=16, ls=14))
    b.append(box(1060, 30, 500, 100, "COMPATIBILITY API", ["SoulModel — distinct historical semantics"],
                 "data", ts=16, ls=14))
    b.append(arrow(205, 130, 205, 210, "bad", "external LLM absent", C["bad"], dash=True))
    b.append(arrow(710, 130, 710, 210, "a"))
    targets = [
        (40, "ACTIVE INFERENCE", "Engine, Learner", "active"),
        (430, "EMOTION", "via active inference", "emotion"),
        (820, "MEMORY", "LessonMemory + layers", "memory"),
        (1210, "TEXT", "bytes → symbols", "text"),
    ]
    for x, t, d, k in targets:
        b.append(box(x, 210, 350, 90, t, [d], k, ts=15, ls=14))
    for cx in (215, 605, 995, 1385):
        b.append(arrow(710, 130, cx, 210, "a"))
    b.append(arrow(1195, 80, 1060, 80, "dim", "separate", C["dim"]))
    b.append(box(40, 340, 1520, 92, "SOLID = WIRED TODAY",
                 ["runtime → active inference → emotion; runtime → memory; runtime → text; runtime → rule supervisor"],
                 "runtime", ts=16, ls=15))
    b.append(box(40, 456, 1520, 120, "DASHED = ABSENT OR DEFERRED",
                 ["external teacher LLM and autonomous handover / placement remain out of scope",
                  "C7 requires explicit host calibration; passive text remains its own path"],
                 "missing", ts=16, ls=15, lh=27))
    return panel("HOW THE APIs CONNECT", "source-checked edges only", "".join(b), 610, 6)


# ---------------------------------------------------------------- panel 7
def p7():
    b = []
    groups = [
        (40, "ANYONE", ["run_lesson", "signal_teacher", "request_probe", "memory_health"], "runtime"),
        (430, "TEACHER OR BABY", ["perceive_text", "observe_passive"], "text"),
        (820, "TEACHER OR SUPERVISOR", ["recall_context", "recall_by_key", "checkpoint", "resume"], "memory"),
        (1210, "SUPERVISOR ONLY", ["reinforce", "forget", "replay"], "missing"),
    ]
    for x, t, tools, k in groups:
        b.append(box(x, 26, 350, 60, t, [], k, ts=15))
        for i, tool in enumerate(tools):
            b.append(box(x + 16, 100 + i * 54, 318, 46, tool, [], "data", ts=14))
    b.append(box(40, 360, 1520, 78, "THE TEACHER CANNOT WRITE DRIVES DIRECTLY",
                 ["No set_precision or factor writes. Emotion/habit remains; configured C7 is host-only and never inferred from polarity."],
                 "missing", ts=16, ls=15))
    stages = [
        ("1  MAP", ["teacher maps every tool", "and memory by hand"]),
        ("2  APPRENTICE", ["engine predicts;", "teacher ignores at first"]),
        ("3  TRAIN", ["correct reinforced,", "wrong corrected"]),
        ("4  READINESS", ["58 / 64 balanced", "readiness-only latch"]),
        ("5  SCHOOL", ["freeze core, then", "human courses,", "continual learning"]),
    ]
    for i, (t, d) in enumerate(stages):
        x = 40 + i * 306
        b.append(box(x, 470, 286, 130, t, d, "teacher" if i > 2 else "data", ts=15, ls=13, lh=23))
        if i:
            b.append(arrow(x - 20, 535, x, 535, "a"))
    return panel("TEACHER MAP AND GROWTH PATH", "13 frozen tools · readiness-only, no takeover",
                 "".join(b), 640, 7)


# ---------------------------------------------------------------- panel 8
def p8():
    b = []
    b.append(box(40, 24, 1520, 100, "TEACHER  ·  external LLM  ·  not part of the architecture",
                 ["toy callback only; no external LLM   ·   keyed judgement   ·   typed placement is host-only"],
                 "teacher", ts=17, ls=14))
    b.append(arrow(390, 124, 390, 176, "a", "comfort / judgement"))
    b.append(arrow(1220, 124, 1220, 176, "a", "knowledge placement"))
    b.append(box(40, 176, 700, 150, "EMOTION  ·  the single core engine",
                 ["the real Emotion/ crate, used directly", "active inference's affect is its precision bridge, not a copy"],
                 "emotion", ts=17, ls=14, lh=26))
    b.append(box(880, 176, 680, 150, "MEMORY HIERARCHY",
                 ["facts → semantic   ·   skills → procedural", "events → episodic   ·   temporary → short-term"],
                 "memory", ts=17, ls=14, lh=26))
    b.append(arrow(390, 326, 390, 386, "a", "shapes precision γ"))
    b.append(arrow(1220, 326, 300, 386, "dim", "stored experience", C["dim"], dash=True))
    b.append(box(40, 386, 1000, 190, "ACTIVE INFERENCE  ·  automatic, never directly touched",
                 ["perceive → plan → score G → select → act → learn", "teacher never writes A / B / C / D / E or γ",
                  "minimises free energy; emotion sets how sharply"], "active", ts=17, ls=14, lh=28))
    b.append(box(1080, 386, 480, 190, "META-COGNITION",
                 ["C1–C9 previews a cloned validated state", "pre-commit gate: stop/continue veto",
                  "58/64 latch is informational; no learned placement"], "meta", ts=17, ls=14, lh=28))
    b.append(arrow(1040, 480, 1080, 480, "a", "pre-commit gate", C["arrow"]))
    b.append(poly([(1560, 124), (1580, 124), (1580, 560), (1560, 560)], "bad", C["bad"], 1.8, True))
    b.append(text(1180, 548, "teacher ↔ metacognition: after autonomy only", 13, C["muted"], mono=True))
    b.append(box(40, 604, 1520, 82, "THE CHAIN",
                 ["teacher judges an action → Emotion shapes Active Inference → Active Inference constrains metacognition actions"],
                 "runtime", ts=16, ls=15))
    return panel("RUNTIME FLOW — IMPLEMENTED AND DEFERRED EDGES",
                 "solid = connected in current runtime · dashed = absent or deferred",
                 "".join(b), 720, 8)


# ---------------------------------------------------------------- panel 9
def p9():
    b = []
    b.append(box(40, 26, 600, 92, "TYPED HOST PLACEMENT ONLY",
                 ["trusted host API, not a JSON tool"], "teacher", ts=17, ls=14))
    b.append(arrow(640, 72, 760, 72, "a"))
    b.append(box(760, 26, 800, 92, "HIERARCHICAL MEMORY",
                 ["one format and one owner per store"], "memory", ts=17, ls=14))
    rows = [
        ("FACTS", "semantic memory"),
        ("SKILLS", "procedural memory"),
        ("EVENTS", "episodic / lesson memory"),
        ("TEMPORARY", "short-term memory"),
        ("CURRENT TASK", "working memory"),
    ]
    for i, (kind, where) in enumerate(rows):
        y = 150 + i * 78
        b.append(box(760, y, 230, 62, kind, [], "data", ts=14))
        b.append(box(1010, y, 550, 62, where, [], "memory", ts=14))
    b.append(box(40, 150, 600, 190, "TEACHER + HOST BOUNDARIES",
                 ["teacher judges one action through the frozen tool surface", "host routes placement through MemoryLayers",
                  "never write drives, precision or raw habit values"], "teacher", ts=16, ls=14, lh=28))
    b.append(box(40, 370, 600, 130, "WHAT COMES LATER",
                 ["metacognition learns where to put knowledge", "then takes over placement and action"],
                 "meta", ts=16, ls=14, lh=28))
    b.append(poly([(640, 430), (760, 430), (760, 480)], "bad", C["bad"], 1.8, True))
    b.append(text(660, 420, "learned later", 12.5, C["muted"], mono=True))
    b.append(box(40, 542, 1520, 70, "WHY IT IS PERSISTED",
                 ["stores have layer-specific bounded retention; recall is not a permanence guarantee"],
                 "runtime", ts=16, ls=15))
    return panel("MEMORY PLACEMENT — TEACHER NOW, METACOGNITION LATER",
                 "hierarchical persistence · placement itself becomes a learned act",
                 "".join(b), 650, 9)


# ------------------------------------------------------- the unified AGI system
def agi_system():
    """One diagram: the whole child as a single system built on its subsystems."""
    b = []

    # ---- teacher, outside the system boundary
    b.append(box(80, 30, 800, 100, "TEACHER  ·  external  ·  not part of the architecture",
                 ["judges one action: reward / punish", "never writes A / B / C / D / E or precision"],
                 "teacher", ts=16, ls=14, lh=26))
    b.append(box(1050, 30, 480, 100, "HOST-SIDE PLACEMENT",
                 ["typed API · no new JSON tool", "facts · skills · events · task"],
                 "teacher", ts=16, ls=14, lh=26))

    # ---- the one child system
    b.append('<rect x="40" y="160" width="1520" height="1140" fill="none" '
             'stroke="#000000" stroke-width="1.5"/>')
    b.append(text(60, 190, "ONE CHILD SYSTEM  ·  UnifiedAgent owns the parts", 15, C["ink"],
                  mono=True, weight="700"))

    # ---- the causal chain, left column
    b.append(box(80, 230, 800, 170, "1  ·  EMOTION  ·  the single core driver",
                 ["one engine: settings · state & forecast · time step",
                  "observation update · streaming filter · calibration",
                  "active inference's affect is its bridge, not a second engine"],
                 "emotion", ts=16, ls=14, lh=30))
    b.append(box(80, 480, 800, 190, "2  ·  ACTIVE INFERENCE  ·  automatic",
                 ["perceive → plan → score free energy → select → act → learn",
                  "it minimises free energy by itself",
                  "the teacher never touches its model or precision"],
                 "active", ts=16, ls=14, lh=30))
    b.append(box(80, 750, 800, 170, "3  ·  META-COGNITION  ·  downstream",
                 ["rule supervisor: permissions · envelopes · probes · halts",
                  "C1–C9 engine: belief · estimate · alarm · confidence · effort",
                  "its actions are shaped by active inference"],
                 "meta", ts=16, ls=14, lh=30))
    b.append(box(80, 1000, 800, 100, "HANDOVER  ·  NOT READY",
                 ["pre-label Laplace predictor · balanced 58/64 latch", "readiness only · no authority transfer"],
                 "runtime", ts=15, ls=14, lh=26))
    b.append(box(80, 1160, 800, 110, "INPUT DOOR  ·  text perception",
                 ["opaque bytes → permanent symbol id", "no tokenizer, no alphabet, no images"],
                 "text", ts=15, ls=14, lh=28))

    # ---- memory, right column
    b.append(box(1050, 230, 480, 780, "HIERARCHICAL MEMORY",
                 ["FACTS → semantic",
                  "SKILLS → procedural",
                  "EVENTS → episodic",
                  "TEMPORARY → short-term",
                  "CURRENT TASK → working",
                  "",
                  "one door: MemoryLayers",
                  "right layer, not a bigger corpus"],
                 "memory", ts=16, ls=14, lh=90))
    b.append(box(1050, 1060, 480, 150, "DEFERRED  ·  META-COGNITION",
                 ["no learned placement policy", "readiness remains disabled"],
                 "meta", ts=15, ls=14, lh=30))

    # ---- the designed chain
    b.append(arrow(480, 130, 480, 230, "a", "judgement of one action", ldy=-14))
    b.append(arrow(480, 400, 480, 480, "a", "shaped precision", ldy=-14))
    b.append(arrow(480, 670, 480, 750, "a", "shaped actions", ldy=-14))
    b.append(arrow(1290, 130, 1290, 230, "a", "host placement API", ldy=-14))
    b.append(arrow(880, 575, 1050, 575, "a", "lived experience", size=13, ldy=-10))
    b.append(poly([(80, 1215), (20, 1215), (20, 575), (80, 575)], "a", C["arrow"], 1.6))
    b.append(text(24, 565, "bytes in", 12.5, C["muted"], mono=True))

    # ---- the one gated, delayed edge
    b.append(poly([(880, 80), (980, 80), (980, 835), (880, 835)],
                  "bad", C["bad"], 1.6, True))
    b.append(text(890, 824, "disabled: predictor missing", 12.5, C["muted"], mono=True))

    return panel("UNIFIED RUNTIME — CURRENT BOUNDARIES",
                 "external teacher · one core emotion · automatic active inference · downstream metacognition · hierarchical memory",
                 "".join(b), 1320, 10)


PANELS = [p1(), p2(), p3(), p4(), p5(), p6(), p7(), p8(), p9()]
AGI = agi_system()

CSS = f"""
* {{ box-sizing: border-box; }}
html {{ background: #ffffff; }}
body {{ margin:0; padding:36px 32px 64px; background:#ffffff; color:#000000;
       font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       -webkit-font-smoothing: antialiased; }}
header, .panel, footer {{ max-width:{W}px; margin-left:auto; margin-right:auto; }}
header {{ margin-bottom:32px; }}
h1 {{ font-size:30px; font-weight:650; letter-spacing:-0.02em; margin:0 0 10px;
      padding-bottom:14px; border-bottom:2px solid #000000; }}
.meta {{ color:#444444; font-size:13px; line-height:1.6;
         font-family: ui-monospace, Menlo, Consolas, monospace; }}
.legend {{ display:flex; gap:26px; flex-wrap:wrap; margin-top:16px; font-size:13px; color:#444444; }}
.legend span {{ display:inline-flex; align-items:center; gap:8px; }}
.key-line {{ width:22px; height:0; border-top:2px solid #000000; display:inline-block; }}
.key-line.dash {{ border-top-style:dashed; }}
.key-block {{ width:12px; height:12px; background:#202426; display:inline-block; }}
.panel {{ margin-bottom:40px; }}
.panel-head {{ display:flex; gap:12px; align-items:flex-start; margin:0 0 12px;
               padding-bottom:10px; border-bottom:1px solid #d8d8d8; }}
.pnum {{ width:28px; height:28px; flex:0 0 28px; background:#000000; color:#ffffff;
         display:grid; place-items:center; font:600 13px ui-monospace, Menlo, monospace; }}
.ptitle {{ font-size:19px; font-weight:650; line-height:1.25; }}
.psub {{ font-family:ui-monospace, Menlo, Consolas, monospace; font-size:12px;
         color:#555555; margin-top:4px; }}
svg {{ display:block; width:100%; height:auto; }}
footer {{ border-top:1px solid #d8d8d8; padding-top:16px; color:#444444;
          font-size:13px; line-height:1.7; }}
"""

LEGEND = (
    '<span><i class="key-block"></i>runtime (charcoal)</span>'
    '<span><i class="key-line"></i>wired today</span>'
    '<span><i class="key-line dash"></i>not built / not wired</span>'
)


def page(panels, standalone=False):
    body = "".join(p[0] for p in panels)
    head = ""
    if not standalone:
        head = ("<header><h1>Soul — components, connections, teacher map</h1>"
                '<div class="meta">source-only map · solid = wired · dashed = not built / not wired'
                " · DIAGRAMS/build_system_map.py</div>"
                f'<div class="legend">{LEGEND}</div></header>')
    foot = ("<footer>Every name here is a real subsystem or part of one, read from source. "
            "The external teacher LLM and learned placement policy are absent; C7 requires explicit host calibration. The signed readiness latch is informational only; dashed edges mark absent authority-transfer paths.</footer>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>Soul system map</title><style>{CSS}</style></head><body>{head}{body}{foot}</body></html>")


AGI_LEGEND = (
    '<span><i class="key-block"></i>the child (charcoal = runtime)</span>'
    '<span><i class="key-line"></i>designed chain</span>'
    '<span><i class="key-line dash"></i>absent or deferred</span>'
)


def agi_page():
    head = ("<header><h1>Soul — one unified runtime</h1>"
            '<div class="meta">the whole child as a single system · the teacher is outside it · '
            "plain-language topology · DIAGRAMS/build_system_map.py</div>"
            f'<div class="legend">{AGI_LEGEND}</div></header>')
    foot = ("<footer>One child system, built from its real subsystems. The teacher is outside: it judges "
            "one action; typed placement stays behind the MemoryLayers host door; it cannot write drives or precision. "
            "Emotion drives active inference, which stays automatic; active inference shapes metacognition. "
            "C7 is unavailable without explicit host calibration, and the bounded signed predictor only reports readiness; it cannot take over. "
            "Memory retention is layer-bounded, not permanent.</footer>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>Soul — unified runtime</title><style>{CSS}</style></head>"
            f"<body>{head}{AGI[0]}{foot}</body></html>")


def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT / "system-map.html").write_text(page(PANELS), encoding="utf-8")
    for i, p in enumerate(PANELS, 1):
        (ROOT / f"system-panel-{i}.html").write_text(page([p], standalone=True), encoding="utf-8")
    (ROOT / "agi-system.html").write_text(agi_page(), encoding="utf-8")
    print(f"wrote system-map.html, {len(PANELS)} panels and agi-system.html to {ROOT}")


if __name__ == "__main__":
    main()
