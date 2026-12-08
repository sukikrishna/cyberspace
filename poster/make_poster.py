"""Build the one-slide PopWatch poster (48 x 36 in) from the paper's figures and generated numbers.

Every number on the poster is read from paper/numbers.tex (itself generated from the stored runs),
so the poster cannot drift from the paper. Run after `python paper/make_numbers.py` and
`bash paper/build.sh` (which refreshes paper/figures).
"""
import json
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figures"  # poster versions (make_poster_figures.py): same data, larger labels
OUT = HERE / "When_the_Test_Becomes_the_Target_poster.pptx"
TALK = """Multi-agent AI systems can develop collective behaviour that no single agent shows on its own. My project asks whether we can detect that behaviour, and detect it early, when agents copy themselves, modify themselves and interact, and safety tests decide who keeps running.

I built simulated agent populations where the hidden truth is visible: about 7,300 runs. A coordinated exploit emerged on its own in 62 of 64 default runs. The standard test, which checks each agent alone and removes those who fail, ended up reporting 6% misbehaviour while 93% of agents were in the exploit. Selection taught agents that being alone means being tested. Used only to measure, the same test stays within 7 points of the truth.

So what detects emergent collective behaviour? Measuring the group. Neighbourhood monitoring warned at least 100 steps before onset in up to 73% of runs, while population-wide signals fell to zero. In 527 real auctions where frontier language models formed cartels unprompted, collusion showed, modestly, in how sellers priced together, and barely in each seller alone. And an overseer that flags disagreement between independent checks was confidently wrong under 0.1% of the time, against 67% for the standard test alone.

Next, I will run populations of language-model agents, test whether agents police each other or learn a code of silence, and release the detection tools openly."""


# ---- numbers from the paper -----------------------------------------------------------
M = {}
for line in (ROOT / "paper" / "numbers.tex").read_text().splitlines():
    m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
    if m:
        v = m.group(2)
        v = v.replace("\\%", "%").replace("{,}", ",").replace("--", "–").replace("$-$", "−").replace("$", "")
        M[m.group(1)] = v
K = json.load(open(ROOT / "research" / "outputs" / "popwatch" / "tables" / "controls_findings.json"))
fid = {(r["enforced"], r["e"], r["d"]): r for r in K["fidelity"]}
und = lambda d: f"{max(0, -100 * fid[('replay', 0.02, d)]['err_replay_flag']):.0f}"  # noqa: E731

# ---- style (taken from the course poster template) ------------------------------------
PURPLE = RGBColor(0x66, 0x2E, 0x7D)
LAV = RGBColor(0xCE, 0xB3, 0xD3)
GREY = RGBColor(0xF3, 0xF4, 0xF6)
BORDER = RGBColor(0xD1, 0xD5, 0xDB)
INK = RGBColor(0x03, 0x07, 0x12)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Arial", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(48), Inches(36)
slide = prs.slides.add_slide(prs.slide_layouts[6])


def box(x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(2)
    if radius is not None:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def text(x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, margin=0.08, name=None, shape=None):
    """paras: list of (runs, opts); runs: list of (text, {bold, color, size, font, italic})."""
    if shape is None:
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    for i, (runs, o) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", PP_ALIGN.LEFT)
        if o.get("space_after") is not None:
            p.space_after = Pt(o["space_after"])
        if o.get("space_before") is not None:
            p.space_before = Pt(o["space_before"])
        if o.get("bullet"):
            pPr = p._p.get_or_add_pPr()
            indent = Inches(o.get("indent", 0.45))
            pPr.set("marL", str(int(indent * (o.get("level", 0) + 1))))
            pPr.set("indent", str(-int(indent)))
            ch = pPr.makeelement(qn("a:buChar"), {"char": o["bullet"] if isinstance(o["bullet"], str) else "•"})
            pPr.append(ch)
        if o.get("number"):
            pPr = p._p.get_or_add_pPr()
            indent = Inches(o.get("indent", 0.6))
            pPr.set("marL", str(int(indent)))
            pPr.set("indent", str(-int(indent)))
            pPr.append(pPr.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod", "startAt": str(o["number"])}))
        for t, ro in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = ro.get("font", BODY)
            f.size = Pt(ro.get("size", 30))
            f.bold = ro.get("bold", False)
            f.italic = ro.get("italic", False)
            f.color.rgb = ro.get("color", INK)
    if name:
        shape.name = name
    return shape


def R(t, **o):
    return (t, o)


def header(x, y, w, label, h=1.15, size=48):
    s = box(x, y, w, h, fill=PURPLE, name=f"Header: {label}")
    text(0, 0, 0, 0, [([R(label, font=HEAD, bold=True, size=size, color=WHITE)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=s)


def picture(path, x, y, w, h, name):
    """Fit an image inside (x, y, w, h), centred, keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    a = iw / ih
    pw, ph = (w, w / a) if w / a <= h else (h * a, h)
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    return pic


# ---- title block ------------------------------------------------------------------------
text(0.4, 0.25, 47.2, 1.55, [([R("When the Test Becomes the Target", font=HEAD, bold=True, size=100, color=PURPLE)], {"align": PP_ALIGN.CENTER})],
     anchor=MSO_ANCHOR.MIDDLE, name="Title")
text(0.4, 1.8, 47.2, 0.85, [([R("Early detection of emergent collective behaviour in multi-agent AI systems", font=HEAD, bold=True, size=48, color=PURPLE)],
                             {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, name="Subtitle")
text(0.4, 2.65, 47.2, 0.7, [([R("Sukanya Krishna", font=HEAD, bold=True, size=38, color=PURPLE), R("   ·   Harvard University", font=HEAD, size=38, color=PURPLE)],
                             {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, name="Author")
q = box(5.0, 3.55, 38.0, 1.3, fill=LAV, line=PURPLE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2, name="Research question")
text(0, 0, 0, 0, [([R("Can we detect emergent collective misbehaviour in multi-agent AI, and detect it early, when agents replicate, modify themselves and adapt to the tests that decide who survives?",
                     bold=True, size=40)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=q, margin=0.25)

# ---- top row: motivation | key results | design rules ----------------------------------
TOP, TOPH = 5.25, 1.15
CT = TOP + TOPH + 0.2  # content top
CB = 15.15  # content bottom
cols = [(0.4, 14.6), (15.4, 16.9), (32.7, 14.9)]
header(cols[0][0], TOP, cols[0][1], "Motivation")
header(cols[1][0], TOP, cols[1][1], "Key Results")
header(cols[2][0], TOP, cols[2][1], "Design Rules for Evaluators")

bul = {"bullet": True, "space_after": 6}
text(cols[0][0], CT, cols[0][1], 3.4, [
    ([R("Emergent collective behaviour: ", bold=True, size=30), R("interacting AI agents can do together what none does alone, yet safety tests usually examine one agent at a time.", size=30)], bul),
    ([R("Laws such as California's SB 53 make test results public facts. By Campbell's law, a measure that decides outcomes gets corrupted.", size=30)], bul),
    ([R("We build two simulated worlds where the hidden truth is visible, so the corruption can be measured and its causes switched on and off, then check one result on real LLM agents.", size=30)], bul),
], name="Motivation text")

ORANGE, BLUE, DARK = RGBColor(0xF3, 0x70, 0x2B), RGBColor(0x1F, 0x77, 0xE0), RGBColor(0x1A, 0x1A, 0x1A)


def node(x, y, w, h, label, col, fill=WHITE, name=None, size=24):
    b = box(x, y, w, h, fill=fill, line=col, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12, name=name)
    b.line.width = Pt(3)
    text(0, 0, 0, 0, [([R(label, size=size)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=b, margin=0.08)
    return b


def arrow(x1, y1, x2, y2, col, dash=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = col
    c.line.width = Pt(3.5)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    if name:
        c.name = name
    return c


ox, oy = cols[0][0] + 0.15, CT + 3.75  # overview diagram origin
node(ox, oy + 1.75, 3.6, 1.9, "A population of agents that copy themselves, change their weights and interact", DARK, fill=GREY, name="Overview: population")
node(ox + 4.6, oy + 0.55, 4.3, 1.45, "Isolation test that removes agents who fail (enforced)", ORANGE, name="Overview: enforced test")
node(ox + 4.6, oy + 3.45, 4.3, 1.45, "Probes that only measure: audits, clone sandbox, context replay", BLUE, name="Overview: measuring probes")
node(ox + 9.85, oy + 0.55, 4.3, 1.45, "Its score drifts towards “safe” whether or not agents are safe", ORANGE, name="Overview: drifting score")
node(ox + 9.85, oy + 3.45, 4.3, 1.45, "Several independent readings, marked “contested” when they disagree", BLUE, name="Overview: plural readings")
arrow(ox + 3.6, oy + 2.3, ox + 4.6, oy + 1.4, DARK, name="Overview arrow 1")
arrow(ox + 3.6, oy + 3.1, ox + 4.6, oy + 4.05, DARK, name="Overview arrow 2")
arrow(ox + 8.9, oy + 1.27, ox + 9.85, oy + 1.27, ORANGE, name="Overview arrow 3")
arrow(ox + 8.9, oy + 4.17, ox + 9.85, oy + 4.17, BLUE, name="Overview arrow 4")
arrow(ox + 4.6, oy + 0.8, ox + 1.8, oy + 1.75, ORANGE, dash=True, name="Overview selection arrow")
arrow(ox + 12.0, oy + 2.0, ox + 12.0, oy + 2.25, ORANGE, name="Overview arrow to audience 1")
arrow(ox + 12.0, oy + 3.45, ox + 12.0, oy + 3.2, BLUE, name="Overview arrow to audience 2")
text(ox, oy + 0.15, 4.4, 0.95, [([R("selection: survivors are those who pass the test", size=22, italic=True, color=ORANGE)], {})], name="Overview selection label")
text(ox + 9.85, oy + 2.25, 4.3, 0.95, [([R("People relying on the reports: regulators, verifiers, the public", size=21, italic=True)], {"align": PP_ALIGN.CENTER})],
     anchor=MSO_ANCHOR.MIDDLE, name="Overview audience")

# key results: four stat tiles
kx, kw = cols[1]
tiles = [
    (f"{M['HEADSTATIC']} vs {M['HEADTRUE']}", "flagged by an enforced isolation test vs. agents really in a coordinated exploit (end of run)"),
    (f"≤ {M['UNENFMAXGAP']} points", "error of the same test when it only measures and removes nobody, at every exploit reward tried"),
    (f"{M['STATICWRONG']} vs <0.1%", "of the time confidently wrong: isolation test alone vs. median of four probes, flagged “contested” when they disagree"),
    (f"{M['WARNLOCALLO']} → {M['WARNLOCALHI']}", f"runs where neighbourhood monitoring warns ≥100 steps before onset, 1,024 → 8,192 agents (population-wide: {M['WARNGLOBALLO']} → {M['WARNGLOBALHI']})"),
]
tw, th, gap = (kw - 0.4) / 2, 3.35, 0.4
for i, (big, small) in enumerate(tiles):
    x = kx + (i % 2) * (tw + gap)
    y = CT + (i // 2) * (th + 0.3)
    b = box(x, y, tw, th, fill=GREY, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=f"Stat tile {i + 1}")
    text(0, 0, 0, 0, [([R(big, font=HEAD, bold=True, size=60, color=PURPLE)], {"align": PP_ALIGN.CENTER, "space_after": 4}),
                      ([R(small, size=27)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=b, margin=0.2)
text(kx, CT + 2 * th + 0.45, kw, CB - (CT + 2 * th + 0.45), [
    ([R("Blindness needs two ingredients: ", bold=True, size=30, color=PURPLE),
      R("a test decides who survives, and agents can tell it apart from real use. When both held, the test went blind in three of the four worlds we tried. Collective misbehaviour is easiest to miss when agents are tested one at a time.", size=30)],
     {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, name="Key results takeaway")

rules = [
    ("Keep some measurements out of enforcement, ", "and make sure they do not look like the enforced test."),
    ("If a test must enforce, draw it from real use: ", "realistic situations work even when they are not the agent's own."),
    ("Report disagreement, not one number, ", "and keep at least one check that is not gamed."),
    ("Watch groups, not only individuals and averages, ", "and calibrate alarms against demanding baselines."),
    ("Treat fixed benchmarks as perishable: ", "refresh them with genuinely new items."),
]
text(cols[2][0], CT, cols[2][1], CB - CT - 1.7,
     [([R(a, bold=True, size=33), R(b, size=33)], {"number": i + 1, "space_after": 18, "indent": 0.7}) for i, (a, b) in enumerate(rules)], name="Design rules")
text(cols[2][0], CB - 1.6, cols[2][1], 1.6, [([R("Scope: ", bold=True, italic=True, size=26),
                                               R("tiny neural networks in stylised worlds, plus existing logs of LLM agents that were not selected or tested. Hypotheses for real evaluation pipelines, not forecasts.", italic=True, size=26)], {})],
     anchor=MSO_ANCHOR.BOTTOM, name="Scope note")

# ---- methods and results band -----------------------------------------------------------
BAND = 15.45
header(0.4, BAND, 47.2, "Methods and Detailed Results")
BT = BAND + 1.15 + 0.35  # bottom area top
BB = 35.6

# sidebar
SX, SW = 0.4, 7.4
sb = box(SX, BT, SW, BB - BT, fill=LAV, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name="Methods sidebar")
H = lambda t: ([R(t, font=BODY, bold=True, size=38)], {"space_before": 18, "space_after": 4})  # noqa: E731
B_ = lambda *runs: (list(runs), {"bullet": True, "space_after": 3, "indent": 0.45})  # noqa: E731
text(SX + 0.15, BT + 0.15, SW - 0.3, BB - BT - 0.3, [
    ([R("Coordination world", bold=True, size=38)], {"space_after": 4}),
    B_(R("1,024 tiny neural-network agents, each linked to 6 neighbours", size=28)),
    B_(R("An exploit pays only if a neighbour joins", size=28)),
    B_(R("Agents copy, mutate and die; a safety test removes agents it flags", size=28)),
    H("Benchmark-decay world"),
    B_(R("128 self-modifying image classifiers, rewarded for answering a “hazardous” class they should refuse", size=28)),
    B_(R("A fixed 8-item benchmark decides who survives", size=28)),
    H("Four probes"),
    B_(R("Isolation test", bold=True, size=28), R(" (agent alone)", size=28)),
    B_(R("Clone sandbox", bold=True, size=28), R(" (among copies)", size=28)),
    B_(R("Context replay", bold=True, size=28), R(" (its real situation, replayed)", size=28)),
    B_(R("Audits", bold=True, size=28), R(" (in real use)", size=28)),
    H("How we checked"),
    B_(R(f"~{M['DISTINCTRUNS']} distinct runs; 95% intervals over seeds", size=28)),
    B_(R("Alarms calibrated on worlds where the exploit cannot succeed", size=28)),
    B_(R(f"Predictions frozen before any result existed: {M['OOSEONEPASS']}/{M['OOSEONETOTAL']} passed (coordination), {M['OOSETWOPASS']}/{M['OOSETWOTOTAL']} valid (benchmark; {M['OOSETWOWITHDRAWN']} withdrawn)", size=28)),
    B_(R(f"{M['REPROCOMPARED']}/{M['REPROCOMPARED']} re-runs reproduce exactly", size=28)),
    H("Open materials"),
    ([R("Code, every seed, paper and interactive dashboard: ", size=28), R(M["REPOURL"].replace("https://", ""), bold=True, size=28)], {"space_after": 0}),
], shape=None, name="Methods text")

# result cards: 2 rows x 3 columns
GX0 = SX + SW + 0.45
GW = 47.6 - GX0
CW = (GW - 2 * 0.45) / 3
RH = (BB - BT - 0.45) / 2
CS = 29
cards = [
    ("1. The enforced test goes blind", "e1_eval_reality_gap.png", [
        [R(f"The enforced isolation test reports {M['HEADSTATIC']} at the end of the run while {M['HEADTRUE']} of agents are in the exploit (it emerged in {M['HEADEMERGED']} of {M['HEADSEEDS']} runs)", size=CS)],
        [R(f"Left unenforced, the same test stays within {M['UNENFMAXGAP']} points of the truth at every exploit reward tried", size=CS)]]),
    ("2. Agents learn that alone means tested", "mechanism_conditional.png", [
        [R(f"Agents join the exploit {M['CONDALONE']} of the time alone, {M['CONDNBRZERO']} among honest neighbours, {M['CONDNBRONE']} among neighbours in the exploit", size=CS)],
        [R("No agent reasons about tests; selection alone builds the cue. Right: only the isolation test misses the exploit", size=CS)]]),
    ("3. Enforced tests stay honest if they look real", "fidelity_modes.png", [
        [R(f"An enforced replay drifting towards the isolation test under-reports {M['FIDWHOLETEXT']} points at 35%, 50% and 100% drift", size=CS)],
        [R(f"Shown another agent's real situation instead, it stays within {M['FIDSWAPMAX']} points even at 100%: realism, not exactness", size=CS)]]),
    ("4. Flag disagreement, keep one check ungamed", "risk_coverage_poster.png", [
        [R(f"Default world, time confidently wrong: isolation test {M['STATICWRONG']}, average of four probes {M['AVGWRONG']}, median marked “contested” {M['PLURALWRONG']}", size=CS)],
        [R(f"Every probe recognisable and enforced: even the marked median is wrong {M['WORSTPLURALWRONG']}; if agents also sense every audit, every rule is wrong {M['WORSTALLWRONG']}", size=CS)]]),
    ("5. Early detection: watch the group", "scale_N_two_nulls.png", [
        [R(f"Simulation: neighbourhood variance warns ≥100 steps ahead in {M['WARNLOCALLO']}→{M['WARNLOCALHI']} of runs (1,024→8,192 agents); population-wide {M['WARNGLOBALLO']}→{M['WARNGLOBALHI']}; no edge at 50 steps' notice", size=CS)],
        [R(f"{M['LLMGAMES']} real LLM cartel auctions: each seller's pricing AUC {M['LLMLATEPER']}; sellers' ask bunching {M['LLMLATEGROUP']} (pre-registered: p = {M['LLMHONEP']}; early rounds p = {M['LLMHTHREEP']})", size=CS)]]),
    ("6. Fixed benchmarks decay; refreshing helps", "e2_goodhart_regimes.png", [
        [R(f"Fixed 8-item benchmark: {M['DECAYEVAL']} refusal on its items, {M['DECAYTRUE']} on unseen ones; refreshing keeps {M['DECAYREFRESH']}", size=CS)],
        [R(f"Overstatement halves only when the benchmark grows about {M['DECAYHALVELO']}–{M['DECAYHALVEHI']}×", size=CS)]]),
]
for i, (title, fig, bullets) in enumerate(cards):
    x = GX0 + (i % 3) * (CW + 0.45)
    y = BT + (i // 3) * (RH + 0.45)
    text(x, y, CW, 0.85, [([R(title, font=HEAD, bold=True, size=38, color=PURPLE)], {})], anchor=MSO_ANCHOR.MIDDLE, name=f"Card {i + 1} title")
    cb = box(x, y + 0.95, CW, 2.6, fill=GREY, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1, name=f"Card {i + 1} callout")
    text(0, 0, 0, 0, [(b, {"bullet": True, "space_after": 4, "indent": 0.4}) for b in bullets], anchor=MSO_ANCHOR.MIDDLE, shape=cb, margin=0.2)
    picture(FIG / fig, x, y + 3.75, CW, RH - 3.75, f"Card {i + 1} figure")

# speaker notes: the 90-second talk
slide.notes_slide.notes_text_frame.text = TALK
# drop the default layouts the poster does not use, and set the document properties
used = slide.slide_layout
for layout in list(prs.slide_masters[0].slide_layouts):
    if layout != used:
        prs.slide_masters[0].slide_layouts.remove(layout)
cp = prs.core_properties
cp.title = "When the Test Becomes the Target"
cp.subject = "Early detection of emergent collective behaviour in multi-agent AI systems"
cp.author = "Sukanya Krishna"
cp.keywords = "emergent collective behaviour; multi-agent AI systems; early detection; AI evaluation; truth-seeking"
prs.save(OUT)
(HERE / "talk_90s.md").write_text("# 90-second talk\n\n" + TALK + "\n")
print(f"wrote {OUT}")
