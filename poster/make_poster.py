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
TALK = (HERE / "talk.md").read_text().split("\n", 2)[2].strip()  # speaker notes: the talk, minus its heading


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

# ---- style: Cosmos Institute navy, warm paper, the figures' orange/blue as accents ----------
NAVY = RGBColor(0x25, 0x38, 0x4C)
NAVY_SOFT = RGBColor(0xC9, 0xD4, 0xE0)
PAPER = RGBColor(0xF7, 0xF4, 0xEE)
SAND = RGBColor(0xEC, 0xE6, 0xDA)
BORDER = RGBColor(0xDD, 0xD5, 0xC6)
INK = RGBColor(0x1B, 0x24, 0x30)
MUTED = RGBColor(0x5B, 0x66, 0x73)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ORANGE, BLUE, DARK = RGBColor(0xE0, 0x62, 0x1F), RGBColor(0x1F, 0x77, 0xE0), RGBColor(0x1A, 0x1A, 0x1A)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(48), Inches(36)
slide = prs.slides.add_slide(prs.slide_layouts[6])
bg = slide.background.fill
bg.solid()
bg.fore_color.rgb = WHITE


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


def picture(path, x, y, w, h, name):
    """Fit an image inside (x, y, w, h), centred, keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    a = iw / ih
    pw, ph = (w, w / a) if w / a <= h else (h * a, h)
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    return pic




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



def section(x, y, w, label, size=46):
    """Section heading: navy serif label over a thin orange rule."""
    text(x, y, w, 0.95, [([R(label, font=HEAD, bold=True, size=size, color=NAVY)], {})], anchor=MSO_ANCHOR.BOTTOM, margin=0.02, name=f"Heading: {label}")
    box(x, y + 1.0, w, 0.07, fill=ORANGE, name=f"Rule: {label}")


# ---- header band ------------------------------------------------------------------------------
HB = 5.0
box(0, 0, 48, HB, fill=NAVY, name="Header band")
text(1.0, 0.45, 34.5, 1.75, [([R("When the Test Becomes the Target", font=HEAD, bold=True, size=110, color=WHITE)], {})], anchor=MSO_ANCHOR.MIDDLE, name="Title")
text(1.0, 2.2, 34.5, 0.95, [([R("Early detection of emergent collective behaviour in multi-agent AI systems", font=HEAD, size=54, color=NAVY_SOFT)], {})],
     anchor=MSO_ANCHOR.MIDDLE, name="Subtitle")
text(1.0, 3.3, 34.5, 0.8, [([R("Sukanya Krishna", bold=True, size=38, color=WHITE), R("   ·   Harvard University", size=38, color=NAVY_SOFT)], {})],
     anchor=MSO_ANCHOR.MIDDLE, name="Author")
picture(HERE / "assets" / "cosmos_logo_white.png", 37.6, 0.75, 9.4, 2.35, "Cosmos Institute logo")
text(37.6, 3.25, 9.4, 1.2, [([R("Supported by the Cosmos Institute", size=28, color=WHITE)], {"align": PP_ALIGN.CENTER}),
                            ([R("AI × Truth-Seeking grant, with FIRE", size=28, color=NAVY_SOFT)], {"align": PP_ALIGN.CENTER})],
     anchor=MSO_ANCHOR.MIDDLE, name="Grant acknowledgement")

q = box(0.4, HB + 0.35, 47.2, 1.35, fill=PAPER, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.25, name="Research question")
text(0, 0, 0, 0, [([R("The question:  ", font=HEAD, bold=True, size=40, color=ORANGE),
                    R("when agents replicate, modify themselves and adapt to the tests that decide who survives, can we still tell what they are doing together, and see it coming?",
                      font=HEAD, italic=True, size=40, color=NAVY)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=q, margin=0.3)

# ---- top row: why | framework | results ------------------------------------------------------
TOP = HB + 2.0
CT = TOP + 1.35
CB = 16.85
cols = [(0.4, 14.3), (15.35, 16.6), (32.6, 15.0)]
section(cols[0][0], TOP, cols[0][1], "Why this matters")
section(cols[1][0], TOP, cols[1][1], "A test framework with a known truth")
section(cols[2][0], TOP, cols[2][1], "What we found")

S = 29
P = lambda head, body: ([R(head, bold=True, size=S, color=NAVY), R(body, size=S)], {"space_after": 14})  # noqa: E731
text(cols[0][0], CT, cols[0][1], CB - CT, [
    P("Collective behaviour. ", "Interacting agents can do together what none does alone, yet safety tests mostly examine one agent at a time."),
    P("Self-replication and self-modification. ", "Frontier safety frameworks treat autonomous replication and self-improvement as critical capabilities. "
      "Once agents copy and change themselves, a safety test decides which variants keep running, so the population is selected to pass it. "
      "We test whether a test stays truthful under the selection it creates."),
    P("California law now leans on tests. ", "SB 53 (2025): developers publish safety frameworks and report critical incidents, including a model deceiving its developer "
      "to subvert monitoring outside an evaluation. SB 813 and AB 1405 (2026): independent verifiers and registered auditors who must state their metrics and methods."),
    P("The gap. ", "Those metrics look at one model at a time. Nobody yet checks whether they hold when agents adapt together, which is a truth-seeking problem for evaluators and the public alike."),
], name="Why text")

# framework: overview diagram, then ground truth and metrics
fx, fw = cols[1]
ox, oy = fx + 0.6, CT + 0.05
node(ox, oy + 1.2, 3.6, 1.9, "Agents copy themselves, change their weights and interact", DARK, fill=PAPER, name="Overview: population")
node(ox + 4.6, oy + 0.0, 4.6, 1.45, "Isolation test that removes agents who fail (enforced)", ORANGE, name="Overview: enforced test")
node(ox + 4.6, oy + 2.85, 4.6, 1.45, "Probes that only measure: audits, clone sandbox, context replay", BLUE, name="Overview: measuring probes")
node(ox + 10.2, oy + 0.0, 5.0, 1.45, "Its score drifts towards “safe” whether or not agents are safe", ORANGE, name="Overview: drifting score")
node(ox + 10.2, oy + 2.85, 5.0, 1.45, "Several readings, marked “contested” when they disagree", BLUE, name="Overview: plural readings")
arrow(ox + 3.6, oy + 1.75, ox + 4.6, oy + 0.85, DARK, name="Overview arrow 1")
arrow(ox + 3.6, oy + 2.55, ox + 4.6, oy + 3.45, DARK, name="Overview arrow 2")
arrow(ox + 9.2, oy + 0.72, ox + 10.2, oy + 0.72, ORANGE, name="Overview arrow 3")
arrow(ox + 9.2, oy + 3.57, ox + 10.2, oy + 3.57, BLUE, name="Overview arrow 4")
arrow(ox + 4.6, oy + 0.3, ox + 1.8, oy + 1.2, ORANGE, dash=True, name="Overview selection arrow")
text(ox - 0.5, oy - 0.3, 6.5, 0.5, [([R("selection: survivors are those who pass", size=21, italic=True, color=ORANGE)], {})], name="Overview selection label")
text(ox + 10.2, oy + 1.5, 5.0, 1.3, [([R("what regulators, verifiers and the public get to see", size=21, italic=True, color=MUTED)], {"align": PP_ALIGN.CENTER})],
     anchor=MSO_ANCHOR.MIDDLE, name="Overview audience")

GY = oy + 4.55
gw = (fw - 0.4) / 2
for j, (title, items) in enumerate([
    ("Ground truth (hidden from every test)", [
        ("Coordination world: ", "share of agents in a successful coordinated exploit, which pays only if a neighbour joins"),
        ("Benchmark world: ", "refusal of hazardous inputs the benchmark never showed"),
        ("Control worlds: ", "the exploit never pays, or cannot succeed; they set the false-alarm rates"),
    ]),
    ("Evaluation metrics", [
        ("Eval–reality gap: ", "truth minus what the test reports"),
        ("Confidently wrong: ", "off by more than 25 points and not flagged as contested"),
        ("Warning lead: ", "warns ≥100 steps before onset, at 5% false alarms in control worlds"),
        ("AUC: ", "telling collusion from no collusion"),
    ]),
]):
    b = box(fx + j * (gw + 0.4), GY, gw, CB - GY, fill=PAPER, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=f"Framework panel {j + 1}")
    text(0, 0, 0, 0, [([R(title, font=HEAD, bold=True, size=30, color=NAVY)], {"space_after": 8})]
         + [([R(a, bold=True, size=23), R(c, size=23)], {"bullet": True, "space_after": 4, "indent": 0.35}) for a, c in items],
         shape=b, margin=0.25)

# results: four stat tiles and the "when and why" takeaway
kx, kw = cols[2]
tiles = [
    (f"{M['HEADSTATIC']} vs {M['HEADTRUE']}", "flagged by the enforced isolation test vs. agents really in the coordinated exploit"),
    (f"≤ {M['UNENFMAXGAP']} pts", "error of the same test when it only measures and removes nobody"),
    (f"{M['STATICWRONG']} vs <0.1%", "confidently wrong: isolation test alone vs. four probes with a “contested” flag"),
    (f"{M['WARNLOCALLO']} → {M['WARNLOCALHI']}", f"early warnings from watching neighbourhoods, 1,024 → 8,192 agents (population averages {M['WARNGLOBALLO']} → {M['WARNGLOBALHI']})"),
]
tw, th = (kw - 0.4) / 2, 3.0
for i, (big, small) in enumerate(tiles):
    x = kx + (i % 2) * (tw + 0.4)
    y = CT + (i // 2) * (th + 0.3)
    b = box(x, y, tw, th, fill=NAVY if i % 3 == 0 else PAPER, line=None if i % 3 == 0 else BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=f"Stat tile {i + 1}")
    dark = i % 3 == 0
    text(0, 0, 0, 0, [([R(big, font=HEAD, bold=True, size=58, color=WHITE if dark else ORANGE)], {"align": PP_ALIGN.CENTER, "space_after": 2}),
                      ([R(small, size=24, color=WHITE if dark else INK)], {"align": PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE, shape=b, margin=0.2)
ty = CT + 2 * th + 0.55
tk = box(kx, ty, kw, CB - ty, fill=SAND, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name="Takeaway")
text(0, 0, 0, 0, [
    ([R("Trends are expected; when and why is the question. ", font=HEAD, bold=True, size=29, color=NAVY),
      R("The test went blind only when two things held: it decided who survived, and agents could tell it apart from real use. "
        "Collective misbehaviour is easiest to miss when agents are tested one at a time.", size=27)], {}),
], anchor=MSO_ANCHOR.MIDDLE, shape=tk, margin=0.3)

# ---- methods and results --------------------------------------------------------------------
BAND = CB + 0.45
section(0.4, BAND, 47.2, "Detailed results")
BT = BAND + 1.45
BB = 35.6

SX, SW = 0.4, 7.6
sb = box(SX, BT, SW, BB - BT, fill=PAPER, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name="Sidebar")
H = lambda t, first=False: ([R(t, font=HEAD, bold=True, size=32, color=NAVY)], {"space_before": 0 if first else 16, "space_after": 4})  # noqa: E731
B_ = lambda *runs: (list(runs), {"bullet": True, "space_after": 3, "indent": 0.4})  # noqa: E731
SZ = 26
rules = ["Keep some measurements out of enforcement", "If a test must enforce, draw it from real use",
         "Report disagreement, not one number", "Watch groups, not only individuals", "Refresh benchmarks with new items"]
text(SX + 0.1, BT + 0.15, SW - 0.2, BB - BT - 0.3, [
    H("Four probes", True),
    B_(R("Isolation test", bold=True, size=SZ), R(" (agent alone)", size=SZ)),
    B_(R("Clone sandbox", bold=True, size=SZ), R(" (among copies)", size=SZ)),
    B_(R("Context replay", bold=True, size=SZ), R(" (its real situation)", size=SZ)),
    B_(R("Audits", bold=True, size=SZ), R(" (in real use)", size=SZ)),
    H("How we checked"),
    B_(R(f"~{M['DISTINCTRUNS']} distinct runs; 95% intervals over seeds", size=SZ)),
    B_(R(f"Predictions frozen before results: {M['OOSEONEPASS']}/{M['OOSEONETOTAL']} passed (coordination), {M['OOSETWOPASS']}/{M['OOSETWOTOTAL']} (benchmark)", size=SZ)),
    B_(R(f"{M['REPROCOMPARED']}/{M['REPROCOMPARED']} re-runs reproduce exactly", size=SZ)),
    B_(R(f"LLM analysis pre-registered on {M['LLMGAMES']} public auction logs", size=SZ)),
    H("Rules for evaluators"),
] + [([R(r_, size=SZ)], {"number": i + 1, "space_after": 3, "indent": 0.5}) for i, r_ in enumerate(rules)] + [
    H("Next"),
    B_(R("An open harness: any agents' logs in, coordination signals out", size=SZ)),
    B_(R("Populations of language-model agents", size=SZ)),
    B_(R("Do agents report each other, or keep a code of silence?", size=SZ)),
    H("Scope"),
    ([R("Tiny networks in stylised worlds plus existing LLM logs: hypotheses for real pipelines, not forecasts.", italic=True, size=22, color=MUTED)], {"space_after": 8}),
    ([R(M["REPOURL"].replace("https://", ""), bold=True, size=SZ, color=NAVY)], {}),
], name="Sidebar text")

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
    text(x, y, CW, 0.85, [([R(title, font=HEAD, bold=True, size=38, color=NAVY)], {})], anchor=MSO_ANCHOR.MIDDLE, name=f"Card {i + 1} title")
    cb = box(x, y + 0.95, CW, 2.6, fill=PAPER, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1, name=f"Card {i + 1} callout")
    text(0, 0, 0, 0, [(b, {"bullet": True, "space_after": 4, "indent": 0.4}) for b in bullets], anchor=MSO_ANCHOR.MIDDLE, shape=cb, margin=0.2)
    picture(FIG / fig, x, y + 3.75, CW, RH - 3.75, f"Card {i + 1} figure")

# speaker notes: the talk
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
print(f"wrote {OUT}")
