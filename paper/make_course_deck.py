"""Course presentation deck (paper/course_presentation.pptx): 20 slides, basics first, then technical detail.

Numbers match paper/qrd2027.html. Figures come from paper/make_figures.py and paper/make_deck_figures.py.

    python paper/make_course_deck.py [output.pptx]
"""
from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "course_presentation.pptx"

DARK, INK, MUTED = "16232E", "1B1B1B", "5B6670"
ORANGE, ORANGE_T, BLUE, GREEN, RED = "EB6834", "B9461A", "2A78D6", "1A7F4B", "B42318"
TINT, TINT2, WHITE, LINE = "EEF2F6", "FDF0EA", "FFFFFF", "C9D1D9"
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5
TOP = 1.5  # where content starts, below the title

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
N = {"n": 0}


def rgb(h):
    return RGBColor.from_string(h)


def _zero(tf):
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)


def _runs(p, content, size, color, bold, font, italic=False):
    parts = content if isinstance(content, list) else [(content, {})]
    for t, o in parts:
        r = p.add_run()
        r.text = t
        f = r.font
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", italic)
        f.name = o.get("font", font)
        f.color.rgb = rgb(o.get("color", color))


def text(s, content, x, y, w, h, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, space=0):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    _zero(tf)
    lines = content if isinstance(content, tuple) else (content,)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        _runs(p, line, size, color, bold, font, italic)
    return tb


def bullets(s, items, x, y, w, h, size=15, color=INK, space=6, bullet_color=ORANGE):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    _zero(tf)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        sub = isinstance(it, tuple)  # ("sub", content) = second-level bullet
        if sub:
            it = it[1]
        ind = 0.55 if sub else 0.25
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(ind)))
        pPr.set("indent", str(-Inches(0.22)))
        bc = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(bc, qn("a:srgbClr")).set("val", MUTED if sub else bullet_color)
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "–" if sub else "•")
        _runs(p, it, size - 1 if sub else size, color, False, BODY)
    return tb


def box(s, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1.25)
    else:
        sh.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.text_frame.text = ""
    return sh


def badge(s, label, x, y, d=0.5, fill=ORANGE, color=WHITE, size=16):
    c = box(s, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    _zero(tf)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True, BODY)
    return c


def arrow(s, x1, y1, x2, y2, color=INK, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln()
    if dash:
        etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
    te = etree.SubElement(ln, qn("a:tailEnd"))
    te.set("type", "triangle")
    return c


def image(s, name, x, y, w=None, h=None):
    iw, ih = Image.open(FIG / name).size
    if w is None:
        w = h * iw / ih
    if h is None:
        h = w * ih / iw
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(w), Inches(h))


def slide(t, section=None):
    """New content slide: title and optional section tag."""
    s = prs.slides.add_slide(BLANK)
    N["n"] += 1
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(WHITE)
    if section:
        text(s, section.upper(), 0.6, 0.28, 8, 0.3, 11, ORANGE_T, True)
    text(s, t, 0.6, 0.5, 12.1, 0.7, 27, INK, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "When Does Adapting Pay? · Gujarathi, Burhade · IIT Madras", 0.6, 7.05, 8, 0.3, 10, MUTED)
    text(s, str(N["n"]), 12.2, 7.05, 0.5, 0.3, 10, MUTED, align=PP_ALIGN.RIGHT)
    return s


def dark_slide():
    s = prs.slides.add_slide(BLANK)
    N["n"] += 1
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(DARK)
    return s


def stat(s, big, label, x, y, w, h=1.25, color=ORANGE_T, size=30, fill=TINT, label_size=13):
    box(s, x, y, w, h, fill=fill)
    text(s, big, x + 0.2, y + 0.1, w - 0.4, 0.6, size, color, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, label, x + 0.2, y + 0.7, w - 0.4, h - 0.75, label_size, INK)


def table(s, rows, x, y, widths, row_h=0.36, size=13, head_fill=DARK, bold_first=True, aligns=None, fills=None):
    tb = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)),
                            Inches(row_h * len(rows))).table
    for j, wd in enumerate(widths):
        tb.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, v in enumerate(r):
            c = tb.cell(i, j)
            c.fill.solid()
            f = head_fill if i == 0 else (fills[i] if fills and fills.get(i) else (TINT if i % 2 == 0 else WHITE))
            c.fill.fore_color.rgb = rgb(f)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = aligns[j] if aligns else PP_ALIGN.LEFT
            _runs(p, v, size, WHITE if i == 0 else INK, i == 0 or (bold_first and j == 0), BODY)
    return tb


def heading(s, t, x, y, w, color=INK, size=18):
    text(s, t, x, y, w, 0.4, size, color, True, HEAD)


L, C, Rt = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT

# =============================================================== 1. title
s = dark_slide()
text(s, "When Does Adapting Pay?", 0.9, 1.7, 11.5, 1.0, 48, WHITE, True, HEAD)
text(s, "A benchmark with an exact answer key for adaptive investment strategies", 0.9, 2.75, 11.5, 0.6, 24, "C9D6E2",
     False, HEAD, italic=True)
badge(s, "", 0.9, 4.05, 0.22)
text(s, "Rajavi Gujarathi · Ishan Burhade", 1.3, 3.95, 11, 0.45, 20, WHITE)
text(s, "Supervisor: Dr. Jayganthan", 1.3, 4.4, 10, 0.4, 16, "C9D6E2")
text(s, "Indian Institute of Technology Madras · Course project presentation", 1.3, 4.8, 10, 0.4, 16, "C9D6E2")

# =============================================================== 2. summary
s = slide("The project on one page")
heading(s, "The question", 0.6, TOP, 5.6)
text(s, "Markets go through good and bad periods. Is it worth adapting your investments to follow them, or is it "
        "better to keep one fixed plan? Can several strategies combined, or their disagreement, help?",
     0.6, TOP + 0.45, 5.6, 1.4, 15)
heading(s, "What we built", 0.6, TOP + 1.9, 5.6)
bullets(s, ["A simulated market whose rules and hidden states we record, so the optimal decision is known every day",
            "Two “perfect” reference investors (oracles) and an exact scoring method",
            "6 strategy families, 4 ways to combine them, 13 market types plus a 25-market grid",
            "Every prediction and pass rule written down before its test data was generated"],
        0.6, TOP + 2.35, 5.6, 2.8, 15, space=6)
res = [("H1", "Do adapting strategies react too slowly after a shock?", "It depends on the shock", MUTED),
       ("H2", "Does smart combining beat a simple average?", "No", RED),
       ("H3", "Is disagreement between strategies an early warning?", "No (AUROC 0.52–0.55)", RED),
       ("H4", "Can we predict in advance when adapting pays?", "Yes: 17 / 17 markets, 3 strategies", GREEN)]
heading(s, "Four hypotheses, tested on fresh data", 6.7, TOP, 6.0)
for k, (hid, q, a, col) in enumerate(res):
    y = TOP + 0.55 + k * 1.15
    box(s, 6.7, y, 6.03, 1.0, fill=TINT)
    badge(s, hid, 6.85, y + 0.22, 0.56, fill=DARK, size=14)
    text(s, q, 7.6, y + 0.12, 5.0, 0.4, 14.5, INK)
    text(s, a, 7.6, y + 0.52, 5.0, 0.4, 15.5, col, True)

# =============================================================== 3. decision + Merton
s = slide("The basic decision, and the textbook answer", section="Background")
heading(s, "The decision", 0.6, TOP, 5.9)
bullets(s, ["One risky asset (a stock index) and cash earning a safe rate r = 3% a year",
            "Each trading day the investor picks π, the fraction of wealth in the stock, using only past prices",
            "Allowed range 0 ≤ π ≤ 1.5: 0 = all cash, 1 = all in, 1.5 = borrow 50% extra",
            "Goal: maximise expected log wealth, i.e. long-run growth (the Kelly criterion). The best choice "
            "depends only on today's outlook, so it can be computed exactly every day"],
        0.6, TOP + 0.45, 5.9, 2.6, 14.5, space=6)
heading(s, "Merton's rule (if μ and σ were known)", 0.6, TOP + 3.05, 5.9)
text(s, ([("g(π) = r + π(μ − r) − ½ π²σ²      ", {"bold": True, "font": HEAD, "size": 17}),
          ("expected log growth", {"color": MUTED})],
         [("π* = (μ − r) / σ² = 0.05 / 0.04 = 1.25", {"bold": True, "font": HEAD, "size": 17})],
         "with drift μ = 8%, volatility σ = 20%. The curve is flat at the top: holding 0.87 instead of 1.25 "
         "costs only 0.29% a year, so wrong decisions hide in returns."),
     0.6, TOP + 3.5, 5.9, 1.9, 14, space=5)
image(s, "deck_growth.png", 6.9, TOP + 0.2, w=5.83)

# =============================================================== 4. weak signal
s = slide("The catch: the average return is almost invisible", section="Background")
stat(s, "40×", "Daily noise (1.26%) vs. daily average return (0.03%)", 0.6, TOP, 3.0, h=1.5)
stat(s, "64 years", "Of data to know μ within ±2.5% a year: (0.20/0.025)²", 0.6, TOP + 1.75, 3.0, h=1.5)
stat(s, "±5", "Error in π* from 1 year of data; the allowed range is only 0 to 1.5", 0.6, TOP + 3.5, 3.0, h=1.5)
image(s, "deck_noise.png", 3.9, TOP + 0.1, h=4.0)
text(s, "Error in the estimated Merton fraction: (σ/√T)/σ² = 5/√T with σ = 0.20.",
     3.9, TOP + 4.25, 5.9, 0.5, 12, MUTED)
text(s, ("Why: a drift estimated from T years has standard error σ/√T. For T = 1 that is ±20% a year. "
         "Dividing by σ² = 0.04 gives ±5 in π*.",
         "So any strategy that re-estimates μ from recent data often hits its limits (0 or 1.5).",
         "And because the growth curve is flat, profit cannot separate a good decision from a lucky one."),
     9.95, TOP + 0.1, 2.78, 5.0, 14, space=12)

# =============================================================== 5. structure
s = slide("Our approach: a simulated market with an answer key", section="Method")
text(s, "Back-tests on history cannot say what the right move was. We simulate markets whose parameters and hidden "
        "states are recorded, so the optimal allocation π*t is known every day and every decision can be graded.",
     0.6, TOP, 12.1, 0.7, 15)
Y = TOP + 0.75
box(s, 0.6, Y + 1.25, 2.6, 1.7, fill="E3EDF9")
text(s, ("Market simulator", [("E0–E4, H4 grid, seeded splits", {"size": 13, "bold": False, "color": MUTED})]),
     0.75, Y + 1.45, 2.3, 1.3, 17, INK, True, HEAD, align=C)
box(s, 4.3, Y, 3.6, 1.45, fill=TINT2)
text(s, ("Players (6)", [("fixed mix, rolling Merton, online HMM, vol target, trend, BOCPD", {"size": 13, "bold": False})]),
     4.45, Y + 0.1, 3.3, 1.3, 17, INK, True, HEAD, align=C)
box(s, 4.3, Y + 1.8, 3.6, 1.25, fill=TINT2)
text(s, ("Allocators (4)", [("EW, IU, EXP, disagreement gate", {"size": 13, "bold": False})]),
     4.45, Y + 1.92, 3.3, 1.0, 17, INK, True, HEAD, align=C)
box(s, 4.3, Y + 3.35, 3.6, 1.15, fill="EDEDEB")
text(s, ("Oracles (2)", [("full information; information-matched", {"size": 13, "bold": False})]),
     4.45, Y + 3.47, 3.3, 1.1, 17, INK, True, HEAD, align=C)
box(s, 9.1, Y + 0.65, 3.63, 3.2, fill="E4F4EC")
text(s, ("Scoring", [("exact expected log growth", {"size": 13, "bold": False})],
         [("regret vs. both oracles", {"size": 13, "bold": False})], [("policy error |π − π*|", {"size": 13, "bold": False})],
         [("adaptation latency", {"size": 13, "bold": False})], [("alarm AUROC", {"size": 13, "bold": False})],
         [("paired bootstrap 95% CIs", {"size": 13, "bold": False})]),
     9.25, Y + 0.8, 3.33, 2.9, 17, INK, True, HEAD, align=C)
arrow(s, 3.2, Y + 1.6, 4.3, Y + 0.8)
text(s, "prices only", 2.75, Y + 0.75, 1.4, 0.3, 12, MUTED, italic=True)
arrow(s, 6.1, Y + 1.45, 6.1, Y + 1.8)
arrow(s, 7.9, Y + 0.7, 9.1, Y + 1.35)
arrow(s, 7.9, Y + 2.4, 9.1, Y + 2.3)
arrow(s, 7.9, Y + 4.0, 9.1, Y + 3.35)
arrow(s, 3.2, Y + 2.65, 4.3, Y + 3.9, color=MUTED, dash=True)
text(s, "hidden state, true parameters", 0.6, Y + 3.25, 3.0, 0.5, 12, MUTED, italic=True, align=Rt)
text(s, "Solid: information strategies see. Dashed: ground truth, seen only by oracles and the scorer.",
     9.1, Y + 4.0, 3.63, 0.7, 11.5, MUTED)

# =============================================================== 6. markets
s = slide("The market worlds, from easy to hard", section="Method")
rows = [("Market", "What changes", "Years"),
        ("E0", "Nothing: μ = 8%, σ = 20%. The answer is always π* = 1.25", "2"),
        ("E1 drift / vol", "At day 252: drift falls to −10%, or volatility doubles to 40%", "2"),
        ("E1 jump / crash", "One −10% return; the crash also doubles volatility", "2"),
        ("E1 drift, random", "Drift drop on a random day between 150 and 350", "2"),
        ("E1 precursor (3)", "Crash at day 315 after a slow drift erosion, a volatility ramp, or no warning", "2"),
        ("E2a regime", "Hidden bull/bear: μ ∈ {8%, 0%}, average lengths 252 / 63 days", "2"),
        ("E2b regime", "Hidden (μ, σ) ∈ {(8%, 15%), (−10%, 30%)}", "2"),
        ("E3 regime + jumps", "E2b plus jumps: 1 a year in bull, 6 in bear, mean −3%", "8"),
        ("E4 stochastic vol", "Volatility drifts (CIR process: θ = 0.04, κ = 4, ξ = 0.4), about 7–33%", "8"),
        ("H4 grid (25)", "Two regimes; Sharpe gap d and regime length τ varied on a 5 × 5 grid", "8")]
table(s, rows, 0.6, TOP, (2.4, 8.9, 0.8), row_h=0.43, size=14, aligns=(L, L, C))
text(s, "A hidden Markov chain switches the regime; strategies never see which regime is active. E4's volatility is a "
        "15-state chain so that the exact optimal filter still exists. 252 trading days a year.",
     0.6, TOP + 4.9, 12.1, 0.5, 13, MUTED)

# =============================================================== 7. oracles + scoring
s = slide("The answer key: two oracles and an exact score", section="Method")
box(s, 0.6, TOP, 6.0, 1.6, fill=TINT)
badge(s, "1", 0.8, TOP + 0.2)
heading(s, "Full-information oracle", 1.5, TOP + 0.15, 5.0)
text(s, "Knows the parameters and the current hidden state; holds the allocation that maximises one-step expected log "
        "growth. Does not foresee scheduled shocks.", 1.5, TOP + 0.6, 4.95, 1.0, 13.5)
box(s, 0.6, TOP + 1.8, 6.0, 1.6, fill=TINT)
badge(s, "2", 0.8, TOP + 2.0)
heading(s, "Information-matched oracle", 1.5, TOP + 1.95, 5.0)
text(s, "Knows the model, sees only prices. Runs the exact Bayesian forward filter: the best any price-only "
        "investor can do.", 1.5, TOP + 2.4, 4.95, 1.0, 13.5)
bullets(s, ["Gap 1 → 2 = value of information (unknowable from prices); gap 2 → strategy = what the strategy lost",
            "Verified: an online filter agent reproduces oracle 2 to ~10⁻¹²; the filter matches brute-force "
            "enumeration of all 2¹⁰ regime paths to 10⁻¹⁵"], 0.6, TOP + 3.6, 6.0, 1.7, 13, space=5)
heading(s, "Main score: exact expected regret", 7.0, TOP, 5.7)
text(s, [("R = Σ", {"font": HEAD, "size": 20, "bold": True}), ("t ≥ B", {"size": 12}),
         (" [ g", {"font": HEAD, "size": 20, "bold": True}), ("t", {"size": 12}), ("(π*", {"font": HEAD, "size": 20, "bold": True}),
         ("t", {"size": 12}), (") − g", {"font": HEAD, "size": 20, "bold": True}), ("t", {"size": 12}),
         ("(π", {"font": HEAD, "size": 20, "bold": True}), ("t", {"size": 12}), (") ] Δt", {"font": HEAD, "size": 20, "bold": True})],
     7.2, TOP + 0.5, 5.5, 0.6, 20)
bullets(s, ["gt = expected log growth given the true state, so each day's return noise is integrated out exactly",
            "B = burn-in after which every estimation window has filled",
            "Agrees with realised-wealth regret on average, with 12 to 3,000× lower variance"],
        7.0, TOP + 1.25, 5.7, 1.9, 13.5, space=5)
rows = [("Other measures", ""),
        ("Policy error", "mean |πt − π*t|"),
        ("Adaptation latency", "days until within 0.1 of π* for 10 days"),
        ("Detection AUROC", "0.5 = chance, 1 = perfect alarm"),
        ("Bootstrap 95% CI", "paired over the same paths")]
table(s, rows, 7.0, TOP + 3.1, (2.1, 3.63), row_h=0.42, size=12.5)

# =============================================================== 8. players
s = slide("The strategies we tested", section="Method")
rows = [("Player", "How it decides"),
        ("Fixed mix", "Holds a constant fraction (e.g. 1.25). The non-adaptive benchmark"),
        ("Rolling Merton", "Estimates μ and σ on a rolling window, plugs them into π* = (μ−r)/σ²"),
        ("Online HMM", "Refits a 2-state Gaussian hidden Markov model on past returns; holds the filtered optimum"),
        ("Volatility target", "Scales exposure inversely to recent volatility"),
        ("Trend", "Follows exponentially weighted moving-average signals (time-series momentum)"),
        ("BOCPD", "Bayesian online change-point detection; estimates drift since the last detected change")]
table(s, rows, 0.6, TOP, (2.0, 5.6), row_h=0.68, size=13)
heading(s, "Allocators", 8.65, TOP, 4.1)
bullets(s, [[("EW: ", {"bold": True}), ("equal weights", {})],
            [("IU: ", {"bold": True}), ("weights inverse to each member's own uncertainty", {})],
            [("EXP: ", {"bold": True}), ("exponential weights on recent log wealth", {})],
            [("Gate: ", {"bold": True}), ("cuts exposure when members disagree", {})]], 8.65, TOP + 0.45, 4.1, 2.1, 14,
        space=5)
heading(s, "Populations", 8.65, TOP + 2.55, 4.1)
bullets(s, [[("P1: ", {"bold": True}), ("fixed mix, rolling Merton, online HMM", {})],
            [("P2: ", {"bold": True}), ("P1 + vol target, trend, BOCPD (more different)", {})],
            [("P3: ", {"bold": True}), ("6 members of P1's kinds, different windows (more, not different)", {})]],
        8.65, TOP + 3.0, 4.1, 1.9, 14, space=5)
text(s, "Same tuning budget for every family; settings chosen on separate training seeds (train/val), checks on dev, "
        "and test splits that were never used for tuning.", 0.6, TOP + 4.95, 12.1, 0.5, 13, MUTED)

# =============================================================== 9. one path
s = slide("One example: even the right model is fooled by noise", section="Why the signal is weak")
image(s, "fig2_path.png", 0.6, TOP, h=5.3)
heading(s, "How to read it", 6.5, TOP, 6.2)
bullets(s, ["Market E2b (hidden bull/bear, 2 years), one dev path. Top: price; grey = hidden bear state. "
            "Bottom: fraction in stocks",
            "Black, full-information oracle: moves to cash exactly when the bear state begins and returns when it ends",
            "Grey dashed, information-matched oracle: exact Bayesian filter. Reacts within days, but random bad "
            "days in the bull state pull it out several times",
            "Coloured, learning agents: they must also estimate the model. With ~±5 error in π* they spend most "
            "days pinned at 0 or 1.5"], 6.5, TOP + 0.45, 6.2, 3.6, 14.5, space=8)
box(s, 6.5, TOP + 4.15, 6.23, 1.05, fill=TINT2)
text(s, "Key fact behind every result: prices carry little information about the current regime, and every adaptive "
        "rule pays for estimating from noise.", 6.7, TOP + 4.15, 5.9, 1.05, 14.5, INK, True, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================== 10. H1
s = slide("H1: Do adaptive strategies react too slowly after a shock?", section="Results · H1")
heading(s, "Hypothesis", 0.6, TOP, 6.0)
text(s, "A rolling-window agent keeps averaging old data after a change; a model-based filter (online HMM) explicitly "
        "models regime switches. We predicted rolling agents would lag.", 0.6, TOP + 0.45, 6.0, 1.2, 14.5)
heading(s, "Method", 0.6, TOP + 1.75, 6.0)
bullets(s, ["7 shock markets, 2,000 test paths each",
            "Rolling Merton vs. online HMM, paired over paths",
            "Post-shock cumulative policy error; jump in error at the shock; adaptation latency (Kaplan–Meier median)"],
        0.6, TOP + 2.2, 6.0, 1.8, 14.5, space=6)
heading(s, "Result: rolling Merton vs. online HMM", 7.0, TOP, 5.7)
for k, (n, lab, col, sub) in enumerate((("3", "no clear difference", MUTED, "the other shock markets"),
                                         ("2", "rolling is better", GREEN, "both drift drops"),
                                         ("2", "rolling is worse", RED, "the −10% jump, and E2b"))):
    y = TOP + 0.5 + k * 1.0
    box(s, 7.0, y, 5.73, 0.85, fill=TINT)
    text(s, n, 7.2, y, 0.7, 0.85, 30, col, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, [(lab, {"bold": True}), ("   " + sub, {"color": MUTED})], 8.0, y, 4.6, 0.85, 15, anchor=MSO_ANCHOR.MIDDLE)
text(s, "The jump in error at the shock differs clearly in only 2 markets, once in each direction.", 7.0, TOP + 3.55,
     5.7, 0.6, 13.5, MUTED)
box(s, 0.6, TOP + 4.3, 12.13, 0.9, fill=TINT2)
text(s, [("Verdict: lag depends on the shock, not the agent class. ", {"bold": True}),
         ("A single −10% return stays in a rolling window for its whole length, while a filter discounts it. A drift "
          "change is so slow to show up in noisy prices that neither agent is fast.", {})],
     0.8, TOP + 4.3, 11.8, 0.9, 14, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================== 11. H2
s = slide("H2: Does smart combining beat simple averaging?", section="Results · H2")
heading(s, "Strongest test: the optimum is in the group", 0.6, TOP, 6.0)
text(s, "We added the information-matched oracle (the optimal price-only policy) as a member. A good allocator should "
        "move most weight onto it.", 0.6, TOP + 0.45, 6.0, 0.8, 14.5)
stat(s, "25–48%", "Weight the allocators gave the optimal member. Two years of log-wealth differences of a few "
     "percent cannot tell members apart.", 0.6, TOP + 1.35, 6.0, h=1.4, fill=TINT2)
heading(s, "Follow-up with more diverse members", 0.6, TOP + 3.0, 6.0)
text(s, "P2 (6 different families) on the unused test2 split, 2,000 paths per market, run once: no allocator beat the "
        "best single agent on both policy error and crash risk, and P2 was no better than the equally large but "
        "uniform P3.", 0.6, TOP + 3.45, 6.0, 1.6, 14)
heading(s, "Main test (test split)", 7.1, TOP, 5.6)
rows = [("Finding", "Number"),
        ("Allocator beats agent chosen on train", "36 of 212 comparisons"),
        ("EW regret reduction vs fixed mix, E2a", "0.0034 [0.0032, 0.0036]"),
        ("EW regret reduction vs fixed mix, E2b", "0.0011 [0.0001, 0.0020]"),
        ("IU and EXP vs EW", "no better"),
        ("Disagreement gate vs EW", "worse"),
        ("Crash-window CVaR vs fixed mix", "worse in 40 of 40")]
table(s, rows, 7.1, TOP + 0.45, (3.3, 2.33), row_h=0.5, size=13)
box(s, 7.1, TOP + 4.15, 5.63, 1.05, fill=TINT)
text(s, [("Verdict: not supported. ", {"bold": True}), ("Averaging helps only because independent estimation errors "
         "partly cancel; uncertainty and disagreement carry no extra information.", {})],
     7.3, TOP + 4.15, 5.3, 1.05, 14, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================== 12. H3
s = slide("H3: Is disagreement between strategies an early warning?", section="Results · H3")
image(s, "fig6_h3.png", 0.6, TOP + 0.1, w=7.3)
heading(s, "AUROC", 8.2, TOP, 4.5)
text(s, "Treat a signal as an alarm. AUROC = probability it reads higher on a day when a change is really happening "
        "than on a normal day. 1 = perfect, 0.5 = coin flip.", 8.2, TOP + 0.4, 4.53, 1.3, 14)
stat(s, "0.85–1.00", "Rolling volatility, where volatility changes or prices jump", 8.2, TOP + 1.75, 2.2,
     h=1.5, color=BLUE, size=22, label_size=12)
stat(s, "0.52–0.55", "Disagreement between agents, same markets", 10.53, TOP + 1.75, 2.2, h=1.5, size=22,
     label_size=12)
bullets(s, ["Drift-only changes (shaded): every signal 0.49–0.52",
            "Added to a logistic baseline of standard signals, disagreement never has an interval above zero",
            "Before the precursor crashes: 0.499 and 0.503",
            "Verdict: not supported. Disagreement is a noisy echo of volatility"], 8.2, TOP + 3.45, 4.53, 1.9, 13, space=3)

# =============================================================== 13. H4 setup + theory
s = slide("H4: When should adapting pay? The trade-off", section="Results · H4")
bullets(s, ["Adapting = estimating from a recent window of W years. Short window: noisy (error variance ~σ²/W). "
            "Long window: stale (mixes the previous regime)",
            [("d", {"bold": True}), (" = Sharpe-ratio gap between bull and bear (how much there is to gain); ", {}),
             ("τ", {"bold": True}), (" = expected regime length in years (how much data before a switch)", {})],
            "25 markets: two regimes, σ = 0.20, drifts 0.08 ± 0.1d, average Sharpe 0.25 (best fixed allocation "
            "1.25); d ∈ {0.5, 1, 1.5, 2, 3} × τ ∈ {0.25, 0.5, 1, 2, 4}; 8-year paths, 2-year burn-in"],
        0.6, TOP, 12.1, 1.6, 14, space=4)
image(s, "deck_threshold.png", 0.6, TOP + 1.7, w=7.8)
heading(s, "Closed form, no position limits", 8.5, TOP + 1.75, 4.2)
text(s, ([("Flat window, a = 2W/τ:", {})],
         [("d²τ > 4 / max", {"font": HEAD, "bold": True, "size": 16}), ("a", {"size": 11}),
          ("[(1−e", {"font": HEAD, "bold": True, "size": 16}), ("−a", {"size": 11}),
          (")/a − e", {"font": HEAD, "bold": True, "size": 16}), ("−a", {"size": 11}),
          ("] ≈ 13.4", {"font": HEAD, "bold": True, "size": 16})],
         [("best window ≈ 0.9τ. Exponential weights: d²τ > 4.", {})]),
     8.5, TOP + 2.2, 4.2, 1.2, 13.5, space=4)
bullets(s, ["At d = 1, regimes must last over 13 years for a rolling rule to pay",
            "Limits [0, 1.5] clip the worst estimation errors, so adapting pays earlier (blue dots below the curves); "
            "no single number remains, so we computed the boundary numerically"],
        8.5, TOP + 3.4, 4.2, 2.0, 13, space=4)

# =============================================================== 14. H4 map
s = slide("The prediction, computed and frozen before the test", section="Results · H4")
image(s, "fig3_map.png", 0.6, TOP, h=5.2)
heading(s, "How the map was computed", 7.9, TOP, 4.8)
bullets(s, ["In units of allocation × volatility, the optimal position in each regime equals its Sharpe ratio",
            "A W-year rolling estimate = average Sharpe ratio over the window + Gaussian noise, s.d. 1/√W",
            "Clip to [0, 1.5], average over the exact distribution of time spent in each regime, subtract the best "
            "fixed allocation → predicted gain G(d, τ) at the best window (21–504 days)"],
        7.9, TOP + 0.45, 4.8, 2.8, 13.5, space=5)
heading(s, "Deciding markets", 7.9, TOP + 3.25, 4.8)
bullets(s, [[("17: ", {"bold": True}), ("12 predicted “win” (blue), 5 predicted “lose” (red)", {})],
            "Excluded: |G| < 0.2% (“too close”, 2) and markets seen in a pilot (“trial”, 6); "
            "still run and reported"], 7.9, TOP + 3.7, 4.8, 1.6, 13.5, space=5)

# =============================================================== 15. H4 verdicts + size
s = slide("H4 result: right in sign in 17/17 markets, and in size", section="Results · H4")
rows = [("Claim", "Rule", "Result"),
        ("H4a  rolling Merton (map built for it)", "≥ 11/12, 5/5", "12/12, 5/5"),
        ("H4b  trend (not built for it)", "≥ 10/12, 4/5", "12/12, 5/5"),
        ("H4b  BOCPD (not built for it)", "≥ 10/12, 4/5", "12/12, 5/5"),
        ("H4c  averaging costs ≥ 0.2% where adapting pays", "≥ 8/10", "8/10")]
table(s, rows, 0.6, TOP, (3.65, 1.3, 1.15), row_h=0.5, size=12.5, aligns=(L, C, C), fills={i: "E4F4EC" for i in range(1, 5)})
bullets(s, ["Correct = whole 95% paired-bootstrap interval of (agent − best fixed) on the predicted side of zero",
            "Always saying “win” would score 12/17, so both counts are required",
            "Settings tuned on 500 train paths; final run 1,000 never-used test3 paths per market, once",
            "Narrowest call: BOCPD at d = 1.5, τ = 0.5, lower bound still +0.16% a year",
            "Trend and BOCPD work very differently from rolling Merton: the boundary is a property of the market's "
            "signal-to-noise ratio, not of one algorithm"], 0.6, TOP + 2.7, 6.1, 2.7, 13, space=4)
image(s, "fig4_pred.png", 7.0, TOP, h=3.65)
for k, (big, lab) in enumerate((("0.9994", "correlation, predicted vs measured"), ("0.11%", "mean absolute error a year"),
                                ("24/25", "predictions inside measured 95% CI"))):
    stat(s, big, lab, 7.0 + k * 1.93, TOP + 3.8, 1.8, h=1.4, size=21, label_size=11.5)

# =============================================================== 16. averaging + capture
s = slide("Who captures the gain, and when averaging helps", section="Results · H4")
image(s, "deck_capture.png", 0.6, TOP + 0.1, w=5.9)
text(s, "Capture = agent's gain over the best fixed allocation ÷ the information-matched oracle's gain (median, "
        "markets where that oracle gains > 2% a year). Trend beats rolling Merton in 21/25 markets, as the lower "
        "threshold (4 < 13.4) suggests. The online HMM must learn means, volatilities and switching rates, so it "
        "needs a much stronger signal.", 0.6, TOP + 3.4, 5.9, 2.0, 13.5)
image(s, "fig5_avg.png", 7.15, TOP, w=5.4)
bullets(s, [[("Little to gain (5 “lose” markets): ", {"bold": True}), ("the average beats every single agent by "
                                                                       "0.08–0.20% a year, because noise cancels", {})],
            [("A lot to gain: ", {"bold": True}), ("averaging costs up to 2% a year by diluting good agents, mostly "
                                                  "with the weak HMM", {})],
            "This explains H2: the earlier markets sat on the left, so there was no signal to find"],
        6.9, TOP + 4.0, 5.83, 1.4, 12.5, space=2)

# =============================================================== 17. E3/E4 + ranking
s = slide("Two harder markets, and a ranked benchmark", section="Results · robustness")
image(s, "fig7_e34.png", 0.6, TOP, h=3.9)
bullets(s, [[("E3 (regimes + jumps): ", {"bold": True}), ("oracle +2.9% a year over the best fixed mix. Online HMM "
             "is best (+0.8%, 28% captured); BOCPD +0.2%; rolling Merton −0.7%, trend −0.6%", {})],
            [("E4 (stochastic volatility): ", {"bold": True}), ("even the true model gains only 0.5%; every adaptive "
             "agent loses 1.0–1.3% a year", {})],
            "Prices alone give 78% (E3) and 75% (E4) of the full-information gain"],
        0.6, TOP + 4.0, 6.3, 1.5, 12.5, space=3)
heading(s, "Ranked benchmark", 7.3, TOP, 5.4)
text(s, "Tier rule: the best policy leads tier 1; every policy whose paired 95% interval against it contains zero "
        "joins it; repeat. 22–23 policies per market in E0–E2, 9 in E3/E4.", 7.3, TOP + 0.4, 5.43, 1.1, 13)
rows = [("Markets", "Tier 1 on outcome"),
        ("E1 drift, jump, crash; precursors", "Gated allocator (P2)"),
        ("E0", "EW over P3"),
        ("E1 vol", "Fixed mix 0.25"),
        ("E2a / E2b", "EW over P2 / vol target"),
        ("E3 / E4", "Online HMM / fixed mix 1.25")]
table(s, rows, 7.3, TOP + 1.55, (2.9, 2.53), row_h=0.46, size=12.5)
text(s, "No policy leads everywhere. The gated allocator is tier 1 where the drift falls or a crash comes, but "
        "tier 16–17 in E0 and E2a. In E2b, trend is tier 1 for decision quality but tier 11 for outcome.",
     7.3, TOP + 4.45, 5.43, 1.0, 12.5, MUTED)

# =============================================================== 18. takeaways + limitations
s = dark_slide()
text(s, "Takeaways", 0.6, 0.45, 12, 0.8, 32, WHITE, True, HEAD)
text(s, "One mechanism explains all results: the signal adaptive strategies chase is weak relative to the noise.",
     0.6, 1.2, 12.1, 0.5, 17, "C9D6E2", italic=True)
less = [("Adapting needs a large, lasting difference between regimes",
         "Measured by d²τ. At a Sharpe gap of 1, regimes must last several years; the boundary can be computed in advance."),
        ("Position limits move the boundary in favour of adapting",
         "Clipping cuts off the worst estimation errors, so adapting pays earlier than the unconstrained formula says."),
        ("Averaging is a cure for noise, not a way to find signal",
         "It helps where there is little to gain and hurts where there is a lot; drop weak members when the signal is strong."),
        ("An answer key makes testing precise",
         "Exact scoring lets a quantitative prediction be written down first and then tested cleanly on fresh data.")]
for k, (a, b) in enumerate(less):
    y = 1.95 + k * 0.95
    badge(s, str(k + 1), 0.6, y, 0.5, size=17)
    text(s, a, 1.35, y - 0.04, 11.3, 0.42, 19, WHITE, True, HEAD)
    text(s, b, 1.35, y + 0.4, 11.3, 0.42, 14, "C9D6E2")
text(s, "Limitations", 0.6, 5.85, 3, 0.35, 15, ORANGE, True)
text(s, "One risky asset, Gaussian returns within states, no trading costs (they would move the boundary against "
        "adapting). H4 regimes have equal volatility and length. Settings were tuned with the true score, which helps "
        "every agent, so real investors would do worse. H4a is close to a check of the calculation; the evidence is in H4b, H4c.",
     0.6, 6.2, 12.1, 0.75, 12.5, "C9D6E2")

# =============================================================== 19. publication scope
s = slide("Publication scope: where this work can go", section="Next steps")
rows = [("Venue", "Why it fits", "Timing"),
        ("QRD 2027, IIT Bombay", "Our current target; the paper is already written for it", "Paper due 20 Dec 2026; conference 5–6 Mar 2027"),
        ("SoFiE 2027 (Society for Financial Econometrics), HEC Montréal", "Regime switching, filtering and exact scoring are core topics",
         "Submit by 22 Jan 2027; conference 16–18 Jun 2027"),
        ("NeurIPS Datasets & Benchmarks track 2027", "A benchmark with exact ground truth is what the track is for",
         "Usually due around May"),
        ("ACM ICAIF 2027 (AI in Finance)", "Main AI-in-finance conference: agents, benchmark, ensembles",
         "Past deadlines early August"),
        ("FMA Annual Meeting 2027, San Francisco", "Large finance meeting, open to portfolio choice",
         "Past deadlines early April; meeting Oct 2027"),
        ("India Finance Conference 2027 (IFA, at an IIM)", "Main Indian finance research venue",
         "Past deadlines mid-August"),
        ("IIM Calcutta Finance Research Conference", "Well-regarded Indian finance venue", "Likely around September"),
        ("IEEE CIFEr 2028; Lancaster FinEc 2028", "Computational finance / financial econometrics",
         "2027 deadlines passed; aim for 2028")]
table(s, rows, 0.6, TOP, (4.6, 4.5, 3.03), row_h=0.47, size=12)
heading(s, "Journals", 0.6, TOP + 4.4, 6.0)
text(s, "Quantitative Finance · Journal of Banking & Finance · Journal of Asset Management · Journal of "
        "Financial Econometrics · Applied Stochastic Models in Business and Industry",
     0.6, TOP + 4.8, 7.4, 0.7, 13)
box(s, 8.3, TOP + 4.4, 4.43, 1.1, fill=TINT2)
text(s, "Plan: post a preprint (SSRN / arXiv q-fin.PM), submit to SoFiE by 22 January, then a journal. "
        "Proceedings venues (ICAIF, NeurIPS, CIFEr) count as publication.",
     8.45, TOP + 4.4, 4.15, 1.1, 12, INK, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================== 20. thanks
s = dark_slide()
text(s, "Thank you", 0.9, 2.4, 11.5, 1.0, 48, WHITE, True, HEAD)
text(s, "Questions and feedback welcome", 0.9, 3.4, 11.5, 0.6, 24, "C9D6E2", False, HEAD, italic=True)
badge(s, "", 0.9, 4.55, 0.22)
text(s, "Code, configurations, results and a live dashboard: github.com/fangirl27/ugrc-bench", 1.3, 4.45, 11, 0.45,
     17, WHITE)
text(s, "Rajavi Gujarathi · Ishan Burhade · Supervisor: Dr. Jayganthan · IIT Madras", 1.3, 4.9, 11, 0.4, 15,
     "C9D6E2")

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
