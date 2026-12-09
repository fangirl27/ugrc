"""Build the QRD 2027 talk (paper/qrd2027_talk.pptx) with python-pptx.

Uses the PNG figures written by paper/make_figures.py. Every number matches paper/qrd2027.html.

    python paper/make_slides.py [output.pptx]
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
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "qrd2027_talk.pptx"

DARK, INK, MUTED = "16232E", "1B1B1B", "5B6670"
ORANGE, ORANGE_T, BLUE, GREEN = "EB6834", "B9461A", "2A78D6", "1A7F4B"
TINT, TINT2, WHITE, LINE = "EEF2F6", "FDF0EA", "FFFFFF", "C9D1D9"
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
N = {"n": 0}


def new_slide(dark=False, footer=True):
    s = prs.slides.add_slide(BLANK)
    N["n"] += 1
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(DARK if dark else WHITE)
    if footer and not dark:
        text(s, "QRD 2027 · When does adapting pay?", 0.6, 7.0, 6, 0.3, 10, MUTED)
        text(s, str(N["n"]), 12.2, 7.0, 0.5, 0.3, 10, MUTED, align=PP_ALIGN.RIGHT)
    return s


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
         anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    lines = content if isinstance(content, tuple) else (content,)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, color, bold, font, italic)
    return tb


def bullets(s, items, x, y, w, h, size=17, color=INK, space=8, bullet_color=ORANGE):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.28)))
        pPr.set("indent", str(-Inches(0.28)))
        bc = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(bc, qn("a:srgbClr")).set("val", bullet_color)
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        _runs(p, it, size, color, False, BODY)
    return tb


def box(s, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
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
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True, BODY)
    return c


def title(s, t, color=INK, size=30):
    text(s, t, 0.6, 0.42, 12.1, 0.95, size, color, True, HEAD, anchor=MSO_ANCHOR.MIDDLE, name="Title")


def image(s, name, x, y, w=None, h=None):
    path = FIG / name
    iw, ih = Image.open(path).size
    if w is None:
        w = h * iw / ih
    if h is None:
        h = w * ih / iw
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def stat(s, big, label, x, y, w, color=ORANGE_T, size=40, label_size=14, fill=TINT, h=1.6, label_y=0.95):
    box(s, x, y, w, h, fill=fill)
    text(s, big, x + 0.25, y + 0.15, w - 0.5, 0.8, size, color, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, label, x + 0.25, y + label_y, w - 0.5, h - label_y - 0.1, label_size, INK)


def arrow(s, x1, y1, x2, y2, color=INK, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln()
    if dash:
        etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
    te = etree.SubElement(ln, qn("a:tailEnd"))
    te.set("type", "triangle")
    te.set("w", "med")
    te.set("len", "med")
    return c


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


# ---------------------------------------------------------------- 1. title
s = new_slide(dark=True, footer=False)
text(s, "When Does Adapting Pay?", 0.9, 1.75, 11.5, 1.1, 50, WHITE, True, HEAD)
text(s, "Testing investing strategies in a market where we know the right answer", 0.9, 2.85, 11.5, 0.7, 26, "C9D6E2", False, HEAD,
     italic=True)
badge(s, "", 0.9, 4.15, 0.22, fill=ORANGE)
text(s, "Rajavi Gujarathi · Ishan Burhade · Dr. Jayganthan", 1.3, 4.05, 10, 0.45, 20, WHITE)
text(s, "Indian Institute of Technology Madras", 1.3, 4.5, 10, 0.4, 16, "C9D6E2")
text(s, "QRD 2027 · IIT Bombay · 5–6 March 2027", 1.3, 4.9, 10, 0.4, 16, "C9D6E2")
notes(s, "Introduce yourselves. One line: we built a market simulator where the best decision is known exactly, "
         "and used it to find out when it is worth adapting to a changing market at all.")

# ---------------------------------------------------------------- 2. problem
s = new_slide()
title(s, "Profit cannot tell skill from luck")
text(s, "Did this strategy make good decisions, or was it lucky?", 0.6, 1.5, 12, 0.5, 20, MUTED, italic=True)
stat(s, "40×", "Daily random price jumps are about 40 times bigger than the real trend.",
     0.6, 2.5, 3.85, size=54, h=2.9, label_size=17, label_y=1.25)
stat(s, "64 years", "Of price data needed just to measure the trend reasonably well.", 4.75, 2.5, 3.85, size=54, h=2.9, label_size=17, label_y=1.25)
stat(s, "0.3%", "All that a fairly wrong decision costs per year. So mistakes hide easily.",
     8.9, 2.5, 3.85, size=54, h=2.9, label_size=17, label_y=1.25)
text(s, "So profit alone is a bad way to judge an investing strategy.",
     0.6, 5.85, 12, 0.5, 20, INK, True)
notes(s, "Daily mean return about 0.03 percent, daily standard deviation about 1.26 percent: noise is forty times the "
         "signal. The standard error of a drift estimate is sigma over root T, so plus or minus 2.5 percent takes "
         "(0.20/0.025)^2 = 64 years. And the growth curve is flat at the top, so even quite wrong positions cost "
         "little, which makes skill even harder to see in returns.")

# ---------------------------------------------------------------- 3. idea
s = new_slide()
title(s, "Our idea: a market with an answer key")
box(s, 0.6, 1.7, 5.85, 4.7, fill=TINT)
text(s, "Usual way: test on past data", 0.95, 1.95, 5.2, 0.5, 22, MUTED, True, HEAD)
bullets(s, ["You only see the final profit",
            "Nobody knows what the right move was",
            "Skill and luck stay mixed up",
            "You'd need decades of data to tell them apart"], 0.95, 2.75, 5.2, 3.4, 21, space=16, bullet_color=MUTED)
box(s, 6.9, 1.7, 5.85, 4.7, fill=TINT2)
text(s, "Our way: a computer market", 7.25, 1.95, 5.2, 0.5, 22, ORANGE_T, True, HEAD)
bullets(s, ["We set the rules, so we know the truth",
            "We know the right move every single day",
            "Every decision is graded, like an exam",
            "We grade decisions, not luck"], 7.25, 2.75, 5.2, 3.4, 21, space=16)
notes(s, "Instead of history, we use a simulator whose parameters and hidden states we know. That lets us compute the "
         "optimal log-utility allocation at every step and mark every decision of every agent against it.")

# ---------------------------------------------------------------- 4. structure
s = new_slide()
title(s, "Strategies see only prices; the answer key sees everything")
bx = dict(fill=TINT)
box(s, 0.6, 3.0, 2.6, 1.7, fill="E3EDF9")
text(s, ("Computer market", [("makes the prices", {"size": 14, "bold": False, "color": MUTED, "font": BODY})]),
     0.8, 3.25, 2.2, 1.3, 19, INK, True, HEAD, align=PP_ALIGN.CENTER)
box(s, 4.3, 1.55, 3.6, 1.55, fill=TINT2)
text(s, ("Strategies", [("6 different ways of investing, like real investors",
                      {"size": 14, "bold": False, "color": INK, "font": BODY})]),
     4.5, 1.7, 3.2, 1.3, 19, INK, True, HEAD, align=PP_ALIGN.CENTER)
box(s, 4.3, 3.45, 3.6, 1.2, fill=TINT2)
text(s, ("Combiners", [("mix strategies, like taking a vote", {"size": 14, "bold": False, "font": BODY})]),
     4.5, 3.6, 3.2, 0.95, 19, INK, True, HEAD, align=PP_ALIGN.CENTER)
box(s, 4.3, 5.05, 3.6, 1.5, fill="EDEDEB")
text(s, ("Answer key", [("2 perfect investors that know", {"size": 14, "bold": False, "font": BODY})],
                     [("more than the strategies", {"size": 14, "bold": False, "font": BODY})]),
     4.5, 5.15, 3.2, 1.3, 19, INK, True, HEAD, align=PP_ALIGN.CENTER)
box(s, 9.1, 2.45, 3.6, 2.6, fill="E4F4EC")
text(s, ("Grading", [("compares every decision", {"size": 14, "bold": False, "font": BODY})], [("with the answer key", {"size": 14, "bold": False, "font": BODY})],
                     [("", {"size": 14, "bold": False, "font": BODY})], [("how good? how fast?", {"size": 14, "bold": False, "font": BODY})],
                     [("how much money lost?", {"size": 14, "bold": False, "font": BODY})]),
     9.3, 2.55, 3.2, 2.7, 19, INK, True, HEAD, align=PP_ALIGN.CENTER)
arrow(s, 3.2, 3.4, 4.3, 2.4)
text(s, "prices only", 2.75, 2.55, 1.4, 0.35, 13, MUTED, italic=True)
arrow(s, 6.1, 3.1, 6.1, 3.45)
arrow(s, 7.9, 4.05, 9.1, 3.95)
arrow(s, 7.9, 2.3, 9.1, 2.9)
arrow(s, 7.9, 5.8, 9.1, 4.9)
arrow(s, 3.2, 4.4, 4.3, 5.6, color=MUTED, dash=True)
text(s, "secret info (good or bad times)", 1.3, 5.25, 2.7, 0.6, 13, MUTED, italic=True, align=PP_ALIGN.RIGHT)
notes(s, "Solid arrows: what the agents see, which is prices only. Dashed: the hidden state and true parameters, which "
         "reach only the oracles and the scorer. Players are six families of adaptive investors; allocators combine "
         "them.")

# ---------------------------------------------------------------- 5. markets
s = new_slide()
title(s, "We built many market worlds, from easy to hard")
rows = [("World", "What happens", "Years"),
        ("E0", "A calm market that never changes", "2"),
        ("E1", "One sudden event: a crash, or the market gets worse or wilder", "2"),
        ("E1 warning", "A crash with a slow warning sign before it", "2"),
        ("E2", "The market secretly switches between good and bad times", "2"),
        ("E3", "Good and bad times, plus sudden drops", "8"),
        ("E4", "How wild the market is keeps changing", "8"),
        ("H4 grid", "25 versions for our main test", "8")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.6), Inches(1.65), Inches(12.1), Inches(4.4)).table
for j, wd in enumerate((2.2, 8.8, 1.1)):
    tbl.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(DARK if i == 0 else (TINT if i % 2 == 0 else WHITE))
        c.margin_left = c.margin_right = Inches(0.12)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if j == 2 else PP_ALIGN.LEFT
        _runs(p, v, 16, WHITE if i == 0 else INK, i == 0 or j == 0, BODY)
text(s, "Each day the investor decides how much money to put in stocks: from 0% up to 150% (borrowing a bit).", 0.6, 6.25, 12.1, 0.6, 15, MUTED)
notes(s, "E0 is the constant market, where the answer is the Merton fraction 1.25. E1 adds one scheduled shock. E2 has "
         "hidden bull and bear regimes. E3 adds jumps whose frequency depends on the regime; E4 has stochastic "
         "volatility built as a 15-state chain so the exact filter still works. The H4 grid is for our main result.")

# ---------------------------------------------------------------- 6. oracles and score
s = new_slide()
title(s, "Two perfect investors act as our answer key")
box(s, 0.6, 1.65, 5.85, 2.2, fill=TINT)
badge(s, "1", 0.9, 1.95)
text(s, "Investor 1: knows everything", 1.6, 1.95, 4.6, 0.5, 20, INK, True, HEAD)
text(s, "Even knows if we are in good or bad times. Impossible in real life, but shows the best case.", 1.6, 2.5, 4.6, 1.2,
     16)
box(s, 0.6, 4.1, 5.85, 2.2, fill=TINT)
badge(s, "2", 0.9, 4.4)
text(s, "Investor 2: best real investor", 1.6, 4.4, 4.6, 0.5, 20, INK, True, HEAD)
text(s, "Knows how the market works but sees only prices. The best anyone could really do.", 1.6, 4.95,
     4.6, 1.2, 16)
text(s, "So every mistake splits in two", 7.0, 1.65, 5.7, 0.5, 20, INK, True, HEAD)
bullets(s, [[("Bad luck: ", {"bold": True}), ("nobody could have known", {})],
            [("Bad strategy: ", {"bold": True}), ("the strategy's own fault", {})]], 7.0, 2.2, 5.7, 1.2, 17)
stat(s, "12–3,000×", "More reliable than judging by profit, because we grade the decision, not the luck.",
     7.0, 3.55, 5.7, size=40, h=1.55, fill=TINT2)
text(s, "We checked both answer keys carefully: they are exactly right.", 7.0, 5.3, 5.7, 1.0, 15, MUTED)
notes(s, "The score is the exact expected log growth given the true state at each step, so it integrates out the return "
         "noise. It agrees with realised regret on average but is 12 to 3,000 times less noisy.")

# ---------------------------------------------------------------- 7. players and protocol
s = new_slide()
title(s, "Six strategies, and rules we fixed before testing")
text(s, "The six strategies", 0.6, 1.6, 6, 0.5, 20, INK, True, HEAD)
pl = [("Fixed mix", "always the same amount in stocks"), ("Rolling Merton", "textbook formula on recent months"),
      ("Online HMM", "guesses good or bad times"), ("Volatility target", "invests less when markets are wild"),
      ("Trend", "follows the recent direction"), ("BOCPD", "watches for the moment things change")]
for k, (a, b) in enumerate(pl):
    y = 2.2 + k * 0.62
    badge(s, str(k + 1), 0.6, y, 0.42, size=14)
    text(s, [(a, {"bold": True}), ("  " + b, {"color": MUTED})], 1.2, y + 0.05, 5.2, 0.4, 16)
text(s, "Plus 4 ways to combine them: a simple average and 3 smarter methods",
     0.6, 6.05, 6.0, 0.7, 15, INK)
box(s, 7.0, 1.6, 5.7, 3.55, fill=TINT)
text(s, "Fair testing", 7.35, 1.85, 5.0, 0.5, 20, INK, True, HEAD)
bullets(s, ["We wrote down our predictions before testing",
            "Each test was run only once, on fresh data",
            "Every strategy got the same chance to tune",
            "So we couldn't fiddle the results afterwards"], 7.35, 2.45, 5.05, 3.9, 16)
notes(s, "Six families of adaptive investors, each seeing only past prices. Four ways to combine them. Everything was "
         "pre-registered: the rules were written before each test split was used, and each final split was used once.")

# ---------------------------------------------------------------- 8. weak signal
s = new_slide()
title(s, "Even the right model is fooled by noise")
image(s, "fig2_path.png", 0.6, 1.5, h=5.35)
text(s, "One example", 6.6, 1.7, 6.1, 0.5, 20, INK, True, HEAD)
bullets(s, ["Grey area: a hidden bad period",
            "Black (knows everything): pulls out right when bad times start",
            "Grey dashed (best real investor): still fooled by noise a few times",
            "Coloured (our strategies): jump between all-in and all-out, confused by noise"],
        6.6, 2.35, 6.1, 4.0, 17)
notes(s, "This shows the weak signal in one picture. Even the oracle that knows the true model gets fooled. Agents that "
         "also have to learn the model spend most of their time at a position limit.")

# ---------------------------------------------------------------- 9. H1 and H2
s = new_slide()
title(s, "Combining strategies cleverly doesn't help")
box(s, 0.6, 1.65, 5.85, 3.75, fill=TINT)
text(s, "Q1 · Too slow after a shock?", 0.95, 1.9, 5.2, 0.5, 20, INK, True, HEAD)
text(s, "It depends", 0.95, 2.5, 5.2, 0.7, 34, ORANGE_T, True, HEAD)
bullets(s, ["No clear winner across 7 kinds of shock",
            "It depends on the type of shock, not the strategy"], 0.95, 3.35, 5.2, 2.9, 16)
box(s, 6.9, 1.65, 5.85, 3.75, fill=TINT)
text(s, "Q2 · Does smart combining win?", 7.25, 1.9, 5.2, 0.5, 20, INK, True, HEAD)
text(s, "No", 7.25, 2.5, 5.2, 0.7, 34, ORANGE_T, True, HEAD)
bullets(s, ["We hid the perfect strategy in the group: the combiners still couldn't find it",
            "A simple average did just as well as the clever methods",
            "Same answer when we tried again with more strategies"], 7.25, 3.35, 5.2, 2.9, 16)
text(s, "Averaging only helps because random mistakes cancel out.", 0.6, 5.75, 12, 0.4, 16, INK, True)
notes(s, "H1: lag depends on the shock. A single minus-10-percent return stays in a rolling window, so rolling agents "
         "are slower after jumps; neither agent is fast after a slow drift change. H2: when we put the optimal policy "
         "into the population, allocators still cannot find it, because two years of returns cannot tell members "
         "apart. Uncertainty weighting and exponential weighting do no better than equal weights.")

# ---------------------------------------------------------------- 10. H3
s = new_slide()
title(s, "When strategies disagree, it is not a warning sign")
image(s, "fig6_h3.png", 0.6, 1.55, w=7.4)
stat(s, "0.85–1.00", "Alarm score of a simple \u201chow wild is the market\u201d check (1 = perfect)", 8.45, 1.6, 4.25,
     color=BLUE, size=36, h=1.6)
stat(s, "0.52–0.55", "Alarm score of strategies disagreeing (0.5 = coin flip)", 8.45, 3.4, 4.25,
     size=36, h=1.6)
text(s, "When the market changes quietly, no alarm catches it.",
     8.45, 5.25, 4.25, 1.3, 15, INK)
notes(s, "H3 asked whether disagreement between agents warns of trouble beyond standard signals. It does not. Rolling "
         "volatility detects volatility changes and jumps almost perfectly; disagreement is near chance. Added to a "
         "logistic baseline it never helps, and before the precursor crashes its AUROC is 0.499 and 0.503.")

# ---------------------------------------------------------------- 11. H4 question
s = new_slide()
title(s, "Main question: when is changing your strategy worth it?")
image(s, "fig3_map.png", 6.35, 1.5, w=6.4)
text(s, "The idea", 0.6, 1.6, 5.5, 0.5, 20, INK, True, HEAD)
bullets(s, ["Changing your strategy pays only if good and bad times are very different…",
            "…and each phase lasts long enough",
            "Otherwise you just chase noise",
            "We calculated this map before testing anything"],
        0.6, 2.2, 5.5, 3.2, 17)
box(s, 0.6, 5.45, 5.5, 1.2, fill=TINT2)
text(s, "Blue: changing should pay. Red: it should lose. Up: bigger difference. Right: longer phases.", 0.85, 5.6, 5.0, 0.95,
     16, INK)
notes(s, "A short window is noisy and a long one is out of date, so adapting should pay only when the regimes differ a "
         "lot and last long enough. We calculated the predicted gain for each of 25 markets before running anything. "
         "Too-close cells and cells seen in a pilot were never used for a verdict.")

# ---------------------------------------------------------------- 12. H4 verdicts
s = new_slide()
title(s, "Our prediction was right in all 17 markets")
text(s, "1,000 fresh simulations per market, run once \u00b7 we said changing wins in 12 markets and loses in 5",
     0.6, 1.5, 12.1, 0.4, 16, MUTED)
cards = [("Strategy 1", "the one our maths was built for", "17 / 17"), ("Strategy 2", "trend: maths never built for it", "17 / 17"),
         ("Strategy 3", "BOCPD: maths never built for it", "17 / 17"), ("Averaging", "hurts where changing pays most", "8 / 10")]
for k, (h, who, v) in enumerate(cards):
    x = 0.6 + k * 3.08
    box(s, x, 2.2, 2.85, 3.3, fill=TINT2 if k < 3 else TINT)
    text(s, h, x + 0.25, 2.4, 2.4, 0.5, 20, ORANGE_T, True, HEAD)
    text(s, who, x + 0.25, 2.9, 2.4, 0.7, 16, INK)
    text(s, v, x + 0.2, 3.7, 2.5, 0.7, 28, INK, True, HEAD)
    text(s, "correct", x + 0.25, 4.6, 2.4, 0.5, 18, GREEN, True)
text(s, "We only counted a market as correct when the result was clearly on the predicted side.", 0.6, 5.85, 12.1, 0.8,
     15, MUTED)
notes(s, "H4a: the rule the calculation was made for. H4b: two agents it was not made for, trend and change-point "
         "detection; both followed the boundary in every deciding market. H4c: where adapting pays most, the "
         "equal-weight average is worse than the best single agent in 8 of 10 markets, exactly the registered "
         "minimum.")

# ---------------------------------------------------------------- 13. size
s = new_slide()
title(s, "We even predicted how much")
image(s, "fig4_pred.png", 0.6, 1.5, h=5.3)
stat(s, "0.9994", "How closely prediction and reality match (1 = perfect)", 7.4, 1.5, 5.3,
     size=38, h=1.55)
stat(s, "0.11%", "Average miss per year: tiny", 7.4, 3.2, 5.3, size=38, h=1.55)
stat(s, "28%", "Of the possible gain caught by the HMM strategy (grey dots). Others caught 89–95%. Learning more needs a stronger signal.", 7.4, 4.9, 5.3, size=38, h=1.95, fill=TINT2)
notes(s, "Each dot is one market. The dashed line is a perfect prediction. The prediction falls inside the measured "
         "interval in 24 of 25 markets. Trend beats rolling Merton in 21 of 25, as expected for an exponentially "
         "weighted rule. The grey online HMM is reported only, not part of any verdict.")

# ---------------------------------------------------------------- 14. averaging
s = new_slide()
title(s, "Averaging helps only when there is little to gain")
image(s, "fig5_avg.png", 0.6, 1.55, w=7.2)
text(s, "Left: little to gain", 8.25, 1.65, 4.45, 0.5, 20, BLUE, True, HEAD)
text(s, "Averaging helps a little, because random mistakes cancel out.", 8.25, 2.2, 4.45, 1.3, 16)
text(s, "Right: a lot to gain", 8.25, 3.65, 4.45, 0.5, 20, ORANGE_T, True, HEAD)
text(s, "Averaging hurts, up to 2% a year, because it mixes good strategies with a weak one.", 8.25, 4.2, 4.45, 1.6, 16)
text(s, "Averaging fixes noise, but can't find the answer.", 8.25, 6.0, 4.45, 0.5, 17, INK, True)
notes(s, "This ties H2 back to H4. The x axis is how much adapting can gain at all, from the information-matched "
         "oracle. Where that is small, averaging helps. Where it is large, averaging dilutes the good agents, "
         "especially when a weak member is included.")

# ---------------------------------------------------------------- 15. E3/E4 and ranking
s = new_slide()
title(s, "Two harder markets")
image(s, "fig7_e34.png", 0.6, 1.55, w=7.0)
bullets(s, [[("Good/bad times + sudden drops: ", {"bold": True}), ("the strategy that looks for good and bad times wins", {})],
            [("Wildness keeps changing: ", {"bold": True}), ("every changing strategy loses to keeping a fixed amount", {})]],
        8.0, 1.7, 4.7, 2.7, 16)
box(s, 8.0, 4.4, 4.7, 1.75, fill=TINT)
text(s, "Ranking every strategy", 8.25, 4.55, 4.2, 0.5, 18, INK, True, HEAD)
text(s, "No single strategy wins in every market.", 8.25, 5.05,
     4.2, 1.4, 15)
notes(s, "On E3 the information-matched oracle gains 2.9 percent a year over the fixed mix; the online HMM captures 28 "
         "percent of that. On E4 even the true model gains only 0.5 percent a year, and every agent's drift noise "
         "costs more than that. The ranked benchmark puts every price-only policy into tiers per market.")

# ---------------------------------------------------------------- 16. takeaways
s = new_slide(dark=True, footer=False)
text(s, "Takeaways", 0.6, 0.45, 12, 0.9, 34, WHITE, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
less = [("Only change your strategy for big, lasting changes", "short or small changes just make you chase noise"),
        ("Limits on investing help", "they stop the worst mistakes"),
        ("Averaging cancels noise, but can't find the answer", "drop weak strategies when there is a lot to gain")]
for k, (a, b) in enumerate(less):
    y = 1.6 + k * 1.15
    badge(s, str(k + 1), 0.6, y, 0.6, size=20)
    text(s, a, 1.45, y - 0.02, 11, 0.45, 22, WHITE, True, HEAD)
    text(s, b, 1.45, y + 0.45, 11, 0.4, 16, "C9D6E2")
text(s, "What we didn't cover", 0.6, 5.15, 5.8, 0.4, 17, ORANGE, True)
text(s, "One stock, no trading fees, a simulated market", 0.6, 5.55, 5.8, 0.8, 15, "C9D6E2")
text(s, "Next steps", 6.9, 5.15, 5.8, 0.4, 17, ORANGE, True)
text(s, "More stocks, trading fees, and real market data", 6.9, 5.55, 5.8, 0.8, 15,
     "C9D6E2")
text(s, "Code, data and live dashboard: github.com/fangirl27/ugrc-bench", 0.6, 6.65, 12, 0.4, 16, WHITE)
notes(s, "Close with the three lessons. Then thank the audience and take questions. Backup material: the full table "
         "of 25 markets in the paper's appendix, and the formula behind 13.4.")

# speaker notes: the full talk script, one "## Slide N" section per slide (paper/TALK_SCRIPT.md)
import re  # noqa: E402

script = (HERE / "TALK_SCRIPT.md").read_text(encoding="utf-8")
parts = dict(re.findall(r"^## Slide (\d+)[^\n]*\n(.*?)(?=^## |\Z)", script, flags=re.S | re.M))
for i, sl in enumerate(prs.slides, start=1):
    if str(i) in parts:
        say = re.sub(r"<div.*?</div>", "", parts[str(i)], flags=re.S)  # blue explainer boxes are for us only
        say = say.replace("**Say:**", "").replace("*", "").strip()
        notes(sl, re.sub(r"(?<!\n)\n(?!\n)", " ", say))

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
