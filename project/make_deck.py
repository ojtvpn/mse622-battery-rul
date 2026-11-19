"""Build a fresh results-based deck from the finished IEEE paper.
Clean light theme, navy accent, real figures + numbers synced to main.tex.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

FIG = "paper/figures"
OUT = "../devjyoti_saha (research paper).pptx"

# Palette
NAVY   = RGBColor(0x0F, 0x2A, 0x4A)
BLUE   = RGBColor(0x1F, 0x5C, 0x99)
ACCENT = RGBColor(0xE0, 0x7B, 0x16)   # amber
INK    = RGBColor(0x20, 0x24, 0x2C)
GREY   = RGBColor(0x5B, 0x63, 0x70)
LIGHT  = RGBColor(0xF2, 0xF5, 0xF9)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
GREEN  = RGBColor(0x1E, 0x8E, 0x3E)
RED    = RGBColor(0xC0, 0x39, 0x2B)

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]

def slide():
    return prs.slides.add_slide(BLANK)

def rect(s, x, y, w, h, color, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    sp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sp.fill.solid(); sp.fill.fore_color.rgb = color
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(1)
    sp.shadow.inherit = False
    return sp

def txt(s, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        space_after=6, line_spacing=1.0):
    tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if isinstance(runs[0], tuple): runs = [runs]
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space_after); p.space_before = Pt(0)
        p.line_spacing = line_spacing
        for (t, sz, col, bold) in para:
            r = p.add_run(); r.text = t
            r.font.size = Pt(sz); r.font.color.rgb = col; r.font.bold = bold
            r.font.name = "Calibri"
    return tb

def bullets(s, x, y, w, h, items, sz=18, col=INK, gap=10, lh=1.05):
    tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        if isinstance(it, tuple): text, lvl = it
        else: text, lvl = it, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.space_before = Pt(0); p.line_spacing = lh
        p.level = lvl
        bullet = "•  " if lvl == 0 else "–  "
        r = p.add_run(); r.text = bullet + text
        r.font.size = Pt(sz - lvl*2); r.font.color.rgb = (col if lvl==0 else GREY)
        r.font.name = "Calibri"; r.font.bold = False
    return tb

def header(s, kicker, title):
    rect(s, 0, 0, SW, Inches(1.18), WHITE)
    rect(s, 0, 0, Inches(0.22), Inches(1.18), ACCENT)
    txt(s, Inches(0.55), Inches(0.16), Inches(12), Inches(0.3),
        [[(kicker.upper(), 13, ACCENT, True)]])
    txt(s, Inches(0.55), Inches(0.42), Inches(12.3), Inches(0.7),
        [[(title, 28, NAVY, True)]])
    rect(s, Inches(0.55), Inches(1.16), Inches(12.23), Pt(2), LIGHT)

def footer(s, n):
    txt(s, Inches(0.5), Inches(7.06), Inches(9), Inches(0.3),
        [[("Hybrid RF–LSTM–XGBoost for Li-ion RUL & SOH  —  Devjyoti Saha, MSE 622", 10, GREY, False)]])
    txt(s, Inches(12.2), Inches(7.06), Inches(0.8), Inches(0.3),
        [[(str(n), 10, GREY, True)]], align=PP_ALIGN.RIGHT)

def add_image_fit(s, path, x, y, w, h, frame=True):
    """Fit image inside box w x h preserving aspect, centered. Returns picture."""
    iw, ih = Image.open(path).size
    ar = iw / ih; box_ar = w / h
    if ar > box_ar:
        nw = w; nh = int(w / ar)
    else:
        nh = h; nw = int(h * ar)
    nx = x + (w - nw) // 2; ny = y + (h - nh) // 2
    if frame:
        rect(s, nx - Emu(9000), ny - Emu(9000), nw + Emu(18000), nh + Emu(18000), RGBColor(0xDD,0xE3,0xEB))
    return s.shapes.add_picture(path, nx, ny, nw, nh)

# ---------------------------------------------------------------- 1 TITLE
s = slide()
rect(s, 0, 0, SW, SH, NAVY)
rect(s, 0, Inches(4.55), SW, Inches(0.06), ACCENT)
rect(s, 0, 0, SW, Inches(0.06), ACCENT)
txt(s, Inches(0.9), Inches(1.15), Inches(11.6), Inches(0.4),
    [[("MSE 622  ·  TOPIC PRESENTATION / RESEARCH PAPER", 15, RGBColor(0x9C,0xC3,0xE8), True)]])
txt(s, Inches(0.9), Inches(1.7), Inches(11.6), Inches(2.3),
    [[("A Hybrid Random Forest–LSTM–XGBoost Framework", 40, WHITE, True)],
     [("for Lithium-Ion Battery Remaining Useful Life", 40, WHITE, True)],
     [("and State-of-Health Prognostics", 40, WHITE, True)]],
    line_spacing=1.02, space_after=2)
txt(s, Inches(0.9), Inches(4.85), Inches(11), Inches(0.5),
    [[("Devjyoti Saha", 24, WHITE, True)]])
txt(s, Inches(0.9), Inches(5.4), Inches(11), Inches(1.2),
    [[("MS Electronics & Communications Engineering  ·  AI and Automation Specialization", 16, RGBColor(0xC9,0xD8,0xEA), False)],
     [("devnobosaha@gmail.com", 15, RGBColor(0x9C,0xC3,0xE8), False)]],
    space_after=4)
txt(s, Inches(0.9), Inches(6.55), Inches(11.6), Inches(0.5),
    [[("Filtration  →  Memory  →  Regression    |    Evaluated on HNEI (14 cells) & NASA PCoE (4 cells)", 14, RGBColor(0x8F,0xB2,0xD4), False)]])

# ---------------------------------------------------------------- 2 MOTIVATION
s = slide(); header(s, "Motivation", "Why battery prognostics — and why “trust,” not just accuracy")
bullets(s, Inches(0.55), Inches(1.45), Inches(7.0), Inches(5.3), [
    "Li-ion cells power most EVs and grid storage; every cell fades, and end-of-life is reached near 80% of nominal capacity.",
    "Remaining Useful Life (RUL) + State of Health (SOH) drive predictive maintenance, warranty planning, and safe operation.",
    "The open problem today is deployable trust, not raw accuracy. Three gaps recur:",
    ("A single model captures only part of the degradation signal.", 1),
    ("Black-box networks are hard to justify under safety standards like ISO 26262.", 1),
    ("Real operation is messy: temperature swings, sensor noise, dropped telemetry, tight edge budgets.", 1),
    "A late-life capacity “knee” (sharp nonlinear fade) trips up linear, single-family models.",
], sz=18, gap=11)
# right callout card
rect(s, Inches(8.0), Inches(1.55), Inches(4.78), Inches(4.9), LIGHT)
rect(s, Inches(8.0), Inches(1.55), Inches(4.78), Inches(0.55), NAVY)
txt(s, Inches(8.2), Inches(1.62), Inches(4.4), Inches(0.45),
    [[("THE CORE IDEA", 14, WHITE, True)]])
txt(s, Inches(8.25), Inches(2.35), Inches(4.3), Inches(4.0),
    [[("No single learner sees the whole picture.", 19, NAVY, True)],
     [("", 8, INK, False)],
     [("Tree ensembles: great structured regressors, but blind to temporal history.", 16, INK, False)],
     [("", 6, INK, False)],
     [("Recurrent nets: track sequence dynamics, but stumble on noisy, redundant inputs.", 16, INK, False)],
     [("", 8, INK, False)],
     [("→ Chain them so each handles the sub-problem it does best.", 17, ACCENT, True)]],
    space_after=4, line_spacing=1.03)
footer(s, 2)

# ---------------------------------------------------------------- 3 CONTRIBUTIONS
s = slide(); header(s, "Contributions", "What this work adds")
cards = [
    ("01", "Staged hybrid pipeline", "RF feature filtration → LSTM temporal memory → XGBoost regression. No single component owns the full mapping."),
    ("02", "Honest evaluation", "Leave-cells-out (GroupKFold) on 14 HNEI cells — avoids the optimistic bias of random cycle splitting."),
    ("03", "Robustness + interpretability", "Quantified degradation under Gaussian noise & missing telemetry, plus RF importance for BMS justification."),
]
x = Inches(0.55); w = Inches(3.95); gap = Inches(0.26)
for i,(num,t,d) in enumerate(cards):
    cx = x + i*(w+gap)
    rect(s, cx, Inches(1.7), w, Inches(4.6), LIGHT)
    rect(s, cx, Inches(1.7), w, Inches(0.12), ACCENT)
    txt(s, cx+Inches(0.25), Inches(2.0), w-Inches(0.5), Inches(0.9),
        [[(num, 44, RGBColor(0xC3,0xCE,0xDB), True)]])
    txt(s, cx+Inches(0.25), Inches(2.95), w-Inches(0.5), Inches(0.8),
        [[(t, 22, NAVY, True)]])
    txt(s, cx+Inches(0.25), Inches(3.85), w-Inches(0.5), Inches(2.2),
        [[(d, 17, INK, False)]], line_spacing=1.08)
footer(s, 3)

# ---------------------------------------------------------------- 4 ARCHITECTURE
s = slide(); header(s, "Architecture", "Filtration → Memory → Regression")
stages = [
    ("Random Forest", "FILTRATION", "Ranks 8–10 cycle indicators by impurity reduction; prunes low-value, noisy inputs before sequence modeling.", BLUE),
    ("LSTM encoder", "MEMORY", "Sliding window of W cycles → single-layer LSTM (hidden 48). Final hidden state = learned temporal embedding.", NAVY),
    ("XGBoost", "REGRESSION", "Concatenates RF-selected last-cycle features + LSTM embedding; 600 trees, depth 5, lr 0.04 → final RUL.", ACCENT),
]
bx = Inches(0.55); bw = Inches(3.75); by = Inches(2.1); bh = Inches(3.2); ag = Inches(0.55)
for i,(t,tag,d,col) in enumerate(stages):
    cx = bx + i*(bw+ag)
    rect(s, cx, by, bw, bh, WHITE, line=RGBColor(0xCF,0xD8,0xE2))
    rect(s, cx, by, bw, Inches(0.7), col)
    txt(s, cx, by+Inches(0.1), bw, Inches(0.5), [[(tag, 15, WHITE, True)]], align=PP_ALIGN.CENTER)
    txt(s, cx, by+Inches(0.95), bw, Inches(0.6), [[(t, 23, NAVY, True)]], align=PP_ALIGN.CENTER)
    txt(s, cx+Inches(0.25), by+Inches(1.65), bw-Inches(0.5), Inches(1.4),
        [[(d, 15.5, INK, False)]], align=PP_ALIGN.CENTER, line_spacing=1.08)
    if i < 2:
        txt(s, cx+bw, by+Inches(1.1), ag, Inches(0.8), [[("➔", 30, ACCENT, True)]], align=PP_ALIGN.CENTER)
txt(s, Inches(0.55), Inches(5.7), Inches(12.2), Inches(1.0),
    [[("Validation: ", 18, NAVY, True), ("GroupKFold keyed on cell identity — all cycles of a battery fall entirely in train OR test, never both. "
      "5 folds for HNEI, 4-fold leave-one-cell-out for NASA. Reported as MAE / RMSE / R², averaged over folds.", 18, INK, False)]],
    line_spacing=1.06)
footer(s, 4)

# ---------------------------------------------------------------- 5 DATASETS
s = slide(); header(s, "Datasets", "Two public benchmarks, two difficulty regimes")
# HNEI card
def ds_card(cx, title, sub, rows, col):
    w = Inches(5.95)
    rect(s, cx, Inches(1.55), w, Inches(4.95), LIGHT)
    rect(s, cx, Inches(1.55), w, Inches(0.75), col)
    txt(s, cx+Inches(0.3), Inches(1.66), w-Inches(0.6), Inches(0.55),
        [[(title, 22, WHITE, True)]])
    txt(s, cx+Inches(0.3), Inches(2.45), w-Inches(0.6), Inches(0.4),
        [[(sub, 16, col, True)]])
    yy = Inches(3.0)
    for k,v in rows:
        txt(s, cx+Inches(0.3), yy, Inches(2.3), Inches(0.4), [[(k, 15, GREY, True)]])
        txt(s, cx+Inches(2.5), yy, w-Inches(2.8), Inches(0.5), [[(v, 15, INK, False)]])
        yy += Inches(0.62)
ds_card(Inches(0.55), "HNEI", "14 × NMC-LCO 18650 cells", [
    ("Capacity", "2.8 Ah nominal, >1000 cycles @ 25°C"),
    ("Features", "8 per cycle (discharge time, voltage decrement, V max/min, time @4.15V, CC time, charge/total time)"),
    ("Records", "~1050–1080 cycles per cell"),
    ("Target", "RUL in cycles (norm. by max = 1133)"),
    ("Protocol", "5-fold leave-cells-out (GroupKFold)"),
], BLUE)
ds_card(Inches(6.83), "NASA PCoE", "4 × LiCoO₂ 18650 cells (B0005/6/7/18)", [
    ("Capacity", "2.0 Ah nominal, room temperature"),
    ("Features", "10 per cycle (capacity, discharge time, V mean/min/max, current, temp mean/max, deep-discharge time)"),
    ("EOL", "1.4 Ah (70%) capacity threshold"),
    ("Target", "RUL in cycles (norm. by max = 167)"),
    ("Protocol", "4-fold leave-one-cell-out (hardest)"),
], ACCENT)
footer(s, 5)

# ---------------------------------------------------------------- 6 HNEI RESULTS (table + bar)
s = slide(); header(s, "Results · HNEI", "Hybrid wins on every metric (5-fold, cell-disjoint)")
# table
tbl_x = Inches(0.55); tbl_y = Inches(1.55); tbl_w = Inches(6.0)
rows = [
    ("Model","MAE","RMSE","R²","MAE (cyc)"),
    ("SVM","0.140","0.220","0.284","158.7"),
    ("Random Forest","0.036","0.050","0.967","40.7"),
    ("LSTM","0.201","0.236","0.217","227.3"),
    ("XGBoost","0.039","0.055","0.960","44.6"),
    ("Hybrid (ours)","0.033","0.046","0.973","37.0"),
]
rh = Inches(0.66); colw = [2.0,1.0,1.0,1.0,1.0]
cum = [tbl_x]
for cwid in colw: cum.append(cum[-1] + Inches(cwid))
for ri,row in enumerate(rows):
    ry = tbl_y + ri*rh
    is_head = ri==0; is_hy = row[0].startswith("Hybrid")
    bg = NAVY if is_head else (RGBColor(0xFD,0xF0,0xDE) if is_hy else (WHITE if ri%2 else LIGHT))
    rect(s, tbl_x, ry, tbl_w, rh, bg)
    if is_hy: rect(s, tbl_x, ry, Inches(0.08), rh, ACCENT)
    for ci,val in enumerate(row):
        col = WHITE if is_head else (NAVY if is_hy else INK)
        bold = is_head or is_hy
        al = PP_ALIGN.LEFT if ci==0 else PP_ALIGN.CENTER
        txt(s, cum[ci]+(Inches(0.15) if ci==0 else 0), ry+Inches(0.13),
            Inches(colw[ci]), Inches(0.45), [[(val, 15.5, col, bold)]], align=al)
add_image_fit(s, f"{FIG}/fig_benchmark_hnei.png", Inches(6.85), Inches(1.7), Inches(6.0), Inches(2.7))
txt(s, Inches(6.85), Inches(4.45), Inches(6.0), Inches(0.5),
    [[("MAE (↓) and R² (↑) with std-dev error bars over 5 cell-disjoint folds.", 13, GREY, False)]], align=PP_ALIGN.CENTER)
rect(s, Inches(0.55), Inches(5.95), Inches(12.23), Inches(0.85), LIGHT)
txt(s, Inches(0.75), Inches(6.06), Inches(12), Inches(0.7),
    [[("Takeaway:  ", 17, ACCENT, True),
      ("Hybrid cuts normalized MAE by 9% over the best standalone (RF) and 17% over XGBoost — R² = 0.973, ~37-cycle error. "
       "LSTM-only and SVM collapse once within-cell memorization is forbidden.", 17, INK, False)]], line_spacing=1.05)
footer(s, 6)

# ---------------------------------------------------------------- 7 HNEI prediction quality
s = slide(); header(s, "Results · HNEI", "Prediction quality on held-out cells")
add_image_fit(s, f"{FIG}/fig_pred_vs_actual_hnei.png", Inches(0.6), Inches(1.55), Inches(5.0), Inches(4.6))
txt(s, Inches(0.6), Inches(6.2), Inches(5.0), Inches(0.5),
    [[("Predicted vs. actual RUL — points hug the ideal diagonal.", 13, GREY, False)]], align=PP_ALIGN.CENTER)
add_image_fit(s, f"{FIG}/fig_rul_trajectory_hnei.png", Inches(6.0), Inches(1.7), Inches(6.8), Inches(3.7))
txt(s, Inches(6.0), Inches(5.45), Inches(6.8), Inches(0.5),
    [[("Predicted vs. true RUL decay for a representative unseen cell.", 13, GREY, False)]], align=PP_ALIGN.CENTER)
txt(s, Inches(6.0), Inches(6.0), Inches(6.8), Inches(1.0),
    [[("The hybrid tracks the full degradation trajectory — including the late-life knee — for cells it never saw in training.", 17, INK, False)]],
    line_spacing=1.05)
footer(s, 7)

# ---------------------------------------------------------------- 8 NASA RESULTS
s = slide(); header(s, "Results · NASA PCoE", "Data scarcity: the honest result")
rows = [
    ("Model","MAE","RMSE","R²","MAE (cyc)"),
    ("SVM","0.145","0.182","0.237","24.2"),
    ("Random Forest","0.096","0.129","0.668","16.1"),
    ("LSTM","0.105","0.130","0.641","17.5"),
    ("XGBoost","0.112","0.143","0.599","18.7"),
    ("Hybrid (ours)","0.102","0.139","0.618","17.1"),
]
tbl_x=Inches(0.55); tbl_y=Inches(1.6)
cum=[tbl_x]
for cwid in colw: cum.append(cum[-1]+Inches(cwid))
for ri,row in enumerate(rows):
    ry=tbl_y+ri*rh; is_head=ri==0; is_rf=row[0]=="Random Forest"
    bg=NAVY if is_head else (RGBColor(0xE3,0xF1,0xE6) if is_rf else (WHITE if ri%2 else LIGHT))
    rect(s, tbl_x, ry, Inches(6.0), rh, bg)
    if is_rf: rect(s, tbl_x, ry, Inches(0.08), rh, GREEN)
    for ci,val in enumerate(row):
        col=WHITE if is_head else (GREEN if is_rf else INK); bold=is_head or is_rf
        al=PP_ALIGN.LEFT if ci==0 else PP_ALIGN.CENTER
        txt(s, cum[ci]+(Inches(0.15) if ci==0 else 0), ry+Inches(0.13), Inches(colw[ci]), Inches(0.45),
            [[(val,15.5,col,bold)]], align=al)
add_image_fit(s, f"{FIG}/fig_benchmark_nasa.png", Inches(6.85), Inches(1.65), Inches(6.0), Inches(2.7))
rect(s, Inches(0.55), Inches(5.7), Inches(12.23), Inches(1.15), RGBColor(0xFB,0xF7,0xEF))
txt(s, Inches(0.75), Inches(5.8), Inches(12), Inches(1.0),
    [[("Why RF edges ahead here:  ", 17, ACCENT, True),
      ("only 3 training cells per fold — too few sequences for the LSTM's temporal-memory advantage to pay off, so the learners bunch together "
       "(hybrid R² = 0.62 vs RF 0.67). ", 16.5, INK, False),
      ("Lesson: hybrid depth earns its keep with enough cells; small fleets favor simpler ensembles.", 16.5, NAVY, True)]],
    line_spacing=1.04)
footer(s, 8)

# ---------------------------------------------------------------- 9 EEMD ABLATION
s = slide(); header(s, "Ablation", "EEMD denoising — a useful negative result")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.2), Inches(4.0), [
    "Mode-decomposition front-ends (EMD/EEMD) are widely recommended in prior work — so we tested one.",
    "On these datasets, EEMD denoising HURTS on both benchmarks.",
    "Cause: features are already cycle-level and smooth, so the highest-frequency IMF carries real degradation signal — not noise. Discarding it deletes information and adds boundary artifacts.",
    "Guideline: reserve EEMD for raw, high-rate telemetry — not pre-aggregated feature series.",
], sz=18, gap=14)
# comparison table
tx=Inches(7.0); ty=Inches(1.7); tw=Inches(5.8)
erows=[("Variant","HNEI R²","HNEI MAE","NASA R²","NASA MAE"),
       ("Without EEMD (final)","0.973","0.033","0.618","0.102"),
       ("With EEMD","0.306","0.176","−0.160","0.162")]
ecol=[2.0,1.0,1.0,1.0,0.8]; ecum=[tx]
for cwid in ecol: ecum.append(ecum[-1]+Inches(cwid))
erh=Inches(0.85)
for ri,row in enumerate(erows):
    ry=ty+ri*erh; is_head=ri==0; is_final=row[0].startswith("Without")
    bg=NAVY if is_head else (RGBColor(0xE3,0xF1,0xE6) if is_final else RGBColor(0xFB,0xE6,0xE3))
    rect(s, tx, ry, tw, erh, bg)
    for ci,val in enumerate(row):
        col=WHITE if is_head else (GREEN if is_final else RED); bold=is_head or is_final or ci>0
        al=PP_ALIGN.LEFT if ci==0 else PP_ALIGN.CENTER
        txt(s, ecum[ci]+(Inches(0.12) if ci==0 else 0), ry+Inches(0.2), Inches(ecol[ci]), Inches(0.5),
            [[(val, 15 if ci==0 else 17, col, bold)]], align=al)
txt(s, tx, ty+3*erh+Inches(0.1), tw, Inches(0.6),
    [[("Hybrid R² collapses with EEMD — final model omits it.", 14, GREY, False)]], align=PP_ALIGN.CENTER)
footer(s, 9)

# ---------------------------------------------------------------- 10 ROBUSTNESS
s = slide(); header(s, "Robustness", "Graceful degradation under noise & dropout (HNEI hybrid)")
add_image_fit(s, f"{FIG}/fig_robustness_hnei.png", Inches(0.6), Inches(1.55), Inches(7.2), Inches(3.7))
txt(s, Inches(0.6), Inches(5.3), Inches(7.2), Inches(0.4),
    [[("Hybrid R² under increasing Gaussian noise (left) and missing telemetry (right).", 13, GREY, False)]], align=PP_ALIGN.CENTER)
rect(s, Inches(8.05), Inches(1.6), Inches(4.75), Inches(4.7), LIGHT)
txt(s, Inches(8.3), Inches(1.75), Inches(4.3), Inches(0.5), [[("WHAT HOLDS, WHAT BREAKS", 14, ACCENT, True)]])
bullets(s, Inches(8.3), Inches(2.35), Inches(4.3), Inches(4.0), [
    "Missing telemetry: R² = 0.92 at 5% dropout, 0.83 at 10% — robust.",
    "Gaussian noise is harsher: it corrupts every channel at once → motivates on-board denoising / noise-aware training.",
    "NASA hybrid stays noise-tolerant (R² = 0.91 at σ = 0.10) — its dominant capacity feature is slow and high-signal.",
], sz=16.5, gap=14)
footer(s, 10)

# ---------------------------------------------------------------- 11 INTERPRETABILITY
s = slide(); header(s, "Interpretability", "Which physical indicators drive the prediction")
add_image_fit(s, f"{FIG}/fig_rf_importance_hnei.png", Inches(0.6), Inches(1.6), Inches(7.0), Inches(4.5))
txt(s, Inches(0.6), Inches(6.15), Inches(7.0), Inches(0.4),
    [[("RF feature importance (HNEI), averaged over folds.", 13, GREY, False)]], align=PP_ALIGN.CENTER)
bullets(s, Inches(8.0), Inches(1.9), Inches(4.9), Inches(4.5), [
    "Discharge- and voltage-derived indicators dominate the degradation signal.",
    "RF ranking gives a transparent, traceable account of each prediction — not a black box.",
    "This is exactly the evidence a BMS engineer needs to sign off under ISO 26262.",
    "Interpretability is a first-class design goal here, not an afterthought.",
], sz=18, gap=14)
footer(s, 11)

# ---------------------------------------------------------------- 12 CONCLUSION
s = slide(); header(s, "Conclusion", "What we showed — and what's next")
rect(s, Inches(0.55), Inches(1.5), Inches(6.05), Inches(4.7), LIGHT)
txt(s, Inches(0.8), Inches(1.65), Inches(5.6), Inches(0.5), [[("KEY FINDINGS", 15, ACCENT, True)]])
bullets(s, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.0), [
    "Staged RF→LSTM→XGBoost beats every standalone baseline on HNEI: R² = 0.973, ~37-cycle MAE, cell-disjoint.",
    "Degrades gracefully under moderate telemetry loss.",
    "NASA PCoE (4 cells, leave-one-out): hybrid stays competitive (R² = 0.62) but RF edges ahead — depth needs data.",
    "EEMD denoising hurts on already-smoothed features — an honest negative result.",
], sz=16.5, gap=12)
rect(s, Inches(6.85), Inches(1.5), Inches(5.93), Inches(4.7), NAVY)
txt(s, Inches(7.1), Inches(1.65), Inches(5.5), Inches(0.5), [[("FUTURE WORK", 15, RGBColor(0x9C,0xC3,0xE8), True)]])
bullets(s, Inches(7.1), Inches(2.2), Inches(5.5), Inches(4.0), [
    "Measure real compute & memory cost on embedded BMS hardware.",
    "Add calibrated uncertainty bands for real-time safety warnings.",
    "Use transfer learning to bridge small-fleet datasets like NASA PCoE.",
], sz=17, gap=14, col=WHITE)
# recolor navy-card bullets to light
footer(s, 12)

# ---------------------------------------------------------------- 13 THANK YOU
s = slide()
rect(s, 0, 0, SW, SH, NAVY)
rect(s, 0, Inches(3.7), SW, Inches(0.06), ACCENT)
txt(s, Inches(0.9), Inches(2.5), Inches(11.6), Inches(1.2),
    [[("Thank you", 52, WHITE, True)]])
txt(s, Inches(0.9), Inches(3.95), Inches(11.6), Inches(1.5),
    [[("Devjyoti Saha  ·  MS ECE (AI & Automation)  ·  MSE 622", 20, RGBColor(0xC9,0xD8,0xEA), False)],
     [("devnobosaha@gmail.com", 18, RGBColor(0x9C,0xC3,0xE8), False)],
     [("Full paper, code, and figures reproduce from a single fixed-seed run.", 16, RGBColor(0x8F,0xB2,0xD4), False)]],
    space_after=8)

prs.save(OUT)
print("SAVED", os.path.abspath(OUT), "slides:", len(prs.slides._sldIdLst))
