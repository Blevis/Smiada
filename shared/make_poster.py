"""Builds poster.pdf (one landscape A3 page) in the frame the spec requires.
Run from the repo root:  python shared/make_poster.py
All numbers are copied from the executed notebook.ipynb (section 5 test run, section 4 CV,
extension); this script never loads data or touches the test set."""

import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE, PANEL, ACCENT = "#fcfcfb", "#f3f2ee", "#2a78d6"   # accent = categorical slot 1

W, H = 16.54, 11.69                      # A3 landscape, inches
fig = plt.figure(figsize=(W, H), facecolor=SURFACE)


def box(x, y, w, h, heading, body=None, width=48, size=12.5, fill=PANEL):
    """Frame box in figure coordinates (0-1) with a heading and wrapped body text."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006",
                                  transform=fig.transFigure, fc=fill, ec="none", zorder=-10))
    fig.text(x + 0.012, y + h - 0.016, heading.upper(), fontsize=11, weight="bold",
             color=INK2, va="top", family="DejaVu Sans")
    if body:
        paras = [textwrap.fill(p, width) for p in body.split("\n")]
        fig.text(x + 0.012, y + h - 0.05, "\n".join(paras), fontsize=size, color=INK,
                 va="top", linespacing=1.4)


# ---- title band ----
fig.text(0.03, 0.955, "A tuned logistic regression costs exactly as much as a one-column\n"
         "checking-account rule: 104 vs 104 on 200 held-out loan applicants",
         fontsize=27, weight="bold", color=INK, va="top", linespacing=1.2)
fig.text(0.03, 0.855, "Team E: Blevis · Gjergj · Sejbi   ·   German Credit (OpenML credit-g v1)   ·   "
         "Holberton ML Handbook, Project 4   ·   2 December 2026",
         fontsize=12.5, color=INK2, va="top")

top, bottom_strip_h, gap = 0.82, 0.245, 0.018
mid_y = 0.03 + bottom_strip_h + gap      # bottom of the middle row
mid_h = top - mid_y

# ---- left column: question / data / approach ----
lx, lw = 0.03, 0.25
h1, h2 = 0.135, 0.165
box(lx, top - h1, lw, h1, "The question",
    "A bank must decide who gets a loan. Approving a bad applicant costs 5, rejecting a "
    "good one costs 1. Can a model decide more cheaply than a simple rule?", width=44, size=12)
box(lx, top - h1 - gap - h2, lw, h2, "The data",
    "1,000 German loan applicants, 1970s–90s; 20 columns (13 categorical, 7 numeric). "
    "Target: bad credit risk (30%). Two sensitive columns: personal_status (sex + marital "
    "status) and foreign_worker.", width=44, size=12)
ah = mid_h - h1 - h2 - 2 * gap
box(lx, mid_y, lw, ah, "The approach")
steps = ["Stratified 80/20 split, seed 42",
         "Baselines: always good; checking rule",
         "Plain LR, tuned LR, RBF SVM in a Pipeline",
         "5-fold CV tuning on training rows only",
         "Threshold t = 0.36 = min CV cost",
         "Test scored once, bootstrap ranges"]
for i, s in enumerate(steps):
    yy = mid_y + ah - 0.05 - i * 0.026
    fig.text(lx + 0.012, yy, f"{i + 1}", fontsize=11, weight="bold", color=SURFACE, va="center",
             ha="center", bbox=dict(boxstyle="circle,pad=0.25", fc=ACCENT, ec="none"))
    fig.text(lx + 0.03, yy, s, fontsize=11.5, color=INK, va="center")

# ---- centre: main result ----
cx, cw = lx + lw + gap, 0.285
box(cx, mid_y, cw, mid_h, "Main result (test set, 200 applicants, 60 bad)")
fig.text(cx + 0.012, top - 0.075, "Total cost", fontsize=13, color=INK2, va="top")
fig.text(cx + 0.012, top - 0.10, "104", fontsize=64, weight="bold", color=INK, va="top")
fig.text(cx + 0.135, top - 0.125, "give or take ~27\n95% range 78 – 132", fontsize=13.5,
         color=INK, va="top", linespacing=1.4)
fig.text(cx + 0.012, top - 0.215, "baseline (checking rule): 104, range 75 – 135\n"
         "paired gap: 0, range −30 to +27", fontsize=13.5, color=INK2, va="top", linespacing=1.4)
fig.add_artist(plt.Line2D([cx + 0.012, cx + cw - 0.012], [top - 0.29, top - 0.29],
                          transform=fig.transFigure, color=GRID, lw=1.5))
fig.text(cx + 0.012, top - 0.305, "F1 (bad)", fontsize=13, color=INK2, va="top")
fig.text(cx + 0.012, top - 0.33, "0.58", fontsize=40, weight="bold", color=INK, va="top")
fig.text(cx + 0.105, top - 0.338, "range 0.49 – 0.66\nbaseline: 0.60 (0.51 – 0.69)",
         fontsize=13.5, color=INK, va="top", linespacing=1.4)
fig.text(cx + 0.012, top - 0.415,
         textwrap.fill("Paired F1 gap −0.02 [−0.07, +0.05]. At the default t = 0.50 (fixed "
                       "before the run): F1 0.63, gap +0.03 [−0.05, +0.10]. Every range "
                       "includes 0: we did not beat the rule.", 50),
         fontsize=12, color=INK2, va="top", linespacing=1.4)

# ---- right: key figure ----
rx = cx + cw + gap
rw = 1 - 0.03 - rx
box(rx, mid_y, rw, mid_h, "Key figure")
ax = fig.add_axes([rx + 0.1, mid_y + 0.12, rw - 0.115, mid_h - 0.19])
ax.set_facecolor(PANEL)
rows = [  # name, total cost, lo, hi, FN, FP
    ("Always good", 300, 240, 360, 60, 0),
    ("Checking rule\n(< 200 DM)", 104, 75, 135, 9, 59),
    ("Tuned LR, t = 0.36", 104, 78, 132, 7, 69),
]
for i, (name, v, lo, hi, fn, fp) in enumerate(rows):
    yy = len(rows) - 1 - i
    c = ACCENT if i == 2 else INK2
    ax.plot([lo, hi], [yy, yy], color=c, lw=2.5, solid_capstyle="round")
    ax.plot(v, yy, "o", ms=11, color=c, mec=PANEL, mew=2)
    right = hi < 300                         # long bar: put its label above instead
    ax.text(hi + 10 if right else v, yy if right else yy + 0.14,
            f"{v}  [{lo}, {hi}]\n{fn} missed bad · {fp} rejected good",
            va="center" if right else "bottom", ha="left" if right else "center",
            fontsize=11, color=INK, linespacing=1.3)
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=11.5, color=INK)
ax.set_xlim(0, 640)
ax.set_xticks(range(0, 401, 100))
ax.spines["bottom"].set_bounds(0, 400)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("Total cost on 200 test applicants\n(5 × missed bad + 1 × rejected good)\ndot = estimate, bar = 95% bootstrap range", fontsize=11, color=INK2)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0, colors=INK2)
fig.text(rx + 0.012, mid_y + 0.035,
         textwrap.fill("Lower is better. Model and rule overlap almost entirely; both remove about "
                       "two thirds of the cost of approving everyone.", 62),
         fontsize=11, color=INK2, va="top", linespacing=1.35)

# ---- bottom strip: where it fails / what did not work / takeaway ----
bw = (1 - 0.06 - 2 * gap) / 3
box(0.03, 0.03, bw, bottom_strip_h, "Where it fails",
    "A 54-year-old homeowner with no checking account and ≥ 1,000 DM in savings was approved "
    "with P(bad) = 0.16 and defaulted (cost 5). 'No checking' is the model's strongest "
    "good signal (12% bad in training); nothing in the 20 columns marks this person as risky, "
    "and the rule approves them too.", width=52, size=12)
box(0.03 + bw + gap, 0.03, bw, bottom_strip_h, "What did not work",
    "Untuned LR scored below the rule (CV F1 0.49 vs 0.56). The RBF SVM was no better than "
    "linear (0.60 vs 0.61). In CV the model looked 18% cheaper (−91 [−159, −26]), "
    "but almost all of that came from the threshold, and it did not show up on the test set: "
    "one column holds most of the signal.", width=52, size=12)
box(0.03 + 2 * (bw + gap), 0.03, bw, bottom_strip_h, "Takeaway",
    "On German Credit a checking-account rule is as good as a tuned model, and simpler to "
    "audit. Dropping sex/marital status and foreign-worker status changed CV cost by "
    "+19 [−18, +55]: not measurable, so a lender has no reason to use them.",
    width=52, size=12, fill="#e6eefa")

fig.savefig("poster.pdf")
fig.savefig("poster_preview.png", dpi=60)
print("wrote poster.pdf")
