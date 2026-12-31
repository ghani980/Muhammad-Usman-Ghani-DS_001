"""Week 3 Part C — prove the palette, do not claim it.
Mohammad Usman Ghani (DS_001). Based on starter/palette_check.py (course starter).
Simulation: Machado, Oliveira & Fernandes (2009) severity-1.0, via vizlib.
Saves partC_palette.png (before/after swatches) and prints Q1-Q4 answers.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vizlib import PALETTE, save_fig, simulate_cvd, style_defaults, verdict, worst_pair

HERE = Path(__file__).resolve().parent
style_defaults()
# Q1 palette I like the look of, NOT chosen for safety: matplotlib tab10 first four.
MY_PALETTE = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]
MY_LABEL = "matplotlib tab10, first four (my pick)"
COURSE_PALETTE = PALETTE["series"] + [PALETTE["series_4th"]]
KINDS = ["normal", "deutan", "protan", "tritan"]

def swatch_sheet(palettes, path):
    fig, axes = plt.subplots(len(palettes), len(KINDS),
                             figsize=(3.0*len(KINDS), 2.3*len(palettes)))
    for row, (pal, label) in enumerate(palettes):
        for col, kind in enumerate(KINDS):
            ax = axes[row, col]
            shown = pal if kind == "normal" else simulate_cvd(pal, kind)
            for i, hexc in enumerate(shown):
                ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=hexc))
                ax.text(i+0.46, -0.22, f"S{i+1}", ha="center", fontsize=8,
                        color=PALETTE["ink_soft"])
            ax.set_xlim(-0.1, len(pal)); ax.set_ylim(-0.4, 1.1); ax.axis("off")
            ax.set_title(kind, fontsize=10)
        axes[row, 0].text(-0.02, 1.30, label, transform=axes[row, 0].transAxes,
                          fontsize=11, fontweight="bold", color=PALETTE["ink"])
    fig.suptitle("tab10 collapses under CVD simulation; the course palette mostly survives",
                 x=0.006, ha="left", fontsize=12.5, fontweight="bold", color=PALETTE["ink"])
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = save_fig(fig, path, "Machado, Oliveira & Fernandes (2009) severity-1.0 matrices in linear RGB "
                              "via vizlib.simulate_cvd; hex = simulated colour. Synthetic/course material, CDB601220.")
    plt.close(fig); return out

def audit(pal, label):
    print(label); rows = {}
    for kind in KINDS:
        i, j, a, b, d = worst_pair(pal, kind); rows[kind] = (i, j, a, b, d)
        print(f"  {kind:7s} closest pair  S{i} {a} vs S{j} {b}   dE {d:5.1f}   {verdict(d)}")
    print(); return rows

def main():
    out = swatch_sheet([(MY_PALETTE, MY_LABEL),
                        (COURSE_PALETTE, "Course palette: Okabe-Ito 3 slots + 4th (#CC79A7)")],
                       HERE / "partC_palette.png")
    print("wrote", out, "\n")
    print("Q1/Q2. Before/after swatches are in partC_palette.png (normal/deutan/protan/tritan).")
    print("Roughly 1 man in 12 and 1 woman in 200 has CVD (brief) — in a cohort of 60, about three readers.\n")
    mine = audit(MY_PALETTE, "Q3a. " + MY_LABEL)
    course = audit(COURSE_PALETTE, "Q3b. Course palette (3 slots + 4th)")
    course3 = audit(PALETTE["series"], "Reference: course palette, 3 slots only")
    wi = min(mine, key=lambda k: mine[k][4]); wc = min(course, key=lambda k: course[k][4])
    i, j, a, b, d = mine[wi]
    print(f"Q3. My tab10 palette's worst collapse: S{i} {a} vs S{j} {b} under {wi}, "
          f"dE {d:.1f} — {verdict(d)}. The green/red pair (S3/S4) is dE {mine['deutan'][4]:.1f} under "
          f"deuteranopia: the classic red/green failure, invisible to me and total for ~6% of men.")
    i, j, a, b, d = course[wc]
    print(f"    The course palette has a worst pair too: S{i} {a} vs S{j} {b} under {wc}, "
          f"dE {d:.1f} — {verdict(d)} (thresholds: >=8 ok, 6-8 needs a second channel, <6 fails). "
          f"It is the FOURTH slot #CC79A7 that creates it: the 3-slot palette's worst CVD pair is "
          f"dE {min(course3[k][4] for k in ['deutan','protan','tritan']):.1f}. So #CC79A7 may only be used "
          f"with direct labels or a table view (and a second encoding channel), never as a bare legend colour; "
          f"it also falls below 3:1 contrast on white.")
    print("\nQ4. Rule for >3 categories (rest of this course): do not find a bigger palette. "
          "Highlight at most three series in the Okabe-Ito slots and put the rest in grey context; "
          "add a non-colour channel instead of a colour — direct labels on the marks, distinct marker "
          "shapes/line styles (redundant coding), ordering, or small multiples/faceting one panel per "
          "category; if a fourth hue (#CC79A7) is genuinely unavoidable, it carries direct labels or a "
          "table view, every time. Identity must never be carried by colour alone.")

if __name__ == "__main__":
    main()
