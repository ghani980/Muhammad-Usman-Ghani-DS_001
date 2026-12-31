"""Week 3 BONUS — Week 1 preattentive pop-out, rebuilt in code.
Mohammad Usman Ghani (DS_001). Based on starter/popout.py (course starter).
Panels: 1 none, 2 colour, 3 SIZE ONLY, 4 colour AND shape (redundant coding).
Builds the stimulus (popout_panels.png), a randomised-order recording template
(popout_recording_template.csv) and, IF real timings exist in popout_results.csv
(5 participants x 4 panels), the results chart. Without real human data it writes
popout_chart_template.png (empty, PENDING) — results are never invented.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from vizlib import PALETTE, save_fig, style_defaults

HERE = Path(__file__).resolve().parent
style_defaults()
ROWS, COLS, TARGET, N_TARGETS, SEED = 12, 18, "3", 9, 1947
PANELS = ["1. No channel", "2. Colour", "3. Size only", "4. Colour + shape"]

def make_grid(seed=SEED):
    rng = np.random.default_rng(seed)
    others = [d for d in "0123456789" if d != TARGET]
    grid = np.array([[rng.choice(others) for _ in range(COLS)] for _ in range(ROWS)], dtype=object)
    for k in rng.choice(ROWS*COLS, size=N_TARGETS, replace=False):
        grid[k // COLS, k % COLS] = TARGET
    return grid

def draw(ax, grid, title, colour=False, size=False, shape=False):
    ax.set_xlim(-0.5, COLS-0.5); ax.set_ylim(-0.5, ROWS-0.5); ax.invert_yaxis(); ax.axis("off")
    ax.set_title(title, fontsize=10.5, loc="left")
    for r in range(ROWS):
        for c in range(COLS):
            d = grid[r, c]; hit = d == TARGET
            if shape and hit:
                ax.add_patch(plt.Circle((c, r), 0.40, fill=False, edgecolor=PALETTE["ink"], lw=1.6))
            ax.text(c, r, d, ha="center", va="center",
                    fontsize=15 if (size and hit) else 11,
                    fontweight="bold" if (size and hit) else "normal",
                    color=PALETTE["highlight"] if (colour and hit) else PALETTE["ink"])

def stimulus():
    grid = make_grid()
    assert int((grid == TARGET).sum()) == N_TARGETS
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    draw(ax[0,0], grid, "1. No channel — you have to read every cell")
    draw(ax[0,1], grid, "2. Colour — the targets appear before you look", colour=True)
    draw(ax[1,0], grid, "3. Size only — larger, same colour", size=True)
    draw(ax[1,1], grid, "4. Colour AND shape — redundant coding", colour=True, shape=True)
    fig.suptitle(f"Count the {TARGET}s. Same {N_TARGETS} targets in all four panels, same positions.",
                 x=0.006, ha="left", fontsize=13.5, fontweight="bold", color=PALETTE["ink"])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = save_fig(fig, HERE/"popout_panels.png",
                   f"{ROWS}x{COLS} grid, {N_TARGETS} targets, seed {SEED}. Week 1 activity rebuilt in Matplotlib; "
                   "course material CDB601220. Show ONE panel at a time when timing.")
    plt.close(fig); return out

def template():
    rng = np.random.default_rng(7)  # randomisation seed for panel order, declared
    rows = []
    for p in range(1, 6):
        for order, panel in enumerate(rng.permutation(PANELS), start=1):
            rows.append(dict(participant=f"P{p}", presentation_order=order, panel=panel,
                             seconds="", count_reported="", correct_9=""))
    path = HERE/"popout_recording_template.csv"
    pd.DataFrame(rows).to_csv(path, index=False); return path

def chart():
    results = HERE/"popout_results.csv"
    if results.exists():
        df = pd.read_csv(results)
        df = df.dropna(subset=["seconds"])
        if df.participant.nunique() >= 5 and len(df) >= 20:
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            means = df.groupby("panel").seconds.mean().reindex(PANELS)
            ax.bar(PANELS, means, color=PALETTE["series"][0], alpha=.35, width=.55)
            for i, panel in enumerate(PANELS):
                s = df[df.panel == panel].seconds
                ax.scatter(np.random.default_rng(1).normal(i, .05, len(s)), s,
                           color=PALETTE["series"][1], zorder=3)
            ax.set_ylim(0, max(df.seconds.max(), means.max())*1.15)
            ax.set_ylabel("Seconds to count the 3s"); ax.set_xlabel("Panel")
            fastest, slowest = means.idxmin(), means.idxmax()
            ax.set_title(f"Fastest: {fastest} ({means.min():.1f}s mean); slowest: {slowest} ({means.max():.1f}s)")
            out = save_fig(fig, HERE/"popout_chart.png",
                           "n=5 participants; panel order randomised per participant (seed 7 template); "
                           "bars = mean, points = individuals; zero baseline.")
            plt.close(fig); return out, True
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.bar(PANELS, [0,0,0,0], color=PALETTE["muted"], alpha=.4, width=.55)
    ax.set_ylim(0, 10); ax.set_ylabel("Mean seconds to count the 3s"); ax.set_xlabel("Panel")
    ax.set_title("PENDING HUMAN DATA — no timings recorded yet (do not report)")
    ax.text(1.5, 5, "Run 5 classmates, fill popout_results.csv\n(see PENDING_HUMAN_READER.md), re-run this script",
            ha="center", fontsize=10, color=PALETTE["ink_soft"])
    out = save_fig(fig, HERE/"popout_chart_template.png",
                   "TEMPLATE ONLY — n=0 so far; planned n=5, order randomised per participant (seed 7); zero baseline.")
    plt.close(fig); return out, False

if __name__ == "__main__":
    print("wrote", stimulus()); print("wrote", template())
    out, real = chart(); print("wrote", out, "| real human data charted:", real)
    if not real:
        print("PENDING: five human timings required — see PENDING_HUMAN_READER.md. No results invented.")
