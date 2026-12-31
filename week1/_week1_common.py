"""Shared helpers for Week 1 solutions (Mohammad Usman Ghani, DS_001).

Data are NOT copied into this repository. They are resolved, in order, from:
  1. $DV_DATA_DIR/week1/assignments/data
  2. ./data  (relative to this script's directory)
  3. ../../source/week1/assignments/data  (relative to this week folder)
Source course repository: https://github.com/UsmarHaider/data-visualization
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CHARTS = HERE / "charts"

# Okabe-Ito colour-blind-safe palette; grey is reserved for context.
BLUE, ORANGE, GREEN, VERMILLION, PINK, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442",
)
GREY, LIGHT_GREY, DARK = "#8c8c8c", "#c9c9c9", "#222222"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 10.5,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week1" / "assignments" / "data")
    candidates.append(HERE / "data")
    candidates.append((HERE / ".." / ".." / "source" / "week1" / "assignments" / "data").resolve())
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(
        "Week 1 data not found. Looked in: " + "; ".join(str(c) for c in candidates)
        + ". Get the data from the source course repository "
          "https://github.com/UsmarHaider/data-visualization "
          "(week1/assignments/data), place it in ./data next to this script, "
          "or set DV_DATA_DIR to a folder containing week1/assignments/data."
    )


def save(fig, name: str) -> Path:
    CHARTS.mkdir(parents=True, exist_ok=True)
    out = CHARTS / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def title_block(ax, title: str, subtitle: str = ""):
    """Finding title (left-aligned) + optional subtitle line."""
    ax.set_title(title, loc="left", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color="#444444")


def footnote(fig, text: str):
    fig.text(0.01, -0.01, text, fontsize=8, color="#555555", ha="left", va="top", wrap=True)
