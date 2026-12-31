#!/usr/bin/env python3
"""
Week 5 Part D1 — four-variable bubble chart (health_indicators.csv).
Mohammad Usman Ghani (DS_001). Synthetic CDB601220 course data (fictional
countries); source https://github.com/UsmarHaider/data-visualization.
Channels: x = gdp_pc (log), y = healthcare_access, AREA = pop_m with
sizes=(24, 950) from Part B1, hue+shape = region (identity, six categories).
Output: partD_bubble.png next to this script, 300 dpi.
Data: $DV_DATA_DIR/week5/assignments/data, ./data, or
../../source/week5/assignments/data relative to this script.
"""
from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week5" / "assignments" / "data")
    candidates += [SCRIPT_DIR / "data",
                   SCRIPT_DIR / ".." / ".." / "source" / "week5"
                   / "assignments" / "data"]
    for c in candidates:
        if (c / "health_indicators.csv").exists():
            return c.resolve()
    raise SystemExit(
        "ERROR: Week 5 course data not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". Set DV_DATA_DIR to a checkout of "
          "https://github.com/UsmarHaider/data-visualization "
          "(data at $DV_DATA_DIR/week5/assignments/data) or use ./data.")


DATA = find_data_dir()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
MUTED, SOFT = PALETTE["muted"], PALETTE["ink_soft"]
# Okabe-Ito hues; six regions also get distinct marker shapes so identity
# is never carried by colour alone (redundant coding).
REGION_COLOURS = {"Andara": "#0072B2", "Borealis": "#D55E00",
                  "Caldera": "#009E73", "Dravira": "#CC79A7",
                  "Esperia": "#E69F00", "Fenwick": "#56B4E9"}
REGION_MARKERS = {"Andara": "o", "Borealis": "s", "Caldera": "^",
                  "Dravira": "D", "Esperia": "v", "Fenwick": "P"}
SIZES = (24.0, 950.0)  # Part B1


def main():
    hi = pd.read_csv(DATA / "health_indicators.csv")
    lo, hi_pt = SIZES
    pmin, pmax = hi.pop_m.min(), hi.pop_m.max()

    def size_of(pop):
        """Area in pt^2, linear in population above the declared floor."""
        return lo + (hi_pt - lo) * (pop - pmin) / (pmax - pmin)

    print(f"n={len(hi)} countries, {hi.region.nunique()} regions, "
          f"missing={int(hi.isna().sum().sum())}; pop {pmin}M-{pmax}M; "
          f"sizes={SIZES}, diameter ratio {np.sqrt(hi_pt/lo):.2f}x; "
          f"GDP outlier Aldonia ${hi.gdp_pc.max():,} "
          f"({hi.gdp_pc.max()/hi.gdp_pc.nlargest(2).iloc[1]:.1f}x second).")

    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    for region, g in hi.groupby("region"):
        ax.scatter(g.gdp_pc, g.healthcare_access, s=size_of(g.pop_m),
                   color=REGION_COLOURS[region],
                   marker=REGION_MARKERS[region], alpha=0.78,
                   edgecolor="white", linewidth=0.7, label=region, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (USD/person/year, log scale — "
                  "differences are multiplicative)")
    ax.set_ylabel("Healthcare access (index 0–100)")
    ax.set_ylim(8, 90)
    ax.set_title("Richer countries have better healthcare access; the "
                 "largest populations sit mid-range")
    # Direct labels for the countries discussed in Part E.
    offsets = {"Wessant": (10, -14), "Vornath": (10, 8),
               "Aldonia": (-118, 8), "Tarrowin": (10, -16)}
    for name, off in offsets.items():
        row = hi[hi.country == name].iloc[0]
        ax.annotate(f"{name} ({row.pop_m:.0f}M people)",
                    (row.gdp_pc, row.healthcare_access), fontsize=8.5,
                    xytext=off, textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.7))
    ax.text(0.01, 0.02,
            "GDP outlier Aldonia ($120,219) is KEPT and labelled; the log "
            "axis is what makes keeping it honest.\n"
            "Bubble AREA carries population: sizes=(24, 950) pt², linear "
            "in population above a declared floor (Part B1).",
            transform=ax.transAxes, fontsize=8, color=SOFT, va="bottom")
    region_handles = [Line2D([], [], marker=REGION_MARKERS[r], linestyle="",
                             color="none", markerfacecolor=REGION_COLOURS[r],
                             markeredgecolor="white", markersize=9, label=r)
                      for r in REGION_COLOURS]
    leg1 = ax.legend(handles=region_handles, title="Region (hue + shape)",
                     loc="lower right", fontsize=8.5, title_fontsize=8.5)
    ax.add_artist(leg1)
    handles = [Line2D([], [], marker="o", linestyle="", color="none",
                      markerfacecolor=MUTED, markeredgecolor="white",
                      markersize=np.sqrt(size_of(v)),
                      label=f"{v:g} million people")
               for v in (1, 10, 50, 353.4)]
    ax.legend(handles=handles, title="Population (bubble area)",
              loc="upper left", fontsize=8.5, title_fontsize=8.5,
              labelspacing=1.5, handletextpad=1.4,
              borderpad=1.0)
    note = (f"n={len(hi)} countries; missing=0; no rows removed. "
            "x=gdp_pc (log), y=healthcare_access, area=pop_m, "
            "hue+shape=region. Source: synthetic CDB601220 Week 5 "
            "course data (fictional countries), "
            "https://github.com/UsmarHaider/data-visualization")
    save_fig(fig, SCRIPT_DIR / "partD_bubble.png",
             note="\n".join(textwrap.wrap(note, width=125)))
    plt.close(fig)
    print("[figure] partD_bubble.png (300 dpi)")


if __name__ == "__main__":
    main()
