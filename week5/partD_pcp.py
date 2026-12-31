#!/usr/bin/env python3
"""
Week 5 Part D2 — parallel coordinates plot (health_indicators.csv).
Mohammad Usman Ghani (DS_001). Synthetic CDB601220 course data (fictional
countries); source https://github.com/UsmarHaider/data-visualization.
Three declared decisions: percentile-rank scaling, greedy |r| axis order
(slide 24), grey-everything + brush one region. All three are stated on
the figure. Output: partD_pcp.png next to this script, 300 dpi.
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

import geolib
from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
SOFT = PALETTE["ink_soft"]
NUMCOLS = ["gdp_pc", "healthcare_access", "urban_pct", "median_age",
           "cases_per_100k"]
BRUSH = "Fenwick"


def greedy_chain(df, cols):
    """Slide-24 greedy axis order by |r| (geolib.corr_chain's rule).

    Implemented locally because geolib.corr_chain() raises 'underlying
    array is read-only' with this environment's pandas/numpy versions;
    the algorithm is identical and reproduces the TASKS.md chain.
    """
    r = df[cols].corr().abs()
    arr = np.array(r.values, dtype=float)
    np.fill_diagonal(arr, 0.0)
    r = pd.DataFrame(arr, index=cols, columns=cols)
    i, j = np.unravel_index(np.argmax(r.values), r.shape)
    order = [cols[i], cols[j]]
    while len(order) < len(cols):
        rest = [c for c in cols if c not in order]
        order.append(max(rest, key=lambda c: r.loc[order[-1], c]))
    return order


def main():
    hi = pd.read_csv(DATA / "health_indicators.csv")
    order = greedy_chain(hi, NUMCOLS)
    corr = hi[NUMCOLS].corr()
    print(f"n={len(hi)}, missing={int(hi.isna().sum().sum())}; greedy "
          f"axis order: {' -> '.join(order)}")
    for a, b in zip(order, order[1:]):
        print(f"  adjacent {a} - {b}: r = {corr.loc[a, b]:+.3f}")

    fig, ax = plt.subplots(figsize=(10.0, 6.8))
    fig.subplots_adjust(bottom=0.30)
    geolib.pcp(ax, hi, order, how="rank",
               highlight=(hi.region == BRUSH).to_numpy())
    ax.set_xlim(-0.15, 4.15)  # geolib pcp xlim truncates the last axis
    ax.set_title("Better access, fewer cases: the access→cases X is the "
                 "strongest pattern in the data (r = −0.80)")
    ax.text(0.0, -0.15,
            "Scaling: axes percentile-rank scaled (0–1; real min/max at axis ends) —\n"
            "chosen because min–max lets the $120,219 GDP outlier flatten its axis\n"
            "(Case 3 / Part B3); rank throws away gap sizes, declared.\n"
            "Axis order: greedy by |r| (slide 24), computed before plotting:\n"
            + " → ".join(order) + ".\n"
            f"Clutter: all 60 countries grey, {BRUSH} (n="
            f"{int((hi.region == BRUSH).sum())}) brushed in orange.\n"
            "Two relationships visible between adjacent axes: (1) healthcare_access →\n"
            "cases_per_100k cross in an X (r = −0.80); (2) urban_pct → median_age run\n"
            "roughly parallel, high-with-high (r = +0.64). cases_per_100k → urban_pct\n"
            "also crosses (r = −0.62).",
            transform=ax.transAxes, fontsize=8.2, color=SOFT, va="top")
    note = (f"n={len(hi)} countries; missing=0; no rows removed. "
            "Source: synthetic CDB601220 Week 5 course data (fictional "
            "countries), https://github.com/UsmarHaider/data-visualization")
    save_fig(fig, SCRIPT_DIR / "partD_pcp.png",
             note="\n".join(textwrap.wrap(note, width=125)))
    plt.close(fig)
    print("[figure] partD_pcp.png (300 dpi)")


if __name__ == "__main__":
    main()
