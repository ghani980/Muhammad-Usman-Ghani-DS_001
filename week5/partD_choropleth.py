#!/usr/bin/env python3
"""
Week 5 Part D3 — normalized choropleth (district_health.csv + districts.geojson).
Mohammad Usman Ghani (DS_001). Synthetic CDB601220 course data, fictional
federation; source https://github.com/UsmarHaider/data-visualization.
Six-step recipe: equal-area projection, join counted, normalized to cases
per 100,000 residents (denominator in the legend title), five natural-break
classes with breaks printed, sequential colour-blind-safe ramp, full
caption. The count returns as proportional symbols (area) with a size
legend, plus a sorted bar chart. Output: partD_choropleth.png, 300 dpi.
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
EXTRACTION_DATE = "2026-12-31"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geolib
from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
MUTED, SOFT, ORANGE = PALETTE["muted"], PALETTE["ink_soft"], \
    PALETTE["series"][1]


def main():
    dh = pd.read_csv(DATA / "district_health.csv")
    dh["rate"] = dh.cases / dh.population * 1e5
    feats = geolib.read_geojson(DATA / "districts.geojson")
    unmatched = sorted(set(dh.code) - {f["code"] for f in feats})
    pooled = dh.cases.sum() / dh.population.sum() * 1e5
    print(f"Join on code: {len(dh)} district rows, {len(feats)} polygons, "
          f"{len(unmatched)} unmatched {unmatched} (self-check: 0).")
    print(f"n={len(dh)}, missing={int(dh.isna().sum().sum())}; "
          f"{dh.cases.sum():,} cases / {dh.population.sum():,} people; "
          f"pooled rate {pooled:.1f} per 100,000 (self-check 52.8).")
    print(f"Top 3 by rate: {list(dh.nlargest(3, 'rate').code)}; "
          f"top 3 by count: {list(dh.nlargest(3, 'cases').code)}; "
          f"r(cases, population) = {dh.cases.corr(dh.population):+.3f}.")
    for scheme in ("equal", "quantile", "natural"):
        e = geolib.breaks(dh.rate, scheme, 5)
        print(f"  scheme {scheme:9s} GVF={geolib.gvf(dh.rate, e):.3f} "
              f"breaks={[round(float(x), 1) for x in e]}")
    print("Chosen: natural breaks (Jenks) — GVF 0.969, tied with "
          "equal-interval (identical partition here) and well above "
          "quantile (0.908, which forces equal counts); natural breaks "
          "are kept because the printed breaks follow the data's gaps.")
    print(f"Suppression check: smallest district count is "
          f"{dh.cases.min()} cases in {dh.population.min():,} people; "
          "rule 'suppress/aggregate a unit rate if cases < 5' suppresses "
          "nothing here. No unit suppressed or merged.")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 6.4), gridspec_kw={"width_ratios": [1.05, 1]})
    edges = geolib.choropleth(
        ax1, feats, dict(zip(dh.code, dh.rate)), scheme="natural", k=5,
        legend_title="Cases per 100,000 residents", fmt="{:,.1f}",
        legend_loc="upper center", legend_anchor=(0.5, -0.02))
    rate_legend = ax1.get_legend()
    ax1.add_artist(rate_legend)
    # Put the count back as proportional symbols (area ∝ cases).
    geolib.prop_symbols(ax1, feats, dict(zip(dh.code, dh.cases)),
                        max_pt=520)
    leg = geolib.size_legend(ax1, dh.cases.to_numpy(), max_pt=520,
                             title="Cases (count, symbol area)",
                             loc="upper center", bbox_to_anchor=(0.5, -0.30),
                             fmt="{:,.0f}")
    ax1.add_artist(leg)
    ax1.set_title("Risk is highest in small northern districts;\n"
                  "the big symbols (counts) sit elsewhere", fontsize=11)

    srt = dh.sort_values("rate", ascending=True)
    top_rate = set(dh.nlargest(3, "rate").code)
    colours = [ORANGE if c in top_rate else MUTED for c in srt.code]
    ax2.barh([f"{c} {n}" for c, n in zip(srt.code, srt.district)],
             srt.rate, color=colours)
    ax2.axvline(pooled, color=PALETTE["ink"], ls="--", lw=1.3,
                label=f"pooled rate {pooled:.1f}")
    ax2.set_xlabel("Cases per 100,000 residents (bars from zero)")
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_title("Every district ranked by risk (orange = top 3: "
                  "D19, D20, D21)", fontsize=11)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Normalized risk points north (D19–D21); raw counts "
                 "would point at the populous centre (D17, D13, D09)",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    note = (f"Units: 24 fictional districts (course districts.geojson, "
            f"synthetic CDB601220 data; no real place). Extraction date: "
            f"{EXTRACTION_DATE}. Projection: Lambert cylindrical "
            "equal-area (geolib). Rate = cases/population x 100,000; "
            "five natural-break (Jenks) classes, breaks "
            + ", ".join(f"{e:.1f}" for e in edges)
            + f". Join: 24/24 matched, 0 failures. n=24; missing=0. "
            "Suppression: none — smallest count 186 cases; rule would "
            "suppress/aggregate units with <5 cases. "
            "Source: https://github.com/UsmarHaider/data-visualization")
    save_fig(fig, SCRIPT_DIR / "partD_choropleth.png",
             note="\n".join(textwrap.wrap(note, width=150)))
    plt.close(fig)
    print("[figure] partD_choropleth.png (300 dpi)")


if __name__ == "__main__":
    main()
