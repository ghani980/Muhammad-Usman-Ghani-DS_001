#!/usr/bin/env python3
"""
Week 5 Part F (BONUS) — a normalized choropleth: population density.
Mohammad Usman Ghani (DS_001).

DATA HONESTY NOTE: this bonus map uses the clearly-labelled PUBLIC COURSE
dataset (synthetic CDB601220 district_health.csv + districts.geojson from
https://github.com/UsmarHaider/data-visualization), NOT independently
sourced real-world data. The places are fictional. It therefore demonstrates
the normalized-map method correctly but does not claim the 'data you found
yourself' sourcing marks; see partF_sources.md. Density = population /
area_km2 (people per square kilometre) — a count normalized by land area.
Five natural-break classes, Lambert cylindrical equal-area projection.
Output: partF_map.png next to this script, 300 dpi.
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
import pandas as pd

import geolib
from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
MUTED, ORANGE = PALETTE["muted"], PALETTE["series"][1]


def main():
    dh = pd.read_csv(DATA / "district_health.csv")
    dh["density"] = dh.population / dh.area_km2  # people per km2
    feats = geolib.read_geojson(DATA / "districts.geojson")
    unmatched = sorted(set(dh.code) - {f["code"] for f in feats})
    print(f"Join on code: {len(dh)} rows, {len(feats)} polygons, "
          f"{len(unmatched)} unmatched {unmatched}.")
    print(f"Density range {dh.density.min():.1f}-{dh.density.max():.1f} "
          f"people/km2; densest {list(dh.nlargest(3, 'density').code)}, "
          f"sparsest {list(dh.nsmallest(3, 'density').code)}; "
          f"r(population, density) = "
          f"{dh.population.corr(dh.density):+.3f}.")
    for scheme in ("equal", "quantile", "natural"):
        e = geolib.breaks(dh.density, scheme, 5)
        print(f"  scheme {scheme:9s} GVF={geolib.gvf(dh.density, e):.3f}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.05]})
    edges = geolib.choropleth(
        ax1, feats, dict(zip(dh.code, dh.density)), scheme="natural", k=5,
        legend_title="People per square kilometre", fmt="{:,.0f}",
        legend_loc="upper center", legend_anchor=(0.5, -0.02))
    ax1.set_title("Where people are crowded (density)", fontsize=11)
    srt = dh.sort_values("density", ascending=True)
    top = set(dh.nlargest(3, "density").code)
    ax2.barh([f"{c} {n}" for c, n in zip(srt.code, srt.district)],
             srt.density,
             color=[ORANGE if c in top else MUTED for c in srt.code])
    ax2.set_xlabel("People per square kilometre (bars from zero)")
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_title("Density ranked: D09, D24, D17 exceed 295/km²;\n"
                  "three districts sit below 7/km²", fontsize=11)
    fig.suptitle("BONUS: five districts hold the crowd — density, not "
                 "headcount, shows where land is under pressure",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    note = ("BONUS map on the public COURSE dataset (synthetic CDB601220, "
            "fictional federation — not real-world data found "
            "independently; see partF_sources.md). Density = population / "
            "area_km2. Five natural-break (Jenks) classes, breaks "
            + ", ".join(f"{e:.0f}" for e in edges)
            + ". Projection: Lambert cylindrical equal-area. Boundaries: "
            f"course districts.geojson. Extraction date {EXTRACTION_DATE}. "
            "Join 24/24, 0 failures; n=24; missing=0; nothing suppressed. "
            "Raw-count version: a population choropleth would darken "
            "D17/D09/D24/D13 by headcount and hide that D11 and D13 are "
            "far more crowded than their totals suggest while huge, "
            "sparse D04/D16 would look important by land alone. "
            "Source: https://github.com/UsmarHaider/data-visualization")
    save_fig(fig, SCRIPT_DIR / "partF_map.png",
             note="\n".join(textwrap.wrap(note, width=145)))
    plt.close(fig)
    print("[figure] partF_map.png (300 dpi)")


if __name__ == "__main__":
    main()
