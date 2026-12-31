#!/usr/bin/env python3
"""
Week 5 Part C — the two-map activity (county_crime.csv).
Mohammad Usman Ghani (DS_001). All course data are synthetic (CDB601220);
source https://github.com/UsmarHaider/data-visualization.

Builds Map A (crimes_reported, a count) and Map B (crimes per 100,000
residents) as SEPARATE files so a reader can be shown A alone first, exactly
as the protocol requires. Same 20 boundaries (D01-D20 of districts.geojson;
D21-D24 have no county row and are omitted, stated on each map), same
five-class natural-breaks scheme, same sequential ramp, same equal-area
projection. The ONLY difference is the denominator. Titles are deliberately
neutral ("Map A" / "Map B") so the finding-title rule does not prime readers.

Reader results are NEVER invented here. Run with --analyse after real readers
have filled partC_reader_results.csv; on the blank template it reports
PENDING and computes nothing.

Data: $DV_DATA_DIR/week5/assignments/data, ./data, or
../../source/week5/assignments/data relative to this script.
"""
from __future__ import annotations

import argparse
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
SRC = ("Source: synthetic CDB601220 Week 5 course data (fictional counties), "
       "https://github.com/UsmarHaider/data-visualization")


def build_maps():
    cc = pd.read_csv(DATA / "county_crime.csv")
    cc["rate"] = cc.crimes_reported / cc.population * 1e5
    feats_all = geolib.read_geojson(DATA / "districts.geojson")
    feats = [f for f in feats_all if f["code"] in set(cc.code)]
    omitted = sorted({f["code"] for f in feats_all} - set(cc.code))
    unmatched = sorted(set(cc.code) - {f["code"] for f in feats_all})
    print(f"Join on code: {len(cc)} county rows, {len(feats)} polygons "
          f"matched, {len(unmatched)} county rows unmatched {unmatched}; "
          f"polygons with no county row omitted: {omitted} "
          "(counties use D01-D20 of the 24-district boundary file).")
    print(f"n={len(cc)} counties, missing={int(cc.isna().sum().sum())}.")
    print(f"r(crimes_reported, population) = "
          f"{cc.crimes_reported.corr(cc.population):+.3f} "
          "(TASKS.md self-check +0.935).")
    top_count = cc.nlargest(3, "crimes_reported")
    top_rate = cc.nlargest(3, "rate")
    print("Top 3 by count: " + ", ".join(
        f"{r.county} ({r.code}, {r.crimes_reported:,})"
        for r in top_count.itertuples()))
    print("Top 3 by rate:  " + ", ".join(
        f"{r.county} ({r.code}, {r.rate:,.0f} per 100,000)"
        for r in top_rate.itertuples()))
    overlap = len(set(top_count.code) & set(top_rate.code))
    cc["rank_count"] = cc.crimes_reported.rank(ascending=False)
    cc["rank_rate"] = cc.rate.rank(ascending=False)
    moved = int(((cc.rank_count - cc.rank_rate).abs() >= 3).sum())
    print(f"League-table overlap: {overlap} of 3. Counties moving >=3 "
          f"places between rankings: {moved} of 20 "
          "(self-check: 7). Elmsworth (22,000 people) and Hollowfield "
          "(12,000) rise from the bottom of the count table to the top "
          "of the rate table.")

    name_of = dict(zip(cc.code, cc.county))
    for label, column, legend_title, fmt, fname in [
            ("Map A", "crimes_reported", "Crimes reported (count)",
             "{:,.0f}", "partC_mapA.png"),
            ("Map B", "rate", "Crimes per 100,000 residents",
             "{:,.0f}", "partC_mapB.png")]:
        fig, ax = plt.subplots(figsize=(6.6, 7.0))
        edges = geolib.choropleth(
            ax, feats, dict(zip(cc.code, cc[column])), scheme="natural",
            k=5, legend_title=legend_title, fmt=fmt,
            legend_anchor=(1.02, 1.0))
        # County name + code inside each polygon so readers can answer.
        lat_ts = float(np.mean([p[1] for f in feats for p in f["ring"]]))
        import matplotlib.patheffects as pe
        cls_of = dict(zip(cc.code, geolib.class_of(cc[column], edges)))
        for f in feats:
            lon, lat = geolib.representative_point(f["ring"])
            x, y = geolib.equal_area_xy([lon], [lat], lat_ts=lat_ts)
            dark = cls_of[f["code"]] >= 3
            ax.text(x[0], y[0], f"{name_of[f['code']]}\n{f['code']}",
                    ha="center", va="center", fontsize=6.8,
                    fontweight="bold",
                    color="white" if dark else PALETTE["ink"],
                    path_effects=[pe.withStroke(
                        linewidth=2.2,
                        foreground=PALETTE["ink"] if dark else "white")])
        ax.set_title(label, fontsize=16)
        note = (f"n=20 counties; missing=0. Five natural-break (Jenks) "
                f"classes, breaks {', '.join(f'{e:,.0f}' for e in edges)}; "
                "sequential blue ramp, dark = more; Lambert cylindrical "
                "equal-area projection. Boundaries: course "
                "districts.geojson D01-D20 (fictional federation, "
                "synthetic); D21-D24 omitted — no county row. " + SRC)
        save_fig(fig, SCRIPT_DIR / fname,
                 note="\n".join(textwrap.wrap(note, width=110)))
        plt.close(fig)
        print(f"[figure] {fname} (300 dpi), class breaks "
              f"{[round(float(e)) for e in edges]}")
    print("Show partC_mapA.png FIRST, alone; only then partC_mapB.png. "
          "See PENDING_HUMAN_READER.md for the full protocol. "
          "Reader results are PENDING until real readers are run — "
          "none are invented in this submission.")


def analyse():
    path = SCRIPT_DIR / "partC_reader_results.csv"
    if not path.exists():
        print(f"PENDING: {path.name} does not exist yet. No reader "
              "results to analyse; none will be invented.")
        return
    df = pd.read_csv(path, dtype=str).fillna("")
    a_cols = ["mapA_choice1", "mapA_choice2", "mapA_choice3"]
    b_cols = ["mapB_choice1", "mapB_choice2", "mapB_choice3"]
    filled = df[df[a_cols + b_cols].apply(
        lambda r: all(str(v).strip() for v in r), axis=1)]
    if len(filled) == 0:
        print("PENDING_HUMAN_READER: partC_reader_results.csv is still "
              "the blank template (0 completed readers). Mean overlap "
              "cannot be computed and must not be invented. Run at "
              "least five real readers per PENDING_HUMAN_READER.md, "
              "fill one row per reader, then re-run with --analyse.")
        return
    overlaps = []
    for _, row in filled.iterrows():
        a = {str(row[c]).strip().lower() for c in a_cols}
        b = {str(row[c]).strip().lower() for c in b_cols}
        overlaps.append(len(a & b))
    print(f"Completed readers: {len(filled)}")
    print(f"Overlap counts (of 3): {overlaps}")
    print(f"Mean overlap: {np.mean(overlaps):.2f} of 3")
    if len(filled) < 5:
        print("WARNING: fewer than five readers — Part C requires at "
              "least five; treat this as preliminary.")
    print("Interpretation sentence (to confirm against the actual "
          "choices): Map A is largely a map of where people live "
          "(r(crimes, population) = +0.935); Map B is a map of risk "
          "per resident. The two league tables share zero counties "
          "in their top three.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analyse", action="store_true",
                    help="analyse partC_reader_results.csv instead of "
                         "building the maps")
    args = ap.parse_args()
    if args.analyse:
        analyse()
    else:
        build_maps()


if __name__ == "__main__":
    main()
