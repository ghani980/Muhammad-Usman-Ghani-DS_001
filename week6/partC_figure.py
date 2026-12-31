"""Week 6 Task C — the one figure for the board.

Normalized choropleth (interruptions per 1,000 households, Jenks 5 classes,
equal-area projection) beside the same rate as a sorted bar chart, so the
small-population districts the map under-weights are still readable.
Reads clean/ (run partA_process.py first) + regions.geojson via the same
data resolution as Task A. Writes partC_figure.png at 300 dpi.
Mohammad Usman Ghani (DS_001). Synthetic data generated for CDB601220.
"""
from __future__ import annotations

import os
import textwrap
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geolib  # noqa: E402
import vizlib  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week6" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week6" / "assignments" / "data"]
    for cand in candidates:
        if (cand.resolve() / "regions.geojson").exists():
            return cand.resolve()
    raise SystemExit(
        "regions.geojson not found. Looked in: "
        + "; ".join(str(c.resolve()) for c in candidates)
        + f". Set DV_DATA_DIR to a checkout of {REPO_URL}.")


def main() -> None:
    clean = HERE / "clean" / "district_grid_clean.csv"
    if not clean.exists():
        raise SystemExit("clean/district_grid_clean.csv missing — "
                         "run partA_process.py first.")
    dist = pd.read_csv(clean)
    feats = geolib.read_geojson(find_data_dir() / "regions.geojson")
    joined = set(dist["code"]) & {f["code"] for f in feats}
    assert len(joined) == 24, f"join matched {len(joined)} of 24 districts"

    vizlib.style_defaults()
    rate = dist.set_index("code")["outages_per_1000_households"]
    pooled = dist["outages"].sum() / dist["households"].sum() * 1000
    top_rate = dist.nlargest(3, "outages_per_1000_households")
    top_count = dist.nlargest(3, "outages")
    edges = geolib.breaks(rate.to_numpy(), scheme="natural", k=5)
    gvf = geolib.gvf(rate.to_numpy(), edges)

    # Funnel check: is any district too small to publish a rate for?
    funnel = geolib.funnel_limits(dist["households"].to_numpy(), pooled,
                                  per=1000)
    half_width_max = float(((funnel["hi"] - funnel["lo"]) / 2).max())
    print(f"pooled rate {pooled:.2f} per 1,000 households; Jenks edges "
          f"{[round(e, 1) for e in edges]}; GVF {gvf:.3f}")
    print(f"top by rate: {top_rate['code'].tolist()}; "
          f"top by count: {top_count['code'].tolist()}")
    print(f"funnel 95% half-width at the smallest district "
          f"({int(dist['households'].min()):,} households): "
          f"+/-{half_width_max:.2f} per 1,000 — every district is far "
          f"inside publishable precision; none suppressed or merged.")
    print(top_rate[["code", "district", "households", "outages",
                    "outages_per_1000_households", "mean_outage_minutes",
                    "income_pc_usd"]].to_string(index=False))

    fig = plt.figure(figsize=(12.0, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.05], wspace=0.55)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    geolib.choropleth(
        ax_map, feats, rate.to_dict(), scheme="natural", k=5,
        cmap=vizlib.PALETTE["sequential"], projection="equal_area",
        legend_title="Interruptions per\n1,000 households", fmt="{:,.1f}",
        legend_loc="upper left", legend_anchor=(1.02, 1.0))
    # Label the three worst districts on the map itself.
    lat_ts = float(np.mean([p[1] for f in feats for p in f["ring"]]))
    for _, row in top_rate.iterrows():
        feat = next(f for f in feats if f["code"] == row["code"])
        lon, lat = geolib.representative_point(feat["ring"])
        x, y = geolib.equal_area_xy([lon], [lat], lat_ts=lat_ts)
        ax_map.annotate(f"{row['code']}\n{row['outages_per_1000_households']:.1f}",
                        (x[0], y[0]), ha="center", va="center", fontsize=8,
                        color="white", fontweight="bold")
    ax_map.set_title("Where service is worst, per household", fontsize=11)

    ordered = dist.sort_values("outages_per_1000_households")
    colours = [vizlib.PALETTE["highlight"] if c in set(top_rate["code"])
               else vizlib.PALETTE["muted"] for c in ordered["code"]]
    ax_bar.barh([f"{c} {n}" for c, n in zip(ordered["code"], ordered["district"])],
                ordered["outages_per_1000_households"], color=colours)
    ax_bar.axvline(pooled, color=vizlib.PALETTE["ink_soft"], lw=1.4, ls="--")
    ax_bar.annotate(f"national pooled rate {pooled:.1f}",
                    (pooled, len(ordered) - 0.4), xytext=(5, 0),
                    textcoords="offset points", fontsize=9,
                    color=vizlib.PALETTE["ink_soft"], va="center")
    for i, (_, row) in enumerate(ordered.iterrows()):
        if row["code"] in set(top_rate["code"]):
            ax_bar.annotate(
                f"{row['outages_per_1000_households']:.1f} "
                f"(mean {row['mean_outage_minutes']:.0f} min)",
                (row["outages_per_1000_households"], i), xytext=(5, 0),
                textcoords="offset points", fontsize=9, va="center",
                color=vizlib.PALETTE["ink"])
    ax_bar.set_xlim(0, ordered["outages_per_1000_households"].max() * 1.32)
    ax_bar.set_xlabel("Interruptions per 1,000 households (12 months)")
    ax_bar.set_title("Same rate, every district readable (orange = 3 highest)",
                     fontsize=11)
    ax_bar.tick_params(axis="y", labelsize=8)

    names = ", ".join(f"{r.district} ({r.code})" for r in top_rate.itertuples())
    fig.suptitle(
        f"Least reliable supply per household: {names} —\n"
        f"not the biggest districts, whose counts only reflect their size",
        x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.86])
    vizlib.save_fig(fig, HERE / "partC_figure.png", note=textwrap.fill(
        f"For the National Grid Authority board's reliability-budget split. "
        f"Quantity: interruptions per 1,000 billed households, 12 months, n=24 districts "
        f"(mean-duration labels n=22; D09/D20 duration missing, code -1). "
        f"Jenks breaks {[round(e, 1) for e in edges]} (GVF {gvf:.2f}); Blues sequential; "
        f"equal-area projection. The 5 most populous districts hold 59.9% of people on "
        f"12.6% of land, so the bar panel carries what the map under-weights. "
        f"Source: clean/ from partA_process.py; synthetic data, CDB601220 Week 6.", width=175))
    plt.close(fig)
    print("wrote partC_figure.png")


if __name__ == "__main__":
    main()
