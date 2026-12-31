"""Week 7 Task D — the one screen (5 panels, 300 dpi).

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads clean/
(written by partA_process.py) + raw GeoJSON boundaries; writes
partD_screen.png next to this script, from any cwd.

Reading order (defended in partE_note.md): verdict tile top-left for the
30-second reader -> the reversal beside it -> where the corridor case is
(map) -> why the headline moved (departure mix) -> whether the fare box
is recovering (journeys vs revenue shares). Hue+shape mean mode in every
panel; map lightness means the boarding rate; nothing else uses colour.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dashlib  # noqa: E402
import geolib  # noqa: E402
import vizlib  # noqa: E402
from partA_process import (MODE_COLORS, MODE_MARKERS, MODES,  # noqa: E402
                           find_data_dir, load_clean)

vizlib.style_defaults()
INK, SOFT, MUTED = (vizlib.PALETTE[k] for k in ("ink", "ink_soft", "muted"))


def main() -> None:
    daily = load_clean("ridership_daily_clean.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    usable = daily[daily.punctuality_usable.astype(str).str.lower().isin(["true", "1"])]
    q1 = usable[(usable.date >= "2025-04-01") & (usable.date <= "2025-06-30")]
    q2 = usable[(usable.date >= "2026-04-01") & (usable.date <= "2026-06-30")]
    dec = dashlib.rate_decomposition(q1, q2, "mode", "trips_on_time", "trips_operated")
    groups = dec["groups"]
    dist = load_clean("district_transit_clean.csv")
    fare = load_clean("fare_revenue_clean.csv")
    aug = fare[fare.month == "2026-08"].groupby("mode")[["trips", "revenue_pkr"]].sum()
    j_share = aug.trips / aug.trips.sum() * 100
    r_share = aug.revenue_pkr / aug.revenue_pkr.sum() * 100

    fig = plt.figure(figsize=(14.5, 8.6))
    axd = dashlib.dashboard_grid(
        fig,
        [["kpi", "reversal", "reversal"],
         ["map", "mix", "fare"]],
        headline="Punctuality did not improve — the mix shifted to the punctual Metro",
        standfirst=("Federal Transit Authority board screen · punctuality: 2025 Q2 vs 2026 Q2, "
                    "departures on time / departures operated · map: boardings per 1,000 residents, "
                    "12 months to 31 Aug 2026 · fare panel: journeys, Aug 2026 (boardings ≠ journeys)"),
        height_ratios=[1.0, 1.35], width_ratios=[0.85, 1.15, 1.15],
        hspace=0.55, wspace=0.30, top=0.85)

    # 1 — verdict tile (top-left, the 30-second read). Arrow+sign in ink:
    # colour is reserved for mode, so the delta is never colour-coded.
    dashlib.kpi_tile(
        axd["kpi"], "Network on-time, 2026 Q2", dec["rate_after"],
        fmt="{:.2f}%",
        note=(f"▲ {dec['change']:+.2f} pts vs 2025 Q2 ({dec['rate_before']:.2f}%)\n"
              f"— the published headline.\nBut within-mode {dec['within']:+.2f} pts, "
              f"mix {dec['mix']:+.2f} pts:\nevery mode fell (panel beside →).\n"
              f"Do not quote it without that panel."))

    # 2 — the reversal, beside the headline number
    ax = axd["reversal"]
    order = ["Metro", "BRT", "Ferry", "Bus"]
    for i, mode in enumerate(order):
        g = groups.loc[mode]
        ax.plot([0, 1], [g.rate_before, g.rate_after], color=MODE_COLORS[mode],
                lw=2.4, marker=MODE_MARKERS[mode], ms=7)
        ax.annotate(f"{mode} {g.rate_before:.1f}%", (0, g.rate_before),
                    xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=10, color=MODE_COLORS[mode],
                    fontweight="bold")
        ax.annotate(f"{g.rate_after:.1f}% ({g.delta:+.2f})", (1, g.rate_after),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=10, color=MODE_COLORS[mode], fontweight="bold")
    ax.plot([0, 1], [dec["rate_before"], dec["rate_after"]], color=MUTED,
            lw=3.2, ls="--", marker="o", ms=6)
    ax.annotate(f"Network {dec['rate_before']:.2f}%", (0, dec["rate_before"]),
                xytext=(-8, -14), textcoords="offset points", ha="right",
                fontsize=10, color=SOFT, fontweight="bold")
    ax.annotate(f"{dec['rate_after']:.2f}% ({dec['change']:+.2f})",
                (1, dec["rate_after"]), xytext=(8, -14),
                textcoords="offset points", fontsize=10, color=SOFT,
                fontweight="bold")
    ax.set_xticks([0, 1], ["2025 Q2", "2026 Q2"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(68, 100)
    ax.set_ylabel("Departures on time (%)")
    ax.set_title("Every mode fell; only the pooled network rose", fontsize=12)

    # 3 — where: normalized map, denominator in words
    feats = geolib.read_geojson(str(find_data_dir() / "regions.geojson"))
    values = dict(zip(dist.code, dist.boardings_per_1000_residents))
    edges = geolib.choropleth(
        axd["map"], feats, values, scheme="natural", k=5,
        projection="equal_area", legend=False)
    from matplotlib.patches import Patch
    cmap = plt.get_cmap(vizlib.PALETTE["sequential"])
    axd["map"].legend(
        handles=[Patch(facecolor=cmap(0.18 + 0.78 * c / 4), edgecolor="white",
                       label=f"{edges[c]:,.0f}–{edges[c + 1]:,.0f}")
                 for c in range(5)],
        title="Boardings per 1,000 residents", loc="upper center",
        bbox_to_anchor=(0.5, -0.01), fontsize=7.5, title_fontsize=8,
        frameon=False)
    lat_ts = float(np.mean([p[1] for f in feats for p in f["ring"]]))
    for r in dist.nlargest(3, "boardings_per_1000_residents").itertuples():
        x, y = geolib.equal_area_xy([r.lon], [r.lat], lat_ts=lat_ts)
        dx = {"D12": -38, "D09": -22, "D21": 0}.get(r.code, 0)
        axd["map"].annotate(f"{r.code}\n{r.boardings_per_1000_residents:,.0f}",
                            (x[0], y[0]), xytext=(dx, 0),
                            textcoords="offset points", fontsize=8.5,
                            ha="center", va="center", color=INK,
                            fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                      edgecolor="none", alpha=0.75))
    axd["map"].set_title("Highest use per resident:\nD12, D21, D09", fontsize=11)

    # 4 — why the headline moved: departure mix (shares sum to 100% each quarter)
    ax = axd["mix"]
    bottom = {0: 0.0, 1: 0.0}
    for mode in ["Bus", "Metro", "BRT", "Ferry"]:
        vals = [groups.loc[mode, "share_before"], groups.loc[mode, "share_after"]]
        ax.bar([0, 1], vals, bottom=[bottom[0], bottom[1]], width=0.52,
               color=MODE_COLORS[mode], edgecolor="white")
        for xi, v in enumerate(vals):
            if v > 6:
                ax.annotate(f"{mode} {v:.1f}%", (xi, bottom[xi] + v / 2),
                            ha="center", va="center", fontsize=9.5,
                            color="white", fontweight="bold")
            bottom[xi] += v
    ax.set_xticks([0, 1], ["2025 Q2", "2026 Q2"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of operated departures (%)")
    ax.set_title("Metro share doubled; Bus 71.6% → 57.6%", fontsize=11)

    # 5 — fare box: journey share (bars, zero baseline) vs revenue share (markers)
    ax = axd["fare"]
    y = np.arange(len(MODES))[::-1]
    for yi, mode in zip(y, MODES):
        ax.barh(yi, j_share[mode], height=0.52, color=MODE_COLORS[mode])
        ax.plot([r_share[mode]], [yi], marker=MODE_MARKERS[mode], ms=10,
                color=INK, mec="white", mew=0.8, ls="none", zorder=5)
        ax.annotate(f"{mode} {j_share[mode]:.1f}% journeys · {r_share[mode]:.1f}% revenue",
                    (max(j_share[mode], r_share[mode]) + 1.5, yi),
                    va="center", fontsize=9.5, color=INK)
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Aug 2026 total (%) — bar = journeys, marker = revenue")
    ax.set_title("Fare box: Metro earns more than its journey share", fontsize=11)

    vizlib.save_fig(
        fig, HERE / "partD_screen.png",
        note=("Parameters: punctuality pooled sum(on time)/sum(operated), complete quarters 2025 Q2 vs 2026 Q2; 7 impossible rows excluded from numerator and denominator;\n"
              "Sep 2026 partial period excluded everywhere; map 5 Jenks classes "
              f"(edges {', '.join(f'{e:,.0f}' for e in edges)}), equal-area, n=24 districts, none suppressed; fare shares of Aug 2026 (parts only).\n"
              "Boardings and journeys never on one axis; by-district route sums never shown (3.096x double count). "
              "Source: synthetic CDB601220 Week 7 files cleaned by partA_process.py — no real place or operator."))
    plt.close(fig)
    print(f"wrote partD_screen.png (network {dec['rate_before']:.2f}% -> "
          f"{dec['rate_after']:.2f}%, within {dec['within']:+.2f}, mix {dec['mix']:+.2f}, "
          f"reversal={dec['reversal']})")


if __name__ == "__main__":
    main()
