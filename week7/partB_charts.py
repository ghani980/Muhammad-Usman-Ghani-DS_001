"""Week 7 Task B — the static spine: four charts, four kinds of question.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads clean/
(written by partA_process.py) plus the raw GeoJSON for boundaries; writes
partB_1.png .. partB_4.png at 300 dpi next to this script, from any cwd.

  partB_1 trend        monthly pooled punctuality by mode (daily returns)
  partB_2 hierarchy    Aug 2026 journeys by mode > ticket type (fare table)
  partB_3 map          boardings per 1,000 residents by district (register)
  partB_4 relationship route crowding vs punctuality (route table)
Boardings and journeys are never drawn on one axis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geolib  # noqa: E402
import tslib  # noqa: E402
import vizlib  # noqa: E402
from partA_process import (HERE as _H, MODE_COLORS, MODE_MARKERS, MODES,  # noqa: E402
                           find_data_dir, load_clean)

vizlib.style_defaults()
INK, SOFT, MUTED = (vizlib.PALETTE[k] for k in ("ink", "ink_soft", "muted"))
SRC = "Source: synthetic CDB601220 Week 7 files, cleaned by partA_process.py (see partA_decisions.md)."


def chart1_trend() -> None:
    daily = load_clean("ridership_daily_clean.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    usable = daily[daily.punctuality_usable.astype(str).str.lower().isin(["true", "1"])]
    complete = usable[usable.date < "2026-09-01"].copy()  # Sep 2026 partial: excluded
    complete["month"] = complete.date.dt.to_period("M").dt.to_timestamp()
    g = (complete.groupby(["month", "mode"])
         .agg(on=("trips_on_time", "sum"), op=("trips_operated", "sum"),
              days=("date", "nunique")).reset_index())
    g["pct"] = g.on / g.op * 100
    net = complete.groupby("month").agg(on=("trips_on_time", "sum"),
                                        op=("trips_operated", "sum"))
    net["pct"] = net.on / net.op * 100

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(net.index, net.pct, color=MUTED, lw=3.2, ls="--", zorder=2,
            label="Network (all modes pooled)")
    for mode in MODES:
        s = g[g["mode"] == mode]
        ax.plot(s.month, s.pct, color=MODE_COLORS[mode], lw=2.2,
                marker=MODE_MARKERS[mode], ms=4.5, label=mode, zorder=3)
        last = s.iloc[-1]
        ax.annotate(f"{mode} {last.pct:.1f}%", (last.month, last.pct),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=MODE_COLORS[mode], fontweight="bold")
    # Metro Feb 2026 rests on 14 filed days (14-day unfiled block): open marker.
    feb = g[(g["mode"] == "Metro") & (g.month == "2026-02-01")].iloc[0]
    ax.plot([feb.month], [feb.pct], marker="o", ms=11, mfc="none",
            mec=MODE_COLORS["Metro"], mew=1.6, ls="none", zorder=4)
    ax.annotate("Metro Feb 2026: only 14 of 28 days filed\n(14-day unfiled block, not zero service)",
                (feb.month, feb.pct), xytext=(-150, 26), textcoords="offset points",
                fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.9))
    ax.set_title("Every mode's punctuality fell over 17 complete months — the network line rose anyway")
    ax.set_ylabel("Departures on time (%)\npooled: sum(on time) / sum(operated)")
    ax.set_xlabel("Month (complete months only, Apr 2025 – Aug 2026)")
    ax.set_ylim(68, 100)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_xlim(pd.Timestamp("2025-04-01"), pd.Timestamp("2026-09-20"))
    ax.legend(loc="lower left", ncols=3, title="Mode (colour + marker + end label)")
    fig.text(0.01, -0.01,
             "Decision: do not quote the network trend as service improvement — fund reliability mode by mode.\n"
             "Parameters: monthly pooled rate (never a mean of daily %); Sep 2026 excluded (Bus/Ferry stopped filing 21 Sep);\n"
             "7 impossible rows excluded from numerator and denominator; 63 unfiled mode-days stay missing, never zero. "
             + SRC,
             fontsize=7.5, color=SOFT, ha="left", va="top")
    vizlib.save_fig(fig, HERE / "partB_1.png")
    plt.close(fig)
    print("wrote partB_1.png (trend)")


def chart2_hierarchy() -> None:
    fare = load_clean("fare_revenue_clean.csv")
    aug = fare[fare.month == "2026-08"].copy()
    total_j = aug.trips.sum()
    total_r = aug.revenue_pkr.sum()
    # order: mode blocks by journeys, ticket types inside
    aug["mode_rank"] = aug["mode"].map({m: i for i, m in enumerate(
        aug.groupby("mode").trips.sum().sort_values(ascending=False).index)})
    aug = aug.sort_values(["mode_rank", "trips"], ascending=[True, False])
    labels, sizes, colors = [], [], []
    for r in aug.itertuples():
        share = r.trips / total_j * 100
        labels.append(f"{r.mode} · {r.ticket_type}\n{share:.1f}% of journeys"
                      if share >= 3 else f"{r.mode}·{r.ticket_type[:1]} {share:.1f}%")
        sizes.append(r.trips)
        colors.append(MODE_COLORS[r.mode])
    fig, ax = plt.subplots(figsize=(9, 6.4))
    tslib.treemap(ax, sizes, labels=labels, colors=colors, fontsize=8.5)
    mode_j = aug.groupby("mode").trips.sum() / total_j * 100
    mode_r = aug.groupby("mode").revenue_pkr.sum() / total_r * 100
    shares = "; ".join(f"{m} {mode_j[m]:.1f}% of journeys / {mode_r[m]:.1f}% of revenue"
                       for m in MODES)
    ax.set_title("Metro is half of all journeys — and an even larger share of the fare box")
    fig.text(0.01, -0.01,
             "Decision: fare-box recovery is now a Metro story; protect Metro yield before chasing Bus volume.\n"
             f"Area = journeys (not boardings, not revenue), Aug 2026, n={total_j:,} journeys; hierarchy mode > ticket type;\n"
             f"'All tickets' total rows excluded (they would double-count to 200%). Shares: {shares}.\n"
             "Small blocks abbreviated (M=Monthly, D=Daily, S=Single); Ferry Daily/Monthly are the two unlabelled slivers (<0.2% each).\n"
             "Journeys drawn, not revenue, because the board question is who travels; revenue shares differ because a pooled\n"
             "Metro journey earns 48.3 PKR vs 26.1 PKR for Bus (Apr 2025–Aug 2026). " + SRC,
             fontsize=7.5, color=SOFT, ha="left", va="top")
    vizlib.save_fig(fig, HERE / "partB_2.png")
    plt.close(fig)
    print("wrote partB_2.png (hierarchy)")


def chart3_map() -> None:
    dist = load_clean("district_transit_clean.csv")
    feats = geolib.read_geojson(str(find_data_dir() / "regions.geojson"))
    values = dict(zip(dist.code, dist.boardings_per_1000_residents))
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    edges = geolib.choropleth(
        ax, feats, values, scheme="natural", k=5, projection="equal_area",
        legend_title="Boardings per 1,000 residents\n(12 months to 31 Aug 2026)",
        legend_loc="upper left", legend_anchor=(1.01, 1.0))
    # label the three highest-rate districts at their register points
    lat_ts = float(np.mean([p[1] for f in feats for p in f["ring"]]))
    top = dist.nlargest(3, "boardings_per_1000_residents")
    for r in top.itertuples():
        x, y = geolib.equal_area_xy([r.lon], [r.lat], lat_ts=lat_ts)
        dx = {"D12": -55, "D09": -30, "D21": 0}.get(r.code, 0)
        ax.annotate(f"{r.code} {r.district}\n{r.boardings_per_1000_residents:,.0f}",
                    (x[0], y[0]), xytext=(dx, 0), textcoords="offset points",
                    fontsize=8.5, ha="center", va="center",
                    color=INK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="none", alpha=0.75))
    ax.set_title("Boarding intensity is highest in Lashkar, Ushkan and Ilyaspur — per resident, not in total")
    fig.text(0.01, -0.01,
             "Decision: the next corridor case is strongest where use per resident is already highest (D12, D21, D09).\n"
             f"Denominator named: boardings attributed to the district / resident population x 1,000; n=24 districts, none suppressed;\n"
             f"5 Jenks (natural-breaks) classes, edges {', '.join(f'{e:,.0f}' for e in edges)}; equal-area projection;\n"
             "lightness = rate only. A raw-count map would instead point at D17, D09, D13 (r with population +0.945). " + SRC,
             fontsize=7.5, color=SOFT, ha="left", va="top")
    vizlib.save_fig(fig, HERE / "partB_3.png")
    plt.close(fig)
    print("wrote partB_3.png (map)")


def chart4_relationship() -> None:
    routes = load_clean("routes_clean.csv")
    usable = routes.dropna(subset=["punctuality_pct"])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axvline(1.0, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.annotate("capacity\n(crowding = 1.0)", (1.0, 60.5), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color=SOFT, va="bottom")
    for mode in MODES:
        s = usable[usable["mode"] == mode]
        ax.scatter(s.crowding_index, s.punctuality_pct, s=85,
                   color=MODE_COLORS[mode], marker=MODE_MARKERS[mode],
                   edgecolor="white", lw=0.8, label=f"{mode} (n={len(s)})", zorder=3)
    for r in usable.nlargest(3, "crowding_index").itertuples():
        ax.annotate(r.route_id, (r.crowding_index, r.punctuality_pct),
                    xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK)
    brt = routes[routes["mode"] == "BRT"]
    ax.set_title("Every BRT route runs over capacity — crowding, not punctuality, is the binding constraint")
    ax.set_xlabel("Crowding index (mean peak passengers / seated-plus-standing capacity)")
    ax.set_ylabel("Route punctuality (% departures on time, AVL)")
    ax.set_xlim(0.3, 1.45)
    ax.set_ylim(58, 102)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02), title="Mode (colour + marker shape)")
    fig.text(0.01, -0.01,
             f"Decision: add BRT/Metro capacity before new Bus coverage — {int((brt.crowding_index > 1).sum())} of {len(brt)} BRT routes exceed capacity.\n"
             f"One point per route, n={len(usable)} of 36 (3 routes with punctuality code 999 excluded, stated here);\n"
             "axes zoomed to the data (x 0.3–1.45, y 58–102) — scatter position, not bar length, so no zero baseline is implied;\n"
             "route boardings are not summed by district (that would count 3.096x). " + SRC,
             fontsize=7.5, color=SOFT, ha="left", va="top")
    vizlib.save_fig(fig, HERE / "partB_4.png")
    plt.close(fig)
    print("wrote partB_4.png (relationship)")


if __name__ == "__main__":
    chart1_trend()
    chart2_hierarchy()
    chart3_map()
    chart4_relationship()
