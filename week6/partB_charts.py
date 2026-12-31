"""Week 6 Task B — three charts, three kinds of question.

1 trend (grid_daily), 2 composition (generation_mix),
3 relationship (district register). Reads clean/ written by
partA_process.py; writes partB_1/2/3.png (300 dpi) next to this script.
Mohammad Usman Ghani (DS_001). Synthetic data generated for CDB601220.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vizlib  # noqa: E402

CLEAN = HERE / "clean"
for f in ["grid_daily_clean.csv", "generation_mix_clean.csv",
          "generation_monthly_totals.csv", "district_grid_clean.csv"]:
    if not (CLEAN / f).exists():
        raise SystemExit(f"clean/{f} missing — run partA_process.py first.")

vizlib.style_defaults()
INK, SOFT, MUTED = (vizlib.PALETTE["ink"], vizlib.PALETTE["ink_soft"],
                    vizlib.PALETTE["muted"])
SRC = "Source: clean/ from partA_process.py; synthetic data, CDB601220 Week 6."


def chart1_trend() -> None:
    daily = pd.read_csv(CLEAN / "grid_daily_clean.csv", parse_dates=["date"])
    # Complete months only: Sep 2026 is partial (to 2026-09-11) and is
    # excluded rather than drawn at full weight.
    d = daily[daily["date"] < "2026-09-01"].copy()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby(["month", "zone"])["peak_load_mw"].agg(["mean", "count"])
    mean = monthly["mean"].unstack()
    indexed = mean.div(mean.iloc[0]) * 100
    n_zone_days = int(monthly["count"].sum())
    n_sentinel = int(d["peak_load_mw"].isna().sum())
    jul = indexed.loc["2026-07-01"].mean()
    jan = indexed.loc["2026-01-01"].mean()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for zone in indexed.columns:  # grey context: all six zones
        ax.plot(indexed.index, indexed[zone], color=MUTED, lw=1.4,
                marker="o", ms=3)
    ax.plot(indexed.index, indexed.mean(axis=1),
            color=vizlib.PALETTE["series"][0], lw=2.8, marker="o", ms=4,
            label="Mean of six zones")
    ax.annotate(f"six zones, Aug 2026:\n{indexed.iloc[-1].min():.0f}-{indexed.iloc[-1].max():.0f}",
                (indexed.index[-1], indexed.iloc[-1].mean()),
                xytext=(8, 0), textcoords="offset points",
                fontsize=8.5, color=SOFT, va="center")
    ax.axhline(100, color=SOFT, lw=0.9, ls="--")
    ax.annotate(f"Jul 2026 mean {jul:.0f}", (pd.Timestamp("2026-07-01"), jul),
                xytext=(-8, 12), textcoords="offset points", fontsize=9,
                color=INK, ha="right")
    ax.annotate(f"Jan 2026 mean {jan:.0f}", (pd.Timestamp("2026-01-01"), jan),
                xytext=(0, -18), textcoords="offset points", fontsize=9,
                color=INK, ha="center")
    ax.set_title(
        f"Every zone peaks together: July peak load is {jul / jan:.1f}x "
        f"January's\n(trend — monthly mean daily peak, Apr 2025 = 100)",
        loc="left")
    ax.set_ylabel("Monthly mean of daily peak load\n(index, Apr 2025 = 100 per zone)")
    ax.set_xlabel("Month (complete months only)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_xlim(indexed.index[0], indexed.index[-1] + pd.Timedelta(days=75))
    ax.legend(loc="upper left")
    fig.tight_layout()
    vizlib.save_fig(fig, HERE / "partB_1.png", note=textwrap.fill(
        f"Decision: size reliability/capacity cover for the July peak, not the annual mean. "
        f"Monthly mean of reported daily peaks, Apr 2025-Aug 2026; partial Sep 2026 excluded. "
        f"n={n_zone_days:,} zone-days; {n_sentinel} sentinel (-1) peaks excluded as missing; "
        f"128 never-reported zone-days are gaps, not zeros. {SRC}", width=150))
    plt.close(fig)
    print(f"partB_1.png trend: Jul26 index {jul:.1f}, Jan26 {jan:.1f}, "
          f"ratio {jul / jan:.2f}, n={n_zone_days}")


def chart2_composition() -> None:
    parts = pd.read_csv(CLEAN / "generation_mix_clean.csv")
    totals = pd.read_csv(CLEAN / "generation_monthly_totals.csv")
    by_source = (parts.groupby(["month", "source"])["mwh"].sum().unstack()
                 .reindex(columns=["Fossil", "Hydro", "Imported", "Renewable"]))
    share = by_source.div(by_source.sum(axis=1), axis=0) * 100
    solar = (parts[parts["subsource"] == "Solar"].set_index("month")["mwh"]
             / totals.set_index("month")["published_total_mwh"] * 100)
    months = pd.to_datetime(share.index + "-01")
    total_first = totals["published_total_mwh"].iloc[0]
    total_last = totals["published_total_mwh"].iloc[-1]
    solar_mwh = parts[parts["subsource"] == "Solar"].set_index("month")["mwh"]
    colours = vizlib.PALETTE["series"] + [vizlib.PALETTE["series_4th"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bottom = np.zeros(len(share))
    for source, colour in zip(share.columns, colours):
        ax.bar(months, share[source], width=24, bottom=bottom,
               color=colour, label=source)
        mid = bottom + share[source].to_numpy() / 2
        ax.annotate(f"{source} {share[source].iloc[-1]:.0f}%",
                    (months[-1] + pd.Timedelta(days=18), mid[-1]),
                    fontsize=9, color=INK, va="center")
        bottom += share[source].to_numpy()
    # Solar is a part of Renewable, plotted on the SAME % axis (no 2nd axis).
    ax.plot(months, solar.to_numpy(), color=INK, lw=2.4, marker="o", ms=4)
    ax.annotate(f"Solar alone: {solar.iloc[0]:.1f}% -> {solar.iloc[-1]:.1f}% of mix",
                (months[2], solar.iloc[2]), xytext=(0, 16),
                textcoords="offset points", fontsize=9.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.9})
    ax.set_ylim(0, 100)
    ax.set_xlim(months[0] - pd.Timedelta(days=20), months[-1] + pd.Timedelta(days=95))
    ax.set_ylabel("Share of that month's generation (%)")
    ax.set_xlabel("Month")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_title(
        f"The renewables shift is real: solar {solar.iloc[0]:.1f}% -> "
        f"{solar.iloc[-1]:.1f}% of the mix\n(composition — and total generation "
        f"fell {abs((total_last / total_first - 1) * 100):.1f}% over the same span, "
        f"so the share is not just a shrinking denominator)",
        loc="left", fontsize=11.5)
    fig.tight_layout()
    vizlib.save_fig(fig, HERE / "partB_2.png", note=textwrap.fill(
        f"Decision: the communications line can claim a real solar shift — solar MWh "
        f"{(solar_mwh.iloc[-1] / solar_mwh.iloc[0] - 1) * 100:+.1f}% Apr 2025-Sep 2026 while "
        f"total generation {(total_last / total_first - 1) * 100:+.1f}%. 100% stacked shares of "
        f"the 8 mutually exclusive parts only (published total rows excluded, else 200%); "
        f"black line = solar share on the same axis. n=18 months. {SRC}", width=150))
    plt.close(fig)
    print(f"partB_2.png composition: solar {solar.iloc[0]:.2f}%->"
          f"{solar.iloc[-1]:.2f}%, total {(total_last / total_first - 1) * 100:+.2f}%")


def chart3_relationship() -> None:
    dist = pd.read_csv(CLEAN / "district_grid_clean.csv")
    r = dist["income_pc_usd"].corr(dist["outages_per_1000_households"])
    r_solar = dist["income_pc_usd"].corr(dist["solar_kw_per_household"])
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sizes = 900 * dist["households"] / dist["households"].max()  # AREA ∝ households
    ax.scatter(dist["income_pc_usd"], dist["outages_per_1000_households"],
               s=sizes, color=vizlib.PALETTE["series"][0], alpha=0.55,
               edgecolor="white", linewidth=0.8)
    top = dist.nlargest(3, "outages_per_1000_households")
    ax.scatter(top["income_pc_usd"], top["outages_per_1000_households"],
               s=900 * top["households"] / dist["households"].max(),
               color=vizlib.PALETTE["highlight"], alpha=0.85,
               edgecolor="white", linewidth=0.8)
    for _, row in dist.iterrows():
        if row["code"] in {"D12", "D11", "D13", "D05", "D17"}:
            ax.annotate(f"{row['code']} {row['district']}",
                        (row["income_pc_usd"], row["outages_per_1000_households"]),
                        xytext=(7, 6), textcoords="offset points", fontsize=9,
                        color=INK)
    # Least-squares line as a visual summary only; r is the statistic.
    coef = np.polyfit(dist["income_pc_usd"],
                      dist["outages_per_1000_households"], 1)
    xs = np.array([dist["income_pc_usd"].min(), dist["income_pc_usd"].max()])
    ax.plot(xs, np.polyval(coef, xs), color=SOFT, lw=1.4, ls="--")
    pooled = dist["outages"].sum() / dist["households"].sum() * 1000
    ax.axhline(pooled, color=MUTED, lw=1.0, ls=":")
    ax.annotate(f"pooled rate {pooled:.1f}", (xs[1], pooled),
                xytext=(-4, 6), textcoords="offset points", fontsize=8.5,
                color=SOFT, ha="right")
    for hh in [100_000, 500_000, 1_500_000]:  # size legend (area, not radius)
        ax.scatter([], [], s=900 * hh / dist["households"].max(),
                   color=MUTED, alpha=0.55, edgecolor="white",
                   label=f"{hh:,} households")
    ax.legend(title="Bubble area = households", loc="lower left", fontsize=8.5, labelspacing=1.8, borderpad=1.0)
    ax.set_xlabel("Income per head (USD/person/year)")
    ax.set_ylabel("Interruptions per 1,000 households (12 months)")
    ax.set_title(
        f"Poorer districts get worse supply: r = {r:+.2f} between income "
        f"and interruption rate\n(relationship — orange = 3 highest rates; "
        f"rooftop solar per household also rises with income, r = {r_solar:+.2f})",
        loc="left", fontsize=11.5)
    fig.tight_layout()
    vizlib.save_fig(fig, HERE / "partB_3.png", note=textwrap.fill(
        f"Decision: target the reliability budget by rate and need, not by raw count — "
        f"the worst rates sit in low-income districts. n=24 districts, 12 months; "
        f"rate denominator is billed households; bubble AREA proportional to households. {SRC}", width=150))
    plt.close(fig)
    print(f"partB_3.png relationship: r(income, rate)={r:+.3f}, "
          f"r(income, solar/household)={r_solar:+.3f}, pooled={pooled:.2f}")


if __name__ == "__main__":
    chart1_trend()
    chart2_composition()
    chart3_relationship()
