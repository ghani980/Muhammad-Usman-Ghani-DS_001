"""Week 1 Task 5 — A real time series (flights.csv).
Mohammad Usman Ghani (DS_001). Run: python task5_flights.py
Passengers are in thousands (the classic AirPassengers series).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from _week1_common import (BLUE, GREY, LIGHT_GREY, VERMILLION, data_dir,
                           footnote, save, title_block)

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
SHORT = [m[:3] for m in MONTHS]


def main():
    df = pd.read_csv(data_dir() / "flights.csv")
    assert len(df) == 144 and df.isna().sum().sum() == 0
    df["month_num"] = df["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month_num"], day=1))
    df = df.sort_values("date").reset_index(drop=True)
    yearly = df.groupby("year")["passengers"].agg(["sum", "mean", "min", "max"])
    yearly["range"] = yearly["max"] - yearly["min"]
    print(yearly.round(1).to_string())
    print("\nMean by month:\n",
          df.groupby("month_num")["passengers"].mean().round(1).to_string())

    # ---- 5.1 Single line over a combined year-month time axis -------------
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(df["date"], df["passengers"], color=BLUE, lw=2)
    peak = df.loc[df["passengers"].idxmax()]
    ax.annotate(f"Peak: {peak['month']} {int(peak['year'])}, {int(peak['passengers'])}k",
                (peak["date"], peak["passengers"]), xytext=(-150, 8),
                textcoords="offset points", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    title_block(ax, "Passengers nearly quadrupled in 12 years, with a summer peak every year",
                "Monthly airline passengers, Jan 1949 – Dec 1960 (thousands)")
    ax.set_xlabel("Year"); ax.set_ylabel("Passengers (thousands)")
    footnote(fig, f"n = 144 months; no missing values. Annual total "
                  f"{int(yearly['sum'].iloc[0]):,}k (1949) → {int(yearly['sum'].iloc[-1]):,}k (1960).")
    save(fig, "task5a_passengers_over_time.png")

    # ---- 5.2 Isolate seasonality: one line per year -----------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for yr, g in df.groupby("year"):
        if yr in (1949, 1960):
            continue
        ax.plot(g["month_num"], g["passengers"], color=LIGHT_GREY, lw=1.2)
    for yr, colour in [(1949, GREY), (1960, VERMILLION)]:
        g = df[df["year"] == yr]
        ax.plot(g["month_num"], g["passengers"], color=colour, lw=2.6, marker="o", ms=3.5)
        ax.annotate(str(yr), (12, g["passengers"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", fontsize=10, fontweight="bold",
                    color=colour, va="center")
    ax.set_xticks(range(1, 13), SHORT)
    ax.set_xlim(1, 12.7)
    title_block(ax, "Every year peaks in July–August and troughs in late autumn/winter",
                "One line per year (grey = 1950–59; first and last years highlighted)")
    ax.set_xlabel("Month"); ax.set_ylabel("Passengers (thousands)")
    footnote(fig, "n = 144 months (12 years × 12 months); no missing values. "
                  "The vertical spread between years is growth, not seasonality.")
    save(fig, "task5b_seasonal_lines_by_year.png")

    # ---- 5.3 Busiest month at a glance: mean by month, calendar order -----
    by_month = df.groupby("month_num")["passengers"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colours = [VERMILLION if m in (7, 8) else LIGHT_GREY for m in by_month.index]
    bars = ax.bar([SHORT[m - 1] for m in by_month.index], by_month.values, color=colours)
    for bar, v in zip(bars, by_month.values):
        if v > 340 or v < 240:
            ax.annotate(f"{v:.0f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, by_month.max() * 1.15)  # bars start at zero
    title_block(ax, "July and August tie as the busiest months; November is quietest",
                "Mean passengers by calendar month, 1949–1960 (months kept in calendar order)")
    ax.set_xlabel("Month"); ax.set_ylabel("Mean passengers (thousands)")
    footnote(fig, f"Each bar averages 12 years. July mean {by_month.loc[7]:.1f}k vs "
                  f"August {by_month.loc[8]:.1f}k — effectively a tie; November {by_month.loc[11]:.1f}k. "
                  "Bars start at zero; no missing values.")
    save(fig, "task5c_mean_by_month_bar.png")

    # ---- Settling chart: seasonal index (month as % of that year's mean) --
    df["index"] = df["passengers"] / df.groupby("year")["passengers"].transform("mean") * 100
    idx_by_month = df.groupby("month_num")["index"].mean()
    print("\nSeasonal index by month:\n", idx_by_month.round(1).to_string())
    fig, ax = plt.subplots(figsize=(9, 5))
    for yr, g in df.groupby("year"):
        ax.plot(g["month_num"], g["index"], color=LIGHT_GREY, lw=1.1)
    ax.plot(idx_by_month.index, idx_by_month.values, color=VERMILLION, lw=3,
            marker="o", ms=4, label="Mean seasonal index, 1949–1960")
    ax.axhline(100, color=GREY, ls="--", lw=1.2)
    ax.annotate(f"Jul–Aug ≈ {idx_by_month.loc[7]:.0f} (24% above the year's average)",
                (7.5, idx_by_month.loc[7]), xytext=(-40, 14), textcoords="offset points",
                fontsize=9.5, fontweight="bold", color=VERMILLION)
    ax.set_xticks(range(1, 13), SHORT)
    title_block(ax, "The swing is mostly multiplicative: July stays ~24% above average",
                "Seasonal index = month ÷ that year's monthly mean × 100 (grey = individual years)")
    ax.set_xlabel("Month"); ax.set_ylabel("Seasonal index (year mean = 100)")
    ax.legend(fontsize=9)
    footnote(fig, f"Absolute within-year range grew {int(yearly['range'].iloc[0])}k (1949) → "
                  f"{int(yearly['range'].iloc[-1])}k (1960) while the peak/trough ratio stayed "
                  f"≈1.4–1.6 — growth, not stronger seasonality. n = 144; no missing values.")
    save(fig, "task5d_seasonal_index.png")


if __name__ == "__main__":
    main()
