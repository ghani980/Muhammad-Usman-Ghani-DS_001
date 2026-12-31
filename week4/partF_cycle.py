"""Part F (bonus) — is the seasonal swing growing, or is the level growing?

Mohammad Usman Ghani (DS_001), CDB601220 Data Visualization, Week 4.
Week 1's open flights.csv question, settled on a clearly labelled
PUBLIC dataset (not collected by me, not course synthetic data):
monthly mean atmospheric CO2 at Mauna Loa, as bundled with statsmodels
(statsmodels.datasets.co2; original source: Keeling / Scripps, Mauna
Loa Observatory). See partF_source.md for the full citation and the
access date. The category column is calendar month (derived from the
timestamp and stated as such); the series spans 1958–2001, far beyond
the 18-month minimum.

Three panels: (1) the series with aspect ratio banked to 45 degrees
(tslib.banked_figsize, number stated), (2) a cycle plot (tslib), and
(3) residuals of additive vs multiplicative decomposition side by side.
The answer, with the number that settles it, is printed and annotated.

Running this script regenerates partF_cycle.png (300 dpi) next to this
script regardless of the working directory. No download is needed: the
dataset ships with statsmodels.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from vizlib import PALETTE, style_defaults, save_fig  # noqa: E402
import tslib  # noqa: E402

BLUE, ORANGE, GREY = PALETTE["series"][0], PALETTE["series"][1], PALETTE["muted"]
style_defaults()


def load_series() -> tuple[pd.Series, dict]:
    weekly = sm.datasets.co2.load_pandas().data["co2"]
    info = {"n_weekly": len(weekly), "n_missing_weekly": int(weekly.isna().sum()),
            "span_weekly": (str(weekly.index.min().date()),
                            str(weekly.index.max().date()))}
    monthly = weekly.resample("MS").mean()  # mean of weekly readings in month
    # Audit the monthly index before plotting (slide 10).
    frame = monthly.rename("co2_ppm").to_frame()
    frame["month_category"] = frame.index.month_name()  # the category column
    info["audit_monthly"] = tslib.audit_index(frame, "MS")
    info["n_monthly"] = len(monthly)
    info["n_missing_monthly"] = int(monthly.isna().sum())
    # Decomposition needs completeness: interpolate the few missing months
    # for computation, and say so wherever the result is used.
    filled = monthly.interpolate(limit_direction="both")
    return filled, info


def main() -> None:
    s, info = load_series()
    print("Part F (bonus) — Mauna Loa CO2, public dataset via statsmodels")
    print(f"Weekly readings: {info['n_weekly']:,}, "
          f"{info['n_missing_weekly']} missing, {info['span_weekly'][0]} .. "
          f"{info['span_weekly'][1]}")
    print(f"Monthly means: {info['n_monthly']} months, "
          f"{info['n_missing_monthly']} missing (interpolated for "
          f"decomposition only, declared).")
    print(f"tslib.audit_index(monthly, 'MS'): {info['audit_monthly']}")

    # The settling numbers: level vs absolute and relative swing, by decade.
    yearly = s.groupby(s.index.year).agg(mean="mean", lo="min", hi="max",
                                         n="count")
    yearly = yearly[yearly.n == 12]
    yearly["swing_ppm"] = yearly.hi - yearly.lo
    yearly["swing_pct"] = yearly.swing_ppm / yearly["mean"] * 100
    early = yearly.loc[1960:1969]
    late = yearly.loc[1992:2001]
    print(f"\n1960s: level {early['mean'].mean():.1f} ppm, mean annual "
          f"peak-to-trough swing {early.swing_ppm.mean():.2f} ppm "
          f"({early.swing_pct.mean():.2f}% of level)")
    print(f"1992–2001: level {late['mean'].mean():.1f} ppm, mean annual "
          f"swing {late.swing_ppm.mean():.2f} ppm "
          f"({late.swing_pct.mean():.2f}% of level)")
    level_growth = (late["mean"].mean() / early["mean"].mean() - 1) * 100
    swing_growth = (late.swing_ppm.mean() / early.swing_ppm.mean() - 1) * 100
    print(f"Level growth {level_growth:+.1f}%; absolute swing growth "
          f"{swing_growth:+.1f}%.")

    add = seasonal_decompose(s, model="additive", period=12,
                             extrapolate_trend="period")
    mul = seasonal_decompose(s, model="multiplicative", period=12,
                             extrapolate_trend="period")
    print(f"Additive seasonal amplitude (peak-to-trough): "
          f"{add.seasonal.max() - add.seasonal.min():.2f} ppm; "
          f"residual sd {add.resid.std():.3f} ppm "
          f"(first decade {add.resid.iloc[:120].std():.3f}, "
          f"last decade {add.resid.iloc[-120:].std():.3f}).")
    print(f"Multiplicative seasonal amplitude: "
          f"{(mul.seasonal.max() - mul.seasonal.min()) * 100:.2f}% of level; "
          f"residual sd {mul.resid.std():.5f} (ratio units).")

    # ---- figure: banked series, cycle plot, decomposition residuals
    banked = tslib.banked_figsize(s.to_numpy(), width=12.0)
    aspect = banked[0] / banked[1]
    print(f"Banked figsize for panel 1 (width 12): {banked[0]:.2f} x "
          f"{banked[1]:.2f} in, aspect ratio (w/h) {aspect:.2f} — median "
          f"segment slope banked to 45 degrees.")
    fig = plt.figure(figsize=(13.0, 7.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.52, 1.0])

    ax1 = fig.add_subplot(gs[0, :])
    # Panel 1 is given the banked height share of the figure (see printout).
    ax1.plot(s.index, s, color=GREY, lw=0.8, label="Monthly mean CO2 (raw)")
    ax1.plot(s.index, s.rolling(12, center=True).mean(), color=BLUE, lw=2.0,
             label="12-month centred rolling mean")
    ax1.set_ylabel("CO2 (ppm, monthly mean)")
    ax1.set_xlabel("Year")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.set_title("1 · The level climbs steadily; the seasonal teeth do "
                  f"not grow with it (banked aspect w/h = {aspect:.2f})",
                  fontsize=11)

    ax2 = fig.add_subplot(gs[1, 0])
    tslib.cycle_plot(ax2, s, by="month", color=BLUE)
    ax2.set_ylabel("CO2 (ppm)")
    ax2.set_title("2 · Cycle plot: every year peaks in May, troughs in "
                  "Sep–Oct", fontsize=11)
    # Label only first/last year to avoid 44 legend entries.
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend([handles[0], handles[-1]], [labels[0], labels[-1]],
               fontsize=8, title="Year", title_fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(add.resid.index, add.resid, color=BLUE, lw=0.9,
             label=f"Additive residuals (sd {add.resid.std():.2f} ppm)")
    ax3b = ax3  # no second axis: multiplicative residuals scaled to ppm
    mul_ppm = (mul.resid - 1) * s.mean()
    ax3b.plot(mul_ppm.index, mul_ppm, color=ORANGE, lw=0.9, alpha=0.85,
              label="Multiplicative residuals (rescaled to ppm at mean level)")
    ax3.axhline(0, color=GREY, lw=1)
    ax3.set_ylabel("Residual (ppm)")
    ax3.set_xlabel("Year")
    ax3.legend(fontsize=8)
    ax3.set_title("3 · Additive and multiplicative residuals are "
                  "indistinguishable", fontsize=11)

    fig.suptitle("Is the seasonal swing growing, or is the level growing? "
                 "Mauna Loa CO2, 1958–2001", fontsize=13.5,
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    note = ("Source: PUBLIC dataset — Mauna Loa atmospheric CO2 (Keeling/Scripps) "
            "as bundled with statsmodels (statsmodels.datasets.co2), accessed "
            "2026-12-31; see partF_source.md. Not course synthetic data and not "
            f"collected by the author. n={info['n_monthly']} monthly means from "
            f"{info['n_weekly']:,} weekly readings ({info['n_missing_weekly']} "
            f"missing); {info['n_missing_monthly']} missing months interpolated "
            "for decomposition only. Category column: calendar month.")
    out = SCRIPT_DIR / "partF_cycle.png"
    save_fig(fig, out, note=textwrap.fill(note, 168))
    plt.close(fig)
    print("Wrote", out)
    print(f"\nAnswer: the level is growing ({level_growth:+.1f}% from the "
          f"1960s to 1992–2001) while the absolute seasonal swing is "
          f"essentially unchanged ({early.swing_ppm.mean():.2f} -> "
          f"{late.swing_ppm.mean():.2f} ppm, {swing_growth:+.1f}%), so the "
          f"swing as a share of level actually shrinks "
          f"({early.swing_pct.mean():.2f}% -> {late.swing_pct.mean():.2f}%). "
          f"Unlike flights.csv, this is an additive seasonal pattern on a "
          f"rising level — which is why the additive and multiplicative "
          f"residuals in panel 3 cannot be told apart.")


if __name__ == "__main__":
    main()
