"""Part A — rebuild nine broken charts, then redesign them (Week 4, DS_001).

Mohammad Usman Ghani (DS_001), CDB601220 Data Visualization, Week 4.
Each case: (1) a faithful rebuild of the published recipe, labelled
BAD EXAMPLE and checked against the self-check number in TASKS.md, and
(2) an honest redesign. Running this script regenerates
partA_figures/caseNN_bad.png, partA_figures/caseNN_redesign.png (300 dpi)
and partA_diagnosis.pdf (both figures + diagnosis per case), next to
this script regardless of the working directory.

All data are synthetic, generated for CDB601220 (see DATA_DICTIONARY.md);
no number here is a finding about a real business.
Course source: https://github.com/UsmarHaider/data-visualization
"""
from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))  # for the copied course toolkits
from vizlib import PALETTE, style_defaults, save_fig  # noqa: E402
import tslib  # noqa: E402,F401  (audit_index etc. used below)

BLUE, ORANGE, GREEN = PALETTE["series"]
PINK = PALETTE["series_4th"]
GREY, INK = PALETTE["muted"], PALETTE["ink"]
SRC = "Synthetic CDB601220 course data (Week 4); not a real business."


def find_data() -> Path:
    """Resolve the course data folder (never copied into this repo)."""
    candidates = []
    if os.environ.get("DV_DATA_DIR"):
        candidates.append(Path(os.environ["DV_DATA_DIR"]) / "week4/assignments/data")
    candidates.append(SCRIPT_DIR / "data")
    candidates.append(SCRIPT_DIR / "../../source/week4/assignments/data")
    for c in candidates:
        if (c / "sessions_hourly.csv").exists():
            return c.resolve()
    raise SystemExit(
        "Course data not found. Set DV_DATA_DIR so that "
        "$DV_DATA_DIR/week4/assignments/data exists, or place the data in "
        "./data next to this script. Source: "
        "https://github.com/UsmarHaider/data-visualization")


DATA = find_data()
FIGDIR = SCRIPT_DIR / "partA_figures"
FIGDIR.mkdir(exist_ok=True)
style_defaults()
CHECKS: list[str] = []


def check(label: str, ok: bool, detail: str) -> None:
    CHECKS.append(f"{'PASS' if ok else 'FAIL'}  {label}: {detail}")
    if not ok:
        raise AssertionError(f"self-check failed — {label}: {detail}")


def bad_ax(fig, ax, claim: str) -> None:
    ax.set_title(f"BAD EXAMPLE — “{claim}”", fontsize=10.5)
    ax.text(0.99, 0.96, "BAD EXAMPLE", transform=ax.transAxes, ha="right",
            va="top", fontsize=9, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc=ORANGE, ec="none"))


def finish(fig, name: str, note: str) -> Path:
    fig.tight_layout()
    path = FIGDIR / name
    save_fig(fig, path, note=textwrap.fill(note, 112))
    plt.close(fig)
    return path


def month_axis(ax) -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=35)


# --------------------------------------------------------------------- case 1
def case01():
    df = pd.read_csv(DATA / "case01_orders_stringdate.csv")
    s = df.sort_values("month")  # the recipe: sort the text column
    drops = np.diff(s.orders.to_numpy())
    check("case01", len(s) == 24 and drops.min() == -978 and -958 in drops,
          f"24 points, drops {sorted(d for d in drops if d < 0)}")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(range(len(s)), s.orders, marker="o", color=BLUE)
    ax.set_xticks(range(len(s)), s.month, rotation=60, ha="left", fontsize=7.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("Orders per month (count)")
    ax.set_xlabel("month (text, sorted as text)")
    bad_ax(fig, ax, "Orders peak in Q1 and collapse every year")
    finish(fig, "case01_bad.png",
           f"n=24 months, branch={df.branch.iloc[0]}. {SRC}")

    d = df.assign(date=pd.to_datetime(df.month, format="%Y-%m")).sort_values("date")
    growth = (d.orders.iloc[-1] / d.orders.iloc[0] - 1) * 100
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(d.date, d.orders, marker="o", color=BLUE)
    ax.set_ylim(0, None)
    ax.set_ylabel("Orders per month (count)")
    ax.set_xlabel("Month (parsed as a date)")
    month_axis(ax)
    ax.set_title(f"Orders rose every month for two years (+{growth:.1f}%, no cycle)")
    finish(fig, "case01_redesign.png",
           f"n=24 months, 0 missing; monthly change +{d.orders.diff().min():.0f} to "
           f"+{d.orders.diff().max():.0f}. {SRC}")
    return dict(
        claim="Orders peak in Q1 and collapse every year — a clear annual cycle",
        conclusion="The chart invites: orders climb, collapse twice a year, "
                   "so there is a strong annual cycle to plan around.",
        decoy="First objection: the y-axis is truncated, exaggerating the "
              "drops. It does not hold — the recipe sets the axis from zero "
              "and the drops are 958 and 978 orders on a ~5,000 level, "
              "visible at any baseline. Nor is it missing data: n=24 of 24 "
              "months, one branch throughout.",
        mechanism="The month column is text in YYYY-M form with no zero "
                  "padding, so sorting it as text is lexicographic: "
                  "2024-1, 2024-10, 2024-11, 2024-12, 2024-2, … October–"
                  "December are plotted before February. Each “collapse” "
                  "is the join from December back to February of the same "
                  "year (5,259 → 4,301, −958; 6,405 → 5,427, −978). Parsed "
                  "as dates, orders rise in all 23 month-to-month steps "
                  "(+59 to +124) from 4,200 to 6,405 (+52.5%): growth, "
                  "no cycle at all.",
        redesign="Same line, x parsed with format %Y-%m and sorted as a "
                 "DatetimeIndex (audit: 24 monthly periods, 0 duplicates, "
                 "0 missing). The cycle disappears because it was never "
                 "in the data — it was in the sort.")


# --------------------------------------------------------------------- case 2
def case02():
    df = pd.read_csv(DATA / "case02_shop_closed.csv", parse_dates=["date"])
    rise = (df.sales_pkr_k.iloc[-1] / df.sales_pkr_k.iloc[0] - 1) * 100
    check("case02", len(df) == 69 and df.sales_pkr_k.iloc[0] == 207
          and df.sales_pkr_k.iloc[-1] == 253 and abs(rise - 22.2) < 0.1,
          f"69 points, 207 -> 253 ({rise:+.1f}%)")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(df))
    ax.plot(x, df.sales_pkr_k, marker="o", ms=3, color=BLUE, label="Daily sales")
    slope, intercept = np.polyfit(x, df.sales_pkr_k, 1)
    ax.plot(x, intercept + slope * x, color=ORANGE, ls="--",
            label="Least-squares trend (per row)")
    ax.set_xlabel("Row number (dates treated as labels)")
    ax.set_ylabel("Sales per day (PKR thousands)")
    ax.legend()
    bad_ax(fig, ax, "Sales grew steadily, 22%, across the quarter")
    finish(fig, "case02_bad.png", f"n=69 rows plotted as if consecutive. {SRC}")

    full = df.set_index("date").reindex(
        pd.date_range(df.date.min(), df.date.max(), freq="D"))
    audit = tslib.audit_index(df.set_index("date"), "D")
    cal_slope = np.polyfit((df.date - df.date.min()).dt.days, df.sales_pkr_k, 1)[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(full.index, full.sales_pkr_k, marker="o", ms=3, color=BLUE,
            label="Sales on recorded days")
    ax.axvspan(pd.Timestamp("2025-02-03"), pd.Timestamp("2025-02-23"),
               color=GREY, alpha=0.25)
    ax.text(pd.Timestamp("2025-02-13"), 262, "21 days with\nno records",
            ha="center", fontsize=8, color=INK)
    ax.set_ylabel("Sales per day (PKR thousands)")
    ax.set_xlabel("Calendar date")
    ax.legend(loc="lower right")
    ax.set_title("March exceeded January — February is unrecorded")
    finish(fig, "case02_redesign.png",
           f"n=69 recorded days in a 90-day span; {audit['n_missing']} missing "
           f"days shown as a break, not filled. {SRC}")
    jan, mar = (df[df.date.dt.month == m].sales_pkr_k.mean() for m in (1, 3))
    return dict(
        claim="Sales grew steadily, 22%, across the quarter",
        conclusion="The chart invites: steady, uninterrupted growth of "
                   "about 22% through the quarter, well summarised by the "
                   "straight trend line.",
        decoy="First objection: weekend closures make the spacing uneven. "
              "It does not hold — recorded days include all seven weekdays "
              "(9–10 of each) and 67 of the 68 gaps between consecutive "
              "records are exactly one day. The unevenness is one block, "
              "not a weekly rhythm.",
        mechanism="Plotting against row number spends the x-axis on rows, "
                  "so equal distance no longer means equal duration. The "
                  "69 records span 90 calendar days (1 Jan–31 Mar 2025); "
                  "21 consecutive days, 3–23 February, have no records at "
                  "all and vanish from the chart. The trend slope is "
                  f"{slope:.2f} PKR k per row but {cal_slope:.2f} per "
                  "calendar day — the row axis makes growth look about "
                  "37% faster and, worse, “steady”: January averaged "
                  f"{jan:.0f} and March {mar:.0f} PKR k/day, but whether "
                  "the rise was gradual or a step during the unrecorded "
                  "three weeks is unknowable from this file.",
        redesign="Calendar x-axis, reindexed onto all 90 days so the line "
                 "breaks across 3–23 February, with the gap shaded and "
                 "counted (audit_index: 69 rows, 0 duplicates, 21 "
                 "missing). No values are invented for the missing days — "
                 "closed and unrecorded are not the same as zero.")


# --------------------------------------------------------------------- case 3
def case03():
    df = pd.read_csv(DATA / "case03_bandwidth_levels.csv", parse_dates=["ts"])
    s = df.set_index("ts").sort_index().concurrent_users
    daily_sum = s.resample("D").sum()
    jun = daily_sum[daily_sum.index.month == 6].mean()
    jul = daily_sum[daily_sum.index.month == 7].mean()
    check("case03", abs(jun - 8800) < 60 and abs(jul - 12500) < 80,
          f"June daily-sum mean {jun:,.0f}, July {jul:,.0f} ({(jul/jun-1)*100:+.0f}%)")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(daily_sum.index, daily_sum, color=BLUE)
    ax.set_ylim(0, None)
    ax.set_ylabel("Concurrent users, summed over the day (user-hours, mislabelled)")
    ax.set_xlabel("Day")
    bad_ax(fig, ax, "Peak load jumped 43% overnight on 1 July")
    finish(fig, "case03_bad.png", f"n={len(df):,} hourly rows, level summed. {SRC}")

    daily_mean, daily_max = s.resample("D").mean(), s.resample("D").max()
    hours = s.resample("D").count()
    m_jun = daily_mean[daily_mean.index.month == 6].mean()
    m_jul = daily_mean[daily_mean.index.month == 7].mean()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    axes[0].plot(daily_mean.index, daily_mean, color=BLUE,
                 label="Daily mean concurrent users")
    axes[0].plot(daily_max.index, daily_max, color=GREY, lw=1.2,
                 label="Daily maximum (peak load)")
    axes[0].set_ylabel("Concurrent users (level)")
    axes[0].legend()
    axes[0].set_title("Load was flat — the recorder changed on 1 July")
    axes[1].bar(hours.index, hours, width=0.9, color=GREY)
    axes[1].set_ylim(0, 24)
    axes[1].set_ylabel("Hours recorded\nper day (count)")
    axes[1].set_xlabel("Day")
    fig.tight_layout()
    finish(fig, "case03_redesign.png",
           f"n={len(df):,} hourly rows; June mean {hours[hours.index.month==6].mean():.1f} "
           f"h/day recorded, July 24.0. {SRC}")
    return dict(
        claim="Peak load jumped 43% overnight on 1 July",
        conclusion="The chart invites: demand stepped up by about 43% on "
                   "1 July and stayed there, so capacity must follow.",
        decoy="First objection: a real event (a launch, a campaign) drove "
              "more traffic. It does not hold — bytes_served per recorded "
              "hour and the daily maximum of concurrent users barely move "
              f"(daily max mean {daily_max[daily_max.index.month==6].mean():.0f} "
              f"in June vs {daily_max[daily_max.index.month==7].mean():.0f} "
              "in July, +3.7%), and the step lands exactly on the month "
              "boundary, which is where collection changes, not demand.",
        mechanism="concurrent_users is a level — users connected at an "
                  "instant — and the recipe resamples it with sum(), so "
                  "the “daily” value scales with how many hours were "
                  "recorded. June days have only 12–20 recorded hours "
                  "(mean 16.4 of 24; 227 hours missing in the file, all "
                  "in June); every July day has 24. Summing therefore "
                  f"inflates July by roughly 24/16.4. The honest daily "
                  f"mean actually fell slightly: {m_jun:.0f} users in June "
                  f"vs {m_jul:.0f} in July ({(m_jul/m_jun-1)*100:.1f}%). "
                  "A flow such as bytes_served may be summed; a level "
                  "must be averaged (or maxed, if peak is the question).",
        redesign="Daily mean (blue) and daily maximum (grey) of the level, "
                 "with recorded-hours-per-day as its own panel underneath "
                 "— no second axis. The aggregation is named in the axis "
                 "label, and the coverage change that manufactured the "
                 "step is visible.")


# --------------------------------------------------------------------- case 4
def case04():
    df = pd.read_csv(DATA / "case04_intervention_lag.csv", parse_dates=["date"])
    s = df.set_index("date").conversion_pct
    trailing = s.rolling(31).mean()
    centred = s.rolling(31, center=True).mean()
    check("case04", str(trailing.idxmin().date()) == "2025-09-07",
          f"31-day trailing mean bottoms {trailing.idxmin().date()}")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(s.index, s, color=GREY, lw=1, label="Daily conversion (raw)")
    ax.plot(trailing.index, trailing, color=BLUE,
            label="31-day trailing rolling mean")
    ax.axvline(trailing.idxmin(), color=ORANGE, ls="--")
    ax.annotate("turning point\n7 Sep", (trailing.idxmin(), trailing.min()),
                xytext=(8, 18), textcoords="offset points", fontsize=8)
    ax.set_ylabel("Conversion (% of sessions)")
    ax.set_xlabel("Day")
    ax.legend()
    bad_ax(fig, ax, "The new checkout flow started working on 7 September")
    finish(fig, "case04_bad.png", f"n={len(s)} days, raw kept in grey. {SRC}")

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(s.index, s, color=GREY, lw=1, label="Daily conversion (raw)")
    ax.plot(centred.index, centred, color=BLUE,
            label="31-day centred rolling mean")
    ax.plot(trailing.index, trailing, color=ORANGE, ls="--", lw=1.4,
            label="31-day trailing mean (for comparison)")
    ax.axvline(centred.idxmin(), color=GREEN, ls=":")
    ax.annotate(f"centred turn\n{centred.idxmin():%d %b}",
                (centred.idxmin(), centred.min()),
                xytext=(-58, 20), textcoords="offset points", fontsize=8)
    ax.set_ylabel("Conversion (% of sessions)")
    ax.set_xlabel("Day")
    ax.legend(fontsize=8)
    ax.set_title("Conversion turned in late August, not 7 September")
    finish(fig, "case04_redesign.png",
           f"n={len(s)} days, 0 missing; centred mean loses 15 days at each end. {SRC}")
    return dict(
        claim="The new checkout flow started working on 7 September",
        conclusion="The chart invites: conversion kept falling until "
                   "7 September, then the intervention took effect.",
        decoy="First objection: 31 days is simply too much smoothing. It "
              "does not hold as the explanation — a 7-day centred mean "
              "also turns in late August (26 Aug), and the raw series' "
              "lowest day is 3 September with values already rising "
              "through the first week of September. Window length "
              "changes smoothness; it is the trailing alignment that "
              "moves the date.",
        mechanism="A trailing mean timestamped at the end of its window "
                  "describes the window's centre, half a window earlier. "
                  "The 31-day trailing minimum on 7 September is the "
                  "31-day centred minimum on 23 August shifted by exactly "
                  "15 days — the same numbers, relabelled. So the chart "
                  "dates the turn a fortnight late, and any intervention "
                  "launched in between gets credited or blamed wrongly. "
                  "Even the centred date does not prove the checkout "
                  "caused the rise; that needs the launch date and a "
                  "comparison, neither of which is in the file.",
        redesign="Raw in grey with the 31-day centred mean on top (window "
                 "named in the legend), the trailing mean kept dashed so "
                 "the 15-day shift is visible, and the turn marked at "
                 "23 August. Centred is for retrospective reading; a "
                 "live dashboard must use trailing and say so (Part B.4).")


# --------------------------------------------------------------------- case 5
def case05():
    df = pd.read_csv(DATA / "case05_revenue_window.csv")
    df["date"] = pd.to_datetime(df.month, format="%Y-%m")
    w = df[(df.date >= "2025-05-01") & (df.date <= "2025-11-01")]
    fall = (w.revenue_pkr_m.iloc[-1] / w.revenue_pkr_m.iloc[0] - 1) * 100
    check("case05", len(w) == 7 and w.revenue_pkr_m.iloc[0] == 158.8
          and w.revenue_pkr_m.iloc[-1] == 92.2 and abs(fall + 41.9) < 0.1,
          f"7 points, 158.8 -> 92.2 ({fall:.1f}%)")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(w.date, w.revenue_pkr_m, marker="o", color=BLUE)
    ax.set_ylim(0, None)
    ax.set_ylabel("Revenue per month (PKR millions)")
    ax.set_xlabel("Month (May–November 2025 only)")
    month_axis(ax)
    bad_ax(fig, ax, "Revenue has fallen for six straight months")
    finish(fig, "case05_bad.png", "n=7 of 36 available months shown. " + SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(df.date, df.revenue_pkr_m, marker="o", ms=3, color=GREY,
            label="All 36 months")
    ax.plot(w.date, w.revenue_pkr_m, marker="o", color=ORANGE,
            label="The published window (May–Nov 2025)")
    ax.set_ylim(0, None)
    ax.set_ylabel("Revenue per month (PKR millions)")
    ax.set_xlabel("Month")
    month_axis(ax)
    ax.legend()
    ax.set_title("A May peak and November trough, growing yearly")
    finish(fig, "case05_redesign.png",
           f"n=36 complete months, 0 missing; window highlighted, not hidden. {SRC}")
    yoy = []
    for y in (2023, 2024, 2025):
        sub = df[df.date.dt.year == y]
        may = sub[sub.date.dt.month == 5].revenue_pkr_m.iloc[0]
        nov = sub[sub.date.dt.month == 11].revenue_pkr_m.iloc[0]
        yoy.append((may, nov, (nov / may - 1) * 100, sub.revenue_pkr_m.mean()))
    return dict(
        claim="Revenue has fallen for six straight months",
        conclusion="The chart invites: the business is in a sustained "
                   "decline of about 42% and something must be done.",
        decoy="First objections: the axis is truncated (it is not — it "
              "starts at zero) and the sample is too small (the file has "
              "36 complete months, 2023-01 to 2025-12, no gaps). Both "
              "fail; the chart is drawn honestly from a dishonestly "
              "chosen window.",
        mechanism="The window starts at the seasonal peak and ends at "
                  "the seasonal trough. Revenue peaks in May/June and "
                  "troughs in November every year, and the same May→"
                  f"November fall occurred in 2023 ({yoy[0][2]:.1f}%) and "
                  f"2024 ({yoy[1][2]:.1f}%) before 2025 ({yoy[2][2]:.1f}%). "
                  "Meanwhile every month of 2025 is above the same month "
                  "of 2024 (+5.9% to +13.3%) and the annual mean rose "
                  f"{yoy[0][3]:.1f} → {yoy[1][3]:.1f} → {yoy[2][3]:.1f} "
                  "PKR m. The fall is the calendar, not the business.",
        redesign="All 36 months in grey with the published seven "
                 "highlighted in orange, so the reader sees both the "
                 "window and what it was cut from. This is the "
                 "“incomplete, not wrong” pattern: the fix is context "
                 "beside the same chart, plus year-on-year comparison "
                 "for any growth claim.")


# --------------------------------------------------------------------- case 6
def case06():
    df = pd.read_csv(DATA / "case06_monthly_partial.csv", parse_dates=["date"])
    s = df.set_index("date").orders
    monthly, days = s.resample("MS").sum(), s.resample("MS").count()
    check("case06", len(monthly) == 10 and monthly.iloc[-2] == 10805
          and monthly.iloc[-1] == 4041,
          f"10 bars, Sep {monthly.iloc[-2]:,} Oct {monthly.iloc[-1]:,}")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(monthly.index, monthly, width=22, color=BLUE)
    ax.set_ylim(0, None)
    ax.set_ylabel("Orders per month (sum)")
    ax.set_xlabel("Month")
    month_axis(ax)
    bad_ax(fig, ax, "Orders collapsed in October")
    finish(fig, "case06_bad.png", f"n={len(s)} daily rows summed by month. {SRC}")

    daily_mean = s.resample("MS").mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colours = [GREY if d < 28 else BLUE for d in days]
    ax.bar(daily_mean.index, daily_mean, width=22, color=colours)
    for x, v, d in zip(daily_mean.index, daily_mean, days):
        ax.text(x, v + 6, f"{d:.0f}d", ha="center", fontsize=7.5, color=INK)
    ax.set_ylim(0, None)
    ax.set_ylabel("Orders per day (mean within month)")
    ax.set_xlabel("Month (label = days recorded)")
    month_axis(ax)
    ax.set_title("Orders/day were highest in October (11 days)")
    finish(fig, "case06_redesign.png",
           f"n={len(s)} days, Jan–11 Oct 2025; October is a partial month, "
           f"shown per-day and in grey. {SRC}")
    like = (s.loc["2025-10-01":"2025-10-11"].sum()
            / s.loc["2025-09-01":"2025-09-11"].sum() - 1) * 100
    return dict(
        claim="Orders collapsed in October",
        conclusion="The chart invites: October orders fell to 37% of "
                   "September's — a collapse demanding an explanation.",
        decoy="First objection: October is seasonally weak. It does not "
              "hold — orders per day rose monotonically all year "
              "(306/day in January to 360/day in September) and the "
              "first eleven days of October are the strongest yet. "
              "There is no October in the file to be weak; there are "
              "eleven days of one.",
        mechanism="The extract ends on 11 October, so the October bar "
                  "sums 11 days against September's 30. A monthly total "
                  "of a flow is only comparable across complete periods. "
                  "Per day, October averaged 367.4 orders — the highest "
                  "month in the file, +2.0% on September's 360.2 — and "
                  f"like-for-like, 1–11 October (4,041) is {like:+.1f}% "
                  "against 1–11 September (3,975). The “collapse” is "
                  "the extraction date.",
        redesign="Mean orders per day by month (bars from zero), each "
                 "labelled with its recorded day count and the partial "
                 "month greyed. If a monthly total must be shown, the "
                 "partial bar is hatched and annotated “11 of 31 days” "
                 "— never left to be read as a complete month.")


# --------------------------------------------------------------------- case 7
def case07():
    df = pd.read_csv(DATA / "case07_stacked_products.csv")
    df["date"] = pd.to_datetime(df.month, format="%Y-%m")
    cols = ["product_a", "product_b", "product_c", "product_d"]
    total = df[cols].sum(axis=1)
    check("case07", abs(total.min() - 548) < 2 and abs(total.max() - 709) < 2,
          f"total envelope {total.min():.0f}–{total.max():.0f}")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.stackplot(df.date, [df[c] for c in cols],
                 labels=[c.replace("_", " ").title() for c in cols],
                 colors=[BLUE, ORANGE, GREEN, PINK], alpha=0.9)
    ax.set_ylabel("Revenue per month (PKR millions, stacked)")
    ax.set_xlabel("Month")
    month_axis(ax)
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    bad_ax(fig, ax, "Product D has been erratic since mid-2024")
    finish(fig, "case07_bad.png",
           "n=36 months; 4th hue (pink) used with direct legend labels. " + SRC)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for ax, c, colour in zip(axes.flat, cols, [BLUE, ORANGE, GREEN, PINK]):
        ax.plot(df.date, df[c], marker="o", ms=3, color=colour)
        ax.set_ylim(0, 300)
        ax.set_title(c.replace("_", " ").title(), fontsize=10)
        month_axis(ax)
    fig.suptitle("Product B is the volatile line; D is the steadiest and "
                 "slowly rising", x=0.02, ha="left", fontweight="bold")
    fig.text(0.01, 0.0, "Revenue per month (PKR millions), shared scale from zero",
             fontsize=9, color=PALETTE["ink_soft"])
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    finish(fig, "case07_redesign.png",
           "n=36 months per panel; pink panel direct-labelled by title. " + SRC)
    sd, cv = df[cols].std(), df[cols].std() / df[cols].mean() * 100
    baseline = df[cols[:3]].sum(axis=1)
    return dict(
        claim="Product D has been erratic since mid-2024",
        conclusion="The chart invites: the top band (D) jumps around, so "
                   "D is the unstable product line to investigate.",
        decoy="First objection: the total is volatile, so every product "
              "looks volatile. Partly true but it does not explain the "
              "claim — D's own thickness barely changes; what jumps is "
              "the position of both its edges. A reader tracking the "
              "top edge is tracking the total, not D.",
        mechanism="In a stacked area only the bottom series has a fixed "
                  "baseline; every band above inherits the movement of "
                  "everything below it. Product B, second from the "
                  f"bottom, is by far the most volatile line (sd "
                  f"{sd['product_b']:.1f} PKR m, CV {cv['product_b']:.1f}%), "
                  "and its swings leak upward: the baseline under D "
                  f"(A+B+C) has sd {baseline.std():.1f} and correlates "
                  f"{np.corrcoef(df.product_b, baseline)[0,1]:.2f} with B, "
                  f"while D itself has sd {sd['product_d']:.1f} "
                  f"(CV {cv['product_d']:.1f}%) — the steadiest of the "
                  "four — and rises gently from about 97 (2023 mean) to "
                  "104 PKR m (2025 mean). The erratic band is B wearing "
                  "D's outline.",
        redesign="Unstack: four small-multiple panels on a shared scale "
                 "from zero (Week 1's way out of spaghetti), so each "
                 "product is read against a fixed baseline by position. "
                 "The stack is legal here — the parts are exclusive and "
                 "exhaustive — but it cannot answer “which line is "
                 "volatile?” for any band except the bottom one.")


# --------------------------------------------------------------------- case 8
def case08():
    df = pd.read_csv(DATA / "case08_channel_attrib.csv")
    flags = [c for c in df.columns if c.startswith("touch_")]
    shares = df[flags].mean() * 100
    expect = dict(touch_search=42.6, touch_social=32.3, touch_email=27.5,
                  touch_direct=28.6)
    check("case08", all(abs(shares[k] - v) < 0.1 for k, v in expect.items()),
          "; ".join(f"{k} {shares[k]:.1f}%" for k in flags)
          + f"; sum {shares.sum():.1f}%")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.pie(shares, labels=[f"{c.replace('touch_','').title()}\n{v:.1f}%"
                           for c, v in shares.items()],
           colors=[BLUE, ORANGE, GREEN, PINK], startangle=90,
           counterclock=False, wedgeprops=dict(edgecolor="white"))
    ax.set_title("")
    bad_ax(fig, ax, "Paid search drives 43% of our customers")
    finish(fig, "case08_bad.png",
           f"n={len(df):,} customers; slices sum to {shares.sum():.1f}%. " + SRC)

    order = shares.sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh([c.replace("touch_", "").title() for c in order.index], order,
            color=BLUE)
    for i, v in enumerate(order):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 50)
    ax.set_xlabel("Customers touched by channel (% of 4,000; channels overlap)")
    ax.set_title("Search reached most customers; 27.6% saw 2+ channels")
    finish(fig, "case08_redesign.png",
           f"n={len(df):,} customers; bars sum to {shares.sum():.1f}% because "
           f"parts are not exclusive. {SRC}")
    per = df[flags].sum(axis=1)
    return dict(
        claim="Paid search drives 43% of our customers",
        conclusion="The chart invites: channels partition the customer "
                   "base, search owns 43% of it, and budget should follow "
                   "the slices.",
        decoy="First objection: the percentages are rounded or mislabelled. "
              "It does not hold — recomputing from the flags reproduces "
              "42.6/32.3/27.5/28.6 exactly. The arithmetic is right; the "
              "whole is wrong.",
        mechanism="The four touch flags are not exclusive: a customer can "
                  "be touched by several channels before buying. The "
                  f"shares sum to {shares.sum():.1f}%, not 100% — "
                  f"{(per >= 2).sum():,} of {len(df):,} customers "
                  f"({(per >= 2).mean()*100:.1f}%) have two or more "
                  f"touches and {(per == 4).sum()} have all four (none "
                  "have zero). A pie forces these overlapping reaches "
                  "into a partition of a whole that does not exist, and "
                  "“drives” adds a causal claim no touch flag supports. "
                  "Slide 32's first condition — exclusive parts — fails "
                  "before any drawing decision.",
        redesign="Sorted horizontal bars of reach (% of customers touched "
                 "per channel, from zero, values printed), with the "
                 "overlap stated in the axis label and title. Reach is "
                 "a length question, not a share question; attribution "
                 "would need a model, not a pie.")


# --------------------------------------------------------------------- case 9
def case09():
    df = pd.read_csv(DATA / "case09_premium_share.csv")
    df["share"] = df.premium_revenue_pkr_m / df.total_revenue_pkr_m * 100
    df["other"] = df.total_revenue_pkr_m - df.premium_revenue_pkr_m
    check("case09", df.share.iloc[0] == 24.0 and df.share.iloc[-1] == 38.0,
          f"share {df.share.iloc[0]:.1f}% -> {df.share.iloc[-1]:.1f}%")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(df.quarter, df.share, marker="o", color=BLUE)
    ax.set_ylim(0, None)
    ax.annotate(f"{df.share.iloc[-1]:.0f}%", (len(df) - 1, df.share.iloc[-1]),
                xytext=(4, 6), textcoords="offset points", fontweight="bold")
    ax.set_ylabel("Premium share of revenue (%)")
    ax.set_xlabel("Quarter")
    bad_ax(fig, ax, "Premium is now 38% of revenue — a record")
    finish(fig, "case09_bad.png", "n=8 quarters, share only. " + SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(df.quarter, df.premium_revenue_pkr_m, color=BLUE, label="Premium")
    ax.bar(df.quarter, df.other, bottom=df.premium_revenue_pkr_m, color=GREY,
           label="Other revenue")
    for i, (tot, sh) in enumerate(zip(df.total_revenue_pkr_m, df.share)):
        ax.text(i, tot + 22, f"{sh:.0f}%", ha="center", fontsize=8.5,
                fontweight="bold")
    ax.set_ylim(0, None)
    ax.set_ylabel("Revenue per quarter (PKR millions, stacked)")
    ax.set_xlabel("Quarter (label = premium share)")
    ax.legend()
    ax.set_title("Premium flat; share up because total fell 40%")
    finish(fig, "case09_redesign.png",
           "n=8 quarters; share labels above absolute stacked bars. " + SRC)
    return dict(
        claim="Premium is now 38% of revenue — a record",
        conclusion="The chart invites: premium is succeeding — a record "
                   "share, rising every quarter for two years.",
        decoy="First objection: the share is miscomputed or the axis "
              "truncated. Neither holds — 228/600 is exactly 38.0%, the "
              "axis starts at zero, and the rise is monotone. This chart "
              "is not wrong; it is incomplete, the second such case "
              "(with case 5).",
        mechanism="A share can rise because the numerator grows or "
                  "because the denominator shrinks. Here premium revenue "
                  "is essentially flat — 240 → 228 PKR m (−5.0%) — while "
                  "total revenue fell 1,000 → 600 (−40.0%) and other "
                  "revenue collapsed 760 → 372 (−51.1%). The record "
                  "share is a shrinking-business artefact: premium held "
                  "up while everything else halved, which is a different "
                  "management story from premium growth.",
        redesign="The same share, kept as labels, but plotted over the "
                 "absolute stacked bars (premium + other = total, from "
                 "zero) so numerator, denominator and share are all "
                 "visible at once. No second axis is needed — the share "
                 "is text, the money is length.")


CASES = [case01, case02, case03, case04, case05, case06, case07, case08, case09]


def build_pdf(diagnoses: list[dict]) -> Path:
    """partA_diagnosis.pdf — one case per page, both figures per case."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table)
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT

    out = SCRIPT_DIR / "partA_diagnosis.pdf"
    styles = {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=15,
                                leading=18, alignment=TA_LEFT),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=10.5,
                            leading=13, spaceBefore=7, spaceAfter=2),
        "body": ParagraphStyle("b", fontName="Helvetica", fontSize=9.8,
                               leading=13.5, alignment=TA_LEFT),
        "small": ParagraphStyle("s", fontName="Helvetica-Oblique", fontSize=8.5,
                                leading=11, textColor="#5B6573"),
    }
    story = [Paragraph("Part A — Nine charts taken apart", styles["title"]),
             Spacer(1, 3 * mm),
             Paragraph("Mohammad Usman Ghani (DS_001) · CDB601220 Data "
                       "Visualization, Week 4 · Time-Series, Proportions "
                       "&amp; Hierarchies", styles["body"]),
             Spacer(1, 2 * mm),
             Paragraph("Each case rebuilds the published chart from its "
                       "recipe (labelled BAD EXAMPLE, self-check number "
                       "verified in partA_charts.py), then gives the "
                       "conclusion it invites, the decoy objection ruled "
                       "out from the data, the mechanism with the number "
                       "that proves it, and an honest redesign. All data "
                       "are synthetic, generated for CDB601220; no number "
                       "is a finding about a real business. Source: "
                       "github.com/UsmarHaider/data-visualization.",
                       styles["body"]),
             Spacer(1, 3 * mm),
             Paragraph("Self-checks (all must pass before any diagnosis):",
                       styles["h"])]
    for line in CHECKS:
        story.append(Paragraph(line, styles["small"]))
    story.append(PageBreak())

    for i, d in enumerate(diagnoses, start=1):
        story.append(Paragraph(f"Case {i} — “{d['claim']}”", styles["title"]))
        story.append(Spacer(1, 2 * mm))
        imgs = Table([[Image(str(FIGDIR / f"case{i:02d}_bad.png"),
                              width=88 * mm, height=49 * mm),
                       Image(str(FIGDIR / f"case{i:02d}_redesign.png"),
                             width=88 * mm, height=49 * mm)]],
                     colWidths=[90 * mm, 90 * mm])
        story.append(imgs)
        story.append(Paragraph("Left: faithful rebuild (BAD EXAMPLE). "
                               "Right: redesign. Both 300 dpi, regenerated "
                               "by partA_charts.py.", styles["small"]))
        for head, key in [("Conclusion and the decoy", None),
                          ("Mechanism", "mechanism"),
                          ("Redesign", "redesign")]:
            story.append(Paragraph(head, styles["h"]))
            text = (d["conclusion"] + " " + d["decoy"]) if key is None else d[key]
            story.append(Paragraph(text, styles["body"]))
        if i < len(diagnoses):
            story.append(PageBreak())

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColorRGB(0.36, 0.40, 0.45)
        canvas.drawString(15 * mm, 10 * mm,
                          "DS_001 · Week 4 Part A · synthetic CDB601220 data")
        canvas.drawRightString(195 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm,
                      rightMargin=15 * mm, topMargin=14 * mm,
                      bottomMargin=14 * mm,
                      title="Week 4 Part A diagnosis — DS_001").build(
                          story, onFirstPage=footer, onLaterPages=footer)
    return out


def main() -> None:
    diagnoses = [fn() for fn in CASES]
    print("Self-checks against TASKS.md anchors:")
    for line in CHECKS:
        print(" ", line)
    pdf = build_pdf(diagnoses)
    print(f"Wrote 18 figures to {FIGDIR} and {pdf}")


if __name__ == "__main__":
    main()
