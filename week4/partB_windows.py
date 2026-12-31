"""Part B — smoothing, windows and panel shape, computed (Week 4, DS_001).

Mohammad Usman Ghani (DS_001), CDB601220 Data Visualization, Week 4.
Works on the cleaned daily session series from Part D (cleaning rules in
partD_figure.clean_sessions: explicit per-format parse, sorted,
de-duplicated, sentinel -1 hours set to missing, resampled daily as a
flow sum, 13 missing days left as NaN breaks, partial final month kept
as complete days and flagged). Running this script prints the answers
and saves them to partB_output.txt next to this script.

All data are synthetic, generated for CDB601220; no number here is a
finding about a real business.
Course source: https://github.com/UsmarHaider/data-visualization
"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import tslib  # noqa: E402
from partD_figure import clean_sessions  # noqa: E402


def main() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        run()
    text = buf.getvalue()
    print(text, end="")
    (SCRIPT_DIR / "partB_output.txt").write_text(text, encoding="utf-8")


def run() -> None:
    _, daily, info = clean_sessions()
    print("Part B — Smoothing, windows and panel shape (DS_001, Week 4)")
    print("Synthetic CDB601220 course data; not a real business.")
    print(f"Cleaned daily series: {daily.index.min().date()} .. "
          f"{daily.index.max().date()}, {len(daily)} calendar days, "
          f"{int(daily.isna().sum())} missing (NaN breaks), "
          f"mean {daily.mean():,.0f} sessions/day, sd {daily.std():,.0f}.")
    print(f"Hourly audit before resampling: {info['audit_hourly']}")

    # ---- Q1: the window is a hypothesis
    print("\nQ1. tslib.window_report() for windows 7, 28, 91 (centred means)")
    report = tslib.window_report(daily, (7, 28, 91))
    print(report.to_string(index=False))
    cycles = {7: "one week — cancels the day-of-week cycle exactly, "
                 "because every window contains each weekday once",
              28: "four weeks — also cancels the weekly cycle (28 is a "
                  "multiple of 7) and additionally smooths week-to-week "
                  "noise, at the cost of spreading events such as Black "
                  "Friday over a month",
              91: "a quarter (13 weeks) — cancels the weekly cycle and "
                  "most within-quarter movement, leaving only the slow "
                  "annual swing; turns are located very imprecisely"}
    for row in report.itertuples():
        print(f"  window {row.window:>2}d: removes {cycles[row.window]}; "
              f"removes {row.variation_removed_pct:.1f}% of raw sd "
              f"({row.raw_sd:,.0f} -> {row.smoothed_sd:,.0f}); "
              f"loses {row.periods_lost_each_end} periods at each end "
              f"(centred; tslib uses min_periods={max(2, row.window // 2)}).")
    print("  Choice for Part D: 7 days. The cycle that drowns the trend "
          "is weekly (weekend days average ~28k vs ~21k on weekdays), and "
          "7 is the shortest window that cancels it exactly. Going to 28 "
          "or 91 buys only 3–7 more points of variation removed while "
          "costing 14/45 days at each end and smearing the November peak "
          "across a month/quarter. The criterion is the cycle cancelled, "
          "not smoothness.")

    # ---- Q2: three smoothers against one spike
    bf = pd.Timestamp("2024-11-29")
    print(f"\nQ2. Three smoothers at Black Friday, {bf.date()} "
          f"(raw {daily[bf]:,.0f} sessions; median of the surrounding "
          f"fortnight ~24,600)")
    mean14 = daily.rolling(14, center=True).mean()[bf]
    median14 = daily.rolling(14, center=True).median()[bf]
    ewma14 = daily.ewm(span=14, adjust=False).mean()[bf]
    print(f"  14-day centred mean   : {mean14:,.0f}")
    print(f"  14-day centred median : {median14:,.0f}")
    print(f"  EWMA (span=14, causal): {ewma14:,.0f}  "
          f"(alpha = 2/(14+1) = {2/15:.3f}; trailing by construction, "
          f"so it also carries the spike forward into December)")
    print("  Monitoring dashboard: the median (or a short trailing EWMA "
          "with the raw value beside it). The median is robust — one "
          "113,710 day moves it to 24,698, essentially the fortnight "
          "median — so an alert threshold on the smoothed line is not "
          "tripped for a fortnight by a single known event; the spike "
          "itself is shown raw and annotated. Quarterly report: the "
          "centred mean, because a quarterly total/average must account "
          "for every session including Black Friday's; the median would "
          "silently delete real revenue-bearing traffic from the level. "
          "The mean's cost — spreading the spike over 14 days — is "
          "acceptable retrospectively and is declared by naming the "
          "window on the chart.")

    # ---- Q3: decompose
    print("\nQ3. seasonal_decompose(model='additive', period=7)")
    print("  Note: seasonal_decompose needs a complete series, so the 13 "
          "missing days are linearly interpolated for this computation "
          "only (declared; the plotted series in Part D keeps the "
          "breaks). No other values are altered.")
    from statsmodels.tsa.seasonal import seasonal_decompose
    filled = daily.interpolate(limit_direction="both")
    dec = seasonal_decompose(filled, model="additive", period=7,
                             extrapolate_trend="period")
    amp = float(dec.seasonal.max() - dec.seasonal.min())
    print(f"  Weekly seasonal peak-to-trough amplitude: {amp:,.0f} "
          f"sessions/day (Saturday/Sunday about +5,000, midweek about "
          f"-2,200 to -2,300).")
    print(f"  Largest residual: {dec.resid.idxmax().date()} at "
          f"{dec.resid.max():+,.0f} sessions — Black Friday, exactly the "
          f"event worth investigating once trend and weekly cycle are "
          f"removed. (Next largest in magnitude is the following day, "
          f"{dec.resid.idxmin().date()} at {dec.resid.min():+,.0f}, the "
          f"decomposition's echo of the spike.)")
    try:
        seasonal_decompose(filled, model="additive", period=365,
                           extrapolate_trend="period")
        print("  period=365 ran.")
    except ValueError as exc:
        print(f"  period=365 cannot be run honestly on this series: "
              f"statsmodels refuses ({exc}). The series has {len(filled)} "
              f"days = 1.45 annual cycles, short of the 2 complete cycles "
              f"(730 days) decomposition requires.")
    print("  In one sentence: with period=365 the annual swing (the "
          "rise into November and fall into April) would move out of "
          "trend/residual into the seasonal component — but on 1.45 "
          "cycles that annual 'seasonal' cannot be separated from trend "
          "growth, so the honest statement is that it is not yet "
          "estimable from this extract.")

    # ---- Q4: trailing or centred
    print("\nQ4. tslib.lag_at_turn(series, window=31)")
    for how in ("min", "max"):
        lag = tslib.lag_at_turn(daily, 31, how=how)
        print(f"  how='{how}': trailing turn {lag['trailing_turn'].date()}, "
              f"centred turn {lag['centred_turn'].date()}, lag "
              f"{lag['lag_periods']} days, half-window {lag['half_window']} days.")
    print("  The lag equals the half-window exactly: a trailing mean is "
          "the centred mean relabelled 15 days later (same window "
          "contents, timestamped at the end instead of the centre), so "
          "this is arithmetic, not an empirical surprise. A live "
          "dashboard refreshing each morning MUST show the trailing mean "
          "— the centred value for today needs 15 days of future that do "
          "not exist yet — and its caption must say so, e.g. '31-day "
          "trailing mean: each point averages the 31 days ending on that "
          "date, so turning points appear about 15 days after they "
          "occur.' Publishing a centred line on a live dashboard either "
          "backdates knowledge or silently revises history as the "
          "future arrives.")

    # ---- Q5: the window is a claim
    print("\nQ5. Every start month x window length: rising vs falling")
    print("  Interpretation declared: the 12 start months are the first "
          "12 month-starts of the series (Apr 2024 .. Mar 2025) — the "
          "series does not contain 12 later starts with full windows — "
          "and window lengths are in days. A straight line is fitted by "
          "least squares against calendar days from the start (missing "
          "days omitted, not compressed), and the sign of its slope is "
          "counted.")
    starts = pd.date_range(daily.index.min().normalize(), periods=12, freq="MS")
    rising = falling = 0
    table = []
    for start in starts:
        row = []
        for w in (7, 14, 28, 56, 91):
            seg = daily.loc[start:start + pd.Timedelta(days=w - 1)].dropna()
            slope = np.polyfit((seg.index - start).days, seg.to_numpy(), 1)[0]
            row.append(f"{slope:+7.0f}")
            rising += slope > 0
            falling += slope < 0
        table.append(f"  start {start.date()}  slopes/day by window "
                     f"7/14/28/56/91: {' '.join(row)}")
    print("\n".join(table))
    print(f"  Rising: {rising} of 60 combinations. Falling: {falling} of 60.")
    print("  Why Tufte's Lie Factor cannot be computed here: LF = "
          "(effect shown)/(effect in the data) assumes there is a single "
          "effect in the data — one true change that the graphic may "
          "exaggerate or understate. A cherry-picked window has no such "
          "denominator: the 'effect' (the slope) is created by the "
          "choice of start and length itself, and on this unchanged "
          f"series {rising} choices say rising and {falling} say falling, "
          "so there is no window-free effect to divide by. Any LF "
          "computed against a favoured window would just encode that "
          "favouritism. The honest substitute is disclosure of the "
          "choice set: state the window and start fixed in advance and "
          "why (Part E), show the full series with the window "
          "highlighted rather than cropped to it, and report the "
          "sensitivity — here, that a near-even split of defensible "
          "windows reverses the sign, so no short-window trend claim "
          "from this series should be made without its window attached.")


if __name__ == "__main__":
    main()
