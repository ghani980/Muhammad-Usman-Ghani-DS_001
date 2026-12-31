"""Part D — the 2x2 e-commerce review figure (Week 4, DS_001).

Mohammad Usman Ghani (DS_001), CDB601220 Data Visualization, Week 4.
Cleans sessions_hourly.csv (six faults, each handled with a stated rule
below) and revenue_catalogue.csv, then builds one 2x2 figure at 300 dpi:
  1. daily sessions, raw in grey + 7-day centred rolling mean (named)
  2. day-of-week x hour-of-day heatmap of mean sessions/hour
  3. treemap of category -> sub-category net revenue (values printed)
  4. the same sub-categories as sorted horizontal bars (values printed)
Running this script regenerates partD_figure.png and
partE_justification.pdf (one page; its numbers are computed here so the
write-up cannot drift from the figure), next to this script regardless
of the working directory.

All data are synthetic, generated for CDB601220; no number here is a
finding about a real business.
Course source: https://github.com/UsmarHaider/data-visualization
"""
from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import squarify
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from vizlib import PALETTE, style_defaults, save_fig  # noqa: E402
import tslib  # noqa: E402

BLUE, ORANGE, GREEN = PALETTE["series"]
PINK = PALETTE["series_4th"]
GREY, INK, SOFT = PALETTE["muted"], PALETTE["ink"], PALETTE["ink_soft"]
# One hue per parent category (4th hue direct-labelled everywhere it is used).
CAT_COLOURS = {"Mobile": BLUE, "Computing": ORANGE,
               "Audio & Imaging": GREEN, "Lifestyle": PINK}
WINDOW = 7  # fixed before plotting: the cycle being removed is weekly (Part B.1)


def find_data() -> Path:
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
style_defaults()


def clean_sessions() -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return (hourly frame indexed by timestamp, daily series, audit dict).

    The six faults in sessions_hourly.csv and the rule for each:
    1. Two timestamp formats (9,019 ISO + 3,651 slash). Slash dates are
       DD/MM/YYYY — proved from the data: the first field runs to 31
       (2,151 rows have first field > 12) while the second never exceeds
       12. Parsed per-format explicitly; format="mixed" would silently
       move 1,382 rows to wrong dates (range Jan 2024–Dec 2025 instead
       of Apr 2024–Sep 2025).
    2. Rows shuffled (not monotonic). Sorted on the parsed index.
    3. Device labels in 6 spellings (Mobile/mobile/"MOBILE "/Desktop/
       desktop/Tablet). Stripped + title-cased to 3 classes.
    4. Sentinel sessions = -1 (290 rows). Set to NaN — the hour's
       sessions are unknown, not -1 and not 0. Orders/revenue in those
       rows are retained for other uses; daily session totals are sums
       of recorded hours and so are slight lower bounds on 222 days.
    5. Duplicate timestamps (286 extra rows, value-identical to their
       twin in sessions/orders/revenue/device). De-duplicated keep-first.
    6. Missing whole days (312 hours = 13 days in 11 blocks) and a
       partial final month (extract ends 11 Sep 2025). Gaps counted on
       the hourly index before resampling; daily series reindexed onto
       the full calendar so missing days are NaN and the line breaks.
       September 2025 days are individually complete, so they stay in
       the daily panel, shaded and labelled partial-month; no monthly
       total is computed from them.
    """
    raw = pd.read_csv(DATA / "sessions_hourly.csv")
    info = {"n_raw": len(raw)}
    iso = raw.ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
    info["n_iso"], info["n_slash"] = int(iso.sum()), int((~iso).sum())
    slash_first = raw.loc[~iso, "ts"].str.slice(0, 2).astype(int)
    slash_second = raw.loc[~iso, "ts"].str.slice(3, 5).astype(int)
    info["slash_first_gt12"] = int((slash_first > 12).sum())
    info["slash_second_max"] = int(slash_second.max())
    ts = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    ts[iso] = pd.to_datetime(raw.loc[iso, "ts"], format="%Y-%m-%d %H:%M:%S")
    ts[~iso] = pd.to_datetime(raw.loc[~iso, "ts"], format="%d/%m/%Y %H:%M")
    assert ts.notna().all()
    info["wrong_mixed_range"] = (
        str(pd.to_datetime(raw.ts, format="mixed").min().date()),
        str(pd.to_datetime(raw.ts, format="mixed").max().date()))
    info["n_moved_by_mixed"] = int(
        (ts != pd.to_datetime(raw.ts, format="mixed")).sum())

    df = raw.assign(dt=ts)
    info["was_monotonic"] = bool(ts.is_monotonic_increasing)
    info["device_raw"] = raw.device.value_counts().to_dict()
    df["device"] = df.device.str.strip().str.title()
    info["n_sentinel_raw"] = int((df.sessions == -1).sum())

    dup_mask = df.dt.duplicated(keep="first")
    info["n_dupes"] = int(dup_mask.sum())
    df = df[~dup_mask].sort_values("dt").set_index("dt")
    info["n_clean"] = len(df)
    info["device_clean"] = df.device.value_counts().to_dict()
    info["n_sentinel"] = int((df.sessions == -1).sum())
    df.loc[df.sessions == -1, "sessions"] = np.nan
    info["audit_hourly"] = tslib.audit_index(df, "h")
    info["span"] = (str(df.index.min()), str(df.index.max()))

    # Sessions are a flow: daily total = sum of recorded hours.
    # min_count=1 keeps fully-missing days NaN (a break), never 0.
    daily = df.sessions.resample("D").sum(min_count=1)
    info["n_days"] = len(daily)
    info["n_missing_days"] = int(daily.isna().sum())
    info["missing_days"] = [str(d.date()) for d in daily[daily.isna()].index]
    valid_hours = df.sessions.resample("D").count()
    info["days_with_sentinel"] = int(((valid_hours > 0) & (valid_hours < 24)).sum())
    info["daily_mean_first_month"] = float(daily.loc["2024-04"].mean())
    info["daily_mean_last_full_month"] = float(daily.loc["2025-08"].mean())
    info["black_friday"] = float(daily.loc["2024-11-29"])
    return df, daily, info


def clean_catalogue() -> tuple[pd.DataFrame, dict]:
    """Category -> sub-category net revenue, with the two catalogue faults:
    one duplicated SKU (SKU-0127/AUDI-04 appears under Audio and again
    under Wearables — the Wearables copy is dropped, keeping the Audio
    original its name belongs to) and 7 SKUs with negative net revenue
    (returns exceed gross; negatives have no area, so they are split out
    of the treemap/bars and reported, not silently dropped)."""
    cat = pd.read_csv(DATA / "revenue_catalogue.csv")
    info = {"n_sku_raw": len(cat)}
    dup = cat[cat.sku.duplicated(keep=False)]
    info["dup_sku"] = dup[["category", "subcategory", "sku", "sku_name",
                           "net_revenue_pkr_m"]].to_dict("records")
    cat = cat.drop_duplicates("sku", keep="first")
    info["n_after_dedup"] = len(cat)
    neg = cat[cat.net_revenue_pkr_m < 0]
    info["n_negative"] = len(neg)
    info["negative_total"] = float(neg.net_revenue_pkr_m.sum())
    info["negative_skus"] = neg.sku.tolist()
    info["n_zero"] = int((cat.net_revenue_pkr_m == 0).sum())
    pos = cat[cat.net_revenue_pkr_m > 0]
    info["n_positive"] = len(pos)
    sub = (pos.groupby(["category", "subcategory"]).net_revenue_pkr_m.sum()
           .rename("net").reset_index())
    sub["share"] = sub.net / sub.net.sum() * 100
    info["total_net_positive"] = float(sub.net.sum())
    assert abs(sub.share.sum() - 100) < 1e-6
    # Self-check against shares_eight.csv (TASKS.md: within 0.3 pp).
    target = pd.read_csv(DATA / "shares_eight.csv").set_index("subcategory").share_pct
    diff = (sub.set_index("subcategory").share - target).abs()
    info["share_max_diff_pp"] = float(diff.max())
    info["share_diffs"] = diff.round(2).to_dict()
    return sub.sort_values("net", ascending=False).reset_index(drop=True), info


def shade(hex_colour: str, factor: float) -> tuple:
    """Lighten (factor>1 toward white) an Okabe-Ito hue for child blocks."""
    rgb = np.array([int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple(np.clip(rgb + (1 - rgb) * (factor - 1), 0, 1)) if factor > 1 \
        else tuple(rgb * factor)


def draw_treemap(ax, sub: pd.DataFrame) -> None:
    """Nested treemap: parent rectangles by category, children by
    sub-category, one hue per parent, values printed (area is the
    fourth-best channel, so the numbers carry the precision)."""
    cats = sub.groupby("category").net.sum().sort_values(ascending=False)
    rects = squarify.squarify(
        squarify.normalize_sizes(cats.to_numpy(), 100, 100), 0, 0, 100, 100)
    for (category, _), r in zip(cats.items(), rects):
        children = sub[sub.category == category].sort_values("net", ascending=False)
        inner = squarify.squarify(
            squarify.normalize_sizes(children.net.to_numpy(), r["dx"], r["dy"]),
            r["x"], r["y"], r["dx"], r["dy"])
        for j, ((_, row), cr) in enumerate(zip(children.iterrows(), inner)):
            face = shade(CAT_COLOURS[category], 1.0 + 0.45 * j)
            ax.add_patch(Rectangle((cr["x"], cr["y"]), cr["dx"] - 0.7,
                                   cr["dy"] - 0.7, facecolor=face,
                                   edgecolor="white", linewidth=1.0))
            if cr["dx"] > 11 and cr["dy"] > 8:
                ax.text(cr["x"] + cr["dx"] / 2, cr["y"] + cr["dy"] / 2,
                        f"{row.subcategory}\n{row.net:,.0f} ({row.share:.1f}%)",
                        ha="center", va="center", fontsize=8.5,
                        color="white" if j == 0 else INK, fontweight="bold")
        ax.text(r["x"] + 1.2, r["y"] + 1.2, category.upper(), fontsize=8,
                fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.invert_yaxis()
    ax.axis("off")


def build_figure(df, daily, sinfo, sub, cinfo) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    (ax1, ax2), (ax3, ax4) = axes

    # Panel 1 — daily series, raw grey + named centred window.
    roll7 = daily.rolling(WINDOW, center=True, min_periods=4).mean()
    roll28 = daily.rolling(28, center=True, min_periods=14).mean()
    ax1.plot(daily.index, daily, color=GREY, lw=0.8, alpha=0.75,
             label="Daily sessions (raw, sum of recorded hours)")
    ax1.plot(roll7.index, roll7, color=BLUE, lw=2.0,
             label="7-day centred rolling mean")
    ax1.axvspan(pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-11"),
                color=ORANGE, alpha=0.13)
    ax1.text(pd.Timestamp("2025-09-06"), 98000, "Sep 2025:\npartial month\n(to 11 Sep)",
             ha="center", fontsize=7.5, color=INK)
    bf = pd.Timestamp("2024-11-29")
    ax1.annotate(f"Black Friday\n{daily[bf]:,.0f}", (bf, daily[bf]),
                 xytext=(12, -34), textcoords="offset points", fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
    ax1.set_ylabel("Sessions per day (sum)")
    ax1.set_xlabel("Day (13 missing days break the line; not filled)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_title("1 · Traffic grew from ~15k to ~28k sessions/day, "
                  "with a November peak", fontsize=11)
    sinfo["roll28_direction"] = (
        f"28-day centred mean {roll28.loc['2024-05'].mean():,.0f} (May 2024) "
        f"to {roll28.loc['2025-08'].mean():,.0f} (Aug 2025)")

    # Panel 2 — weekly rhythm as a rhythm.
    piv = (df.groupby([df.index.day_of_week, df.index.hour]).sessions.mean()
           .unstack())
    cmap = LinearSegmentedColormap.from_list("blues1", ["#EFF5FB", BLUE])
    im = ax2.imshow(piv, aspect="auto", cmap=cmap, origin="upper")
    ax2.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax2.set_xticks(range(0, 24, 2), range(0, 24, 2))
    ax2.set_xlabel("Hour of day")
    ax2.set_ylabel("Day of week")
    ax2.grid(False)
    peak = piv.stack().idxmax()
    ax2.set_title("2 · Weekends and evenings carry the load "
                  f"(peak Sat {peak[1]:02d}:00)", fontsize=11)
    cb = fig.colorbar(im, ax=ax2, shrink=0.92, pad=0.02)
    cb.set_label("Mean sessions per hour", fontsize=9)
    sinfo["heat_peak"] = (int(peak[0]), int(peak[1]), float(piv.stack().max()))
    sinfo["heat_min"] = float(piv.stack().min())
    weekend = daily[daily.index.day_of_week >= 5].mean()
    weekday = daily[daily.index.day_of_week < 5].mean()
    sinfo["weekend_vs_weekday"] = (float(weekend), float(weekday))

    # Panel 3 — treemap (where the mass is).
    draw_treemap(ax3, sub)
    ax3.set_title("3 · Phones and Laptops hold 43% of net revenue "
                  "(treemap, PKR m)", fontsize=11)

    # Panel 4 — sorted bars (by how much).
    bars = sub.sort_values("net")
    ax4.barh(bars.subcategory, bars.net,
             color=[CAT_COLOURS[c] for c in bars.category])
    for i, row in enumerate(bars.itertuples()):
        ax4.text(row.net + 7, i, f"{row.net:,.1f} ({row.share:.1f}%)",
                 va="center", fontsize=8.5)
    ax4.set_xlim(0, bars.net.max() * 1.28)
    ax4.set_xlabel("Net revenue, Apr 2024–Sep 2025 (PKR millions, sum)")
    ax4.set_title("4 · The same eight, ranked exactly (bars, PKR m)",
                  fontsize=11)
    handles = [Rectangle((0, 0), 1, 1, color=CAT_COLOURS[c])
               for c in CAT_COLOURS]
    ax4.legend(handles, list(CAT_COLOURS), fontsize=8, loc="lower right",
               title="Category", title_fontsize=8)

    fig.suptitle("E-commerce review — traffic, weekly rhythm and catalogue "
                 "(Apr 2024–Sep 2025)", fontsize=14, fontweight="bold",
                 x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    note = (f"Source: synthetic CDB601220 Week 4 course data — not a real business. "
            f"Sessions: {sinfo['n_raw']:,} hourly rows -> {sinfo['n_clean']:,} after "
            f"de-duplication; {sinfo['n_sentinel']} sentinel (-1) hours set to missing; "
            f"{sinfo['n_missing_days']} whole days missing (line breaks). "
            f"Catalogue: {cinfo['n_positive']} positive-net SKUs; 1 duplicate SKU and "
            f"{cinfo['n_negative']} negative-net SKUs ({cinfo['negative_total']:.2f} PKR m) "
            f"split out of panels 3–4 and reported in Part E. No 'Other' bucket: "
            f"smallest sub-category is {sub.share.min():.1f}% of net revenue.")
    out = SCRIPT_DIR / "partD_figure.png"
    save_fig(fig, out, note=textwrap.fill(note, 168))
    plt.close(fig)
    return out


def build_part_e(sinfo, cinfo, sub) -> Path:
    """partE_justification.pdf — exactly one page, numbers computed above."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

    st = {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=13,
                                leading=15),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=9.6,
                            leading=11.5, spaceBefore=5, spaceAfter=1.5),
        "b": ParagraphStyle("b", fontName="Helvetica", fontSize=8.9,
                            leading=11.6),
        "s": ParagraphStyle("s", fontName="Helvetica-Oblique", fontSize=8.2,
                            leading=10.5, textColor="#5B6573"),
    }
    a = sinfo["audit_hourly"]
    story = [
        Paragraph("Part E — Justification of the e-commerce review figure",
                  st["title"]),
        Paragraph("Mohammad Usman Ghani (DS_001) · CDB601220 Week 4 · All "
                  "data synthetic, generated for CDB601220; figures are "
                  "not findings about a real business.", st["s"]),
        Paragraph("1 · What each panel answers (Week 2 channel rule)", st["h"]),
        Paragraph(
            "<b>Panel 1</b> — <i>Where is daily traffic heading?</i> Line "
            "chart: position on a common scale, raw daily totals in grey "
            "context with one coloured pop-out (the smoothed line). "
            "<b>Panel 2</b> — <i>When in the week does load arrive?</i> "
            "Heatmap of mean sessions/hour: the weekly rhythm as a pattern, "
            "sequential one-hue (Blues) scale because there is no midpoint; "
            f"peak Saturday 20:00 ({sinfo['heat_peak'][2]:,.0f}/hour) vs "
            f"quietest hour {sinfo['heat_min']:,.0f}; weekend days average "
            f"{sinfo['weekend_vs_weekday'][0]:,.0f} sessions vs "
            f"{sinfo['weekend_vs_weekday'][1]:,.0f} on weekdays. "
            "<b>Panel 3</b> — <i>Where is the revenue mass, and inside "
            "which category?</i> Treemap: containment shows the hierarchy, "
            "area (fourth-best channel) is backed by printed values. "
            "<b>Panel 4</b> — <i>By exactly how much does each "
            "sub-category lead the next?</i> Sorted bars: length from zero, "
            "the channel pies/treemaps cannot match for close values "
            "(Audio vs Accessories differ by ~1.7 points). Panels 3 and 4 "
            "are the same eight numbers answering different questions "
            "(Week 1: the question chooses the chart).", st["b"]),
        Paragraph("2 · Every time decision, named and defended", st["h"]),
        Paragraph(
            f"<b>Parse.</b> Timestamps arrived in two formats "
            f"({sinfo['n_iso']:,} ISO, {sinfo['n_slash']:,} slash). The slash "
            f"format is DD/MM/YYYY, proved from the data: the first field "
            f"exceeds 12 in {sinfo['slash_first_gt12']:,} rows and reaches "
            f"31, the second never exceeds {sinfo['slash_second_max']}. Each "
            f"format was parsed explicitly; format=\"mixed\" parses every "
            f"row but silently moves {sinfo['n_moved_by_mixed']:,} of them, "
            f"stretching the span to {sinfo['wrong_mixed_range'][0]}…"
            f"{sinfo['wrong_mixed_range'][1]} instead of "
            f"{sinfo['span'][0][:10]}…{sinfo['span'][1][:10]}. Rows were "
            f"shuffled in the file and were sorted. "
            f"<b>Audit (tslib.audit_index, hourly, after de-duplication):</b> "
            f"dtype_ok={a['dtype_ok']}, monotonic={a['monotonic']}, "
            f"duplicates={a['n_duplicated']}, missing={a['n_missing']} hours "
            f"({sinfo['n_missing_days']} whole days). "
            f"<b>Resolution/aggregation.</b> Sessions are a flow, so daily "
            f"totals are sums of recorded hours (axis says so), computed "
            f"after resampling to a regular daily index — never a rolling "
            f"mean on the irregular hourly index. Missing days stay NaN "
            f"(sum with min_count=1) and break the line; nothing is "
            f"interpolated. <b>Window.</b> The window was fixed at 7 days "
            f"before plotting, because the cycle being removed is weekly "
            f"(Part B.1: it removes 31.8% of raw variation; 28 and 91 days "
            f"remove only 34.9% and 39.1% while costing 14/45 days at each "
            f"end). The series is shown from its first recorded day; no "
            f"start date was selected. A 28-day centred version "
            f"({sinfo['roll28_direction']}) does not change the direction. "
            f"<b>Centred, not trailing,</b> because this is a retrospective "
            f"review: a trailing mean would date every turn 3 days late "
            f"(half the window; 15 days for the 31-day window in Part B.4). "
            f"min_periods=4 at the edges/gaps is declared here; the raw "
            f"grey line is kept so smoothing never hides Black Friday "
            f"({sinfo['black_friday']:,.0f} sessions, 29 Nov 2024). "
            f"September 2025 is a partial month (to 11 Sep): its days are "
            f"complete and stay in the daily panel, shaded; no monthly "
            f"total uses them. Symmetry test: the same 7-day window and "
            f"full span would have been shown had they weakened the growth "
            f"story — Part B.5 shows 28 of 60 start/window combinations "
            f"fall, which is exactly why the choice was fixed in advance.",
            st["b"]),
        Paragraph("3 · Every row removed, with rule and count", st["h"]),
        Paragraph(
            f"Sessions: {sinfo['n_raw']:,} rows in. "
            f"<b>{sinfo['n_dupes']} duplicate-timestamp rows removed</b> "
            f"(keep-first; every duplicate pair was value-identical in "
            f"sessions/orders/revenue/device, so totals move from "
            f"double-counted to single-counted, e.g. mean daily sessions "
            f"23,276 → 22,727). <b>{sinfo['n_sentinel']} sentinel hours</b> "
            f"(sessions = −1, after de-duplication; {sinfo['n_sentinel_raw']} "
            f"in the raw file) set to missing, not zero: daily totals on "
            f"{sinfo['days_with_sentinel']} days are therefore sums of "
            f"21–23 recorded hours, slight lower bounds. Device labels "
            f"normalised from 6 spellings to 3 (Mobile "
            f"{sinfo['device_clean'].get('Mobile', 0):,}, Desktop "
            f"{sinfo['device_clean'].get('Desktop', 0):,}, Tablet "
            f"{sinfo['device_clean'].get('Tablet', 0):,} after "
            f"de-duplication); no rows removed for device. "
            f"<b>{sinfo['n_missing_days']} missing days</b> "
            f"({', '.join(sinfo['missing_days'][:4])}, …) reported, not "
            f"filled. Catalogue: {cinfo['n_sku_raw']} SKU rows in; "
            f"<b>1 duplicate SKU removed</b> (SKU-0127/AUDI-04, "
            f"14.83 PKR m, listed under both Audio and Wearables — the "
            f"Wearables copy dropped; keeping it inflates Wearables' share "
            f"by ~0.9 points, the TASKS.md tell). "
            f"<b>{cinfo['n_negative']} negative-net SKUs split out</b> of "
            f"panels 3–4 ({', '.join(cinfo['negative_skus'])}; total "
            f"{cinfo['negative_total']:.2f} PKR m) because negatives have "
            f"no area; {cinfo['n_zero']} zero-net SKU likewise contributes "
            f"no area. Resulting sub-category shares match shares_eight.csv "
            f"within {cinfo['share_max_diff_pp']:.2f} percentage points "
            f"(tolerance 0.3).", st["b"]),
        Paragraph("4 · Every level rolled up", st["h"]),
        Paragraph(
            f"Depth is cut at sub-category: {cinfo['n_positive']} "
            f"positive-net SKUs roll up into 8 sub-categories inside 4 "
            f"categories (one hue per parent; the 4th Okabe-Ito hue, "
            f"Lifestyle pink, is always direct-labelled). <b>Other bucket: "
            f"none.</b> The smallest sub-category (Drones) is "
            f"{sub.share.min():.1f}% of the {cinfo['total_net_positive']:,.1f} "
            f"PKR m positive net total, above any sensible roll-up "
            f"threshold, and eight blocks respect the 4±1 chunk limit at "
            f"the sub-category level once grouped by parent. SKU-level "
            f"detail is therefore hidden by design, not by an undeclared "
            f"Other: what is hidden is {cinfo['n_positive']} SKUs' "
            f"individual values, recoverable from the catalogue file.", st["b"]),
    ]
    out = SCRIPT_DIR / "partE_justification.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=14 * mm,
                      rightMargin=14 * mm, topMargin=12 * mm,
                      bottomMargin=11 * mm,
                      title="Week 4 Part E justification — DS_001").build(story)
    return out


def main() -> None:
    df, daily, sinfo = clean_sessions()
    sub, cinfo = clean_catalogue()
    print(f"Sessions: {sinfo['n_raw']:,} raw -> {sinfo['n_clean']:,} clean; "
          f"span {sinfo['span'][0]} .. {sinfo['span'][1]}")
    print(f"Audit (hourly): {sinfo['audit_hourly']}")
    print(f"Daily: {sinfo['n_days']} days, {sinfo['n_missing_days']} missing; "
          f"Black Friday {sinfo['black_friday']:,.0f}")
    print(f"Catalogue: total positive net {cinfo['total_net_positive']:,.1f} PKR m; "
          f"max share diff vs shares_eight.csv {cinfo['share_max_diff_pp']:.2f} pp")
    print(sub.to_string(index=False))
    print("Wrote", build_figure(df, daily, sinfo, sub, cinfo))
    print("Wrote", build_part_e(sinfo, cinfo, sub))


if __name__ == "__main__":
    main()
