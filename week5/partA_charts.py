#!/usr/bin/env python3
"""
Week 5 Part A — rebuild nine misleading charts (labelled BAD) and plot nine
honest redesigns, then assemble partA_diagnosis.pdf with both figures per case.

Mohammad Usman Ghani (DS_001). All course data are synthetic, generated for
CDB601220 (fictional federation / fictional countries); see DATA_DICTIONARY.md.
Toolkit: vizlib.py / geolib.py copied from the course repository
https://github.com/UsmarHaider/data-visualization (attribution in those files).

Data resolution order: $DV_DATA_DIR/week5/assignments/data, ./data,
../../source/week5/assignments/data (relative to this script).
Outputs are written next to this script regardless of the working directory.
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week5" / "assignments" / "data")
    candidates.append(SCRIPT_DIR / "data")
    candidates.append(SCRIPT_DIR / ".." / ".." / "source" / "week5"
                      / "assignments" / "data")
    for c in candidates:
        if (c / "health_indicators.csv").exists():
            return c.resolve()
    raise SystemExit(
        "ERROR: Week 5 course data not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". Set DV_DATA_DIR to a checkout of "
          "https://github.com/UsmarHaider/data-visualization "
          "(data expected at $DV_DATA_DIR/week5/assignments/data), "
          "or place the data in ./data next to this script.")


DATA = find_data_dir()
FIGDIR = SCRIPT_DIR / "partA_figures"
FIGDIR.mkdir(exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import geolib
from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
INK, SOFT, MUTED = PALETTE["ink"], PALETTE["ink_soft"], PALETTE["muted"]
BLUE, ORANGE, GREEN = PALETTE["series"]
BAD_RED = "#B2182B"
SRC = ("Source: synthetic CDB601220 Week 5 course data (fictional places), "
       "https://github.com/UsmarHaider/data-visualization")
NUMCOLS = ["gdp_pc", "healthcare_access", "urban_pct", "median_age",
           "cases_per_100k"]
REGION_COLOURS = {"Andara": "#0072B2", "Borealis": "#D55E00",
                  "Caldera": "#009E73", "Dravira": "#CC79A7",
                  "Esperia": "#E69F00", "Fenwick": "#56B4E9"}
REGION_MARKERS = {"Andara": "o", "Borealis": "s", "Caldera": "^",
                  "Dravira": "D", "Esperia": "v", "Fenwick": "P"}


def caption(fig, n, missing=0, extra=""):
    import textwrap
    note = "\n".join(textwrap.wrap(
        f"n={n}; missing={missing}. {extra} {SRC}", width=118))
    save_fig(fig, FIGDIR / caption.path, note=note)
    plt.close(fig)
    print(f"  wrote partA_figures/{caption.path}")


def bad_banner(ax, text="BAD — faithful rebuild of the published recipe"):
    ax.text(0.01, 0.98, text, transform=ax.transAxes, fontsize=9,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="square,pad=0.35", fc=BAD_RED, ec="none"),
            va="top", ha="left", zorder=20)


def greedy_chain(df, cols):
    """Slide-24 greedy axis order by |r| (same rule as geolib.corr_chain).

    Implemented locally because geolib.corr_chain() raises
    'underlying array is read-only' with the pandas/numpy versions in this
    environment (np.fill_diagonal on a read-only corr matrix). The algorithm
    and result are identical; verified against the TASKS.md self-check.
    """
    r = df[cols].corr().abs()
    arr = np.array(r.values, dtype=float)  # writable copy
    np.fill_diagonal(arr, 0.0)
    r = pd.DataFrame(arr, index=cols, columns=cols)
    i, j = np.unravel_index(np.argmax(r.values), r.shape)
    order = [cols[i], cols[j]]
    while len(order) < len(cols):
        rest = [c for c in cols if c not in order]
        order.append(max(rest, key=lambda c: r.loc[order[-1], c]))
    return order


def load():
    d = {}
    d["hi"] = pd.read_csv(DATA / "health_indicators.csv")
    d["dh"] = pd.read_csv(DATA / "district_health.csv")
    d["dh"]["rate"] = d["dh"].cases / d["dh"].population * 1e5
    d["feats"] = geolib.read_geojson(DATA / "districts.geojson")
    d["c5"] = pd.read_csv(DATA / "case05_flat_rates.csv")
    d["c5"]["rate"] = d["c5"].cases / d["c5"].population * 1e5
    d["sa"] = pd.read_csv(DATA / "smallarea_cases.csv")
    d["sa"]["rate"] = d["sa"].cases / d["sa"].population * 1e5
    d["rp"] = pd.read_csv(DATA / "region_profiles.csv")
    return d


def check_join(feats, df, label):
    codes = {f["code"] for f in feats}
    unmatched = sorted(set(df.code) - codes)
    print(f"  join check ({label}): {len(df)} rows, "
          f"{len(unmatched)} unmatched {unmatched}")
    return unmatched


# ------------------------------------------------------------------- case 1
def case1(d):
    hi = d["hi"]
    print("Case 1: s=pop_m**2 rebuild")
    ratio_pop = hi.pop_m.max() / hi.pop_m.min()
    ratio_area = (hi.pop_m.max() ** 2) / (hi.pop_m.min() ** 2)
    under1 = int((hi.pop_m ** 2 < 1).sum())
    under2m = int((hi.pop_m < 2.0).sum())
    print(f"  ANCHOR CHECK: TASKS.md says largest mark is 589x the area of "
          f"the smallest and 9 countries are <1 pt^2. Computed: population "
          f"ratio {ratio_pop:.0f}x, so s=pop**2 gives an AREA ratio of "
          f"{ratio_area:,.0f}x (=589^2) and a DIAMETER ratio of "
          f"{np.sqrt(ratio_area):.0f}x; only {under1} countries have "
          f"s<1 pt^2 ({under2m} have pop<2.0M, s<4 pt^2). The brief's "
          f"self-check conflates diameter with area — flagged, not fudged.")

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(hi.gdp_pc, hi.healthcare_access, s=hi.pop_m ** 2,
               color=BLUE, alpha=0.45, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (USD/person/year, log scale)")
    ax.set_ylabel("Healthcare access (index 0–100)")
    ax.set_title("BAD: “Large countries are spread across the access range”\n"
                 "— because s = population² lets two bubbles own the plot")
    bad_banner(ax)
    caption.path = "case01_bad.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            "Recipe exactly as published: s=pop_m**2 (area ∝ population²).")

    # Redesign: area proportional to population (affine floor declared),
    # hue+shape = region, size legend in real people.
    lo, hi_pt = 24.0, 950.0
    def size_of(pop):
        return lo + (hi_pt - lo) * (pop - hi.pop_m.min()) / \
            (hi.pop_m.max() - hi.pop_m.min())
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for region, g in hi.groupby("region"):
        ax.scatter(g.gdp_pc, g.healthcare_access, s=size_of(g.pop_m),
                   color=REGION_COLOURS[region],
                   marker=REGION_MARKERS[region], alpha=0.75,
                   edgecolor="white", linewidth=0.6, label=region)
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (USD/person/year, log scale)")
    ax.set_ylabel("Healthcare access (index 0–100)")
    ax.set_ylim(8, 88)
    ax.set_title("Access rises with GDP; population (bubble area) does not "
                 "sort countries by access")
    for name in ["Wessant", "Vornath", "Aldonia"]:
        row = hi[hi.country == name].iloc[0]
        ax.annotate(f"{name}\n{row.pop_m:.0f}M", (row.gdp_pc,
                    row.healthcare_access), fontsize=8,
                    xytext=(6, 6), textcoords="offset points")
    leg1 = ax.legend(title="Region (hue + shape)", loc="lower right",
                     fontsize=8, title_fontsize=8)
    ax.add_artist(leg1)
    handles = [Line2D([], [], marker="o", linestyle="", color="none",
                      markerfacecolor=MUTED, markeredgecolor="white",
                      markersize=np.sqrt(size_of(v)),
                      label=f"{v:g}M people")
               for v in (1, 10, 50, 353.4)]
    ax.legend(handles=handles, title="Population (area)", loc="upper left",
              fontsize=8, title_fontsize=8, labelspacing=1.4)
    caption.path = "case01_redesign.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            f"Area encoding: s = {lo:.0f} + {hi_pt-lo:.0f}×(pop−min)/(max−min) "
            f"pt² (sizes=({lo:.0f},{hi_pt:.0f})); floor declared in Part B1. "
            f"r(population, access)={hi.pop_m.corr(hi.healthcare_access):+.2f}, "
            f"r(log pop, access)={np.log10(hi.pop_m).corr(hi.healthcare_access):+.2f}.")
    return dict(ratio_pop=ratio_pop, ratio_area=ratio_area, under1=under1,
                under2m=under2m)


# ------------------------------------------------------------------- case 2
def case2(d):
    dh, feats = d["dh"], d["feats"]
    check_join(feats, dh, "case 2")
    top_count = dh.nlargest(3, "cases")
    top_rate = dh.nlargest(3, "rate")
    print(f"  cases={dh.cases.sum():,} pop={dh.population.sum():,} "
          f"top-count={list(top_count.code)} top-rate={list(top_rate.code)} "
          f"r(cases,pop)={dh.cases.corr(dh.population):+.3f} "
          f"r(rate,pop)={dh.rate.corr(dh.population):+.3f}")

    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    geolib.choropleth(ax, feats, dict(zip(dh.code, dh.cases)),
                      scheme="natural", k=5, legend_title="Cases (count)",
                      fmt="{:,.0f}", legend_anchor=(1.02, 1.0))
    ax.set_title("BAD: “The outbreak is concentrated in three districts”\n"
                 "— a raw-count choropleth is a population map "
                 f"(top 3: {', '.join(top_count.code)})")
    bad_banner(ax)
    caption.path = "case02_bad.png"
    caption(fig, len(dh), int(dh.isna().sum().sum()),
            "Five natural-break (Jenks) classes of raw case counts; "
            "equal-area projection; boundaries: course districts.geojson "
            "(fictional federation, synthetic).")

    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    edges = geolib.choropleth(
        ax, feats, dict(zip(dh.code, dh.rate)), scheme="natural", k=5,
        legend_title="Cases per 100,000 residents", fmt="{:,.1f}",
        legend_anchor=(1.02, 1.0))
    ax.set_title("Highest risk is in small northern districts "
                 f"({', '.join(top_rate.code)}), not the populous centre")
    caption.path = "case02_redesign.png"
    caption(fig, len(dh), int(dh.isna().sum().sum()),
            "Rate = cases/population×100,000; five natural-break classes, "
            f"breaks {', '.join(f'{e:.1f}' for e in edges)}; equal-area "
            "projection; pooled rate "
            f"{dh.cases.sum()/dh.population.sum()*1e5:.1f} per 100,000. "
            "Boundaries: course districts.geojson (fictional, synthetic).")
    return dict(top_count=list(top_count.code), top_rate=list(top_rate.code),
                edges=edges)


# ------------------------------------------------------------------- case 3
def case3(d):
    hi = d["hi"]
    mm = geolib.scale_frame(hi, NUMCOLS, "minmax")
    below = int((mm.gdp_pc < 0.10).sum())
    print(f"  min-max gdp_pc: {below}/60 below 0.10, "
          f"median {mm.gdp_pc.median():.3f}")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    geolib.pcp(ax, hi, NUMCOLS, how="minmax")
    ax.set_xlim(-0.15, 4.15)  # geolib pcp xlim truncates the last axis
    ax.set_title("BAD: “GDP per capita barely varies” — one outlier "
                 "($120,219) flattens the min–max axis")
    bad_banner(ax)
    caption.path = "case03_bad.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            "Parallel coordinates, file column order, axes min–max scaled; "
            "real min/max printed at axis ends.")

    # Redesign: same chart, different decision — log GDP before scaling.
    hi2 = hi.copy()
    hi2["log10_gdp_pc"] = np.log10(hi2.gdp_pc)
    cols = ["log10_gdp_pc"] + NUMCOLS[1:]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    geolib.pcp(ax, hi2, cols, how="minmax",
               highlight=(hi2.region == "Andara").to_numpy())
    ax.set_xlim(-0.15, 4.15)
    ax.set_title("GDP spans 425× ($283–$120,219); on a log scale the "
                 "variation is visible again")
    ax.text(0.0, -0.14, "Andara brushed (orange); other regions grey. "
            "GDP axis is log10(GDP per capita), then min–max scaled; "
            "all other axes min–max scaled.",
            transform=ax.transAxes, fontsize=8, color=SOFT)
    caption.path = "case03_redesign.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            "Same parallel coordinates plot; only the GDP transform changed.")
    return dict(below=below, median=float(mm.gdp_pc.median()))


# ------------------------------------------------------------------- case 4
def case4(d):
    hi = d["hi"]
    chain = greedy_chain(hi, NUMCOLS)
    print(f"  file order={NUMCOLS}; greedy chain={chain}; "
          f"r(access,cases)={hi.healthcare_access.corr(hi.cases_per_100k):+.3f}")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    geolib.pcp(ax, hi, NUMCOLS, how="minmax")
    ax.set_xlim(-0.15, 4.15)  # geolib pcp xlim truncates the last axis
    ax.set_title("BAD: “Access and case rate are unrelated” — the related "
                 "axes were placed three apart")
    bad_banner(ax)
    caption.path = "case04_bad.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            "File column order, axes min–max scaled; healthcare_access and "
            "cases_per_100k separated by urban_pct and median_age.")

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    geolib.pcp(ax, hi, chain, how="rank",
               highlight=(hi.region == "Fenwick").to_numpy())
    ax.set_xlim(-0.15, 4.15)
    ax.set_title("Access and case rate cross in an X (r = −0.80) once the "
                 "axes are neighbours")
    ax.text(0.0, -0.14, "Axis order: greedy by |r| (slide 24) = "
            + " → ".join(chain) + ". Axes percentile-rank scaled; "
            "Fenwick brushed, others grey.",
            transform=ax.transAxes, fontsize=8, color=SOFT)
    caption.path = "case04_redesign.png"
    caption(fig, len(hi), int(hi.isna().sum().sum()),
            "Same data, same chart type; axis order and scaling changed.")
    return dict(chain=chain)


# ------------------------------------------------------------------- case 5
def case5(d):
    c5, feats = d["c5"], d["feats"]
    check_join(feats, c5, "case 5")
    spread = (c5.rate.max() - c5.rate.min()) / c5.rate.mean() * 100
    print(f"  rate {c5.rate.min():.2f}–{c5.rate.max():.2f}, "
          f"spread {spread:.1f}% of mean {c5.rate.mean():.2f}")
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    geolib.choropleth(ax, feats, dict(zip(c5.code, c5.rate)),
                      scheme="quantile", k=5,
                      legend_title="Cases per 100,000 residents",
                      fmt="{:,.1f}", legend_anchor=(1.02, 1.0))
    ax.set_title("BAD: “A clear five-level gradient” — five quantile "
                 "classes painted over a 7.2% spread")
    bad_banner(ax)
    caption.path = "case05_bad.png"
    caption(fig, len(c5), int(c5.isna().sum().sum()),
            "Five quantile classes (equal counts per class by construction); "
            "equal-area projection; fictional boundaries, synthetic data.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    geolib.choropleth(ax1, feats, dict(zip(c5.code, c5.rate)),
                      scheme="quantile", k=1,
                      legend_title="Cases per 100,000 residents",
                      fmt="{:,.1f}", legend_anchor=(1.02, 1.0))
    ax1.set_title("One class: the honest map", fontsize=11)
    srt = c5.sort_values("rate")
    ax2.scatter(srt.rate, np.arange(len(srt)), color=BLUE, s=42,
                edgecolor="white", zorder=3)
    ax2.axvline(c5.rate.mean(), color=ORANGE, lw=1.6,
                label=f"mean {c5.rate.mean():.1f}")
    ax2.set_xlim(0, 40)
    ax2.set_xlabel("Cases per 100,000 residents (axis from zero)")
    ax2.set_yticks([])
    ax2.set_title("All 24 rates sit in a 2.3-wide band", fontsize=11)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle("Incidence is essentially flat: 31.1–33.4 per 100,000 "
                 "across all 24 districts", fontweight="bold", x=0.02,
                 ha="left")
    caption.path = "case05_redesign.png"
    caption(fig, len(c5), int(c5.isna().sum().sum()),
            "Single class because the spread (7.2% of the mean) does not "
            "support five; strip plot axis starts at zero.")
    return dict(spread=spread)


# ------------------------------------------------------------------- case 6
def case6(d):
    sa = d["sa"]
    pooled = sa.cases.sum() / sa.population.sum() * 1e5
    u32 = sa[sa.unit == "U32"].iloc[0]
    big = sa[sa.population > 100_000]
    print(f"  pooled={pooled:.2f}; U32={u32.rate:.1f} "
          f"({u32.rate/pooled:.1f}x) from {int(u32.cases)} cases / "
          f"{int(u32.population):,} people; >100k units: {len(big)}, "
          f"rates {big.rate.min():.1f}–{big.rate.max():.1f}")
    srt = sa.sort_values("rate", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    colours = [BAD_RED if u == "U32" else MUTED for u in srt.unit]
    ax.barh(srt.unit, srt.rate, color=colours)
    ax.axvline(pooled, color=INK, lw=1.4, ls="--",
               label=f"pooled rate {pooled:.1f}")
    ax.set_xlabel("Cases per 100,000 residents")
    ax.set_title("BAD: “U32 is a hotspot at 4.7× the national rate”\n"
                 "— 9 cases in 22,000 people, ranked as if it were a fact")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="lower right", fontsize=8)
    bad_banner(ax)
    caption.path = "case06_bad.png"
    caption(fig, len(sa), int(sa.isna().sum().sum()),
            "Bars start at zero; ranking raw small-area rates with no "
            "stability check is the error, not the arithmetic.")

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    fl = geolib.funnel_limits(sa.population, pooled)
    ax.fill_between(fl.population, fl.lo, fl.hi, color=BLUE, alpha=0.15,
                    label="95% Poisson limits")
    ax.plot(fl.population, fl.hi, color=BLUE, lw=1.2)
    ax.plot(fl.population, fl.lo, color=BLUE, lw=1.2)
    ax.axhline(pooled, color=INK, lw=1.4, ls="--",
               label=f"pooled rate {pooled:.1f} per 100,000")
    ax.scatter(sa.population, sa.rate, color=MUTED, s=46,
               edgecolor="white", zorder=3, label="40 units")
    ax.scatter([u32.population], [u32.rate], color=ORANGE, s=110,
               edgecolor="white", zorder=4)
    ax.annotate(f"U32: {u32.rate:.1f} from {int(u32.cases)} cases\n"
                f"in {int(u32.population):,} people — flag for "
                "investigation,\nnot a proven hotspot",
                (u32.population, u32.rate), fontsize=8.5,
                xytext=(12, -6), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Population (log scale)")
    ax.set_ylabel("Cases per 100,000 residents")
    ax.set_ylim(0, 48)
    ax.set_title("Small denominators make wide funnels: only U32 sits "
                 "outside the 95% limits")
    ax.legend(loc="upper right", fontsize=8)
    caption.path = "case06_redesign.png"
    caption(fig, len(sa), int(sa.isna().sum().sum()),
            "Funnel plot; every unit shares one true rate by construction "
            "(DATA_DICTIONARY.md). Suppression rule stated in diagnosis: "
            "do not publish a unit rate alone when expected cases < 5.")
    return dict(pooled=pooled)


# ------------------------------------------------------------------- case 7
def case7(d):
    dh = d["dh"]
    r_dist = dh.income_pc_usd.corr(dh.rate)
    rows = []
    for zone, g in dh.groupby("zone"):
        rows.append(dict(zone=zone, n=len(g),
                         rate=g.cases.sum() / g.population.sum() * 1e5,
                         inc_mean=g.income_pc_usd.mean(),
                         inc_w=np.average(g.income_pc_usd,
                                          weights=g.population)))
    z = pd.DataFrame(rows)
    r_zone_mean = z.inc_mean.corr(z.rate)
    r_zone_w = z.inc_w.corr(z.rate)
    print(f"  r district={r_dist:+.3f}; zone (mean income)={r_zone_mean:+.3f}; "
          f"zone (pop-weighted income)={r_zone_w:+.3f}")
    print(z.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(dh.income_pc_usd, dh.rate, color=BLUE, s=64,
               edgecolor="white", zorder=3)
    for _, row in dh.iterrows():
        ax.annotate(row.code, (row.income_pc_usd, row.rate), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", color=SOFT)
    ax.set_xlabel("District income per head (USD/person/year)")
    ax.set_ylabel("Cases per 100,000 residents")
    ax.set_title(f"BAD: “Income and case rate are only weakly related "
                 f"(r = {r_dist:+.2f})” — at district scale, that is")
    bad_banner(ax)
    caption.path = "case07_bad.png"
    caption(fig, len(dh), int(dh.isna().sum().sum()),
            "24 districts; Pearson r on district aggregates.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    ax1.scatter(dh.income_pc_usd, dh.rate, color=MUTED, s=58,
                edgecolor="white", zorder=3)
    ax1.set_xlabel("Income per head (USD)")
    ax1.set_ylabel("Cases per 100,000 residents")
    ax1.set_title(f"24 districts: r = {r_dist:+.2f}", fontsize=11)
    ax2.scatter(z.inc_mean, z.rate, color=ORANGE, s=110,
                edgecolor="white", zorder=3)
    for _, row in z.iterrows():
        ax2.annotate(row.zone, (row.inc_mean, row.rate), fontsize=9,
                     xytext=(5, 5), textcoords="offset points")
    ax2.set_xlabel("Zone mean income per head (USD)")
    ax2.set_title(f"Same land, 6 zones: r = {r_zone_mean:+.2f} "
                  f"(pop-weighted income: {r_zone_w:+.2f})", fontsize=11)
    fig.suptitle("The correlation is a property of the boundaries "
                 "(MAUP), not just of income and disease",
                 fontweight="bold", x=0.02, ha="left")
    caption.path = "case07_redesign.png"
    caption(fig, len(dh), 0,
            "Zone rate = pooled cases/population×100,000 over its 4 member "
            "districts (districts_coarse.geojson members). Aggregation "
            "choice matters: mean vs population-weighted income changes r.")
    return dict(r_dist=r_dist, r_zone_mean=r_zone_mean, r_zone_w=r_zone_w,
                zones=z)


# ------------------------------------------------------------------- case 8
def case8(d):
    dh, feats = d["dh"], d["feats"]
    check_join(feats, dh, "case 8")
    top5 = dh.nlargest(5, "population")
    land_share = top5.area_km2.sum() / dh.area_km2.sum() * 100
    pop_share = top5.population.sum() / dh.population.sum() * 100
    edges = geolib.breaks(dh.rate, "natural", 5)
    dh = dh.assign(cls=geolib.class_of(dh.rate, edges))
    top2 = dh[dh.cls >= 3]
    print(f"  top-5 populous: {land_share:.1f}% of land, "
          f"{pop_share:.1f}% of population; top-2 rate classes: "
          f"{top2.area_km2.sum()/dh.area_km2.sum()*100:.1f}% of land, "
          f"{top2.population.sum()/dh.population.sum()*100:.1f}% of pop, "
          f"{top2.cases.sum()/dh.cases.sum()*100:.1f}% of cases")

    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    geolib.choropleth(ax, feats, dict(zip(dh.code, dh.rate)),
                      scheme="natural", k=5,
                      legend_title="Cases per 100,000 residents",
                      fmt="{:,.1f}", legend_anchor=(1.02, 1.0))
    ax.set_title("BAD: “This is a rural outbreak — look how much of the "
                 "map is dark”\n— dark land is not dark people")
    bad_banner(ax)
    caption.path = "case08_bad.png"
    caption(fig, len(dh), 0,
            "Rate choropleth, five natural-break classes, equal-area "
            "projection; the rate is right, the ink accounting is not.")

    srt = dh.sort_values("rate", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.6),
                                   gridspec_kw={"width_ratios": [1.1, 1]})
    geolib.choropleth(ax1, feats, dict(zip(dh.code, dh.rate)),
                      scheme="natural", k=5,
                      legend_title="Cases per 100,000 residents",
                      fmt="{:,.1f}", legend_loc="upper center",
                      legend_anchor=(0.5, -0.02))
    ax1.set_title("Where risk is high (rate map)", fontsize=11)
    colours = [ORANGE if c in set(top5.code) else MUTED for c in srt.code]
    ax2.barh([f"{c} {n}" for c, n in zip(srt.code, srt.district)],
             srt.rate, color=colours)
    ax2.set_xlabel("Cases per 100,000 residents (bars from zero)")
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_title("Every district, one bar each —\n"
                  "orange = 5 most populous (59.9% of people, "
                  "12.6% of land)", fontsize=11)
    fig.suptitle("Half the country is a twelfth of the map: pair the "
                 "choropleth with a population-aware chart",
                 fontweight="bold", x=0.02, ha="left")
    caption.path = "case08_redesign.png"
    caption(fig, len(dh), 0,
            "Sorted bars give each district equal ink; population shares "
            "stated in the diagnosis. Equal-area projection; fictional "
            "boundaries, synthetic data.")
    return dict(land_share=land_share, pop_share=pop_share)


# ------------------------------------------------------------------- case 9
def radar_area(v):
    v = np.asarray(v, float)
    n = len(v)
    return 0.5 * np.sin(2 * np.pi / n) * sum(
        v[i] * v[(i + 1) % n] for i in range(n))


def case9(d):
    rp = d["rp"]
    a, b = rp.region_a.values, rp.region_b.values
    areas = np.array([(radar_area(a[list(p)]), radar_area(b[list(p)]))
                      for p in itertools.permutations(range(6))])
    print(f"  means A={a.mean():.2f} B={b.mean():.2f}; file-order areas "
          f"A={radar_area(a):,.0f} B={radar_area(b):,.0f}; over all 720 "
          f"axis orders A area {areas[:,0].min():,.0f}–{areas[:,0].max():,.0f}, "
          f"B {areas[:,1].min():,.0f}–{areas[:,1].max():,.0f}, "
          f"A>B in {(areas[:,0] > areas[:,1]).mean()*100:.0f}% of orders")

    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    fig, ax = plt.subplots(figsize=(7.6, 5.8),
                           subplot_kw={"polar": True})
    for vals, colour, label in [(a, BLUE, "Region A"), (b, ORANGE, "Region B")]:
        v = np.concatenate([vals, vals[:1]])
        th = np.concatenate([angles, angles[:1]])
        ax.plot(th, v, color=colour, lw=2, label=label)
        ax.fill(th, v, color=colour, alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(rp.indicator)
    ax.set_ylim(0, 100)
    ax.set_title("BAD: “Region A is stronger — its profile encloses more "
                 "area”\n— enclosed area depends on the arbitrary axis order",
                 pad=28)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)
    bad_banner(ax)
    caption.path = "case09_bad.png"
    caption(fig, 6, 0,
            "Radar chart, file axis order, both profiles filled; "
            "all six indicators share a 0–100 scale.")

    srt = rp.assign(diff=rp.region_a - rp.region_b) \
            .sort_values("diff", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(srt))
    ax.hlines(y, srt.region_b, srt.region_a, color=MUTED, lw=2, zorder=1)
    ax.scatter(srt.region_a, y, color=BLUE, s=95, zorder=3, label="Region A")
    ax.scatter(srt.region_b, y, color=ORANGE, s=95, marker="s", zorder=3,
               label="Region B")
    ax.axvline(a.mean(), color=BLUE, ls="--", lw=1.2)
    ax.axvline(b.mean(), color=ORANGE, ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i} ({df:+.1f})" for i, df in
                        zip(srt.indicator, srt["diff"])])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Rating (0–100, shared scale; dashed = profile means "
                  f"A {a.mean():.1f}, B {b.mean():.1f})")
    ax.set_title("Neither region is stronger overall (means 62.3 vs 62.0); "
                 "each wins different indicators")
    ax.legend(loc="lower right", fontsize=9)
    caption.path = "case09_redesign.png"
    caption(fig, 6, 0,
            "Dumbbell plot sorted by A−B difference (shown in axis labels); "
            "position on a shared scale replaces enclosed area.")
    return dict(area_a=radar_area(a), area_b=radar_area(b), areas=areas)


# ------------------------------------------------------------ diagnosis PDF
DIAGNOSES = [
    dict(n=1, title="Population and healthcare access are unrelated",
         claim="“Population and healthcare access are unrelated — the large "
               "countries are spread right across the range.”",
         conclusion="The invited conclusion is that country size has no "
                    "relationship with healthcare access, because the few "
                    "enormous bubbles sit at several heights. Decoy: “the "
                    "log x-axis is distorting things.” It does not hold: "
                    "GDP spans $283–$120,219 (425×), so a log axis is the "
                    "honest choice, and re-plotting on a linear axis does "
                    "not change which bubbles dominate — the size channel "
                    "does that on either axis.",
         mechanism="Channel: mark AREA. The recipe s=pop_m**2 makes area "
                   "proportional to population squared. Population spans "
                   "589× (0.6–353.4M), so drawn area spans 589² = 346,921× "
                   "and diameter 589×, where an honest area encoding would "
                   "give area 589× and diameter only 24×. Two countries "
                   "(Wessant 353M, Vornath 238M) cover the plot and 9 "
                   "countries under 2.0M shrink below 4 pt², so the reader "
                   "judges ‘spread’ from two marks. Anchor flag: TASKS.md "
                   "says the largest mark is ‘589× the area’ of the smallest "
                   "and 9 countries are under one point; computed values "
                   "are 346,921× area (589× diameter) and only 3 countries "
                   "under 1 pt². The brief conflates diameter with area — "
                   "the mechanism is worse than stated, not better.",
         redesign="Area proportional to population with a declared floor "
                  "(sizes=(24,950), justified in Part B1), hue+shape for "
                  "region, a size legend in real people (1M/10M/50M/353M), "
                  "and direct labels. Now all 60 countries are visible: "
                  "access rises with GDP, while r(population, access) = "
                  "+0.21 (log population +0.27) — weak, and honestly so."),
    dict(n=2, title="The outbreak is concentrated in three districts",
         claim="“The outbreak is concentrated in the three districts around "
               "the capital.”",
         conclusion="The invited conclusion is that D17, D13 and D09 are the "
                    "outbreak’s hotspots and should get the response. "
                    "Decoy: “the natural-breaks classes are hiding the "
                    "pattern.” They are not: any five-class scheme on raw "
                    "counts puts the same populous districts on top, because "
                    "the variable itself is wrong for a risk claim.",
         mechanism="Boundary/denominator: a choropleth of a raw COUNT. "
                   "r(cases, population) = +0.986 across the 24 districts, "
                   "so the ‘outbreak map’ is a population map; "
                   "r(rate, population) = −0.000. The top three by count "
                   "(D17, D13, D09; 6.3–11.0M people) and the top three by "
                   "rate (D19, D20, D21; 1.81M, 1.34M and 1.08M people) share ZERO districts. Total "
                   "30,564 cases in 57,857,000 people (pooled 52.8 per "
                   "100,000) checks out exactly.",
         redesign="Same map, normalized: cases per 100,000 residents in the "
                  "legend title, five natural-break classes with breaks "
                  "printed, equal-area projection. The dark districts move "
                  "to the small northern districts D19 (76.5), D20 (74.2) "
                  "and D21 (68.8) per 100,000."),
    dict(n=3, title="GDP per capita barely varies",
         claim="“GDP per capita barely varies across the sample.”",
         conclusion="The invited conclusion is that these 60 countries are "
                    "economically similar, because the GDP axis is a flat "
                    "band along the bottom. Decoy: “the countries really "
                    "are similar and Aldonia is a data error.” Aldonia "
                    "($120,219, 9.2× the second largest, $13,009) is a "
                    "real kind of country (a rich microstate pattern), and "
                    "even without it GDP spans $283–$13,009, a 46× range.",
         mechanism="Scaling decision inside the same chart type. Min–max "
                   "scaling divides by (max−min) = $119,936, so 58 of 60 "
                   "countries fall below 0.10 and the median sits at 0.017 "
                   "— both anchors reproduce exactly. The axis is not "
                   "showing ‘little variation’; it is showing one outlier "
                   "renting 90% of the axis.",
         redesign="Same parallel coordinates plot, one decision changed: "
                  "log10(GDP per capita) before min–max scaling (GDP "
                  "differences are multiplicative), Andara brushed. The "
                  "425× spread and the ordering of countries become "
                  "readable; the transform is declared on the figure."),
    dict(n=4, title="Healthcare access and case rate are unrelated",
         claim="“Healthcare access and case rate are unrelated — there is "
               "no crossing pattern between them.”",
         conclusion="The invited conclusion is that access buys nothing "
                    "against incidence. Decoy: “parallel coordinates just "
                    "cannot show correlation.” They can — between ADJACENT "
                    "axes, where a negative correlation draws an X-shaped "
                    "waist. The recipe placed the pair three axes apart, "
                    "with urban_pct and median_age between them, where no "
                    "crossing pattern can be read.",
         mechanism="Axis ORDER. r(healthcare_access, cases_per_100k) = "
                   "−0.799, the strongest pair in the file, but file order "
                   "(gdp, access, urban, age, cases) separates them. The "
                   "greedy |r| chain (slide 24) is access → cases → urban "
                   "→ median age → GDP, putting the strongest relationship "
                   "where the eye can see it. Note: geolib.corr_chain() "
                   "crashes in this environment (read-only corr matrix); "
                   "the identical greedy rule was implemented locally and "
                   "reproduces the brief’s chain exactly.",
         redesign="Same chart, computed axis order, percentile-rank scaling "
                  "(declared; immune to the GDP outlier), Fenwick brushed "
                  "against grey. The access→cases X and the cases→urban "
                  "crossing (r = −0.62) are immediately visible."),
    dict(n=5, title="A clear five-level gradient in incidence",
         claim="“There is a clear five-level gradient in incidence across "
               "the federation.”",
         conclusion="The invited conclusion is that some districts are "
                    "genuinely five steps worse than others and resources "
                    "should follow the shading. Decoy: “the colours are "
                    "bad / not colour-blind safe.” The ramp is a sequential "
                    "blue and is fine; recolouring it changes nothing, "
                    "because the lie is in the classification, not the hue.",
         mechanism="Classification over a flat distribution. Rates run "
                   "31.07–33.40 per 100,000 — a spread of 2.33, just 7.2% "
                   "of the mean (32.25); both anchors reproduce. Five "
                   "QUANTILE classes force ~5 districts into each shade "
                   "whatever the spread, so adjacent classes differ by "
                   "fractions of a case per 100,000 yet get a full colour "
                   "step. Classification cannot tell you whether a pattern "
                   "exists; only the spread can.",
         redesign="One class on the map plus a strip plot of all 24 rates "
                  "on an axis from zero, with the mean marked. The honest "
                  "finding is flatness: no district stands out, and any "
                  "gradient story would be invented by the legend."),
    dict(n=6, title="Unit U32 is a hotspot at nearly five times the rate",
         claim="“Unit U32 is a hotspot — it is running at nearly five times "
               "the national rate.”",
         conclusion="The invited conclusion is that U32 needs an emergency "
                    "response. Decoy: “the rate arithmetic is wrong.” It "
                    "is not: 9/22,000×100,000 = 40.9, and the pooled rate "
                    "is 8.72, so 4.7× is arithmetically exact. The error "
                    "is treating a 9-case rate as a measured fact.",
         mechanism="Small denominator. Every one of the 40 units shares "
                   "the SAME true rate by construction. The 10 units over "
                   "100,000 people all read 5.5–12.0 per 100,000, while "
                   "the extremes are all tiny units — exactly the funnel "
                   "shape Poisson noise makes. U32’s 95% funnel limit is "
                   "21.1; it is the only unit of 40 outside the limits, "
                   "which flags it for investigation, not proof of a "
                   "hotspot (Part B5). Publishing ‘4.7×’ with no stability "
                   "check is the failure.",
         redesign="Funnel plot: rate against population (log scale) with "
                  "95% Poisson limits around the pooled rate. Suppression "
                  "rule: do not publish a unit’s rate on its own when its "
                  "expected count is under 5 cases — aggregate it up or "
                  "show it inside the funnel with its denominator. U32 "
                  "(expected ≈1.9 cases) would be aggregated/flagged, "
                  "not headlined."),
    dict(n=7, title="Income and case rate are only weakly related",
         claim="“District income and case rate are only weakly related — "
               "r is about −0.31.”",
         conclusion="The invited conclusion is that income barely matters "
                    "for incidence, so income-targeted intervention is "
                    "pointless. Decoy: “Pearson r is the wrong statistic / "
                    "an outlier is dragging it.” The district scatter shows "
                    "no single leverage point that explains the weakness; "
                    "the same Pearson r on the same land aggregated "
                    "differently gives a different answer, which is the "
                    "tell.",
         mechanism="The Modifiable Areal Unit Problem (MAUP): the "
                   "correlation is a property of the boundaries. Across "
                   "24 districts r = −0.308 (anchor reproduces). Aggregate "
                   "the identical districts into the 6 coarse zones "
                   "(pooled rate per zone) and r = −0.889 using zone mean "
                   "income — the brief’s figure — or −0.746 using "
                   "population-weighted income, so even the aggregation "
                   "convention moves the number. Neither scale is ‘the’ "
                   "truth; quoting one without its scale is the lie. The "
                   "alt-boundary file cannot be re-correlated because no "
                   "unit-level data ship for A01–A24 — stated, not hidden.",
         redesign="Both scales side by side, each labelled with its n and "
                  "r, plus the weighted-income sensitivity. The honest "
                  "claim is scale-conditional: weak between districts, "
                  "strong between zones — and an ecological correlation "
                  "either way, not evidence about individuals."),
    dict(n=8, title="This is a rural outbreak — look how much map is dark",
         claim="“This is a rural outbreak — look how much of the map is "
               "dark.”",
         conclusion="The invited conclusion is that most of the affected "
                    "population is rural, because most of the dark ink is "
                    "in large rural districts. Decoy: “the rate should "
                    "have been normalized.” It already is — this is a "
                    "correct rate choropleth, which is what makes the case "
                    "dangerous. The denominator is right; the ink "
                    "accounting is wrong.",
         mechanism="Land area read as people. The five most populous "
                   "districts hold 59.9% of the population on 12.6% of the "
                   "land (anchors reproduce: 12.59% / 59.88%), so a "
                   "choropleth gives most of the country a twelfth of the "
                   "ink. The top two rate classes cover 31.2% of the land "
                   "but only 26.5% of the population (33.0% of cases). "
                   "‘How much map is dark’ answers a geography question, "
                   "not an epidemiology one.",
         redesign="Keep the rate map for WHERE risk is high, and pair it "
                  "with a sorted bar chart (bars from zero, one bar per "
                  "district, the five most populous highlighted) for WHO "
                  "is affected. No recolouring fixes area-as-people; a "
                  "second chart does."),
    dict(n=9, title="Region A is stronger — its profile encloses more area",
         claim="“Region A is the stronger of the two — its profile encloses "
               "visibly more area.”",
         conclusion="The invited conclusion is that Region A outperforms "
                    "Region B overall. Decoy: “Region A really is better "
                    "on the important indicators.” Nothing in the file "
                    "weights the indicators, and on the unweighted means A "
                    "leads by 0.33 points (62.3 vs 62.0 on 0–100) — noise, "
                    "not strength.",
         mechanism="Enclosed area in a radar chart is a function of axis "
                   "ORDER, because area sums products of neighbouring "
                   "axes. In file order the areas are 9,933 (A) vs 9,433 "
                   "(B) — anchors reproduce — but over all 720 orders A’s "
                   "area ranges 9,366–10,443 and B’s 8,564–10,555, and A "
                   "only ‘wins’ in 65% of orders. Reordering the same six "
                   "numbers can reverse the verdict; angle/area is also "
                   "the worst-read channel in the Week 2 ranking.",
         redesign="Dumbbell plot on the shared 0–100 scale, sorted by "
                  "A−B difference, with both means dashed. Position "
                  "replaces area: A wins funding (+35.5) and equipment "
                  "(+15.3), B wins coverage (−42.7) and training (−8.9); "
                  "overall it is a tie."),
]


def build_pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
    from reportlab.lib import colors

    styles = {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17,
                                leading=21, textColor=colors.HexColor(INK)),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=12.5,
                            leading=15, spaceBefore=4, spaceAfter=4,
                            textColor=colors.HexColor(INK)),
        "body": ParagraphStyle("b", fontName="Helvetica", fontSize=9.8,
                               leading=13.6, alignment=TA_LEFT, spaceAfter=5),
        "small": ParagraphStyle("s", fontName="Helvetica", fontSize=8.5,
                                leading=11.5, textColor=colors.HexColor(SOFT)),
    }
    story = [Paragraph("Week 5 Part A — Nine charts taken apart", styles["title"]),
             Paragraph("Mohammad Usman Ghani (DS_001) · Multivariate Data &amp; "
                       "Geospatial Visualization · Each case: faithful BAD "
                       "rebuild (left), honest redesign (right), then the "
                       "conclusion and decoy, the mechanism with its number, "
                       "and the redesign rationale. All course data are "
                       "synthetic, generated for CDB601220; places are "
                       "fictional. Source: https://github.com/UsmarHaider/"
                       "data-visualization. Figures generated by "
                       "partA_charts.py at 300 dpi.", styles["body"]),
             Paragraph("Anchor audit: every TASKS.md self-check reproduced "
                       "exactly except Case 1, where the brief’s ‘589× the "
                       "area / 9 countries under one point’ is arithmetically "
                       "the diameter ratio; computed area ratio is 346,921× "
                       "with 3 countries under 1 pt². Flagged in Case 1 "
                       "rather than reproduced.", styles["body"])]
    for diag in DIAGNOSES:
        n = diag["n"]
        story.append(PageBreak())
        story.append(Paragraph(f"Case {n} — {diag['title']}", styles["h"]))
        story.append(Paragraph(f"<b>Published claim.</b> {diag['claim']}",
                               styles["body"]))
        imgs = []
        for kind in ("bad", "redesign"):
            p = FIGDIR / f"case{n:02d}_{kind}.png"
            from PIL import Image as PILImage
            with PILImage.open(p) as im:
                w, h = im.size
            width = 88 * mm
            imgs.append(Image(str(p), width=width, height=width * h / w))
        t = Table([[imgs[0], imgs[1]]], colWidths=[90 * mm, 90 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 2),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
        story.append(t)
        story.append(Spacer(1, 3 * mm))
        for label, key in [("Conclusion and decoy", "conclusion"),
                           ("Mechanism", "mechanism"),
                           ("Redesign", "redesign")]:
            story.append(Paragraph(f"<b>{label}.</b> {diag[key]}",
                                   styles["body"]))
    out = SCRIPT_DIR / "partA_diagnosis.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=14 * mm,
                      rightMargin=14 * mm, topMargin=14 * mm,
                      bottomMargin=14 * mm,
                      title="Week 5 Part A diagnosis — DS_001",
                      author="Mohammad Usman Ghani (DS_001)").build(story)
    print(f"  wrote {out.name}")


def main():
    d = load()
    print(f"Data: {DATA}")
    case1(d); case2(d); case3(d); case4(d); case5(d)
    case6(d); case7(d); case8(d); case9(d)
    build_pdf()
    print("Part A done: 9 BAD rebuilds + 9 redesigns in partA_figures/, "
          "partA_diagnosis.pdf assembled.")


if __name__ == "__main__":
    main()
