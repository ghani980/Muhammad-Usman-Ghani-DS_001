#!/usr/bin/env python3
"""
Week 5 Part B — the five channel/spatial decisions, computed.
Mohammad Usman Ghani (DS_001). All course data are synthetic (CDB601220);
source https://github.com/UsmarHaider/data-visualization.
Prints every answer and saves the same text to partB_output.txt next to this
script, plus partB_overplotting.png and partB_funnel.png (300 dpi).
Data: $DV_DATA_DIR/week5/assignments/data, ./data, or
../../source/week5/assignments/data relative to this script.
"""
from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week5" / "assignments" / "data")
    candidates += [SCRIPT_DIR / "data",
                   SCRIPT_DIR / ".." / ".." / "source" / "week5"
                   / "assignments" / "data"]
    for c in candidates:
        if (c / "health_indicators.csv").exists():
            return c.resolve()
    raise SystemExit(
        "ERROR: Week 5 course data not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". Set DV_DATA_DIR to a checkout of "
          "https://github.com/UsmarHaider/data-visualization "
          "(data at $DV_DATA_DIR/week5/assignments/data) or use ./data.")


DATA = find_data_dir()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geolib
from vizlib import PALETTE, save_fig, style_defaults

style_defaults()
BLUE, ORANGE, GREEN = PALETTE["series"]
MUTED, SOFT, INK = PALETTE["muted"], PALETTE["ink_soft"], PALETTE["ink"]
SRC = ("Source: synthetic CDB601220 Week 5 course data (fictional places), "
       "https://github.com/UsmarHaider/data-visualization")
NUMCOLS = ["gdp_pc", "healthcare_access", "urban_pct", "median_age",
           "cases_per_100k"]

LINES: list[str] = []


def out(text=""):
    print(text)
    LINES.append(text)


def save(fig, name, note):
    wrapped = "\n".join(textwrap.wrap(note, width=118))
    save_fig(fig, SCRIPT_DIR / name, note=wrapped)
    plt.close(fig)
    out(f"[figure] {name} (300 dpi)")


def q1_size_range(hi):
    out("=" * 72)
    out("B1 · THE SIZE RANGE (for Part D1)")
    out("=" * 72)
    lo, hi_pt = 24.0, 950.0
    pmin, pmax = hi.pop_m.min(), hi.pop_m.max()
    out(f"Population spans {pmin}M to {pmax}M = {pmax/pmin:.0f}x. "
        f"n={len(hi)}, missing={int(hi.isna().sum().sum())}.")
    out(f"Chosen sizes=(lo, hi) = ({lo:.0f}, {hi_pt:.0f}) pt^2, mapped as")
    out(f"  s(pop) = lo + (hi-lo) * (pop - {pmin}) / ({pmax} - {pmin})")
    out("i.e. the AREA in points^2 (what ax.scatter's s= means) grows "
        "linearly with population above a declared floor; the radius "
        "therefore grows as the square root. That is area encoding, "
        "not radius encoding (contrast Case 1, s=pop**2).")
    out(f"Smallest mark: {lo:.0f} pt^2 = {2*np.sqrt(lo/np.pi):.1f} pt "
        "diameter — still readable and clickable at 300 dpi; a purely "
        f"proportional scale capped at {hi_pt:.0f} pt^2 would give the "
        f"smallest country {hi_pt*pmin/pmax:.1f} pt^2 "
        f"({2*np.sqrt(hi_pt*pmin/pmax/np.pi):.1f} pt across), effectively "
        "invisible.")
    out(f"Largest mark: {hi_pt:.0f} pt^2 = {2*np.sqrt(hi_pt/np.pi):.1f} pt "
        "diameter — large enough to read as 'the giant' without covering "
        "its neighbours the way Case 1's 124,892 pt^2 bubble does.")
    out(f"Implied DIAMETER ratio: sqrt({hi_pt:.0f}/{lo:.0f}) = "
        f"{np.sqrt(hi_pt/lo):.2f}x. Implied AREA ratio: "
        f"{hi_pt/lo:.1f}x, against a true population ratio of "
        f"{pmax/pmin:.0f}x (honest diameter ratio "
        f"{np.sqrt(pmax/pmin):.1f}x).")
    out("Honest cost, declared: the floor compresses the ratio so small "
        "countries stay visible; the size legend therefore shows REAL "
        "values (1M, 10M, 50M, 353.4M) drawn through the same mapping, "
        "so a reader can still convert area back into people. Anyone "
        "needing exact ratios should read the labels/table, not the ink.")
    return lo, hi_pt


def q2_overplotting():
    out()
    out("=" * 72)
    out("B2 · OVERPLOTTING (scatter_dense.csv, 9,000 points)")
    out("=" * 72)
    sd = pd.read_csv(DATA / "scatter_dense.csv")
    in_box = sd.x.between(2.6, 3.6) & sd.y.between(2.5, 3.5)
    out(f"n={len(sd)}, missing={int(sd.isna().sum().sum())}. Ground truth: "
        f"{int(in_box.sum())} points fall in the 1x1 box around the "
        "800-point cluster centre (3.1, 3.0); the main cloud is centred "
        "near (0, 0). Declared parameters: alpha=0.08 (transparent panel), "
        "hexbin gridsize=30, KDE = scipy gaussian_kde, Scott bandwidth, "
        "100x100 grid.")
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.6), sharex=True,
                            sharey=True)
    ax = axs[0, 0]
    ax.scatter(sd.x, sd.y, s=6, color=BLUE, alpha=1.0, linewidths=0)
    ax.set_title("(a) Opaque (alpha=1): cluster visible as a blob,\n"
                 "but density inside it is saturated flat", fontsize=10)
    ax = axs[0, 1]
    ax.scatter(sd.x, sd.y, s=6, color=BLUE, alpha=0.08, linewidths=0)
    ax.set_title("(b) Transparent (alpha=0.08): cluster visible AND\n"
                 "its density gradation is readable", fontsize=10)
    ax = axs[1, 0]
    hb = ax.hexbin(sd.x, sd.y, gridsize=30, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Points per hexagon")
    ax.set_title("(c) Hexbin (gridsize=30): cluster is a clear\n"
                 "secondary density peak with counts", fontsize=10)
    ax = axs[1, 1]
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(np.vstack([sd.x, sd.y]))
    gx, gy = np.meshgrid(np.linspace(-3.6, 4.2, 100),
                         np.linspace(-3.9, 4.3, 100))
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    cf = ax.contourf(gx, gy, dens, levels=12, cmap="Blues")
    fig.colorbar(cf, ax=ax, label="Estimated density")
    ax.set_title("(d) 2-D KDE (Scott bw): secondary peak visible,\n"
                 "but smoothed — bandwidth is an opinion", fontsize=10)
    for ax in axs.ravel():
        ax.plot([3.1], [3.0], marker="+", color=ORANGE, markersize=14,
                markeredgewidth=2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("The 800-point cluster at (3.1, 3.0) survives every "
                 "treatment except as flat saturation when opaque",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "partB_overplotting.png",
         f"n={len(sd)}; missing=0. Orange + marks (3.1, 3.0). {SRC}")
    # Quantitative support: hexbin cell counts near cluster vs main cloud.
    counts, xedges, yedges = np.histogram2d(sd.x, sd.y, bins=30)
    ci = np.argmin(np.abs((xedges[:-1] + xedges[1:]) / 2 - 3.1))
    cj = np.argmin(np.abs((yedges[:-1] + yedges[1:]) / 2 - 3.0))
    out(f"Visibility verdicts: (a) opaque — cluster VISIBLE as a separate "
        f"blob but its internal density is unreadable (every overlap is "
        f"the same ink); (b) transparent alpha=0.08 — VISIBLE with "
        f"gradation; (c) hexbin gridsize=30 — VISIBLE, quantified "
        f"(histogram cell at the cluster centre holds "
        f"{int(counts[ci, cj])} points vs a maximum cell of "
        f"{int(counts.max())} in the main cloud); (d) KDE — VISIBLE as a "
        "secondary peak, smoothed by the bandwidth.")
    out("Publish: the hexbin. It counts rather than estimates, the "
        "colourbar is in real points, and gridsize=30 is declared. "
        "Transparency is the fallback if individual points must remain "
        "identifiable; opaque is not a neutral default, it is a decision "
        "to hide density.")


def q3_scaling_pca(hi):
    out()
    out("=" * 72)
    out("B3 · SCALING AND DIMENSION REDUCTION")
    out("=" * 72)
    out(f"gdp_pc: min ${hi.gdp_pc.min():,}, median "
        f"${hi.gdp_pc.median():,.0f}, max ${hi.gdp_pc.max():,} "
        f"(Aldonia, {hi.gdp_pc.max()/hi.gdp_pc.nlargest(2).iloc[1]:.1f}x "
        "the second largest). What each scaling does to that axis:")
    for how, label in [("minmax", "min-max"), ("zscore", "z-score"),
                       ("rank", "percentile rank")]:
        s = geolib.scale_frame(hi, NUMCOLS, how)["gdp_pc"]
        out(f"  {label:16s} range [{s.min():.3f}, {s.max():.3f}], "
            f"median {s.median():.3f}, IQR "
            f"[{s.quantile(0.25):.3f}, {s.quantile(0.75):.3f}] "
            f"(width {s.quantile(0.75)-s.quantile(0.25):.3f}), "
            f"share below 0.10 of the axis span: "
            f"{(s < s.min() + 0.10*(s.max()-s.min())).mean()*100:.0f}%")
    out("Reading: min-max crushes 58/60 countries below 0.10 (median "
        "0.017) — one outlier rents the axis. Z-score keeps relative gaps "
        "but Aldonia sits at z=+7.50 while the middle half spans only "
        "0.22 z-units. Percentile rank spreads countries evenly "
        "(IQR width 0.49) and is outlier-immune, at the cost of throwing "
        "away gap sizes: $283→$1,500 and $10,000→$120,219 become similar "
        "steps. Part D2 therefore uses rank, declared on the figure.")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(hi[NUMCOLS])
    pca = PCA().fit(X)
    ev = pca.explained_variance_ratio_
    out(f"PCA on the five standardised columns: explained variance "
        f"PC1={ev[0]*100:.1f}%, PC2={ev[1]*100:.1f}%, "
        f"PC3={ev[2]*100:.1f}%, PC4={ev[3]*100:.1f}%, PC5={ev[4]*100:.1f}%.")
    out(f"First two components together: {(ev[0]+ev[1])*100:.1f}%. A "
        f"two-axis picture of this dataset is therefore missing "
        f"{(1-ev[0]-ev[1])*100:.1f}% of the variance — usable as a map, "
        "not as a summary. (Caveat: standardising raw gdp_pc lets "
        "Aldonia dominate PC2; log GDP would change the loadings, which "
        "is itself a scaling decision.)")
    out("PC1 loadings: " + ", ".join(
        f"{c} {v:+.2f}" for c, v in zip(NUMCOLS, pca.components_[0])))
    out("PC2 loadings: " + ", ".join(
        f"{c} {v:+.2f}" for c, v in zip(NUMCOLS, pca.components_[1])))


def q4_projection():
    out()
    out("=" * 72)
    out("B4 · PROJECT BEFORE YOU MEASURE")
    out("=" * 72)
    feats = geolib.read_geojson(DATA / "districts.geojson")
    rows = []
    for f in feats:
        ring = f["ring"]
        sph = geolib.polygon_area_km2(ring)
        x = np.array([p[0] for p in ring])
        y = np.array([p[1] for p in ring])
        deg2 = abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2)
        rows.append(dict(code=f["code"], sph_km2=sph, deg2=deg2,
                         lat=float(np.mean(y))))
    pr = pd.DataFrame(rows)
    pr["share_sph"] = pr.sph_km2 / pr.sph_km2.sum() * 100
    pr["share_deg"] = pr.deg2 / pr.deg2.sum() * 100
    pr["distortion_pp"] = pr.share_deg - pr.share_sph
    north = pr.nlargest(4, "lat")
    worst = pr.loc[pr.distortion_pp.abs().idxmax()]
    out(f"24 districts; spherical total {pr.sph_km2.sum():,.0f} km2. "
        f"Four northernmost by mean latitude: {', '.join(north.code)}.")
    out(f"Their share of total area: spherical (correct) "
        f"{north.share_sph.sum():.2f}% vs raw-degree shoelace "
        f"{north.share_deg.sum():.2f}% — degree arithmetic overstates the "
        f"north by {north.share_deg.sum()-north.share_sph.sum():+.2f} "
        "percentage points, because a degree of longitude shrinks "
        "towards the pole while the shoelace formula pretends it does not.")
    out(f"Most distorted single district: {worst.code} "
        f"(mean lat {worst.lat:.1f}N): true share {worst.share_sph:.2f}% "
        f"vs degree share {worst.share_deg:.2f}% "
        f"({worst.distortion_pp:+.2f} pp). Southern districts are "
        "understated, northern overstated, monotonically with latitude.")
    lat_s, lat_n = pr.lat.min(), pr.lat.max()
    infl_s = 1 / np.cos(np.radians(lat_s))
    infl_n = 1 / np.cos(np.radians(lat_n))
    out(f"Mercator area inflation sec(latitude): {infl_s:.3f}x at the "
        f"southern edge ({lat_s:.1f}N) rising to {infl_n:.3f}x at the "
        f"northern edge ({lat_n:.1f}N) — the north is inflated "
        f"{(infl_n/infl_s-1)*100:.1f}% more than the south.")
    out("Why slide 34 insists on equal-area for a choropleth, in one "
        "sentence: on a choropleth the coloured AREA is the encoding "
        "channel, so a projection that inflates northern districts by "
        "an extra ~10% is not distorting the background, it is falsifying "
        "the data ink itself.")


def q5_funnel():
    out()
    out("=" * 72)
    out("B5 · SMALL-AREA STABILITY (smallarea_cases.csv)")
    out("=" * 72)
    sa = pd.read_csv(DATA / "smallarea_cases.csv")
    sa["rate"] = sa.cases / sa.population * 1e5
    pooled = sa.cases.sum() / sa.population.sum() * 1e5
    lam = pooled / 1e5 * sa.population
    sa["lo"] = np.maximum((lam - 1.96 * np.sqrt(lam)) / sa.population * 1e5, 0)
    sa["hi"] = (lam + 1.96 * np.sqrt(lam)) / sa.population * 1e5
    outside = sa[(sa.rate < sa.lo) | (sa.rate > sa.hi)]
    out(f"n={len(sa)} units, missing={int(sa.isna().sum().sum())}; pooled "
        f"rate {pooled:.2f} per 100,000 "
        f"({int(sa.cases.sum())} cases / {int(sa.population.sum()):,} "
        "people). Every unit shares one true rate by construction.")
    out(f"Units outside the 95% Poisson funnel limits: {len(outside)} of "
        f"40" + (": " + ", ".join(
            f"{r.unit} ({r.rate:.1f} per 100,000, limit {r.hi:.1f}, "
            f"{int(r.cases)} cases in {int(r.population):,} people)"
            for r in outside.itertuples()) if len(outside) else "."))
    from scipy.stats import poisson
    u32 = sa[sa.unit == "U32"].iloc[0]
    lam32 = pooled / 1e5 * u32.population
    p = 1 - poisson.cdf(u32.cases - 1, lam32)
    out(f"For U32 the expected count at the pooled rate is {lam32:.2f} "
        f"cases; P(>= {int(u32.cases)} cases) = {p:.4f} under Poisson "
        "noise. With 40 units scanned, ~2 are expected outside 95% "
        "limits by chance alone; finding exactly 1 is consistent with "
        "pure noise plus one unit worth investigating.")
    out("What it tells you about the Case 6 map: the ranking is mostly a "
        "ranking of denominators. The funnel, not the league table, is "
        "the honest picture — and U32 gets flagged for investigation and "
        "aggregation, not headlined as a 4.7x hotspot.")
    # Minimum population to distinguish 9 from 18 per 100,000.
    # Criterion A (funnel exceedance): upper 95% limit around 9 < 18.
    # lam + 1.96 sqrt(lam) = 2 lam  =>  sqrt(lam) = 1.96, lam = 3.84.
    lam_a = 1.96 ** 2
    pop_a = lam_a / 9 * 1e5
    # Criterion B (non-overlapping 95% intervals around both rates).
    lam_b = (1.96 * (1 + np.sqrt(2))) ** 2
    pop_b = lam_b / 9 * 1e5
    out(f"Minimum population to distinguish 9 from 18 per 100,000: "
        f"by the funnel criterion (upper 95% limit around 9 falls below "
        f"18) you need an expected count above {lam_a:.2f} cases, i.e. "
        f"population > {pop_a:,.0f}. By the stricter criterion that the "
        f"two 95% intervals do not overlap at all, expected count > "
        f"{lam_b:.1f}, i.e. population > {pop_b:,.0f}. U32's 22,000 "
        "people meet neither — its rate cannot distinguish 9 from 18, "
        "let alone prove 40.9.")
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    fl = geolib.funnel_limits(sa.population, pooled)
    ax.fill_between(fl.population, fl.lo, fl.hi, color=BLUE, alpha=0.15,
                    label="95% Poisson limits")
    ax.plot(fl.population, fl.hi, color=BLUE, lw=1.2)
    ax.plot(fl.population, fl.lo, color=BLUE, lw=1.2)
    ax.axhline(pooled, color=INK, lw=1.4, ls="--",
               label=f"pooled rate {pooled:.1f} per 100,000")
    inside = sa[~sa.unit.isin(outside.unit)]
    ax.scatter(inside.population, inside.rate, color=MUTED, s=46,
               edgecolor="white", zorder=3, label="inside limits (39)")
    ax.scatter(outside.population, outside.rate, color=ORANGE, s=110,
               edgecolor="white", zorder=4, label="outside limits (1: U32)")
    ax.annotate("U32: 40.9 from 9 cases\nin 22,000 people",
                (u32.population, u32.rate), fontsize=8.5,
                xytext=(12, -4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Population (log scale)")
    ax.set_ylabel("Cases per 100,000 residents")
    ax.set_ylim(0, 48)
    ax.set_title("One unit in forty falls outside the funnel — the Case 6 "
                 "‘hotspot’ is a denominator")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "partB_funnel.png",
         f"n={len(sa)} units; missing=0; pooled rate {pooled:.2f} per "
         f"100,000. {SRC}")


def main():
    out("Week 5 Part B — five decisions, computed")
    out("Mohammad Usman Ghani (DS_001). All data synthetic (CDB601220), "
        "fictional places.")
    out("Data directory: resolved via $DV_DATA_DIR / ./data / ../../source/week5/assignments/data")
    hi = pd.read_csv(DATA / "health_indicators.csv")
    q1_size_range(hi)
    q2_overplotting()
    q3_scaling_pca(hi)
    q4_projection()
    q5_funnel()
    (SCRIPT_DIR / "partB_output.txt").write_text("\n".join(LINES) + "\n")
    print("\n[saved] partB_output.txt")


if __name__ == "__main__":
    main()
