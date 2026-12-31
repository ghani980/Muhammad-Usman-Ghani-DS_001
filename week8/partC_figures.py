"""Week 8 Task C — four EDA figures, reversal drawn, map normalised.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads clean/
(Part A) and regions.geojson (raw, read-only); writes partC_1.png ..
partC_4.png at 300 dpi next to this script, from any working directory.
Seed 0 stated; no randomness except fixed-seed jitter in Fig. 1 box strip
(not used — box only, so fully deterministic).
Chart rules: finding titles, zero baselines on bars, no dual axes,
Okabe-Ito palette checked with vizlib.cvd_report/worst_pair, identity
never by colour alone (markers + direct labels), n/missing declared,
source note on every figure, fig/ax methods only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edalib  # noqa: E402
import geolib  # noqa: E402
import vizlib  # noqa: E402
from vizlib import PALETTE, MARKERS, save_fig, style_defaults  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"
SEED = 0
SOURCE = ("Source: synthetic CDB601220 Week 8 screening panel / district "
          "register, cleaned in Part A. ")
CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
          "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
          "potassium_mmol"]


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week8" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week8" / "assignments" / "data"]
    for c in candidates:
        if (c / "regions.geojson").exists():
            return c.resolve()
    raise SystemExit("Raw Week 8 data not found; set $DV_DATA_DIR or fetch "
                     f"week8/assignments/data from {REPO_URL}.")


def caption(fig, text: str) -> None:
    fig.text(0.01, 0.005, text, fontsize=8.5, style="italic",
             color=PALETTE["ink"], ha="left", va="bottom", wrap=True)


def main() -> None:
    style_defaults()
    for name in ["clean/screening_panel.csv", "clean/district_health.csv"]:
        if not (HERE / name).exists():
            raise SystemExit(f"{name} missing — run partA_process.py first.")
    df = pd.read_csv(HERE / "clean" / "screening_panel.csv")
    dist = pd.read_csv(HERE / "clean" / "district_health.csv")
    feats = geolib.read_geojson(find_data_dir() / "regions.geojson")

    print("Palette CVD check (vizlib.cvd_report / worst_pair):")
    vizlib.cvd_report(PALETTE["series"])
    for kind in [None, "deutan", "protan", "tritan"]:
        d = vizlib.worst_pair(PALETTE["series"], kind)[-1]
        print(f"  worst pair {kind or 'normal'}: dE {d:.1f} "
              f"({vizlib.verdict(d)}); markers + labels also used")

    # ------------------------------------------------ Fig 1 distribution
    crp = df.crp_mgl.dropna()
    fences = edalib.outlier_fences(crp)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2),
                             gridspec_kw={"height_ratios": [3, 1],
                                          "width_ratios": [1.55, 1],
                                          "hspace": 0.55, "wspace": 0.28})
    ax, axb = axes[0, 0], axes[1, 0]
    bins = np.arange(0, 45, 1.0)  # declared: 1 mg/L bins
    ax.hist(crp, bins=bins, color=PALETTE["series"][0], edgecolor="white",
            linewidth=0.4)
    # What the bin choice hides: same data, 4 mg/L bins, as an outline
    coarse, edges = np.histogram(crp, bins=np.arange(0, 48, 4.0))
    ax.step(edges[:-1], coarse / 4.0, where="post",
            color=PALETTE["series"][1], lw=1.6,
            label="same data, 4 mg/L bins (scaled to per-1 mg/L)")
    ax.axvline(crp.median(), color=PALETTE["series"][2], lw=2,
               label=f"median {crp.median():.2f}")
    ax.axvline(crp.mean(), color=PALETTE["highlight"], lw=2, ls="--",
               label=f"mean {crp.mean():.2f}")
    ax.set_xlim(0, 44)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("CRP (mg/L), 1 mg/L bins; outline = 4 mg/L bins")
    ax.set_ylabel("patients per 1 mg/L bin")
    ax.set_title(f"A. CRP right-skewed (skew {crp.skew():.2f}):\nmedian "
                 f"{crp.median():.2f}, mean {crp.mean():.2f} mg/L", fontsize=11)
    ax.legend(fontsize=8)
    axb.boxplot(crp, orientation="horizontal", patch_artist=True,
                boxprops={"facecolor": PALETTE["series"][0], "alpha": 0.35},
                medianprops={"color": PALETTE["series"][2], "lw": 2},
                flierprops={"marker": "o", "markersize": 2.5,
                            "markerfacecolor": PALETTE["muted"]})
    axb.set_xlim(0, 44)
    axb.set_yticks([])
    axb.set_xlabel("CRP (mg/L) — box hides everything except quartiles: "
                   f"IQR fence flags {fences['iqr_flagged']}, z-rule "
                   f"{fences['z_flagged']} (agree {fences['both']}, "
                   f"IQR-only {fences['iqr_only']})")
    # Age-band prevalence (corrected band; unverified excluded) + filed
    axp = axes[0, 1]
    order = ["18-29", "30-44", "45-59", "60+"]
    ver = df[~df.age_band_unverified.astype(bool)]
    prev = ver.groupby("age_band").diagnosis.agg(["count", "mean"]).reindex(order)
    axp.bar(order, prev["mean"] * 100, color=PALETTE["series"][0],
            edgecolor="white")
    for i, (band, r) in enumerate(prev.iterrows()):
        axp.text(i, r["mean"] * 100 + 0.7,
                 f"{r['mean'] * 100:.1f}%\nn={int(r['count']):,}",
                 ha="center", fontsize=8)
    axp.set_ylim(0, max(prev["mean"] * 100) * 1.25)
    axp.set_ylabel("positive screens (% of patients in band)")
    axp.set_xlabel(f"recomputed age band; n={len(ver):,} "
                   f"({int(df.age_band_unverified.sum())} unverified excl.)")
    axp.set_title("B. Prevalence rises with age band", fontsize=11)
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0, 0.95,
        "Brief's prevalence table reproduces only on the\n"
        "filed (uncorrected) age_band. Corrected bands\n"
        "above; filed-band rates are in the script output.\n"
        "Decision: quote median + IQR for CRP and do not\n"
        "delete IQR-flagged patients — on skewed data the\n"
        "fence flags the tail, not errors.",
        fontsize=8.5, va="top", color=PALETTE["ink"])
    caption(fig, "Decision: report CRP as median + IQR and target follow-up "
                 "by age band, oldest first.")
    save_fig(fig, HERE / "partC_1.png",
             note=SOURCE + f"n={len(crp):,} CRP values, 0 missing; "
                           "histogram bins declared on axis.")
    plt.close(fig)
    print("Age-band prevalence, corrected band (unverified excluded):")
    print(prev.to_string())
    raw = pd.read_csv(find_data_dir() / "screening_panel.csv", dtype=str,
                      keep_default_na=False)
    raw["diagnosis"] = raw.diagnosis.astype(int)
    slash = raw.visit_date.str.contains("/", regex=False)
    dt = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    dt[slash] = pd.to_datetime(raw.loc[slash, "visit_date"],
                               format="%d/%m/%Y")
    dt[~slash] = pd.to_datetime(raw.loc[~slash, "visit_date"],
                                format="%Y-%m-%d")
    raw["visit_dt"] = dt
    filed = (raw.sort_values(["patient_id", "visit_dt"], kind="mergesort")
                .drop_duplicates("patient_id", keep="last"))
    print("Age-band prevalence, FILED band (brief anchor; band disagrees "
          "with age on 159 as-filed rows):")
    print(filed.groupby("age_band").diagnosis.agg(["count", "mean"])
          .reindex(order).to_string())
    print(f"CRP fences: {fences}")

    # ------------------------------------------------ Fig 2 reversal
    pw = edalib.pooled_vs_within(df, "activity_score", "chol_total_mgdl",
                                 "urban_rural")
    print(pw["note"], "reversal:", pw["reversal"])
    print(pw["groups"].to_string(index=False))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    groups = ["Urban", "Peri-urban", "Rural"]
    sub = df.dropna(subset=["activity_score", "chol_total_mgdl"])
    for i, g in enumerate(groups):
        s = sub[sub.urban_rural == g]
        r = s.activity_score.corr(s.chol_total_mgdl)
        ax.scatter(s.activity_score, s.chol_total_mgdl, s=7, alpha=0.28,
                   color=PALETTE["series"][i], marker=MARKERS[i],
                   label=f"{g}: n={len(s):,}, r={r:+.2f}", linewidths=0)
        xs = np.array([s.activity_score.min(), s.activity_score.max()])
        slope, intercept = np.polyfit(s.activity_score, s.chol_total_mgdl, 1)
        ax.plot(xs, intercept + slope * xs, color=PALETTE["series"][i], lw=2.4)
        ax.scatter([s.activity_score.mean()], [s.chol_total_mgdl.mean()],
                   s=180, marker="X", color=PALETTE["series"][i],
                   edgecolor="white", linewidth=1.2, zorder=6)
    xs = np.array([sub.activity_score.min(), sub.activity_score.max()])
    slope, intercept = np.polyfit(sub.activity_score, sub.chol_total_mgdl, 1)
    ax.plot(xs, intercept + slope * xs, color=PALETTE["ink"], lw=2.6,
            ls="--", label=f"Pooled (all groups): n={len(sub):,}, "
                           f"r={pw['pooled_r']:+.2f} — the memo's number")
    ax.set_xlabel("self-reported activity score (0-100; higher = more active)")
    ax.set_ylabel("total cholesterol (mg/dL)")
    ax.set_title("Activity and cholesterol fall together in every group "
                 "(r ≈ -0.74),\nyet the pooled line rises (+0.25) — "
                 "urbanicity moves both")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.annotate("X = group mean: Urban patients are both\nmore active and "
                "higher-cholesterol on average", xy=(67.6, 231),
                xytext=(52, 300), fontsize=8.5,
                arrowprops={"arrowstyle": "->", "color": PALETTE["ink_soft"]})
    fig.subplots_adjust(bottom=0.16)
    caption(fig, "Decision: do NOT rewrite the exercise leaflet — within "
                 "every urbanicity group, more activity goes with lower "
                 "cholesterol.")
    save_fig(fig, HERE / "partC_2.png",
             note=SOURCE + f"n={len(sub):,} of 9,000 (430 activity blanks "
                           "excluded, declared); fit lines are OLS per "
                           "group and pooled.")
    plt.close(fig)

    # ------------------------------------------------ Fig 3 heatmap
    corr = df[CORE24].corr()  # pairwise, un-imputed — declared
    # Greedy correlation chain ordering (geolib.corr_chain's algorithm,
    # reimplemented: the shipped version fails on read-only corr arrays
    # under pandas 3 / numpy 2 — noted, not silently patched in toolkit).
    r_vals = corr.abs().to_numpy(copy=True)
    np.fill_diagonal(r_vals, 0.0)
    r_abs = pd.DataFrame(r_vals, index=CORE24, columns=CORE24)
    i, j = np.unravel_index(np.argmax(r_vals), r_vals.shape)
    ordered = [CORE24[i], CORE24[j]]
    while len(ordered) < len(CORE24):
        rest = [c for c in CORE24 if c not in ordered]
        ordered.append(max(rest, key=lambda c: r_abs.loc[ordered[-1], c]))
    cm = corr.loc[ordered, ordered]
    masked = np.ma.masked_where(np.abs(cm.values) < 0.30, cm.values)
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    cmap = plt.get_cmap(PALETTE["diverging"]).copy()
    cmap.set_bad("#EEF1F5")
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(ordered)))
    ax.set_yticks(range(len(ordered)))
    ax.set_xticklabels(ordered, rotation=90, ha="center", fontsize=8)
    ax.set_yticklabels(ordered, fontsize=8)
    for i in range(len(ordered)):
        for j in range(len(ordered)):
            v = cm.values[i, j]
            if abs(v) >= 0.50 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if abs(v) > 0.72 else PALETTE["ink"])
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Pearson r (pairwise, un-imputed)")
    strong = [(a, b, corr.loc[a, b]) for i, a in enumerate(CORE24)
              for b in CORE24[i + 1:] if abs(corr.loc[a, b]) > 0.80]
    ax.set_title("Only two measured pairs exceed |r| = 0.80 once derived "
                 "twins are excluded:\n"
                 + "; ".join(f"{a}–{b} {v:+.2f}" for a, b, v in strong)
                 + "  (|r| < 0.30 masked)")
    fig.subplots_adjust(bottom=0.14)
    caption(fig, "Decision: derived glucose_mmol / ldl_calc / egfr are OFF "
                 "this heatmap — a twin at r≈1 is arithmetic, not agreement.")
    save_fig(fig, HERE / "partC_3.png",
             note=SOURCE + "24 core measured columns, pairwise complete, "
                           "HbA1c un-imputed (n=6,445 for its pairs; "
                           "median-filling would drop r(glucose,HbA1c) "
                           "0.91 -> 0.76). Order: greedy correlation chain.")
    plt.close(fig)
    print("Core pairs |r|>0.80:", [(a, b, round(v, 4)) for a, b, v in strong])
    print(f"r(sbp,dbp)={corr.loc['sbp_mmhg','dbp_mmhg']:.4f} "
          f"r(glucose,hba1c)={corr.loc['glucose_mgdl','hba1c_pct']:.4f} "
          f"r(diagnosis,meds)={df.diagnosis.corr(df.meds_dispensed):.4f} "
          f"(after-column, off heatmap) "
          f"r(diagnosis,arm)={df.diagnosis.corr(df.questionnaire_arm):.4f} "
          "(randomised null)")

    # ------------------------------------------------ Fig 4 map (rate)
    dist = dist.copy()
    dist["rate_pct"] = dist.diagnosed / dist.screened * 100
    pooled = dist.diagnosed.sum() / dist.screened.sum() * 100
    top_count = dist.nlargest(3, "diagnosed")
    top_rate = dist.nlargest(3, "rate_pct")
    print(f"Map: pooled rate {pooled:.2f}%, district range "
          f"{dist.rate_pct.min():.2f}-{dist.rate_pct.max():.2f}%, "
          f"mean of district rates {dist.rate_pct.mean():.2f}% (not the "
          f"pooled rate), r(diagnosed,population)="
          f"{dist.diagnosed.corr(dist.population):+.4f}, "
          f"r(rate,population)={dist.rate_pct.corr(dist.population):+.4f}")
    print("Top by count:", top_count[["code", "district", "diagnosed"]]
          .to_dict("records"))
    print("Top by rate:", top_rate[["code", "district", "rate_pct"]]
          .round(2).to_dict("records"))
    values = dict(zip(dist.code, dist.rate_pct))
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    edges = geolib.choropleth(
        ax, feats, values, scheme="natural", k=5, cmap=PALETTE["sequential"],
        legend_title="positive screens per 100 people screened\n"
                     "(diagnosed / screened, %; Jenks breaks)",
        fmt="{:.1f}%")
    # Label the three rate leaders at their representative points
    name_of = dict(zip(dist.code, dist.district))
    for f in feats:
        if f["code"] in set(top_rate.code):
            lon, lat = geolib.representative_point(f["ring"])
            x, y = geolib.equal_area_xy(
                [lon], [lat],
                lat_ts=float(np.mean([p[1] for ft in feats
                                      for p in ft["ring"]])))
            ax.annotate(f"{f['code']} {name_of[f['code']]}\n"
                        f"{values[f['code']]:.1f}%",
                        xy=(x[0], y[0]), fontsize=8.5, ha="center",
                        color=PALETTE["ink"], weight="bold",
                        bbox={"boxstyle": "round,pad=0.25",
                              "facecolor": "white", "alpha": 0.85,
                              "edgecolor": "none"})
    ax.set_title("Highest positive rates are Dirgah, Gulrez and Ashkan —\n"
                 "a count map would send clinics to Qilabad, Ilyaspur, "
                 "Zhobara instead (zero overlap)")
    fig.subplots_adjust(bottom=0.15)
    caption(fig, "Decision: site the next clinics by positive rate per "
                 "person screened (denominator named), then size them by "
                 "count — never by count alone.")
    save_fig(fig, HERE / "partC_4.png",
             note=SOURCE + f"Programme totals: {dist.screened.sum():,} "
                           f"screened, {dist.diagnosed.sum():,} diagnosed, "
                           f"pooled {pooled:.2f}%; equal-area projection; "
                           f"Jenks breaks {[round(e, 1) for e in edges]}%. "
                           "Count top-3 D17/D09/D24 share 0 districts "
                           "with rate top-3 D04/D07/D01.")
    plt.close(fig)
    print("Wrote partC_1.png .. partC_4.png (300 dpi)")


if __name__ == "__main__":
    main()
