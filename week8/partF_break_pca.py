"""Week 8 Task F2 (bonus) — break your own PCA, one decision at a time.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads clean/
(Part A); writes partF_figure.png (300 dpi) and partF_note.md next to
this script, from any working directory. Seed 0; deterministic.
Baseline is Part D3: 24 core columns, median-filled, standardised.
"""
from __future__ import annotations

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
from vizlib import PALETTE, save_fig, style_defaults  # noqa: E402

SEED = 0
CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl",
          "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
          "potassium_mmol"]


def summarise(name, X, cols, standardise=True):
    scores, comps, evr, _, _ = edalib.pca_fit(
        np.asarray(X, float), standardise=standardise)
    for i in range(comps.shape[0]):  # sign: largest |loading| positive
        j = int(np.argmax(np.abs(comps[i])))
        if comps[i, j] < 0:
            comps[i] *= -1
            scores[:, i] *= -1
    cum = np.cumsum(evr)
    drops = -np.diff(evr)
    k_elbow = int(np.argmax(drops[:-1] - drops[1:]) + 1)
    top = sorted(zip(cols, comps[0]), key=lambda t: -abs(t[1]))[:3]
    return {"variant": name, "n": len(X), "p": len(cols), "evr": evr,
            "pc1_pct": float(evr[0] * 100), "cum4": float(cum[3] * 100),
            "k_elbow": k_elbow,
            "k95": int(np.searchsorted(cum, 0.95) + 1),
            "top3": top, "scores": scores}


def main() -> None:
    style_defaults()
    clean_path = HERE / "clean" / "screening_panel.csv"
    if not clean_path.exists():
        raise SystemExit("clean/screening_panel.csv missing — run "
                         "partA_process.py first.")
    df = pd.read_csv(clean_path)
    median_fill = df[CORE24].fillna(df[CORE24].median())
    base = summarise("Baseline (D3): median fill, standardised",
                     median_fill, CORE24)

    # (a) imputation strategy
    mean_fill = df[CORE24].fillna(df[CORE24].mean())
    d = df.copy()
    ok = d.hba1c_pct.notna()
    slope, intercept = np.polyfit(d.loc[ok, "glucose_mgdl"],
                                  d.loc[ok, "hba1c_pct"], 1)
    d.loc[d.hba1c_pct.isna(), "hba1c_pct"] = (
        intercept + slope * d.loc[d.hba1c_pct.isna(), "glucose_mgdl"])
    reg_fill = d[CORE24].fillna(d[CORE24].median())
    complete = df.dropna(subset=CORE24)
    # (c) derived twins kept
    cols27 = CORE24 + ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
    # (d) drop 5% most extreme |PC1| rows, refit (medians from baseline,
    # declared — refitting medians too would confound the comparison)
    keep = np.abs(base["scores"][:, 0]) <= np.quantile(
        np.abs(base["scores"][:, 0]), 0.95)

    variants = [
        base,
        summarise("(a) Mean fill instead of median", mean_fill, CORE24),
        summarise("(a) Regression HbA1c + median rest", reg_fill, CORE24),
        summarise("(a) Complete cases only", complete[CORE24], CORE24),
        summarise("(b) NOT standardised (core 24)", median_fill, CORE24,
                  standardise=False),
        summarise("(c) Derived twins kept (27 cols)",
                  df[cols27].fillna(df[cols27].median()), cols27),
        summarise("(d) Drop 5% extreme |PC1| rows",
                  median_fill.loc[keep], CORE24),
    ]
    for v in variants:
        print(f"{v['variant']}: n={v['n']} p={v['p']} PC1={v['pc1_pct']:.2f}% "
              f"cum4={v['cum4']:.1f}% elbow={v['k_elbow']} k95={v['k95']} "
              f"top3={[(c, round(float(x), 3)) for c, x in v['top3']]}")

    fig, ax = plt.subplots(figsize=(10, 6.2))
    labels = [v["variant"].replace(" (D3): median fill, standardised", "")
              for v in variants]
    colours = [PALETTE["ink"]] + [PALETTE["series"][0]] * 3 + \
              [PALETTE["highlight"], PALETTE["series"][1],
               PALETTE["series"][2]]
    bars = ax.barh(labels[::-1], [v["pc1_pct"] for v in variants][::-1],
                   color=colours[::-1], edgecolor="white")
    ax.set_xlim(0, max(v["pc1_pct"] for v in variants) * 1.28)
    for bar, v in zip(bars, variants[::-1]):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"PC1 {v['pc1_pct']:.1f}%  elbow k={v['k_elbow']}  "
                f"95% k={v['k95']}", va="center", fontsize=8.5)
    ax.set_xlabel("PC1 share of total variance (%) — zero baseline")
    ax.set_title("Not standardising breaks PCA most; imputation choice "
                 "barely moves it")
    fig.subplots_adjust(bottom=0.16, left=0.34)
    fig.text(0.01, 0.005,
             "Decision: report standardisation, column set and fill with "
             "every PCA — without them PC1% is uninterpretable.",
             fontsize=8.5, style="italic", color=PALETTE["ink"])
    save_fig(fig, HERE / "partF_figure.png",
             note="Source: synthetic CDB601220 Week 8 panel, cleaned in "
                  "Part A. Baseline n=9,000, 24 core columns; one "
                  "decision varied at a time (see partF_note.md).")
    plt.close(fig)

    def top_str(v):
        return ", ".join(f"`{c}` {x:+.3f}" for c, x in v["top3"])

    md = [
        "# Part F2 (bonus) — break your own PCA",
        "",
        "Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data,",
        "generated by `partF_break_pca.py` from `clean/` (Part A).",
        "Baseline is Part D3 exactly: 24 core measured columns,",
        "median-filled, standardised, n=9,000, sign convention",
        "largest-|loading| positive. One decision varied at a time.",
        "",
        "| Variant | n | p | PC1 % | Cum. k=4 % | Elbow k | 95% k | PC1 top-3 loadings |",
        "|---|---|---|---|---|---|---|---|",
    ]
    md += [f"| {v['variant']} | {v['n']:,} | {v['p']} | {v['pc1_pct']:.2f} | "
           f"{v['cum4']:.1f} | {v['k_elbow']} | {v['k95']} | {top_str(v)} |"
           for v in variants]
    unstd, twins, extreme = variants[4], variants[5], variants[6]
    md += [
        "",
        "**Which single decision moved the answer most: not standardising,",
        f"by a wide margin.** PC1 jumps {base['pc1_pct']:.1f}% -> "
        f"{unstd['pc1_pct']:.1f}%, elbow k {base['k_elbow']} -> "
        f"{unstd['k_elbow']}, 95% k {base['k95']} -> {unstd['k95']}, and PC1 "
        "stops being the metabolic axis entirely — it becomes ferritin +",
        "platelets, the two columns with the largest raw variances in the",
        "core set. That is Part D2's income lesson without income: units,",
        "not patients. Second is keeping the derived twins: PC1 rises to",
        f"{twins['pc1_pct']:.1f}% with glucose_mgdl and glucose_mmol tied at "
        "the top (one measurement, two votes) and the elbow rule collapses",
        f"to k={twins['k_elbow']} — the bend is now the twin artefact, a warning",
        "that elbow rules read whatever structure, real or manufactured,",
        "is largest. Dropping the 5% most extreme |PC1| rows lowers PC1 to",
        f"{extreme['pc1_pct']:.1f}% and pushes 95% k to {extreme['k95']} while "
        "*strengthening* the top loadings — the axis is not driven by a",
        "handful of outliers; trimming the tail removes genuine metabolic",
        "spread. Imputation strategy is the smallest lever here: mean vs",
        f"median fill moves PC1 by {abs(variants[1]['pc1_pct'] - base['pc1_pct']):.2f} "
        "points; regression-filling HbA1c (or complete cases, "
        f"n={variants[3]['n']:,}) raises PC1 to ~"
        f"{variants[2]['pc1_pct']:.1f}% and promotes hba1c_pct into the top-3,",
        "because the fill restores the glucose-HbA1c correlation that",
        "median filling attenuates (Part B) — a real effect on loadings,",
        "a small one on k (elbow and 95% k unchanged).",
        "",
        "**What this means for reporting PCA:** a PC1 percentage or a k",
        "quoted without standardisation, column set (derived twins in or",
        "out), imputation and n is not a result, it is a Rorschach blot —",
        "the same patients support PC1 = "
        f"{extreme['pc1_pct']:.0f}% to {unstd['pc1_pct']:.0f}% and k = "
        f"{twins['k_elbow']} to {extreme['k95']} under defensible-looking",
        "choices, and only the loadings reveal that some of those PC1s are",
        "different objects. Minimum honest report: columns in/out with",
        "reasons, scaling, fill strategy and cells filled, n, both k rules,",
        "and the loading table. Sensitivity to the fill should be shown,",
        "not assumed away — here it was small, and that itself was a",
        "measurement, not a hope.",
        "",
    ]
    (HERE / "partF_note.md").write_text("\n".join(md))
    print("Wrote partF_figure.png, partF_note.md")


if __name__ == "__main__":
    main()
