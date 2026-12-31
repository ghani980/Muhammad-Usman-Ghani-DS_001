"""Week 8 Task D — PCA by hand (5 patients), scale sensitivity, panel PCA.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads
pca_five.csv (raw) and clean/screening_panel.csv (Part A); writes
partD_pca_byhand.md, partD_scree.png, partD_scores.png and
partD_loadings.md next to this script, from any working directory.
Seed 0 stated; PCA is deterministic (sign convention declared below).
Data resolution as in Part A; fails naming the course repository.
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
import vizlib  # noqa: E402
from vizlib import PALETTE, MARKERS, save_fig, style_defaults  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"
SEED = 0
SOURCE = "Source: synthetic CDB601220 Week 8 data, cleaned in Part A. "
COLS31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
          "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl",
          "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
          "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
          "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
          "plate_well_noise", "machine_drift_units", "assay_counts_raw",
          "income_household_pkr"]
CORE24 = [c for c in COLS31 if c not in
          ["glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise",
           "machine_drift_units", "assay_counts_raw",
           "income_household_pkr"]]


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week8" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week8" / "assignments" / "data"]
    for c in candidates:
        if (c / "pca_five.csv").exists():
            return c.resolve()
    raise SystemExit("Raw Week 8 data not found; set $DV_DATA_DIR or fetch "
                     f"week8/assignments/data from {REPO_URL}.")


def orient(scores, comps):
    """Sign convention: largest-|loading| entry of each component > 0."""
    scores, comps = scores.copy(), comps.copy()
    for i in range(comps.shape[0]):
        j = int(np.argmax(np.abs(comps[i])))
        if comps[i, j] < 0:
            comps[i] *= -1
            scores[:, i] *= -1
    return scores, comps


def fmt(v, nd=5):
    return ", ".join(f"{x:+.{nd}f}" for x in np.atleast_1d(v))


def main() -> None:
    style_defaults()
    five = pd.read_csv(find_data_dir() / "pca_five.csv")
    clean_path = HERE / "clean" / "screening_panel.csv"
    if not clean_path.exists():
        raise SystemExit("clean/screening_panel.csv missing — run "
                         "partA_process.py first.")
    df = pd.read_csv(clean_path)

    # ------------------------------------------------ D1 by hand, checked
    x = five[["bmi", "sbp_mmhg"]].to_numpy(float)
    means, sds = x.mean(0), x.std(0, ddof=1)
    dev = x - means
    z = dev / sds
    S = np.cov(z, rowvar=False)  # ddof=1
    # Hand eigenvalues for [[1, .9], [.9, 1]]: 1 +/- 0.9
    lam = np.array([1.9, 0.1])
    w = np.array([[1, -1], [1, 1]], float) / np.sqrt(2)  # columns w1, w2
    scores_hand = z @ w
    evr_hand = lam / lam.sum()
    # Oracles: edalib (numpy) and sklearn, on the same standardised data
    s_ed, c_ed, evr_ed, _, _ = edalib.pca_fit(x, standardise=True)
    from sklearn.decomposition import PCA as SkPCA
    sk = SkPCA().fit(z)
    tol_evr = float(np.max(np.abs(evr_ed - evr_hand)))
    tol_sk = float(np.max(np.abs(sk.explained_variance_ratio_ - evr_hand)))
    tol_load = float(np.max(np.abs(np.abs(c_ed) - np.abs(w.T))))
    assert tol_evr < 1e-8 and tol_sk < 1e-8 and tol_load < 1e-8, \
        (tol_evr, tol_sk, tol_load)
    print(f"D1 oracle check: |evr edalib-hand| max {tol_evr:.2e}, "
          f"|evr sklearn-hand| max {tol_sk:.2e}, |loadings| max "
          f"{tol_load:.2e} (tolerance 1e-8, up to sign)")

    rows = "\n".join(
        f"| {five.patient_id[i]} | {x[i,0]:.0f} | {x[i,1]:.0f} | "
        f"{dev[i,0]:+.0f} | {dev[i,1]:+.0f} | {z[i,0]:+.5f} | {z[i,1]:+.5f} | "
        f"{scores_hand[i,0]:+.5f} | {scores_hand[i,1]:+.5f} |"
        for i in range(len(five)))
    byhand = f"""# Part D1 — PCA by hand on five patients

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 worked example
(`pca_five.csv`, no defects). Arithmetic below is shown in full and
generated/checked by `partD_pca.py` against `edalib.pca_fit()` and
scikit-learn (tolerances at the end). Sign convention: w1 both-positive,
w2 = (-, +); flipping either eigenvector flips its scores and changes
nothing else.

| Patient | bmi | sbp | bmi-28 | sbp-126 | z(bmi) | z(sbp) | PC1 score | PC2 score |
|---|---|---|---|---|---|---|---|---|
{rows}

**Step 1 — Centre.** bmi mean = (24+26+28+30+32)/5 = 140/5 = **28.0**.
sbp mean = (118+126+122+130+134)/5 = 630/5 = **126.0**. Deviations are
the bmi-28 and sbp-126 columns above; each sums to 0, as it must.

**Step 2 — Standardise (ddof=1).** bmi squared deviations
16+4+0+4+16 = 40, variance 40/(5-1) = 10, sd = sqrt(10) = **3.162278**.
sbp squared deviations 64+0+16+16+64 = 160, variance 160/4 = 40,
sd = sqrt(40) = **6.324555**. Divide each deviation by its sd:
z(bmi) = {fmt(z[:,0])}; z(sbp) = {fmt(z[:,1])} (table above).

**Step 3 — Covariance of the standardised columns.** Cross-products of
deviations: (-4)(-8)+(-2)(0)+(0)(-4)+(2)(4)+(4)(8) = 32+0+0+8+32 = 72,
raw covariance 72/4 = 18. Standardised covariance
18/(sqrt(10) x sqrt(40)) = 18/20 = **0.9**, and each standardised
variance is 1, so **S = [[1.0, 0.9], [0.9, 1.0]]** exactly.

**Step 4 — Characteristic equation.** |S - lambda I| =
(1-lambda)^2 - 0.9^2 = lambda^2 - 2 lambda + 0.19 = 0.

**Step 5 — Eigenvalues.** Factor: (lambda - 1.9)(lambda - 0.1) = 0, so
**lambda1 = 1.9, lambda2 = 0.1** exactly. (Equivalently for this
[[1, r], [r, 1]] form, lambda = 1 +/- r = 1 +/- 0.9.)

**Step 6 — Checks before going further.** lambda1 + lambda2 = 2.0 =
trace(S) = 1 + 1. That had to happen: the trace is the total variance,
eigenvalues partition total variance, and with p standardised columns
each contributing variance 1 the total is p = 2 (see closing sentences).
lambda1 x lambda2 = 0.19 = det(S) = 1 - 0.81. Both checks pass.

**Step 7 — Eigenvectors.** For lambda1 = 1.9: (1-1.9)a + 0.9b = 0 gives
a = b; unit length gives **w1 = (0.707107, 0.707107)** = (1/sqrt2, 1/sqrt2).
For lambda2 = 0.1: 0.9a + 0.9b = 0 gives b = -a; unit length, choosing
the brief's sign, **w2 = (-0.707107, +0.707107)**.

**Step 8 — Perpendicular?** w1 . w2 = (0.707107)(-0.707107) +
(0.707107)(0.707107) = -0.5 + 0.5 = **0**. It had to be true: S is
symmetric, and eigenvectors of a symmetric matrix for distinct
eigenvalues are orthogonal — PC2 is by construction the direction of
most remaining variance at right angles to PC1, so the components
carry non-overlapping information.

**Step 9 — Scores** (z . w, patient by patient; table above).
PC1 = {fmt(scores_hand[:,0])}.
E.g. patient 1: (-1.26491 - 1.26491)/sqrt2 = -2.52982/1.41421 = -1.78885.
PC2 = {fmt(scores_hand[:,1])}.
E.g. patient 2: (0.63246 + 0)/sqrt2 = +0.44721, with w2's first entry
negative: -(-0.63246)/sqrt2 + 0 = +0.44721.

**Step 10 — Explained variance.** PC1: 1.9/2 = **0.95**; PC2: 0.1/2 =
**0.05**, exactly. Check: var(PC1 scores, ddof=1) =
{scores_hand[:,0].var(ddof=1):.5f} = lambda1 and var(PC2, ddof=1) =
{scores_hand[:,1].var(ddof=1):.5f} = lambda2 — the eigenvalues are the
score variances, which is what 'variance explained' means.

**Required sentences.** (1) lambda1 + lambda2 = 2, the number of
columns, because standardising gives every column variance 1, total
variance is therefore p, and eigenvalues partition that total without
creating or destroying any of it. (2) S came out as [[1, 0.9], [0.9, 1]],
the correlation matrix, because covariance of standardised variables
*is* correlation — the two matrices coincide exactly when every column
has been divided by its own sd. Had step 2 been skipped, S would have
been the raw covariance [[10, 18], [18, 40]] (kg/m2)^2, mmHg^2 and
mixed units on the off-diagonal; PC1 would tilt toward sbp simply
because mmHg are bigger numbers than BMI units — Part D2 at full scale.

**Oracle agreement.** edalib.pca_fit evr {fmt(evr_ed)} and sklearn PCA
(on the same standardised matrix) evr {fmt(sk.explained_variance_ratio_)};
max |evr difference| vs hand: edalib {tol_evr:.2e}, sklearn {tol_sk:.2e};
max |loading| difference {tol_load:.2e}. All within the stated 1e-8
tolerance, up to the arbitrary sign of each axis.
"""
    (HERE / "partD_pca_byhand.md").write_text(byhand)

    # ------------------------------------------------ D2 scale sensitivity
    # Reference configuration: 9,000 clean rows, blanks median-filled
    # (declared; descriptive, fitted on all rows — Part E fences this).
    X31 = df[COLS31].fillna(df[COLS31].median())
    sens = edalib.scale_sensitivity(X31, COLS31)
    _, comp31, evr31, _, _ = edalib.pca_fit(X31.values, standardise=True)
    _, comp31 = orient(np.zeros((2, len(COLS31))), comp31)
    top31 = sorted(zip(COLS31, comp31[0]), key=lambda t: -abs(t[1]))[:3]
    income_share = float(X31.income_household_pkr.var(ddof=1)
                         / X31.var(ddof=1).sum() * 100)
    print(f"D2 scale sensitivity: {sens}")
    print(f"income share of raw variance {income_share:.4f}%; "
          f"standardised PC1 top {top31}")

    # ------------------------------------------------ D3 core PCA
    X = df[CORE24].fillna(df[CORE24].median())
    n_filled = int(df[CORE24].isna().sum().sum())
    scores, comps, evr, _, _ = edalib.pca_fit(X.values, standardise=True)
    scores, comps = orient(scores, comps)
    cum = np.cumsum(evr)
    k80 = int(np.searchsorted(cum, 0.80) + 1)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"D3 core24 evr% {np.round(evr * 100, 2)}")
    print(f"k80={k80} k90={k90} k95={k95}; cum4={cum[3]*100:.1f}%")

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    k_elbow, k_target = edalib.scree(ax, evr, target=0.95)
    ax.axvline(4, color=PALETTE["series"][2], lw=2.2, ls="-")
    ax.annotate(f"CHOSEN k=4 (elbow rule)\nkeeps {cum[3]*100:.1f}% of variance",
                xy=(4, evr[3] * 100), xytext=(7.5, 62), fontsize=9.5,
                color=PALETTE["series"][2], weight="bold",
                arrowprops={"arrowstyle": "->",
                            "color": PALETTE["series"][2]})
    ax.set_title("Elbow says k=4, 95% rule says k=19 of 24 — "
                 "I choose the elbow for description")
    ax.legend(loc="center right", fontsize=9)
    fig.subplots_adjust(bottom=0.17)
    fig.text(0.01, 0.005,
             "Decision: describe the panel with 4 named components; "
             "k=19 discards only 5 of 24 columns and is not a reduction.",
             fontsize=8.5, style="italic", color=PALETTE["ink"])
    save_fig(fig, HERE / "partD_scree.png",
             note=SOURCE + f"24 core measured columns, standardised, "
                           f"n=9,000, {n_filled:,} cells median-filled "
                           "(declared). Bars per component, line cumulative.")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    for i, (label, val) in enumerate([("negative screen", 0),
                                      ("positive screen", 1)]):
        m = df.diagnosis.values == val
        ax.scatter(scores[m, 0], scores[m, 1], s=8, alpha=0.30,
                   color=PALETTE["series"][i], marker=MARKERS[i],
                   label=f"{label}: n={int(m.sum()):,}", linewidths=0)
        ax.scatter([scores[m, 0].mean()], [scores[m, 1].mean()], s=220,
                   marker="X", color=PALETTE["series"][i],
                   edgecolor="white", linewidth=1.2, zorder=6)
    ax.axhline(0, color=PALETTE["muted"], lw=0.9)
    ax.axvline(0, color=PALETTE["muted"], lw=0.9)
    ax.set_xlabel(f"PC1 score ({evr[0]*100:.1f}% of variance) — metabolic axis")
    ax.set_ylabel(f"PC2 score ({evr[1]*100:.1f}% of variance) — "
                  "blood/nutrition axis")
    ax.set_title("PC1 separates the screens somewhat; PC2 barely does — "
                 "and the clouds overlap heavily")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    fig.subplots_adjust(bottom=0.16)
    fig.text(0.01, 0.005,
             "Caption: PCA never saw the diagnosis; colour was added after. "
             "Overlap means this is description, not a classifier, and "
             "distances are score units, not patient similarity proof.",
             fontsize=8.5, style="italic", color=PALETTE["ink"])
    save_fig(fig, HERE / "partD_scores.png",
             note=SOURCE + "24 core columns standardised, median-filled "
                           f"({n_filled:,} cells), n=9,000; X = group centroid.")
    plt.close(fig)

    names = {
        0: "Metabolic: glucose/BMI/triglycerides up, HDL down",
        1: "Blood and nutrition reserve axis",
        2: "Kidney and liver enzyme axis",
        3: "Blood pressure and pulse axis",
    }
    lt = edalib.loading_table(comps, CORE24, k=4, top=5)
    md = [
        "# Part D — scale sensitivity, loadings, and the choice of k",
        "",
        "Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data,",
        "generated by `partD_pca.py` from `clean/` (Part A).",
        "",
        "## D2 — the memo's third claim reproduced, then refuted",
        "",
        f"31 numeric panel columns, 9,000 clean rows, blanks median-filled",
        f"(declared). **Unstandardised** PCA: PC1 = "
        f"{sens['raw']['pc1_pct']:.3f}% of total variance, k for 95% = "
        f"{sens['raw']['k_for_95pct']}, PC1's largest loading is "
        f"`{sens['raw']['pc1_top_column']}` at "
        f"{sens['raw']['pc1_top_loading']:+.3f}. Income alone is "
        f"{income_share:.4f}% of the raw total variance; largest/smallest "
        f"raw variance ratio is {sens['variance_ratio_max_min']:.2e} "
        f"(income vs creatinine). So the memo's '95% in a single factor'",
        "is arithmetically true and is a fact about units — rupees versus",
        "mg/dL — containing no information about any patient. PCA on",
        "unstandardised columns in different units is not run anywhere",
        "else in this submission.",
        "",
        f"**Standardised**, same 31 columns: PC1 {evr31[0]*100:.2f}%, "
        f"PC2 {evr31[1]*100:.2f}%, PC3 {evr31[2]*100:.2f}%, k for 95% = "
        f"{sens['standardised']['k_for_95pct']} of 31. PC1's top loadings: "
        + ", ".join(f"`{c}` {v:+.3f}" for c, v in top31)
        + ". Note glucose_mgdl and glucose_mmol loading almost identically:",
        "the same measurement voting twice, because it is in the file",
        "twice. That is why D3 drops the derived twins.",
        "",
        "## D3 — PCA on the measured panel, done properly",
        "",
        "Columns in: 31. Dropped, with reasons: derived twins",
        "`glucose_mmol`, `ldl_calc_mgdl`, `egfr` (arithmetic on neighbours);",
        "instrument housekeeping `plate_well_noise`, `machine_drift_units`,",
        "`assay_counts_raw` (measurements of the analyser);",
        "`income_household_pkr` (non-clinical, unit-dominant). Kept: the",
        f"24 core measured columns, standardised, n=9,000, {n_filled:,} "
        "cells median-filled (declared; descriptive fit on all rows —",
        "Part E states what must move inside a pipeline for prediction).",
        "Sign convention: largest-|loading| entry of each component made",
        "positive; mirrored signs are the same axis.",
        "",
        "Scree (% variance, PC1-PC10): "
        + ", ".join(f"{v*100:.1f}" for v in evr[:10]) + ".",
        "Cumulative PC1-PC5: "
        + ", ".join(f"{v*100:.1f}" for v in cum[:5]) + ".",
        f"k for 80% = {k80}, 90% = {k90}, 95% = {k95} of 24; elbow k = "
        f"{k_elbow} (edalib.scree, marked on `partD_scree.png`).",
        "",
        f"**Choice: k = 4 by the elbow rule**, keeping {cum[3]*100:.1f}% of",
        "variance, for *description*: four components can be named from",
        "their loadings (below) and were never told which columns belong",
        "together. The 95% rule's k = 19 keeps 95% by discarding only 5",
        "of 24 columns — nineteen unnamed axes is not a reduction, it is",
        "the data wearing a rotation. What the elbow costs is stated:",
        f"{100 - cum[3]*100:.1f}% of variance is outside the description, so",
        "k=4 must not be sold as 'the panel in four numbers' for",
        "prediction; Part E measures what a model actually wanted.",
        "",
        "| Component | % variance | Five largest loadings | Five-word name |",
        "|---|---|---|---|",
    ]
    for i in range(4):
        md.append(f"| PC{i+1} | {evr[i]*100:.1f} | "
                  f"{lt.loc[f'PC{i+1}', 'top_columns']} | {names[i]} |")
    md += [
        "",
        "Reading the signs: PC1's `hdl_mgdl` loading is negative while",
        "glucose/BMI/triglycerides/HbA1c are positive — a negative loading",
        "is not a small loading, and the name above accounts for the one",
        "column going the other way (protective HDL against the metabolic",
        "cluster). PC2 groups vitamin D, haemoglobin, platelets, ferritin",
        "and albumin; PC3 creatinine with liver enzymes; PC4 both blood",
        "pressures with pulse and age. Four clinically coherent groups,",
        "recovered without labels — that, not the percentages, is the",
        "finding. No component is interpreted anywhere in this submission",
        "without its loadings beside it.",
        "",
        "`partD_scores.png` (PC1 vs PC2, coloured by diagnosis after the",
        "fit) shows partial separation on PC1 and heavy overlap overall:",
        "description, not a classifier. Distances there are in score",
        "units; no cluster sizes or gaps are read off it.",
        "",
    ]
    (HERE / "partD_loadings.md").write_text("\n".join(md))
    print("Wrote partD_pca_byhand.md, partD_scree.png, partD_scores.png, "
          "partD_loadings.md")


if __name__ == "__main__":
    main()
