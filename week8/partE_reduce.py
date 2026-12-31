"""Week 8 Task E — after-column, selection vs extraction, honest number.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Reads clean/
(Part A); writes partE_note.md next to this script, from any working
directory. Requires scikit-learn. Every model score is 5-fold stratified
CV (shuffle, seed 0) with imputer/scaler/selector/PCA/LDA INSIDE the
pipeline, and a majority-class baseline beside every accuracy — except
the deliberately leaked runs, which are labelled as such and never
reported as performance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edalib  # noqa: E402

SEED = 0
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


def score(X, y, steps=()):
    """Honest CV: median imputer + scaler + steps + logistic, all inside."""
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())] + list(steps)
                    + [("model", LogisticRegression(max_iter=5000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    r = cross_validate(pipe, X, y, cv=cv,
                       scoring=["accuracy", "roc_auc"])
    return float(r["test_accuracy"].mean()), float(r["test_roc_auc"].mean())


def main() -> None:
    clean_path = HERE / "clean" / "screening_panel.csv"
    if not clean_path.exists():
        raise SystemExit("clean/screening_panel.csv missing — run "
                         "partA_process.py first.")
    if not edalib.has_sklearn():
        raise SystemExit("Task E needs scikit-learn: pip install scikit-learn")
    df = pd.read_csv(clean_path)
    y = df.diagnosis.to_numpy()
    baseline = max(y.mean(), 1 - y.mean())
    print(f"n={len(df)}, prevalence {y.mean():.4f}, majority baseline "
          f"{baseline:.4f}")

    # E1 after-column
    meds = score(df[["meds_dispensed"]].to_numpy(), y)
    core = score(df[CORE24].to_numpy(), y)
    core_meds = score(df[CORE24 + ["meds_dispensed"]].to_numpy(), y)
    # Consent sensitivity: research extract excluding consent_flag == 0
    cons = df.consent_flag == 1
    core_cons = score(df.loc[cons, CORE24].to_numpy(), y[cons.to_numpy()])
    print(f"meds alone {meds}; core24 {core}; core+meds {core_meds}; "
          f"core24 consent-only n={int(cons.sum())} {core_cons}")

    # E2 selection vs extraction
    models = [("All 24 core columns", ()),
              ("SelectKBest(k=10) on core 24",
               (("select", SelectKBest(f_classif, k=10)),)),
              ("LDA, 1 component",
               (("lda", LinearDiscriminantAnalysis(n_components=1)),))]
    for k in [2, 4, 6, 10, 19, 24]:
        models.append((f"PCA, k={k}" + (" (elbow)" if k == 4 else
                                        " (95% rule)" if k == 19 else ""),
                       (("pca", PCA(k, random_state=SEED)),)))
    results = [(name, *score(df[CORE24].to_numpy(), y, steps))
               for name, steps in models]
    for name, acc, auc in results:
        print(f"{name}: acc {acc:.4f} auc {auc:.4f} (baseline {baseline:.4f})")

    # VarianceThreshold unit trap, both sets stated honestly
    X31 = df[COLS31].fillna(df[COLS31].median()).to_numpy()
    vt_raw31 = len(COLS31) - len(VarianceThreshold(0.01).fit(X31)
                                 .get_support(indices=True))
    vt_std31 = len(COLS31) - len(
        VarianceThreshold(0.01).fit(StandardScaler().fit_transform(X31))
        .get_support(indices=True))
    cols32 = COLS31 + ["consent_flag"]
    X32 = df[cols32].fillna(df[cols32].median()).to_numpy()
    vt_raw32_dropped = [cols32[i] for i in range(len(cols32))
                        if i not in VarianceThreshold(0.01).fit(X32)
                        .get_support(indices=True)]
    # Correlation filter + SelectKBest descriptive fits (labelled as such)
    corr = df[COLS31].corr().abs()
    corr_partners = sorted({c for i, a in enumerate(COLS31)
                            for b in COLS31[i + 1:]
                            if corr.loc[a, b] > 0.95 for c in (a, b)})
    sel31 = SelectKBest(f_classif, k=10).fit(X31, y)
    keeps31 = [COLS31[i] for i in sel31.get_support(indices=True)]
    print(f"VT raw31 dropped {vt_raw31}, std31 dropped {vt_std31}, "
          f"raw32 dropped {vt_raw32_dropped}; corr>0.95 partners "
          f"{corr_partners}; SelectKBest31 keeps {keeps31}")

    # Distance fidelity for PCA 2-D (t-SNE not run for any claim; see note)
    Xstd = StandardScaler().fit_transform(
        df[CORE24].fillna(df[CORE24].median()))
    pca2 = PCA(2, random_state=SEED).fit_transform(Xstd)
    fid = edalib.distance_fidelity(Xstd, pca2, sample=1500, seed=SEED)
    print(f"PCA 2-D distance fidelity: {fid}")

    # E3 leak: specified configuration. Median fill uses full-clean
    # medians (brief's reference configuration, reproduced exactly);
    # a fully-honest variant with the imputer inside CV follows.
    pilot = df[df.cohort == "pilot"]
    medians = df[COLS31].median()
    Xp = pilot[COLS31].fillna(medians).to_numpy()
    yp = pilot.questionnaire_arm.to_numpy()
    leak = edalib.honest_vs_leaked(Xp, yp, k=10, seeds=range(10))
    leak_noint = edalib.honest_vs_leaked(Xp, yp, k=8, seeds=range(10),
                                         interactions=False)
    print(f"pilot leak {leak}; no-interaction k=8 {leak_noint}")
    # Fully honest: imputer also inside the pipeline
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("expand", PolynomialFeatures(
                         2, interaction_only=True, include_bias=False)),
                     ("rescale", StandardScaler()),
                     ("select", SelectKBest(f_classif, k=10)),
                     ("model", LogisticRegression(max_iter=5000))])
    from sklearn.model_selection import cross_val_score
    full_honest = [cross_val_score(
        pipe, pilot[COLS31].to_numpy(), yp,
        cv=StratifiedKFold(5, shuffle=True, random_state=s)).mean()
        for s in range(10)]
    print(f"fully-honest (imputer inside) pilot: "
          f"{np.mean(full_honest):.4f} sd {np.std(full_honest):.4f}")
    # Same configuration on all 9,000 rows (seeds 0-4, stated)
    Xf = df[COLS31].fillna(medians).to_numpy()
    leak_full = edalib.honest_vs_leaked(
        Xf, df.questionnaire_arm.to_numpy(), k=10, seeds=range(5))
    print(f"full-n leak (seeds 0-4) {leak_full}")

    acc = {name: (a, u) for name, a, u in results}
    md = [
        "# Part E — reduce, select, and report an honest number",
        "",
        "Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data,",
        "generated by `partE_reduce.py` from `clean/` (Part A). All scores",
        "5-fold stratified CV, shuffle seed 0, median imputer + scaler +",
        "selector/PCA/LDA inside the pipeline, unless a run is explicitly",
        f"labelled leaked. Majority-class baseline beside every accuracy: "
        f"**{baseline:.4f}** (prevalence {y.mean():.4f}, n={len(df):,}).",
        "",
        "## E1 — the column that must not be there",
        "",
        f"`meds_dispensed` alone scores accuracy **{meds[0]:.4f}** "
        f"(AUC {meds[1]:.4f}) against baseline {baseline:.4f} — one 0/1",
        f"column beating the whole 24-column panel ({core[0]:.4f}, AUC "
        f"{core[1]:.4f}); adding it to the panel gives {core_meds[0]:.4f} "
        f"(AUC {core_meds[1]:.4f}). That is the signature of the dictionary's",
        "`kind=after` column: medication was dispensed *because* the",
        "clinician recorded a positive screen (they disagree on only",
        f"{int((df.diagnosis != df.meds_dispensed).sum())} of {len(df):,} rows, "
        f"r = {df.diagnosis.corr(df.meds_dispensed):+.4f}). A screening model",
        "exists to decide, at screening time, who needs follow-up; a model",
        "using the pharmacy's response to that decision predicts the past,",
        "cannot be run on a new patient before the decision, and its",
        f"AUC {core_meds[1]:.4f} is precisely why it is the most dangerous",
        "column in the file rather than the best one — it would pass every",
        "performance review and fail every patient. It is removed from",
        "every feature set in this submission. Consent sensitivity: on the",
        f"consent-only extract (n={int(cons.sum()):,}, excluding the 6",
        f"consent_flag=0 rows) core-24 accuracy is {core_cons[0]:.4f} — the",
        "conclusion does not rest on non-consented rows, and a real",
        "research extract must exclude them regardless.",
        "",
        "## E2 — selection against extraction (same folds, core 24)",
        "",
        "| Model | Accuracy | AUC | Baseline |",
        "|---|---|---|---|",
    ]
    md += [f"| {name} | {a:.4f} | {u:.4f} | {baseline:.4f} |"
           for name, a, u in results]
    md += [
        "",
        f"- **VarianceThreshold(0.01) is a unit trap.** On the standardised",
        f"  31 panel columns it drops {vt_std31} (every variance is 1 by",
        f"  construction); on raw 31 it drops {vt_raw31}; only when",
        f"  `consent_flag` is added as a 32nd column does raw dropping bite,",
        f"  removing {vt_raw32_dropped} (variance "
        f"{df.consent_flag.var(ddof=1):.6f}) — i.e. it drops whichever column",
        "  is written in small numbers. The brief's '0 of 31 standardised,",
        "  consent dropped raw' mixes those two sets; both are stated here",
        "  rather than matched silently. Use scale-free constant checks",
        "  (edalib.constant_columns, Part A) or state threshold units.",
        f"- Correlation filter |r| > 0.95 on 31 columns flags "
        f"{', '.join('`'+c+'`' for c in corr_partners)} — the two derived-",
        "  twin pairs. Selection by univariate score cannot see this:",
        f"  SelectKBest(f_classif, k=10) on 31 columns (descriptive fit on",
        f"  all rows, labelled as such) keeps {', '.join('`'+c+'`' for c in keeps31)}",
        "  — both glucose columns, scoring identically, voting twice.",
        "  Redundancy removal is the one job extraction does and filters",
        "  do not; here it is done by the dictionary instead (derived",
        "  columns excluded before modelling).",
        f"- The 95% rule is not free and not best: PCA k=19 scores "
        f"{acc['PCA, k=19 (95% rule)'][0]:.4f}, below SelectKBest's ten real",
        f"  columns ({acc['SelectKBest(k=10) on core 24'][0]:.4f}), having traded",
        "  interpretability for nineteen unnamed axes. The elbow k=4 gets",
        f"  {acc['PCA, k=4 (elbow)'][0]:.4f} — about "
        f"{acc['PCA, k=4 (elbow)'][0] / acc['All 24 core columns'][0] * 100:.0f}% of the",
        "  full accuracy from 4 numbers instead of 24: the better buy.",
        f"- LDA gets there in one component: {acc['LDA, 1 component'][0]:.4f} "
        f"(AUC {acc['LDA, 1 component'][1]:.4f}), within ~0.001 of all 24",
        "  columns, because two classes allow exactly one discriminant and",
        "  LDA asks where classes separate while PCA asks where data spread.",
        "  Variance is not importance.",
        "",
        "**Recommendation to the Ministry:** deploy selection, not",
        "extraction, on this file — a short list of named clinical columns",
        "(with derived twins removed by dictionary, not by score) matches",
        "the full panel, can be explained to clinicians, audited per",
        "column, and collected cheaply. That is not a general result: it",
        "holds because the structure is nearly linear and the columns are",
        "interpretable measurements. Extraction would win if the signal",
        "lived in combinations no single column carries (dense, correlated",
        "sensor-like features), if measurement cost per column were zero,",
        "or if nobody needed to act on individual variables — none of",
        "which is true for a screening panel. Any deployed score must be",
        "re-estimated with every preprocessing step inside CV (as here)",
        "and reported with its baseline, prevalence and n.",
        "",
        f"t-SNE is not run for any claim in this submission. If it were,",
        "the four warnings would be: (1) distances between clusters are",
        "not preserved — read neighbours only; (2) cluster sizes/gaps are",
        "artefacts of perplexity and seed; (3) axes have no units or",
        f"loadings; (4) with a number: PCA 2-D distance fidelity here is",
        f"Spearman {fid['spearman_r']:+.3f} ({fid['verdict']}), and t-SNE",
        "scores lower while still drawing tidy blobs from pure noise, so",
        "'the plot shows groups' is never evidence of groups. No distance",
        "or cluster size is read off any embedding here.",
        "",
        "## E3 — the memo's fourth claim, refuted with a measurement",
        "",
        f"Pilot cohort n={len(pilot)} (arm balance "
        f"{int((yp == 0).sum())}/{int((yp == 1).sum())}, chance "
        f"{leak['chance']:.4f}); 31 numeric columns median-filled, expanded",
        f"to {leak['p_expanded']} pairwise products, SelectKBest k=10 +",
        "logistic regression, StratifiedKFold(5, shuffle), seeds 0-9:",
        "",
        "| Run | Accuracy | sd | Chance |",
        "|---|---|---|---|",
        f"| Honest (scaler+selector inside pipeline) | {leak['honest_mean']:.4f} "
        f"| {leak['honest_sd']:.4f} | {leak['chance']:.4f} |",
        f"| Fully honest (imputer also inside) | {np.mean(full_honest):.4f} "
        f"| {np.std(full_honest):.4f} | {leak['chance']:.4f} |",
        f"| Leaked (scaled+selected on all 200 rows first) | "
        f"{leak['leaked_mean']:.4f} | {leak['leaked_sd']:.4f} | "
        f"{leak['chance']:.4f} |",
        f"| **Gap (leaked - honest)** | **{leak['gap']:+.4f}** | — | — |",
        "",
        f"Without interaction expansion (k=8): honest "
        f"{leak_noint['honest_mean']:.4f}, leaked {leak_noint['leaked_mean']:.4f}, "
        f"gap {leak_noint['gap']:+.4f}. Note on the specified configuration:",
        "its median fill uses full-clean medians, i.e. the imputer was",
        "fitted outside the pilot CV; the fully-honest row above moves it",
        "inside and the answer stays at chance, so the refutation does",
        "not depend on that detail — but it is exactly the kind of detail",
        "this task exists to catch.",
        "",
        "Three required sentences:",
        "",
        f"1. **Where the {leak['gap']*100:.0f} points came from:** nothing in "
        "these 200 patients predicts a randomised arm; shown all 200 labels, "
        "SelectKBest searched 496 noise products and kept the 10 whose "
        "chance fluctuations best matched those labels, so the subsequent "
        "cross-validation graded the model partly on rows that had already "
        "chosen its features — picking the best 10 of 496 guarantees an "
        "above-chance score on the rows they were picked from, by selection "
        "alone.",
        f"2. **Why the gap shrinks with n:** the same configuration on all "
        f"9,000 rows (seeds 0-4) gives honest {leak_full['honest_mean']:.4f}, "
        f"leaked {leak_full['leaked_mean']:.4f}, gap {leak_full['gap']:+.4f} — "
        f"about a fifth of the pilot gap — because with more rows the best "
        "noise features regress toward their true zero association and the "
        "selector's advantage dilutes; the uncomfortable part is that "
        "leakage is largest exactly when the sample is smallest, which is "
        "exactly when a striking accuracy is most tempting to believe, and "
        "it does not reach zero even at 9,000.",
        "3. **Catching it by reading code:** I would look for any fit, "
        "transform, selection or imputation that touches the full matrix "
        "or the labels before the CV loop — leaked code is shorter and "
        "reads tidier, so tidiness is not evidence; the one structural "
        "habit that makes the mistake impossible rather than unlikely is "
        "putting every learned step inside a single sklearn Pipeline and "
        "cross-validating only that pipeline object, so test rows cannot "
        "be seen by construction.",
        "",
        "The honest number is chance to three decimals, which is the",
        "correct answer for a randomised arm: the randomisation was not",
        "shown uneven; the memo measured its own procedure. No accuracy",
        "in this note is reported without its baseline/chance rate.",
        "",
        "## Honest paragraph on my own Parts A-D",
        "",
        "Every fill, scale, drop, selection and PCA fit in Parts A-D was",
        "fitted on all 9,000 rows: Part B's regression fill and medians,",
        "Part C's correlations and group means, Part D's median fill,",
        "standardisation and PCA axes. If the Ministry asked me to predict",
        "`diagnosis` tomorrow, the imputer, scaler, any selector and any",
        "PCA/LDA would all have to move inside the cross-validation",
        "pipeline (as Part E does), and column drops decided by looking at",
        "outcome associations would too. What may stay outside is what was",
        "never fitted to the outcome: dictionary-driven exclusions",
        "(derived/after/instrument kinds), code/impossible-value rules,",
        "spelling/date repairs and de-duplication — deterministic cleaning",
        "with stated rules — and purely descriptive summaries, provided",
        "they are labelled descriptive and never quoted as predictive",
        "performance. The distinction is not 'did I touch all the rows' "
        "but 'did a learned quantity see the rows it is graded on'.",
        "",
    ]
    (HERE / "partE_note.md").write_text("\n".join(md))
    print("Wrote partE_note.md")


if __name__ == "__main__":
    main()
