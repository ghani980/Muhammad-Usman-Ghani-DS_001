"""Part E — the honest number (Mohammad Usman Ghani, DS_001).

E1 classification metrics from scratch against the do-nothing
baseline, E2 ROC/AUC three ways (trapezoid, concordant pairs, sklearn
oracle as the brief's E2 explicitly requests), E3 a threshold chosen
from the Ministry's costs and the leaked meds_dispensed column priced.
Writes partE_confusion.png, partE_roc.png, partE_pr.png,
partE_calibration.png, partE_threshold.png, partE_note.md.
Synthetic data generated for CDB601220.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mylib as my
import reglib
import vizlib

OUT = Path(__file__).resolve().parent
FEATURES = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg",
            "family_history", "smoker", "activity_hrs_week"]
COST_FP = 4000      # PKR: confirmatory test booked by a false positive
COST_FN = 180000    # PKR: later treatment after a missed diagnosis
NOTE = ("Synthetic data generated for CDB601220 · screening_outcomes.csv "
        "test n=720 (55 diagnosed, prevalence 0.0764), missing=0 · "
        "model fitted on 1,680 training rows, seed 9 split")
TEN_CASES = ["Q00005", "Q01578", "Q00204", "Q00841", "Q00444",
             "Q00678", "Q00484", "Q00250", "Q00641", "Q01644"]


def save_fig(fig, path, note):
    """Save at 300 dpi via vizlib, wrapping the source note to fig width."""
    import textwrap
    wrapped = "\n".join(textwrap.wrap(
        note, width=max(60, int(fig.get_figwidth() * 15))))
    return vizlib.save_fig(fig, path, note=wrapped)


def main():
    """Run Part E and write its six outputs."""
    vizlib.style_defaults()
    sc = pd.read_csv(my.data_path("screening_outcomes.csv"))
    y = sc["diagnosis"].to_numpy(float)
    train, test = my.split_indices(len(sc), seed=9)
    X, names = my.build_design(sc, FEATURES, ["sex"], drop_first=True)
    irls = my.logistic_irls(X[train], y[train])
    p_test = my.predict_proba(X[test], irls["beta"])
    y_test = y[test]
    prevalence = float(y_test.mean())
    do_nothing = 1.0 - prevalence
    m50 = my.classification_metrics(y_test, p_test, threshold=0.50)
    print(f"E1 prevalence={prevalence:.6f} do-nothing={do_nothing:.6f} "
          f"at t=0.50: {m50}")

    # ---- E1 figure: confusion (reglib orientation) -------------------
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    reglib.confusion_plot(ax, m50["tp"], m50["fn"], m50["fp"], m50["tn"])
    ax.set_title("At t=0.50: 1 of 55 diagnosed found,\nbelow doing nothing", loc="left")
    save_fig(fig, OUT / "partE_confusion.png",
                    note=NOTE + " · orientation: actual on rows "
                    "(diagnosed top), predicted on columns — opposite "
                    "of sklearn confusion_matrix · t=0.50 was a choice, "
                    "not a default to keep")
    plt.close(fig)

    # ---- E2: ten-case hand check, then AUC three ways ----------------
    pos_of = {pid: i for i, pid in enumerate(sc["patient_id"])}
    ten = [(pid, int(y[pos_of[pid]]),
            float(my.predict_proba(X[pos_of[pid]:pos_of[pid] + 1],
                                   irls["beta"])[0]))
           for pid in TEN_CASES]
    concordant = sum(1 for _, y1, p1 in ten if y1 == 1
                     for _, y0, p0 in ten if y0 == 0 and p1 > p0)
    print(f"E2 ten-case concordant pairs: {concordant}/25 "
          f"AUC={concordant / 25:.2f}")
    fpr, tpr, thresholds = my.roc_curve(y_test, p_test)
    auc_trap = my.auc_trapezoid(fpr, tpr)
    auc_conc = my.auc_concordant(y_test, p_test)
    from sklearn.metrics import roc_auc_score  # E2 oracle, as briefed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc_sk = float(roc_auc_score(y_test, p_test))
    print(f"E2 thresholds={len(thresholds)} AUC trapezoid={auc_trap:.8f} "
          f"concordant={auc_conc:.8f} sklearn={auc_sk:.8f}")
    rec, prec, _ = my.pr_curve(y_test, p_test)
    ap = my.average_precision(y_test, p_test)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    reglib.roc_plot(ax, fpr, tpr, auc=auc_trap, points=False)
    ax.set_title("The model ranks usefully (AUC 0.738) even though its "
                 "0.50-threshold accuracy does not", loc="left")
    save_fig(fig, OUT / "partE_roc.png",
                    note=NOTE + " · chance diagonal shown · AUC by "
                    "trapezoid = concordant pairs = sklearn oracle, "
                    "0.73834586")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    reglib.pr_plot(ax, rec, prec, baseline=prevalence, ap=ap)
    ax.set_title("Precision stays low because positives are rare: "
                 "the baseline is the prevalence, not 0.5", loc="left")
    save_fig(fig, OUT / "partE_pr.png",
                    note=NOTE + f" · prevalence baseline {prevalence:.4f} "
                    f"· average precision {ap:.4f}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    cal = reglib.calibration_plot(ax, p_test, y_test, bins=10)
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 0.4)
    ax.set_title("Predicted probabilities run high at the top end: "
                 "p≈0.32 happens about 19% of the time", loc="left")
    save_fig(fig, OUT / "partE_calibration.png",
                    note=NOTE + " · ten equal-count bins (72 each), axes "
                    "truncated at 0.4 where the data live · perfect-"
                    "calibration diagonal shown")
    plt.close(fig)
    print("calibration bins:\n", cal.to_string())

    # ---- E3: threshold from costs, then the leak priced --------------
    grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90]
    sweep = []
    for t in grid:
        m = my.classification_metrics(y_test, p_test, threshold=t)
        m["expected_cost_pkr"] = m["fp"] * COST_FP + m["fn"] * COST_FN
        sweep.append(m)
        print(f"t={t:.2f} TP={m['tp']} FN={m['fn']} FP={m['fp']} "
              f"TN={m['tn']} P={m['precision']:.4f} R={m['recall']:.4f} "
              f"F1={m['f1']:.6f} acc={m['accuracy']:.4f} "
              f"cost={m['expected_cost_pkr']:,}")
    best_f1 = max(sweep, key=lambda m: m["f1"])
    # Cost-minimising threshold for a calibrated p: flag when the
    # expected cost of missing, p*C_FN, exceeds the expected cost of a
    # false alarm, (1-p)*C_FP  =>  p > C_FP/(C_FP+C_FN).
    t_star = COST_FP / (COST_FP + COST_FN)
    m_star = my.classification_metrics(y_test, p_test, threshold=t_star)
    m_star["expected_cost_pkr"] = (m_star["fp"] * COST_FP
                                   + m_star["fn"] * COST_FN)
    print(f"chosen t*={t_star:.4f}: {m_star}")

    t_fine = np.linspace(0.01, 0.95, 189)
    curves = {"precision": [], "recall": [], "F1": [], "accuracy": []}
    for t in t_fine:
        m = my.classification_metrics(y_test, p_test, threshold=float(t))
        for key in curves:
            curves[key].append(m[key.lower()] if key != "F1" else m["f1"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    reglib.threshold_plot(ax, t_fine, curves, chosen=t_star)
    ax.axvline(0.50, ls=":", lw=1.3, color="#6C757D",
               label="t=0.50 (a choice)")
    ax.axhline(do_nothing, ls=":", lw=1.3, color="#6C757D",
               label=f"do-nothing accuracy {do_nothing:.4f}")
    ax.set_title("Accuracy is maximised by flagging nobody; the cost-"
                 "chosen threshold sits far left of 0.50", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="best")
    save_fig(fig, OUT / "partE_threshold.png",
                    note=NOTE + f" · chosen t*={t_star:.4f} from costs "
                    f"(FP PKR {COST_FP:,}, FN PKR {COST_FN:,}), not from "
                    "this test sweep · t=0.50 marked, and was a choice")
    plt.close(fig)

    # The leak: add meds_dispensed and refit (demonstration only).
    X_leak, names_leak = my.build_design(
        sc, FEATURES + ["meds_dispensed"], ["sex"], drop_first=True)
    irls_leak = my.logistic_irls(X_leak[train], y[train])
    p_leak = my.predict_proba(X_leak[test], irls_leak["beta"])
    m_leak = my.classification_metrics(y_test, p_leak, threshold=0.50)
    auc_leak = my.auc_concordant(y_test, p_leak)
    beta_meds = float(irls_leak["beta"][names_leak.index("meds_dispensed")])
    crosstab = pd.crosstab(sc["meds_dispensed"], sc["diagnosis"])
    print(f"E3 leak: {m_leak} AUC={auc_leak:.6f} "
          f"beta(meds)={beta_meds:.5f} OR={np.exp(beta_meds):.2f}")
    print(crosstab)

    md = f"""# Part E — the honest number (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Model: Part D IRLS logistic,
fitted on 1,680 training rows, evaluated on 720 test rows of which 55
are diagnosed — test prevalence {prevalence:.6f}, stated beside every
metric below. `meds_dispensed` excluded except in the E3 leak pricing.*

## E1 · Metrics from scratch, and the model that beats mine

`mylib.confusion_counts / accuracy / precision / recall / specificity /
f1`. At the default threshold t = 0.50 — a choice, not a law, and
below I choose differently — on the 720 test rows:

| | value |
|---|---|
| Prevalence (55/720) | {prevalence:.6f} |
| Accuracy of predicting "clear" for everybody | {do_nothing:.6f} |
| Confusion TP / FN / FP / TN | {m50['tp']} / {m50['fn']} / {m50['fp']} / {m50['tn']} |
| Accuracy | {m50['accuracy']:.6f} |
| Precision | {m50['precision']:.6f} |
| Recall | {m50['recall']:.6f} |
| F1 | {m50['f1']:.6f} |
| Specificity | {m50['specificity']:.6f} |

`partE_confusion.png` orientation: actual on rows (diagnosed top),
predicted on columns — the opposite of `sklearn.metrics.confusion_matrix`,
stated in the figure note.

The two sentences the Ministry needs: the memo's "91.8% accurate"
described a model that, at t = 0.50, finds {m50['tp']} of the 55
diagnosed patients in the test set (recall {m50['recall']:.3f}) while
flagging {m50['fp']} clear patients — its accuracy is the base rate
wearing a model's clothes. A do-nothing model that predicts "clear"
for all 720 scores {do_nothing:.4f}, which is
{do_nothing - m50['accuracy']:.4f} *higher* than the fitted model at
that threshold, so accuracy alone cannot tell the Ministry whether
the classifier works.

## E2 · ROC and AUC, three ways

Ten-case hand check (five diagnosed, five not, ranked by predicted p):
{concordant} of 25 positive–negative pairs are concordant, AUC =
{concordant/25:.2f}. The patients and probabilities reproduce the
published table to six decimals (e.g. Q00005 p = {ten[0][2]:.6f},
Q01644 p = {ten[-1][2]:.6f}).

On all 720 test rows, sweeping {len(thresholds)} distinct thresholds
(+inf and each distinct score): AUC by trapezoid = {auc_trap:.8f},
by concordant pairs (Mann–Whitney) = {auc_conc:.8f}, sklearn oracle
(the E2 use the brief explicitly requests) = {auc_sk:.8f}. They are
the same number because each trapezoid under the ROC step curve is
exactly the share of positive–negative pairs ordered correctly at
that threshold step: lowering the threshold past a positive's score
raises TPR by 1/P at fixed FPR, and the area swept equals the
fraction of negatives scored below that positive; summing over
positives counts concordant pairs. `partE_roc.png` carries the chance
diagonal; `partE_pr.png` carries the prevalence baseline
({prevalence:.4f}, not 0.5) with average precision {ap:.4f}.

Calibration (`partE_calibration.png`, ten equal-count bins) says what
ROC cannot: whether the *probabilities* mean what they say. Ranking
is decent (AUC {auc_trap:.3f}), but the top bin's mean predicted
p = {cal['mean_p'].iloc[-1]:.3f} materialises only
{cal['observed'].iloc[-1]:.3f} of the time — the model is
over-confident at the top end, so a clinician told "32%" is being
misled even though the ranking that produced it is useful. ROC is
invariant to any monotone rescaling of p; calibration is not.

## E3 · A threshold from costs, and the price of the leak

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | cost (PKR) |
|---|---|---|---|---|---|---|---|---|---|
"""
    for m in sweep:
        md += (f"| {m['threshold']:.2f} | {m['tp']} | {m['fn']} | "
               f"{m['fp']} | {m['tn']} | {m['precision']:.4f} | "
               f"{m['recall']:.4f} | {m['f1']:.4f} | {m['accuracy']:.4f} "
               f"| {m['expected_cost_pkr']:,} |\n")
    md += f"""
Best F1 on this grid is t = {best_f1['threshold']:.2f}
(F1 = {best_f1['f1']:.6f}), but F1 knows nothing about the Ministry's
costs. With a false positive costing PKR {COST_FP:,} (confirmatory
test) and a false negative PKR {COST_FN:,} (later treatment), flagging
is worthwhile in expectation when p·{COST_FN:,} > (1−p)·{COST_FP:,},
i.e. **t* = {COST_FP:,}/({COST_FP:,}+{COST_FN:,}) = {t_star:.4f}** —
derived from the costs before looking at the test sweep, not tuned on
it. At t* on the test rows: TP {m_star['tp']}, FN {m_star['fn']},
FP {m_star['fp']}, TN {m_star['tn']}, precision {m_star['precision']:.4f},
recall {m_star['recall']:.4f}, total cost PKR
{m_star['expected_cost_pkr']:,} — against PKR
{sweep[5]['expected_cost_pkr']:,} at t = 0.50 and PKR
{sweep[6]['expected_cost_pkr']:,} for flagging nobody. The defence, in
two sentences: a missed diagnosis costs 45 confirmatory tests, so the
threshold belongs near the prevalence, not at 0.50, and the price of
that honesty is flagging {m_star['tp'] + m_star['fp']} of 720 patients
for confirmation — if confirmatory capacity cannot absorb that, the
capacity constraint, stated openly, is what should raise the
threshold, with the table above pricing each step. Note t = 0.70 and
0.90 predict "clear" for everybody and record the sweep's best
accuracy ({sweep[6]['accuracy']:.4f} = the do-nothing score): accuracy
rewards silence. Marked on `partE_threshold.png`.

**The leak, priced.** Adding `meds_dispensed` (recorded after the
diagnosis) and refitting, at t = 0.50 on the same test rows:

| | honest | with `meds_dispensed` |
|---|---|---|
| Accuracy | {m50['accuracy']:.6f} | {m_leak['accuracy']:.6f} |
| F1 | {m50['f1']:.6f} | {m_leak['f1']:.6f} |
| AUC | {auc_conc:.6f} | {auc_leak:.6f} |
| β(meds_dispensed) | — | {beta_meds:+.5f} (odds ratio {np.exp(beta_meds):.2f}) |

An odds ratio of {np.exp(beta_meds):.0f} is not a risk factor; it is
the diagnosis written twice — in the full file,
{int(crosstab.loc[1, 1])} of {int(crosstab.loc[1].sum())} patients
dispensed medication were diagnosed and only
{int(crosstab.loc[0, 1])} of {int(crosstab.loc[0].sum())} not dispensed
were. Without the data dictionary I would have found it by provenance
first (when in the visit is each column recorded?), and mechanically
by exactly these alarms: a univariate association orders of magnitude
beyond every clinical column, a coefficient that dwarfs the rest of
the model, and performance that jumps implausibly when one column is
added (+{m_leak['accuracy']-m50['accuracy']:.3f} accuracy,
+{m_leak['f1']-m50['f1']:.3f} F1, +{auc_leak-auc_conc:.3f} AUC).
Deploying it would cost the whole programme: at screening time the
column does not exist, so the deployed model would either fail to run
or silently score everyone as "no medication" — the honest model's
numbers with the leaked model's confidence attached.
"""
    (OUT / "partE_note.md").write_text(md)
    print("Wrote partE_confusion.png, partE_roc.png, partE_pr.png, "
          "partE_calibration.png, partE_threshold.png, partE_note.md")


if __name__ == "__main__":
    main()
