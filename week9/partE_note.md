# Part E — the honest number (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Model: Part D IRLS logistic,
fitted on 1,680 training rows, evaluated on 720 test rows of which 55
are diagnosed — test prevalence 0.076389, stated beside every
metric below. `meds_dispensed` excluded except in the E3 leak pricing.*

## E1 · Metrics from scratch, and the model that beats mine

`mylib.confusion_counts / accuracy / precision / recall / specificity /
f1`. At the default threshold t = 0.50 — a choice, not a law, and
below I choose differently — on the 720 test rows:

| | value |
|---|---|
| Prevalence (55/720) | 0.076389 |
| Accuracy of predicting "clear" for everybody | 0.923611 |
| Confusion TP / FN / FP / TN | 1 / 54 / 5 / 660 |
| Accuracy | 0.918056 |
| Precision | 0.166667 |
| Recall | 0.018182 |
| F1 | 0.032787 |
| Specificity | 0.992481 |

`partE_confusion.png` orientation: actual on rows (diagnosed top),
predicted on columns — the opposite of `sklearn.metrics.confusion_matrix`,
stated in the figure note.

The two sentences the Ministry needs: the memo's "91.8% accurate"
described a model that, at t = 0.50, finds 1 of the 55
diagnosed patients in the test set (recall 0.018) while
flagging 5 clear patients — its accuracy is the base rate
wearing a model's clothes. A do-nothing model that predicts "clear"
for all 720 scores 0.9236, which is
0.0056 *higher* than the fitted model at
that threshold, so accuracy alone cannot tell the Ministry whether
the classifier works.

## E2 · ROC and AUC, three ways

Ten-case hand check (five diagnosed, five not, ranked by predicted p):
16 of 25 positive–negative pairs are concordant, AUC =
0.64. The patients and probabilities reproduce the
published table to six decimals (e.g. Q00005 p = 0.600578,
Q01644 p = 0.004317).

On all 720 test rows, sweeping 721 distinct thresholds
(+inf and each distinct score): AUC by trapezoid = 0.73834586,
by concordant pairs (Mann–Whitney) = 0.73834586, sklearn oracle
(the E2 use the brief explicitly requests) = 0.73834586. They are
the same number because each trapezoid under the ROC step curve is
exactly the share of positive–negative pairs ordered correctly at
that threshold step: lowering the threshold past a positive's score
raises TPR by 1/P at fixed FPR, and the area swept equals the
fraction of negatives scored below that positive; summing over
positives counts concordant pairs. `partE_roc.png` carries the chance
diagonal; `partE_pr.png` carries the prevalence baseline
(0.0764, not 0.5) with average precision 0.1818.

Calibration (`partE_calibration.png`, ten equal-count bins) says what
ROC cannot: whether the *probabilities* mean what they say. Ranking
is decent (AUC 0.738), but the top bin's mean predicted
p = 0.319 materialises only
0.194 of the time — the model is
over-confident at the top end, so a clinician told "32%" is being
misled even though the ranking that produced it is useful. ROC is
invariant to any monotone rescaling of p; calibration is not.

## E3 · A threshold from costs, and the price of the leak

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | cost (PKR) |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 50 | 5 | 392 | 273 | 0.1131 | 0.9091 | 0.2012 | 0.4486 | 2,468,000 |
| 0.10 | 37 | 18 | 195 | 470 | 0.1595 | 0.6727 | 0.2578 | 0.7042 | 4,020,000 |
| 0.15 | 22 | 33 | 115 | 550 | 0.1606 | 0.4000 | 0.2292 | 0.7944 | 6,400,000 |
| 0.20 | 14 | 41 | 65 | 600 | 0.1772 | 0.2545 | 0.2090 | 0.8528 | 7,640,000 |
| 0.30 | 8 | 47 | 22 | 643 | 0.2667 | 0.1455 | 0.1882 | 0.9042 | 8,548,000 |
| 0.50 | 1 | 54 | 5 | 660 | 0.1667 | 0.0182 | 0.0328 | 0.9181 | 9,740,000 |
| 0.70 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | 9,900,000 |
| 0.90 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | 9,900,000 |

Best F1 on this grid is t = 0.10
(F1 = 0.257840), but F1 knows nothing about the Ministry's
costs. With a false positive costing PKR 4,000 (confirmatory
test) and a false negative PKR 180,000 (later treatment), flagging
is worthwhile in expectation when p·180,000 > (1−p)·4,000,
i.e. **t* = 4,000/(4,000+180,000) = 0.0217** —
derived from the costs before looking at the test sweep, not tuned on
it. At t* on the test rows: TP 54, FN 1,
FP 572, TN 93, precision 0.0863,
recall 0.9818, total cost PKR
2,468,000 — against PKR
9,740,000 at t = 0.50 and PKR
9,900,000 for flagging nobody. The defence, in
two sentences: a missed diagnosis costs 45 confirmatory tests, so the
threshold belongs near the prevalence, not at 0.50, and the price of
that honesty is flagging 626 of 720 patients
for confirmation — if confirmatory capacity cannot absorb that, the
capacity constraint, stated openly, is what should raise the
threshold, with the table above pricing each step. Note t = 0.70 and
0.90 predict "clear" for everybody and record the sweep's best
accuracy (0.9236 = the do-nothing score): accuracy
rewards silence. Marked on `partE_threshold.png`.

**The leak, priced.** Adding `meds_dispensed` (recorded after the
diagnosis) and refitting, at t = 0.50 on the same test rows:

| | honest | with `meds_dispensed` |
|---|---|---|
| Accuracy | 0.918056 | 0.966667 |
| F1 | 0.032787 | 0.796610 |
| AUC | 0.738346 | 0.968530 |
| β(meds_dispensed) | — | +6.42007 (odds ratio 614.05) |

An odds ratio of 614 is not a risk factor; it is
the diagnosis written twice — in the full file,
208 of 282 patients
dispensed medication were diagnosed and only
15 of 2118 not dispensed
were. Without the data dictionary I would have found it by provenance
first (when in the visit is each column recorded?), and mechanically
by exactly these alarms: a univariate association orders of magnitude
beyond every clinical column, a coefficient that dwarfs the rest of
the model, and performance that jumps implausibly when one column is
added (+0.049 accuracy,
+0.764 F1, +0.230 AUC).
Deploying it would cost the whole programme: at screening time the
column does not exist, so the deployed model would either fail to run
or silently score everyone as "no medication" — the honest model's
numbers with the leaked model's confidence attached.
