# Week 9 checklist — Mohammad Usman Ghani (DS_001)

Synthetic data generated for CDB601220. Every number below was computed
by `mylib.py` (no sklearn import; oracle comparisons only where the
brief sanctions them: B6, D5, E2). `test_mylib.py` asserts 157
published checkpoints and passes; discrepancies are flagged, not hidden.

## Task A — design matrix (`partA_design.py`, `partA_audit.txt`, `partA_rules.md`)
- [x] A1 own `audit_design()` (n, p, rank, deficiency, cond(X), cond(X'X),
      digits lost, constant/NaN columns) on three matrices; cross-checked
      against `reglib.condition_report`.
      M1 1400×13 rank 13 cond 2.5180e6 · M2 1400×14 rank 13 ·
      M3 rank 4, R² on components = 1.0000000000.
- [x] A2 dummy trap: dependent set intercept − East − North − South −
      West = 0 via SVD null space; `inv(X'X)` does not raise, returns
      noise, fit R² ≪ 0; dummy correlations ≈ −0.33 so no pairwise twin.
- [x] A3 rule for what may enter X (component / derived / after, by
      provenance when `kind` is unlabelled); sd(income)=248,695.00,
      sd(bmi)=4.6900, ratio 53,027×.
- ⚠ Flagged: published M2 cond(X)=2.4535e21 vs mine 2.6962e21 — both are
  ratios over a ~1e-15 singular value (platform rounding noise).
  Also `edalib.twin_columns()` pairwise `pairs` misses the trap as the
  brief says, but its regression-based `dependent` check does flag each
  dummy, contrary to the brief's blanket statement.

## Task B — linear, five ways (`partB_linear.py`, `partB_solvers.csv`,
`partB_convergence.png`, `partB_path.png`, `partB_byhand.md`)
- [x] B1 ols_six by hand: X'X=diag(6,4,6), X'y=(300,32,18), β=(50,8,3),
      e=(+1,−1,−2,+2,+1,−1), SSE/SST/SSR=12/322/310, R²=155/161,
      σ²=4, se=(0.816497,1,0.816497), t(β₁)=8; orthogonality + se(β₁)=1
      explained; ols_five β=(20,10), R²=10/11, RMSE 4.472136, MAE 4.
- [x] B2 five solvers (inv / solve / Cholesky with own triangular
      solves / QR / SVD-pinv) on M1, solver table + agreement matrix +
      timings; worst disagreement 6.2e-10 (< 4e-9);
      β(severity)=+2817.22, β(visits)=−591.49, β(insured)=−1353.04.
      QR preferred because normal equations square cond(X).
- [x] B3 same five on singular M2: solve/QR/pinv (and Cholesky here)
      fit at R²=0.830681 with unrelated coefficients; inv fit R²≪0;
      pinv = minimum-norm, max|β|=6605.58; fix = drop_first (East ref).
- [x] B4 GD raw η=0.1 diverged 2 steps, η=1e-6 diverged 3 steps,
      η=1e-12/1e-14 stalled at 20,000 with β≈0; standardised η=0.5
      converges to J=3,148,538.29743937 = QR optimum, back-transform
      derived and verified; one convergence figure, exact J as target.
- [x] B5 two-parameter descent path (visits only, raw, η=0.02, exact
      solution starred) + what the path shape shows.
- [x] B6 oracle: sklearn vs QR agreement reported as comparison only.
- ⚠ Flagged: singular-matrix max|β|/inv-R² digits are platform noise
  (published inv R²=−111.02, mine −28.78; pattern asserted in tests).
  Standardised GD count 623 vs published 617 — stopping rule
  (max|Δβ|<1e-12) is stated by me, not published by the brief;
  J and back-transform agreement (1.09e-11) match.
  sklearn 1.10 default `tol=1e-6` now truncates singular values
  (rank-11 fit, agreement 8408); with `tol=1e-12` agreement 3.7e-10.

## Task C — is it any good (`partC_evaluate.py`, `partC_metrics.csv`,
`partC_residuals.png`, `partC_signflip.png`, `partC_note.md`)
- [x] C1 r2/adj_r2/rmse/mae/mape/residual-SE from scratch, verified on
      ols_five; why R² cannot fall and why adjusted R² exists.
- [x] C2 memo model reproduced (train R² 0.930530, test 0.938909,
      adj 0.929594, test RMSE 1,547.41) vs honest (0.827416 / 0.835934 /
      0.825272 / 2,535.87; test MAE 2,018.15; sd(y)=6,100.60);
      component-column refutation; five noise columns: R² rises every
      time, adjusted R² falls overall.
- [x] C3 sign flip +1,711.87 → −572.65, β(severity)=+2,837.24,
      r=+0.854553; 9/9 one-point bands and 10/10 deciles negative;
      pooled-vs-within figure; Ministry sentences, no causal verbs.
- [x] C4 residual panel (honest model, 979 training rows stated),
      coefficient table with se/t matching published values, three
      drop candidates, |t|<1 for chronic_conditions interpreted, no p-values.
- ⚠ Flagged: published noise-column digits use an unpublished draw;
  seed-9 draw reproduces the qualitative checkpoint only.

## Task D — logistic, twice (`partD_logistic.py`, `partD_convergence.png`,
`partD_coefficients.csv`, `partD_byhand.md`)
- [x] D1 logit_four by hand: p=0.5, J=ln2, ∂J/∂b=0, ∂J/∂w=−0.5,
      one η=1 step w=0.5, p and J exact; separability shown via IRLS
      and GD weight growth with boundary fixed at 2.5000000.
- [x] D2 GD raw η=0.1/1e-4/1e-6 not converged in 30,000 steps
      (η=0.1 worse than ln 2); standardised η=0.5 converges to
      log-loss 0.28036271, back-transformed agreement 4.07e-8.
- [x] D3 IRLS on raw columns, solve never inverse, log-loss 0.28036271,
      β(intercept)=−10.861764, β(glucose)=+0.031866,
      β(family_history)=+0.769996, β(activity)=−0.173354;
      scale-invariance vs cost explained.
- [x] D4 every coefficient as odds ratio + plain-English sentence in
      CSV; OR 2.16 moves p=0.05→0.102 and p=0.40→0.590, shown.
- [x] D5 oracle with C=1e12; why C must be huge.
- ⚠ Flagged: IRLS 8 steps vs published 9 (counting/stopping rule);
  standardised GD 1,046 vs 1,055 steps (same reason);
  separable IRLS-40 β and raw η=0.1 log-loss are damping/clipping/
  trajectory-dependent and do not reproduce under exact Newton /
  unclipped log-loss — growth, boundary and verdict asserted instead.
  Oracle agreement 1.67e-5 vs published ≈8.2e-6 (solver version).

## Task E — the honest number (`partE_honest.py`, five PNGs, `partE_note.md`)
- [x] E1 confusion/accuracy/precision/recall/specificity/F1 from
      scratch; prevalence 0.076389 and do-nothing 0.923611 beside every
      metric; t=0.50 confusion 1/54/5/660, accuracy 0.918056,
      precision 0.166667, recall 0.018182, F1 0.032787,
      specificity 0.992481; confusion orientation stated (opposite sklearn).
- [x] E2 ten-case hand check 16/25 → AUC 0.64; 721 thresholds;
      AUC trapezoid = concordant = sklearn = 0.73834586, equivalence
      explained; ROC with chance diagonal, PR with prevalence baseline,
      calibration plot + what it says that ROC cannot.
- [x] E3 threshold sweep table reproduced; best F1 t=0.10 (0.257840);
      shipped threshold t\*=4000/184000=0.0217 derived from FP/FN costs
      (not tuned on test), marked on threshold plot; t=0.70 best-accuracy
      trap noted; leak priced: accuracy 0.966667, F1 0.796610,
      AUC 0.968530, β(meds)=+6.42007, OR 614.05; how to find it without
      the dictionary and deployment cost stated.

## Task F — bonus 1, ridge (`partF_ridge.py`, `partF_ridge.csv`,
`partF_ridge.png`, `partF_note.md`)
- [x] Ridge β=(X'X+λI)⁻¹X'y via solve on singular M2; any λ>0 unique
      (min eigenvalue = λ, verified); path λ=1e-8…1e6 traced;
      λ→0 limit = pinv minimum-norm solution, explained via SVD
      shrinkage factors; λ chosen by own 5-fold CV (standardised inside
      folds): best λ=1e-8, i.e. shrinkage does not help prediction here —
      ridge's gift is algebraic uniqueness, reported honestly.

## Hygiene
- [x] Exact hand-in names; README.md ten lines; requirements.txt with
      versions used (Python 3.12.3); seed 9 stated wherever random;
      split 979/421 and 1680/720 by the published rule; scalers fitted
      on training rows only; raw `data/` not re-committed (resolution:
      $DV_DATA_DIR/week9/assignments/data → ./data →
      ../../source/week9/assignments/data, else error naming the course repo).
- [x] `mylib.py` importable from the week9 folder, docstring on every
      function, no sklearn/statsmodels/scipy import (grep-verified and
      asserted in test_mylib.py); course toolkits vizlib/edalib/reglib
      copied with attribution headers, used for plotting/diagnostics only.
- [x] Charts: finding titles, source notes with n/missing/synthetic
      CDB601220 disclaimer, 300 dpi, fig/ax throughout, Okabe–Ito
      CVD-safe palette (+ markers/labels where a fourth hue appears),
      no dual axes, no truncated bar axes (no bar charts), chance
      diagonal on ROC, prevalence baseline on PR.
- [x] All scripts + test_mylib.py run in README order from a foreign
      working directory and regenerate outputs; 157/157 checks pass.
- [x] No human/reader results invented; no causal verbs for coefficients;
      no odds ratio reported as probability/risk; no R² for logistic;
      threshold 0.50 always stated as a choice.
