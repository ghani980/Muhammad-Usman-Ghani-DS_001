# Part D — logistic regression, built twice (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Screening design: intercept +
seven measured clinical columns + `sex=M` (female reference);
`meds_dispensed` excluded — it is recorded after the diagnosis
(Part E prices it). Train design 1680×9, rank 9,
cond(X) = 1.9095e+03. Split seed 9: 1,680 train / 720 test.
J(β) = −(1/n)Σ[y log p + (1−y) log(1−p)], p = σ(Xβ); stopping rule
max|Δβ| < 1e-10 unless a fixed step count is stated.*

## D1 · By hand on `logit_four.csv`

At w = b = 0 every p = 0.5, so J = ln 2 = 0.6931471806.
∂J/∂b = 0.0 exactly, because the intercept gradient is
mean(p − y) = 0.5 − 0.5: two passes, two fails, predictions all 0.5.
∂J/∂w = -0.5 exactly. One gradient step at η = 1 gives
w = 0.5, b = 0.0, p = (0.622459, 0.731059, 0.817574, 0.880797),
J = 0.6539199902.

**Separability.** These four points are perfectly separable, so the
log-likelihood keeps increasing as the weights scale up and the
maximum-likelihood weights do not exist: every solver keeps growing
them until stopped. IRLS (exact Newton steps, tol disabled):

| IRLS steps | β | log-loss | boundary −β₀/β₁ |
|---|---|---|---|
| 10 | (-46.68, 18.67) | 4.411e-05 | 2.5000000 |
| 20 | (-96.68, 38.67) | 2.002e-09 | 2.5000000 |
| 30 | (-146.68, 58.67) | 9.075e-14 | 2.5000000 |
| 38 (then X'WX numerically singular) | (-186.68, 74.67) | 1.525e-17 | 2.5000000 |

Gradient descent at η = 1 shows the same growth more slowly:
10 steps β = (-1.24, 0.69), boundary 1.7879; 100 steps β = (-5.72, 2.40), boundary 2.3874; 1000 steps β = (-14.32, 5.80), boundary 2.4681.

*Flagged:* the published checkpoint is IRLS after 40 iterations at
β ≈ (−118.29, +47.32), log-loss 2.86e-11. Exact Newton steps here pass
that log-loss by step ~25 and reach β = (-186.7,
74.7) before W underflows and X'WX becomes
numerically singular at step 39 (caught and reported
by `mylib.logistic_irls`, verdict "singular"). Their solver evidently
damps or floors something mine does not; the reproducible facts are
the ones that matter: weights grow without bound, log-loss → 0, and
the boundary stays at 2.5000000. The boundary is the quantity to
report because it is identified by the data — where p crosses 0.5 —
while the weight magnitude is set only by when you stopped.

## D2 · Gradient descent on `screening_outcomes.csv`

Raw columns, 30,000-step budget, β₀ = 0:

| η | Verdict | Train log-loss | max\|β − β_IRLS\| |
|---|---|---|---|
| 0.1 | max_iter (not converged) | 88.42287368 | 30.73 |
| 0.0001 | max_iter (not converged) | 0.32231559 | 10.84 |
| 1e-06 | max_iter (not converged) | 0.33158305 | 10.86 |

η = 0.1 ends far worse than the 0.693 from predicting 0.5
for everybody. *Flagged:* the published η = 0.1 log-loss is 2.76310211;
the exact (unclipped) log-loss of my endpoint is
88.42287368, and clipping p at 1e-15 in the cost
would report a different number again. In the saturated regime the
reported loss is a property of the clipping convention and the exact
trajectory, not of the data; the verdict — not converged, worse than
chance — is robust. The η = 1e-4 / 1e-6 losses reproduce to ~1e-7.

Standardised with **training-row** means/sds, η = 0.5: converged in
1046 steps to train log-loss 0.28036271,
and after back-transforming (β_j = β̃_j/sd_j,
β₀ = β̃₀ − Σβ̃_j μ_j/sd_j) max|β − β_IRLS| = 4.070e-08.
*Flagged:* published count 1,055 steps, agreement ≈ 4.0e-8; with my
stated stopping rule I get 1046 steps and
4.070e-08. Same optimum, rule-dependent count.

## D3 · Newton–Raphson / IRLS on the raw columns

β ← β + (X'WX)⁻¹X'(y − p) via a solve, never an inverse, W = diag(p(1−p)).
Converged in **8 iterations** (published 9 — one step of
counting/stopping-rule difference; the log-loss agrees) to train
log-loss 0.28036271. β(intercept) =
-10.861764, β(glucose_mgdl) =
+0.031866,
β(family_history) = +0.769996,
β(activity_hrs_week) =
-0.173354. See
`partD_convergence.png`.

Why Newton did not care about scale: (X'WX)⁻¹ is the inverse curvature,
so each axis is rescaled by its own second derivative — a column
measured in hundreds gets a proportionally smaller step automatically,
where a fixed η must compromise between the stiffest and softest axes
and ends up serving neither. The price is forming and solving a p×p
system (X'WX) every iteration: O(np² + p³) per step against gradient
descent's O(np), plus storing/factoring that matrix, and Newton can
overshoot or hit a singular X'WX (separability, D1) where gradient
descent merely crawls. Choose gradient descent when p is large,
data arrive as a stream, or only an approximate optimum is needed;
choose IRLS at this size, where 8 exact steps beat
1046 approximate ones.

## D4 · Coefficients as odds ratios

Full table with one plain-English sentence each:
`partD_coefficients.csv`. Headlines: family history odds ratio
2.15976, activity 0.84084
per hour, glucose 1.03238
per mg/dL. A coefficient of +0.77 is not "77% more likely": it
multiplies the *odds* by 2.16. The same odds ratio moves
probabilities differently depending where they start: a patient at
p = 0.05 goes to p = 0.1021 (+0.0521),
while a patient at p = 0.40 goes to p = 0.5901
(+0.1901) — because odds and probability are
related by p = odds/(1+odds), a curve, not a proportion. No R² is
quoted for this logistic model, deliberately.

## D5 · The oracle

`LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000,
tol=1e-10)` on the same training matrix, comparison only:
max|sklearn − IRLS| = 1.674e-05 (published ≈ 8.2e-6; installed
scikit-learn 1.10.0, solver-version digits). C must be
enormous because C is inverse regularisation strength: at the default
C = 1 sklearn fits a *penalised* model whose coefficients are shrunk
toward zero, and comparing my unpenalised MLE against it would measure
the penalty, not my solver.
