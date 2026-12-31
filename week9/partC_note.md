# Part C — is it any good? (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Split (published rule, seed 9):
979 train / 421 test; everything that learns, learns from train only.
Numbers: `partC_metrics.csv`.*

## C1 · Six metrics from scratch

`mylib.r2 / adj_r2 / rmse / mae / mape / residual_std_error`, verified
on `ols_five.csv` before use: R² = 0.9090909091 (= 10/11),
adjusted R² = 0.878788, RMSE = 4.472136,
MAE = 4.000000, MAPE = 0.092991,
residual SE = 5.773503.

- The thing about R² that C2 exploits: on the data it was fitted to,
  R² **cannot fall** when a column is added — least squares can always
  set the new coefficient to zero, so SSE can only shrink — however
  useless, leaked or component-of-the-target that column is.
- Adjusted R² exists to charge for parameters: it rescales by
  (n−1)/(n−p), so a column that does not earn its degree of freedom
  makes it fall.

## C2 · The memo's R² = 0.931, reproduced and refuted

| Model (979 train / 421 test) | train R² | test R² | adj R² (train) | test RMSE | test MAE |
|---|---|---|---|---|---|
| Memo's: honest nine + `cost_outpatient_pkr` | 0.930530 | 0.938909 | 0.929594 | 1,547.41 | 1,226.59 |
| Honest: nine measured columns + region | 0.827416 | 0.835934 | 0.825272 | 2,535.87 | 2,018.15 |

sd(`annual_cost_pkr`) = 6,100.60 PKR (ddof=1), so the honest test
RMSE of 2,536 PKR is about
0.42 of a standard deviation — a real model,
not a ready-to-use oracle. The memo's number is arithmetically real
and worthless: `cost_outpatient_pkr` is a *component* of the target
(the three components sum to `annual_cost_pkr` exactly, Part A), so
the model is partly adding up the answer, and it cannot answer the
Ministry's question — what a patient-year will cost, and what is
associated with it — because at prediction time the outpatient share
of a cost not yet incurred does not exist. It is not overfitting:
its test R² (0.939) is *higher* than its train R²
(0.931); the leak generalises perfectly, which is
what makes it dangerous.

**R² cannot fall.** Five pure-noise columns (seed 9, standard normal,
added one at a time to the honest matrix, full n=1,400):

| Noise columns | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---||
| R² | 0.830681 | 0.830718 | 0.830731 | 0.830758 | 0.831013 | 0.831272 |
| adjusted R² | 0.829217 | 0.829130 | 0.829020 | 0.828924 | 0.829058 | 0.829197 |

R² rose every time, on columns that are noise by construction;
adjusted R² fell overall (0.829217 → 0.829197).
So "our R² went up when we added the new feature" is, on training
data, a statement about arithmetic, not about the feature.
*Flagged:* the published noise table (R² 0.830681 → 0.831618, adjusted
peaking at 4 columns) uses an unpublished noise draw; with the stated
seed 9 the exact digits differ and adjusted R² falls sooner. The
qualitative checkpoint — R² monotone up, adjusted R² able to fall —
reproduces; the digits cannot without their draw.

## C3 · The sign flip

| Model (n=1,400) | β(visits_year) | R² |
|---|---|---|
| cost ~ visits | +1,711.87 | 0.484902 |
| cost ~ visits + severity | -572.65 | 0.803884 |

with β(severity_index) = +2,837.24
PKR per severity point and r(visits, severity) = +0.854553. Holding
severity fixed, equal-width 1-point bands (β(visits) in PKR):

| Band | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 | 8–9 | 9–10 |
|---|---|---|---|---|---|---|---|---|---||
| n | 96 | 203 | 251 | 225 | 180 | 150 | 102 | 76 | 102 |
| β(visits) | -406 | -420 | -443 | -745 | -351 | -546 | -256 | -207 | -190 |

All nine negative; equal-count severity deciles likewise
10 of 10 negative
(-260, -599, -404, -584, -702, -806, -414, -555, -14, -212). See
`partC_signflip.png` — Week 7's reversal and Week 8's pooled-vs-within
correlation for the third time, now as a regression coefficient.

What the Ministry should be told: among patients of similar severity,
more visits are associated with *lower* annual cost
(-573 PKR per visit holding
severity fixed, observational — associated, not shown to save); the
pooled +1,712 mostly says sicker patients
both visit more and cost more. Acting on the memo — cutting visits to
"save" 1,712 PKR each — would have cut care
to the sickest patients on the strength of their severity, and on
these numbers would be associated with higher, not lower, cost per
patient-year.

## C4 · Residuals and the coefficient table

Fitted on the **979 training rows** (Part B2's coefficients were on all
1,400; the intercept differs for that reason). se = sqrt(diag(σ²(X'X)⁻¹)),
σ² = SSE/(n−p) = 6,353,911, residual SE = 2,520.70 PKR.
No p-values: this data came from a generator I have not seen.

| Column | β | se | t |
|---|---|---|---|
| intercept | 8,196.6588 | 612.4957 | +13.3824 |
| age_years | 29.5740 | 5.4846 | +5.3922 |
| bmi | 99.1211 | 17.4986 | +5.6645 |
| severity_index | 2,756.1647 | 88.2457 | +31.2329 |
| chronic_conditions | 46.6116 | 84.0616 | +0.5545 |
| visits_year | -564.3711 | 62.2455 | -9.0669 |
| days_inpatient | 135.6131 | 94.0286 | +1.4423 |
| distance_km | 29.7162 | 9.2761 | +3.2035 |
| insured | -1,323.3634 | 168.6834 | -7.8453 |
| income_household_pkr | 0.0005 | 0.0003 | +1.4359 |
| region=North | -167.4723 | 220.2046 | -0.7605 |
| region=South | 54.7569 | 227.5326 | +0.2407 |
| region=West | -165.4670 | 245.8969 | -0.6729 |

`partC_residuals.png`: residuals are centred near zero across the
fitted range with no curve, and — unusually cleanly — the spread does
not grow with fitted cost: residual sd by fitted quartile is
2,585, 2,379, 2,568, 2,492 PKR and
corr(|e|, fitted) = -0.0004.
Skewness is +0.086
and kurtosis 3.000,
so the QQ plot sits on its line: on this synthetic file the linear,
homoscedastic, Gaussian-error story is close to true, and the standard
errors above are not obviously optimistic. That cleanliness is itself
information — real cost data rarely behave this well, and the same
panel on real data is where a transformation or a different model
would be argued for. Leverage: 3 of
the top-5 Cook's-distance rows exceed the 2p/n leverage flag, but max
Cook's D in that table is 0.0138, far below any
influence threshold — no single patient is carrying this model.

Three columns I would drop first: `chronic_conditions`
(t = +0.55),
`region=South` (t = +0.24)
and `region=West` (t = -0.67)
— each estimated effect is smaller than its own standard error, so
they are costing degrees of freedom without measurable signal *in this
specification*; region would go as a block or not at all, since
dropping one dummy redefines the reference. |t| < 1 for
`chronic_conditions` does not say chronic conditions do not matter
clinically: severity, visits and inpatient days already carry much of
the same information (collinearity inflates its se), so the data
cannot separate its *additional* association from theirs. Absence of
a separable signal is not evidence of absence of an effect.
