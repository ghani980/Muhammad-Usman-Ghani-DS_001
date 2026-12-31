# Part B — linear regression, five ways (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Matrix 1 (honest): 1400×13,
rank 13, cond(X) = 2.5180e+06. Matrix 2 (all four dummies):
1400×14, rank 13, cond(X) = 2.6962e+21. All
coefficients below are from `mylib.py`; sklearn appears only in B6 as an
oracle comparison. Full solver output: `partB_solvers.csv`.*

## B1 · By hand on `ols_six.csv`

X = [1, x1, x2] (6×3), y = (40, 44, 45, 55, 56, 60).

| Step | Quantity | Value |
|---|---|---|
| X'X | diag(6, 4, 6) | [6 4 6] on the diagonal, 0 off it |
| X'y | (300, 32, 18) | (np.int64(300), np.int64(32), np.int64(18)) |
| (X'X)⁻¹ | diag(1/6, 1/4, 1/6) | read off the diagonal |
| β = (X'X)⁻¹X'y | (50, 8, 3) | (np.float64(50.00000000000002), np.float64(7.999999999999993), np.float64(2.999999999999996)) |
| residuals e | (+1, −1, −2, +2, +1, −1) | (np.int64(0), np.int64(-1), np.int64(-2), np.int64(1), np.int64(0), np.int64(-1)) |
| Σe, Σx1e, Σx2e | 0, 0, 0 | (np.float64(-0.0), np.float64(0.0), np.float64(0.0)) |
| SSE / SST / SSR | 12 / 322 / 310 | 12 / 322 / 310 |
| R² | 310/322 = 155/161 | 0.9627329193 |
| σ² = SSE/(n−p) | 4 (σ = 2) | 4.0 |
| se(β) | (0.816497, 1.000000, 0.816497) | (np.float64(0.816497), np.float64(1.0), np.float64(0.816497)) |
| t(β1) | 8.000000 | 8.000000 |

Σe = Σx1e = Σx2e = 0 had to hold because the normal equations are
exactly X'e = 0: least squares chooses β so the residual is orthogonal
to every column of X, intercept included. X'X diagonal means x1 and x2
are orthogonal (and both centred: each sums to zero, so each is also
orthogonal to the intercept), so neither coefficient has to share
credit with the other — regressing y on x1 alone also gives
β1 = 8.0. On `clinic_costs.csv` the predictors are
anything but orthogonal (visits and severity correlate at +0.855), so
simple and multiple coefficients will differ, and one changes sign
(Part C). se(β1) is exactly 1 because se(β1) = σ·sqrt((X'X)⁻¹₁₁)
= 2·sqrt(1/4) = 2·(1/2) = 1.

`ols_five.csv` check: β = (20.0, 10.0),
R² = 0.9090909091 (= 10/11),
RMSE = 4.472136, MAE = 4.000000.

## B2 · Five solvers on Matrix 1

Worst disagreement between any two of inv / solve / Cholesky / QR /
SVD: **6.203e-10** (checkpoint < 4×10⁻⁹). β(severity_index) =
+2817.22, β(visits_year) =
-591.49, β(insured) =
-1353.04 PKR, fitted on all 1,400 rows
(Part C refits on the 979 training rows and says so). Timings are in
`partB_solvers.csv`; at 1400×13 all five are sub-millisecond-to-milliseconds
and speed decides nothing. QR is still the one to prefer: the normal
equations square the condition number — cond(X) = 2.518e+06
becomes cond(X'X) = 6.340e+12, spending about
13 of float64's ~16 digits before the solve
starts — while QR works at cond(X) and never forms X'X. Here both
survive; B3 is what the squared condition number does when it matters.

## B3 · The same five on the singular Matrix 2

| Solver | max\|β\| | R² of its own fit |
|---|---|---|
| inv(X'X) | 1.8372e+04 | -28.784707 |
| solve(X'X) | 1.2775e+04 | 0.830681 |
| Cholesky | 7.2006e+03 | 0.830681 |
| QR | 1.2344e+17 | 0.830699 |
| SVD/pinv | 6.6056e+03 | 0.830681 |

*Flagged discrepancy:* the published table gives inv max|β| = 2.130e5,
R² = −111.023525; solve 2.105e5; QR 4.375e16, all at R² = 0.830681;
pinv 6.606e3. My pinv and the R² = 0.830681 fits reproduce; the
inv/solve/QR coefficient magnitudes and the inv R² do not, because on
a rank-deficient matrix they are determined by a singular value of
order 1e-15 — rounding noise that varies with BLAS/platform. Cholesky,
which the published table omits, did not raise here either; it returned
a fitting vector of max|β| = 7.201e+03. The reproducible
content is the pattern, not the noise digits.

1. *A definite R² without a unique β:* the fitted values are the
projection of y onto the column space of X, and that projection is
unique even when its coordinates β are not — adding any multiple of
the null vector (intercept − East − North − South − West) changes β
and leaves Xβ untouched. So solve/QR/pinv/Cholesky all fit at
R² = 0.830681 with wildly different coefficients.
2. *R² < 0* means the fit is worse, on its own training data, than
predicting the mean for everyone. Only the inv route produced it
(here R² = -28.78): explicitly inverting X'X, whose
condition number is the square of an already astronomical cond(X),
amplifies rounding noise into the coefficients until even the fitted
values are destroyed. The memo's "solved with the normal equations, so
the answer is exact" is exactly backwards on this matrix.
3. *pinv* returns the minimum-norm least-squares solution: among all
β that fit equally well it picks the one with no component in the null
space the data cannot see, so its coefficients (max|β| =
6.6056e+03, the intercept/dummy split) are the only ones
that could be shown to anyone — still with the caveat that the
individual dummy coefficients are not identified, only their contrasts
are.

Fix chosen: drop a dummy (`drop_first=True`, East reference) — Matrix 1
everywhere else in Parts B–C. (Part F shows ridge making Matrix 2
solvable and converging to the pinv answer as λ → 0.)

## B4 · Gradient descent: made to fail, then made to work

J(β) = (1/2n)||y − Xβ||², β₀ = 0, batch updates, stopping rule
max|Δβ| < 1e-12, budget 20,000 steps. Exact optimum from QR:
J = 3148538.29743937.

| Run | Verdict | Steps | Final J | max\|β − β_QR\| |
|---|---|---|---|---|
| raw, η=0.1 | diverged | 2 | 1.6651e+48 | 5.49491e+18 |
| raw, η=1e-06 | diverged | 3 | 2.02543e+38 | 6.06036e+13 |
| raw, η=1e-12 | max_iter | 20000 | 1.59159e+08 | 8374.56 |
| raw, η=1e-14 | max_iter | 20000 | 1.59168e+08 | 8374.56 |
| standardised, η=0.5 | converged | 623 | 3148538.29743937 | 1.091e-11 (after back-transform) |

The two stalled raw runs end with max|β − β_QR| equal to the QR
intercept (8,374.56): after 20,000 steps β is still
essentially its starting value, zero. *Flagged:* the published
standardised count is 617 steps with back-transform agreement
1.05e-11; with my stated stopping rule (max|Δβ| < 1e-12, which the
brief requires me to state but does not itself publish) I get
623 steps and 1.091e-11. J matches the QR optimum
to eight decimals either way; the step count is a property of the
stopping rule, not of the data.

Back-transform: fitting on Xs_j = (X_j − μ_j)/sd_j gives β̃ with
Σ_j β̃_j·(X_j − μ_j)/sd_j = β₀ + Σ_j β_j X_j, so
**β_j = β̃_j/sd_j** and **β₀ = β̃₀ − Σ_j β̃_j·μ_j/sd_j** — confirmed
numerically above against QR (1.091e-11). Reporting β̃ itself
would report PKR per standard deviation of visits, not per visit.

The memo's sentence, corrected: gradient descent did not fail and the
data are not unsuitable — the *units* were unsuitable, one column in
rupees (sd 248,695) beside one in BMI points (sd 4.69) putting a
53,027× spread between axes of the same bowl so no single η could
serve both; this is Week 8's scale-before-variance lesson with
gradient descent as the victim instead of PCA. See
`partB_convergence.png` (raw and standardised on one log axis, exact J
as the target line).

## B5 · The two-parameter picture

`partB_path.png`: visits_year + intercept on raw units, η = 0.02,
8545 steps to the starred exact solution
β = (11,489.0, 1,711.9). The path zig-zags across a
long narrow valley — most steps are spent correcting overshoot across
the valley rather than travelling along it — which the loss curve,
a single falling number, cannot distinguish from steady progress.

## B6 · The oracle

`LinearRegression(fit_intercept=False)` on Matrix 1, comparison only,
never a reported coefficient. With the installed scikit-learn
1.10.0 the literal default call gives
max|sklearn − QR| = 8408 at rank 11:
since 1.9, `tol` (default 1e-6) is passed as the `cond` cutoff to the
underlying lstsq, and on this matrix 1e-6 × σ_max truncates the two
smallest singular values, silently fitting a rank-11 model. With
`tol=1e-12` the same oracle agrees with my QR to
**3.729e-10** (published ≈ 3.8e-9; same order, version-dependent
digits). A library will fit anything you hand it — including, now, a
matrix it has quietly decided to make smaller.
