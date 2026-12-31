"""Part B — linear regression five ways, then gradient descent (DS_001).

B1 hand derivation on ols_six/ols_five, B2 five solvers on the honest
Matrix 1, B3 the same five on the singular Matrix 2, B4 gradient
descent made to fail on raw columns and to work standardised, B5 the
two-parameter descent path, B6 the sklearn oracle (its only linear
use).  Writes partB_solvers.csv, partB_convergence.png, partB_path.png,
partB_byhand.md.  Synthetic data generated for CDB601220.
"""
import sys
import time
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
NUMERIC = ["age_years", "bmi", "severity_index", "chronic_conditions",
           "visits_year", "days_inpatient", "distance_km", "insured",
           "income_household_pkr"]
NOTE = ("Synthetic data generated for CDB601220 · clinic_costs.csv "
        "n=1,400, missing=0 · seed 9 where random")


def timed(fn, X, y, reps=50):
    """Median wall time (ms) of fn(X, y) over reps, and its result."""
    beta = fn(X, y)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(X, y)
        times.append((time.perf_counter() - t0) * 1e3)
    return beta, float(np.median(times))


def save_fig(fig, path, note):
    """Save at 300 dpi via vizlib, wrapping the source note to fig width."""
    import textwrap
    wrapped = "\n".join(textwrap.wrap(
        note, width=max(60, int(fig.get_figwidth() * 15))))
    return vizlib.save_fig(fig, path, note=wrapped)


def main():
    """Run Part B and write its four outputs."""
    vizlib.style_defaults()
    cc = pd.read_csv(my.data_path("clinic_costs.csv"))
    y = cc["annual_cost_pkr"].to_numpy(float)
    X1, names = my.build_design(cc, NUMERIC, ["region"], drop_first=True)
    X2, names2 = my.build_design(cc, NUMERIC, ["region"], drop_first=False)
    a1, a2 = my.audit_design(X1, names), my.audit_design(X2, names2)
    print(f"Matrix 1 {a1['n']}x{a1['p']} rank {a1['rank']} "
          f"cond {a1['cond_X']:.4e} | Matrix 2 {a2['n']}x{a2['p']} "
          f"rank {a2['rank']} cond {a2['cond_X']:.4e}")

    # ---- B1: hand files ---------------------------------------------
    six = pd.read_csv(my.data_path("ols_six.csv"))
    X6 = np.column_stack([np.ones(6), six["x1_staff_delta"],
                          six["x2_shift_delta"]]).astype(float)
    y6 = six["y_throughput"].to_numpy(float)
    beta6 = my.ols_qr(X6, y6)
    e6 = y6 - X6 @ beta6
    se6, sigma2_6 = my.coef_standard_errors(X6, y6, beta6)
    beta6_simple = my.ols_qr(X6[:, :2], y6)
    five = pd.read_csv(my.data_path("ols_five.csv"))
    X5 = np.column_stack([np.ones(5), five["hours_studied"]]).astype(float)
    y5 = five["exam_score"].to_numpy(float)
    beta5 = my.ols_qr(X5, y5)

    # ---- B2/B3: five solvers, both matrices -------------------------
    rows, sols1, sols2 = [], {}, {}
    for label, X, nm in [("matrix1_honest", X1, names),
                         ("matrix2_singular", X2, names2)]:
        for solver, fn in my.OLS_SOLVERS.items():
            try:
                beta, ms = timed(fn, X, y)
                status = "returned"
            except np.linalg.LinAlgError as exc:
                beta, ms, status = np.full(X.shape[1], np.nan), np.nan, \
                    f"raised LinAlgError: {exc}"
            (sols1 if label.startswith("matrix1") else sols2)[solver] = beta
            r2v = my.r2(y, X @ beta) if np.isfinite(beta).all() else np.nan
            for coef, val in zip(nm, beta):
                rows.append({
                    "matrix": label, "solver": solver, "status": status,
                    "coefficient": coef, "beta": val,
                    "max_abs_beta": float(np.nanmax(np.abs(beta))),
                    "r2_own_fit": r2v, "time_ms_median_of_50": ms,
                    "n": X.shape[0], "p": X.shape[1],
                    "rank": my.audit_design(X, nm)["rank"]})
            print(f"{label} {solver:<12} {status:<9} "
                  f"max|beta|={np.nanmax(np.abs(beta)):.6g} "
                  f"R2={r2v:.6f} {ms:.3f} ms")
    pd.DataFrame(rows).to_csv(OUT / "partB_solvers.csv", index=False)

    tab = reglib.solver_table(sols1, names, reference="QR")
    agree = reglib.agreement_matrix(sols1)
    worst = float(agree.to_numpy().max())
    print("\nSolver table (Matrix 1, reference QR):")
    print(tab.to_string(float_format=lambda v: f"{v:14.6f}"))
    print("\nAgreement matrix (max |difference|):")
    print(agree.to_string(float_format=lambda v: f"{v:.3e}"))
    print(f"Worst disagreement: {worst:.3e} (checkpoint < 4e-9)")

    beta_qr = sols1["QR"]
    j_qr = my.linear_cost(X1, y, beta_qr)

    # ---- B4: gradient descent ---------------------------------------
    gd_raw = {}
    for eta in [1e-1, 1e-6, 1e-12, 1e-14]:
        r = my.ols_gradient_descent(X1, y, eta=eta, max_iter=20000)
        gd_raw[eta] = r
        print(f"GD raw eta={eta:g}: {r['verdict']} after {r['n_iter']} "
              f"steps, J={r['history'][-1]:.6g}, "
              f"max|beta-beta_QR|={np.abs(r['beta'] - beta_qr).max():.6g}")
    Xs, mu, sd = my.standardise_columns(X1)
    gd_std = my.ols_gradient_descent(Xs, y, eta=0.5, max_iter=20000)
    beta_back = my.back_transform(gd_std["beta"], mu, sd)
    back_diff = float(np.abs(beta_back - beta_qr).max())
    print(f"GD standardised eta=0.5: {gd_std['verdict']} in "
          f"{gd_std['n_iter']} steps, J={gd_std['history'][-1]:.8f}, "
          f"J_QR={j_qr:.8f}, max|back-transformed - QR|={back_diff:.3e}")

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    reglib.convergence_plot(ax, {
        "standardised, eta=0.5 (converges)": gd_std["history"],
        "raw, eta=1e-12 (stalled at 20,000)": gd_raw[1e-12]["history"],
        "raw, eta=1e-6 (diverged in 3 steps)": gd_raw[1e-6]["history"],
    }, target=j_qr, ylabel="cost J(beta) = (1/2n)||y-Xbeta||^2")
    ax.set_title("Same code, same data: standardising is what makes "
                 "gradient descent converge", loc="left")
    ax.set_xlim(0, 2000)
    ax.set_ylim(1e6, 1e10)
    ax.annotate("raw eta=1e-6 diverged:\nJ = 2.0e38 by step 3",
                xy=(8, 5e9), fontsize=9,
                color=vizlib.PALETTE["series"][2])
    save_fig(fig, OUT / "partB_convergence.png",
                    note=NOTE + " · x-axis truncated at 2,000 of 20,000 "
                    "stalled steps · stopping rule max|delta beta|<1e-12")
    plt.close(fig)

    # ---- B5: two-parameter descent path (raw visits + intercept) ----
    Xv, _ = my.build_design(cc, ["visits_year"], [])
    beta_v = my.ols_qr(Xv, y)
    path_run = my.ols_gradient_descent(Xv, y, eta=0.02, max_iter=20000,
                                       tol=1e-8, record_path=True)
    path = path_run["path"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    reglib.descent_path_plot(
        ax, path[::max(1, len(path) // 400)],
        lambda b0, b1: np.log10(my.linear_cost(
            Xv, y, np.array([b0, b1]))),
        b0_range=(0, beta_v[0] * 1.25), b1_range=(0, 3400),
        optimum=tuple(beta_v))
    ax.set_xlabel("intercept beta0 (PKR)")
    ax.set_ylabel("beta1, PKR per visit (raw units)")
    ax.set_title("On raw units the walk zig-zags across a narrow valley "
                 "the loss curve cannot show", loc="left")
    save_fig(fig, OUT / "partB_path.png",
                    note=NOTE + f" · visits only, eta=0.02, "
                    f"{path_run['n_iter']} steps, contours log10 J, exact QR solution starred")
    plt.close(fig)
    print(f"B5 path: eta=0.02, {path_run['n_iter']} steps, "
          f"exact beta={beta_v}")

    # ---- B6: the oracle (only linear sklearn call in the submission) -
    from sklearn.linear_model import LinearRegression
    import sklearn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk_literal = LinearRegression(fit_intercept=False).fit(X1, y)
        sk = LinearRegression(fit_intercept=False, tol=1e-12).fit(X1, y)
    oracle_diff = float(np.abs(sk.coef_ - beta_qr).max())
    oracle_literal_diff = float(np.abs(sk_literal.coef_ - beta_qr).max())
    print(f"B6 oracle sklearn {sklearn.__version__}: "
          f"max|sklearn-QR|={oracle_diff:.3e} with tol=1e-12 "
          f"(rank {sk.rank_}); the literal default-tol call gives "
          f"{oracle_literal_diff:.4g} at rank {sk_literal.rank_} — see "
          "partB_byhand.md")

    # ---- by-hand write-up -------------------------------------------
    sing = {s: (float(np.nanmax(np.abs(b))), my.r2(y, X2 @ b))
            for s, b in sols2.items()}
    md = f"""# Part B — linear regression, five ways (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Matrix 1 (honest): {a1['n']}×{a1['p']},
rank {a1['rank']}, cond(X) = {a1['cond_X']:.4e}. Matrix 2 (all four dummies):
{a2['n']}×{a2['p']}, rank {a2['rank']}, cond(X) = {a2['cond_X']:.4e}. All
coefficients below are from `mylib.py`; sklearn appears only in B6 as an
oracle comparison. Full solver output: `partB_solvers.csv`.*

## B1 · By hand on `ols_six.csv`

X = [1, x1, x2] (6×3), y = (40, 44, 45, 55, 56, 60).

| Step | Quantity | Value |
|---|---|---|
| X'X | diag(6, 4, 6) | {np.diag(X6.T @ X6).astype(int)} on the diagonal, 0 off it |
| X'y | (300, 32, 18) | {tuple((X6.T @ y6).astype(int))} |
| (X'X)⁻¹ | diag(1/6, 1/4, 1/6) | read off the diagonal |
| β = (X'X)⁻¹X'y | (50, 8, 3) | {tuple(beta6)} |
| residuals e | (+1, −1, −2, +2, +1, −1) | {tuple(e6.astype(int))} |
| Σe, Σx1e, Σx2e | 0, 0, 0 | {tuple((X6.T @ e6).round(12))} |
| SSE / SST / SSR | 12 / 322 / 310 | {float(e6 @ e6):.0f} / {float(((y6-y6.mean())**2).sum()):.0f} / {float(((X6@beta6-y6.mean())**2).sum()):.0f} |
| R² | 310/322 = 155/161 | {my.r2(y6, X6 @ beta6):.10f} |
| σ² = SSE/(n−p) | 4 (σ = 2) | {sigma2_6:.1f} |
| se(β) | (0.816497, 1.000000, 0.816497) | {tuple(np.round(se6, 6))} |
| t(β1) | 8.000000 | {beta6[1]/se6[1]:.6f} |

Σe = Σx1e = Σx2e = 0 had to hold because the normal equations are
exactly X'e = 0: least squares chooses β so the residual is orthogonal
to every column of X, intercept included. X'X diagonal means x1 and x2
are orthogonal (and both centred: each sums to zero, so each is also
orthogonal to the intercept), so neither coefficient has to share
credit with the other — regressing y on x1 alone also gives
β1 = {beta6_simple[1]:.1f}. On `clinic_costs.csv` the predictors are
anything but orthogonal (visits and severity correlate at +0.855), so
simple and multiple coefficients will differ, and one changes sign
(Part C). se(β1) is exactly 1 because se(β1) = σ·sqrt((X'X)⁻¹₁₁)
= 2·sqrt(1/4) = 2·(1/2) = 1.

`ols_five.csv` check: β = ({beta5[0]:.1f}, {beta5[1]:.1f}),
R² = {my.r2(y5, X5 @ beta5):.10f} (= 10/11),
RMSE = {my.rmse(y5, X5 @ beta5):.6f}, MAE = {my.mae(y5, X5 @ beta5):.6f}.

## B2 · Five solvers on Matrix 1

Worst disagreement between any two of inv / solve / Cholesky / QR /
SVD: **{worst:.3e}** (checkpoint < 4×10⁻⁹). β(severity_index) =
{beta_qr[names.index('severity_index')]:+.2f}, β(visits_year) =
{beta_qr[names.index('visits_year')]:+.2f}, β(insured) =
{beta_qr[names.index('insured')]:+.2f} PKR, fitted on all 1,400 rows
(Part C refits on the 979 training rows and says so). Timings are in
`partB_solvers.csv`; at 1400×13 all five are sub-millisecond-to-milliseconds
and speed decides nothing. QR is still the one to prefer: the normal
equations square the condition number — cond(X) = {a1['cond_X']:.3e}
becomes cond(X'X) = {a1['cond_XtX']:.3e}, spending about
{2*a1['digits_lost']:.0f} of float64's ~16 digits before the solve
starts — while QR works at cond(X) and never forms X'X. Here both
survive; B3 is what the squared condition number does when it matters.

## B3 · The same five on the singular Matrix 2

| Solver | max\\|β\\| | R² of its own fit |
|---|---|---|
| inv(X'X) | {sing["inv(X'X)"][0]:.4e} | {sing["inv(X'X)"][1]:.6f} |
| solve(X'X) | {sing["solve(X'X)"][0]:.4e} | {sing["solve(X'X)"][1]:.6f} |
| Cholesky | {sing["Cholesky"][0]:.4e} | {sing["Cholesky"][1]:.6f} |
| QR | {sing["QR"][0]:.4e} | {sing["QR"][1]:.6f} |
| SVD/pinv | {sing["SVD/pinv"][0]:.4e} | {sing["SVD/pinv"][1]:.6f} |

*Flagged discrepancy:* the published table gives inv max|β| = 2.130e5,
R² = −111.023525; solve 2.105e5; QR 4.375e16, all at R² = 0.830681;
pinv 6.606e3. My pinv and the R² = 0.830681 fits reproduce; the
inv/solve/QR coefficient magnitudes and the inv R² do not, because on
a rank-deficient matrix they are determined by a singular value of
order 1e-15 — rounding noise that varies with BLAS/platform. Cholesky,
which the published table omits, did not raise here either; it returned
a fitting vector of max|β| = {sing["Cholesky"][0]:.3e}. The reproducible
content is the pattern, not the noise digits.

1. *A definite R² without a unique β:* the fitted values are the
projection of y onto the column space of X, and that projection is
unique even when its coordinates β are not — adding any multiple of
the null vector (intercept − East − North − South − West) changes β
and leaves Xβ untouched. So solve/QR/pinv/Cholesky all fit at
R² = {sing["SVD/pinv"][1]:.6f} with wildly different coefficients.
2. *R² < 0* means the fit is worse, on its own training data, than
predicting the mean for everyone. Only the inv route produced it
(here R² = {sing["inv(X'X)"][1]:.2f}): explicitly inverting X'X, whose
condition number is the square of an already astronomical cond(X),
amplifies rounding noise into the coefficients until even the fitted
values are destroyed. The memo's "solved with the normal equations, so
the answer is exact" is exactly backwards on this matrix.
3. *pinv* returns the minimum-norm least-squares solution: among all
β that fit equally well it picks the one with no component in the null
space the data cannot see, so its coefficients (max|β| =
{sing["SVD/pinv"][0]:.4e}, the intercept/dummy split) are the only ones
that could be shown to anyone — still with the caveat that the
individual dummy coefficients are not identified, only their contrasts
are.

Fix chosen: drop a dummy (`drop_first=True`, East reference) — Matrix 1
everywhere else in Parts B–C. (Part F shows ridge making Matrix 2
solvable and converging to the pinv answer as λ → 0.)

## B4 · Gradient descent: made to fail, then made to work

J(β) = (1/2n)||y − Xβ||², β₀ = 0, batch updates, stopping rule
max|Δβ| < 1e-12, budget 20,000 steps. Exact optimum from QR:
J = {j_qr:.8f}.

| Run | Verdict | Steps | Final J | max\\|β − β_QR\\| |
|---|---|---|---|---|
"""
    for eta in [1e-1, 1e-6, 1e-12, 1e-14]:
        r = gd_raw[eta]
        md += (f"| raw, η={eta:g} | {r['verdict']} | {r['n_iter']} | "
               f"{r['history'][-1]:.6g} | "
               f"{np.abs(r['beta'] - beta_qr).max():.6g} |\n")
    md += f"""| standardised, η=0.5 | {gd_std['verdict']} | {gd_std['n_iter']} | {gd_std['history'][-1]:.8f} | {back_diff:.3e} (after back-transform) |

The two stalled raw runs end with max|β − β_QR| equal to the QR
intercept ({beta_qr[0]:,.2f}): after 20,000 steps β is still
essentially its starting value, zero. *Flagged:* the published
standardised count is 617 steps with back-transform agreement
1.05e-11; with my stated stopping rule (max|Δβ| < 1e-12, which the
brief requires me to state but does not itself publish) I get
{gd_std['n_iter']} steps and {back_diff:.3e}. J matches the QR optimum
to eight decimals either way; the step count is a property of the
stopping rule, not of the data.

Back-transform: fitting on Xs_j = (X_j − μ_j)/sd_j gives β̃ with
Σ_j β̃_j·(X_j − μ_j)/sd_j = β₀ + Σ_j β_j X_j, so
**β_j = β̃_j/sd_j** and **β₀ = β̃₀ − Σ_j β̃_j·μ_j/sd_j** — confirmed
numerically above against QR ({back_diff:.3e}). Reporting β̃ itself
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
{path_run['n_iter']} steps to the starred exact solution
β = ({beta_v[0]:,.1f}, {beta_v[1]:,.1f}). The path zig-zags across a
long narrow valley — most steps are spent correcting overshoot across
the valley rather than travelling along it — which the loss curve,
a single falling number, cannot distinguish from steady progress.

## B6 · The oracle

`LinearRegression(fit_intercept=False)` on Matrix 1, comparison only,
never a reported coefficient. With the installed scikit-learn
{sklearn.__version__} the literal default call gives
max|sklearn − QR| = {oracle_literal_diff:.4g} at rank {sk_literal.rank_}:
since 1.9, `tol` (default 1e-6) is passed as the `cond` cutoff to the
underlying lstsq, and on this matrix 1e-6 × σ_max truncates the two
smallest singular values, silently fitting a rank-11 model. With
`tol=1e-12` the same oracle agrees with my QR to
**{oracle_diff:.3e}** (published ≈ 3.8e-9; same order, version-dependent
digits). A library will fit anything you hand it — including, now, a
matrix it has quietly decided to make smaller.
"""
    (OUT / "partB_byhand.md").write_text(md)
    print("Wrote partB_solvers.csv, partB_convergence.png, "
          "partB_path.png, partB_byhand.md")


if __name__ == "__main__":
    main()
