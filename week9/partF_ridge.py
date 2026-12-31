"""Part F (bonus 1) — ridge from scratch and the singular matrix (DS_001).

Implements beta = (X'X + lambda I)^-1 X'y via a solve (mylib.ridge_ols)
on Matrix 2, the rank-deficient design with all four region dummies:
any lambda > 0 makes the solution unique, the coefficient path is
traced from lambda=1e-8 to 1e6, the lambda -> 0 limit is compared
with the pseudo-inverse answer, and lambda is chosen by a 5-fold
cross-validation loop written here (standardising inside each fold
with training-fold statistics only).  Writes partF_ridge.csv,
partF_ridge.png, partF_note.md.  Synthetic data for CDB601220.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mylib as my
import vizlib

OUT = Path(__file__).resolve().parent
NUMERIC = ["age_years", "bmi", "severity_index", "chronic_conditions",
           "visits_year", "days_inpatient", "distance_km", "insured",
           "income_household_pkr"]
NOTE = ("Synthetic data generated for CDB601220 · clinic_costs.csv "
        "n=1,400, missing=0 · Matrix 2: 1400x14, rank 13 (all four "
        "region dummies + intercept)")


def save_fig(fig, path, note):
    """Save at 300 dpi via vizlib, wrapping the source note to fig width."""
    import textwrap
    wrapped = "\n".join(textwrap.wrap(
        note, width=max(60, int(fig.get_figwidth() * 15))))
    return vizlib.save_fig(fig, path, note=wrapped)


def main():
    """Run the ridge bonus and write its three outputs."""
    vizlib.style_defaults()
    cc = pd.read_csv(my.data_path("clinic_costs.csv"))
    y = cc["annual_cost_pkr"].to_numpy(float)
    X2, names2 = my.build_design(cc, NUMERIC, ["region"], drop_first=False)
    a2 = my.audit_design(X2, names2)
    beta_pinv = my.ols_svd(X2, y)
    print(f"Matrix 2 {a2['n']}x{a2['p']} rank {a2['rank']} "
          f"cond {a2['cond_X']:.4e}; pinv max|beta|="
          f"{np.abs(beta_pinv).max():.2f} R2={my.r2(y, X2 @ beta_pinv):.6f}")

    # Trace the ridge path on the raw singular matrix.
    lambdas = np.logspace(-8, 6, 57)
    path_rows, path_betas = [], []
    for lam in lambdas:
        beta = my.ridge_ols(X2, y, float(lam))
        path_betas.append(beta)
        # Uniqueness check: X'X + lam I is positive definite for lam > 0.
        min_eig = float(np.linalg.eigvalsh(
            X2.T @ X2 + lam * np.eye(X2.shape[1]))[0])
        path_rows.append({
            "section": "ridge_path_raw_matrix2", "lambda": float(lam),
            "min_eigenvalue_XtX_plus_lambdaI": min_eig,
            "beta_norm": float(np.linalg.norm(beta)),
            "max_abs_beta": float(np.abs(beta).max()),
            "r2": my.r2(y, X2 @ beta),
            "max_abs_diff_from_pinv": float(np.abs(beta - beta_pinv).max()),
            "intercept": float(beta[0]),
            **{f"beta_{nm}": float(beta[names2.index(nm)])
               for nm in names2 if nm.startswith("region=")}})
    path_betas = np.array(path_betas)
    for lam in [1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]:
        r = min(path_rows, key=lambda d: abs(np.log10(d["lambda"] / lam)))
        print(f"lambda={r['lambda']:.0e} norm={r['beta_norm']:.2f} "
              f"R2={r['r2']:.8f} diff_from_pinv="
              f"{r['max_abs_diff_from_pinv']:.3g} "
              f"intercept={r['intercept']:.1f}")

    # 5-fold CV for lambda, standardised inside folds.  The penalty is
    # applied to standardised coefficients (intercept column left
    # unscaled by standardise_columns but still penalised, matching
    # the stated formula); raw-unit ridge would shrink a dummy and the
    # income coefficient by incomparable amounts.
    rng = np.random.default_rng(9)
    perm = rng.permutation(len(cc))
    folds = np.array_split(perm, 5)
    cv_lambdas = np.logspace(-8, 4, 25)
    cv_rows = []
    for lam in cv_lambdas:
        fold_rmse = []
        for fold in folds:
            trn = np.setdiff1d(perm, fold)
            Xs, mu, sd = my.standardise_columns(X2[trn])
            X_te, _, _ = my.standardise_columns(X2[fold], mu, sd)
            beta = my.ridge_ols(Xs, y[trn], float(lam))
            fold_rmse.append(my.rmse(y[fold], X_te @ beta))
        cv_rows.append({"section": "cv_5fold_standardised",
                        "lambda": float(lam),
                        "cv_rmse_mean": float(np.mean(fold_rmse)),
                        "cv_rmse_sd_across_folds":
                            float(np.std(fold_rmse, ddof=1))})
    best = min(cv_rows, key=lambda d: d["cv_rmse_mean"])
    print(f"CV best lambda={best['lambda']:.3g} "
          f"RMSE={best['cv_rmse_mean']:.3f}; "
          f"lambda=1 RMSE="
          f"{min(cv_rows, key=lambda d: abs(np.log10(d['lambda'])) )['cv_rmse_mean']:.3f}")

    pd.DataFrame(path_rows + cv_rows).to_csv(OUT / "partF_ridge.csv",
                                            index=False)

    # Figure: dummy/intercept paths + norm/R2, no dual axes.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    ax = axes[0]
    series = [("intercept", vizlib.PALETTE["series"][0], "o")]
    for i, nm in enumerate([n for n in names2 if n.startswith("region=")]):
        series.append((nm, [vizlib.PALETTE["series"][1],
                            vizlib.PALETTE["series"][2],
                            vizlib.PALETTE["series_4th"],
                            vizlib.PALETTE["muted"]][i],
                       vizlib.MARKERS[i]))
    for nm, colour, marker in series:
        ax.plot(lambdas, path_betas[:, names2.index(nm)], lw=2.0,
                color=colour, marker=marker, markevery=8, ms=4, label=nm)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("ridge lambda (log scale)")
    ax.set_ylabel("coefficient (PKR, raw units)")
    ax.set_title("(a) Any lambda>0: unique split",
                 loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    ax.plot(lambdas, [r["beta_norm"] for r in path_rows], lw=2.2,
            color=vizlib.PALETTE["series"][0], label="||beta||")
    ax.axhline(np.linalg.norm(beta_pinv), ls="--", lw=1.3,
               color="#6C757D", label="pinv (minimum-norm) ||beta||")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ridge lambda (log scale)")
    ax.set_ylabel("coefficient norm ||beta|| (log scale)")
    ax.set_title("(b) Lambda→0: norm tends to pinv's",
                 loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Ridge makes the singular matrix solvable, and its "
                 "small-lambda limit is the pseudo-inverse answer",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, OUT / "partF_ridge.png",
                    note=NOTE + " · raw-unit path, lambda 1e-8 to 1e6 · "
                    "fourth hue carries marker + direct legend labels")
    plt.close(fig)

    small = path_rows[0]
    md = f"""# Part F (bonus 1) — ridge and the singular matrix (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Matrix 2: {a2['n']}×{a2['p']},
rank {a2['rank']}, cond(X) = {a2['cond_X']:.4e} — the dummy-trap design
from Part A. Ridge is `mylib.ridge_ols`: β = (X'X + λI)⁻¹X'y computed
by a solve, never an inverse. Full path and CV table:
`partF_ridge.csv`; figure: `partF_ridge.png`.*

## Any λ > 0 makes it unique

X'X is positive semidefinite with one zero eigenvalue (the null
direction intercept − East − North − South − West). X'X + λI shifts
every eigenvalue up by λ, so for any λ > 0 the smallest eigenvalue is
λ itself — verified numerically along the path (min eigenvalue column
in the CSV equals λ to rounding) — the matrix is positive definite,
and the solution is unique. Uniqueness is bought, not discovered: the
data still cannot separate the intercept from the four dummies, ridge
simply chooses the split that the penalty prefers.

## The path, λ = 1e-8 → 1e6 (raw units)

| λ | \\|\\|β\\|\\| | max\\|β\\| | R² | max\\|β − β_pinv\\| | intercept |
|---|---|---|---|---|---|
"""
    for lam in [1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]:
        r = min(path_rows, key=lambda d: abs(np.log10(d["lambda"] / lam)))
        md += (f"| {r['lambda']:.0e} | {r['beta_norm']:,.2f} | "
               f"{r['max_abs_beta']:,.2f} | {r['r2']:.8f} | "
               f"{r['max_abs_diff_from_pinv']:.3g} | {r['intercept']:,.1f} |\n")
    md += f"""
At λ = 1e-8 the ridge coefficients already sit within
{small['max_abs_diff_from_pinv']:.3g} PKR of pinv's, at the same
R² = {small['r2']:.6f}. As λ grows the norm shrinks monotonically,
the intercept/dummy split is squeezed toward zero together, and by
λ = 1e6 the shrinkage has destroyed the fit (R² =
{path_rows[-1]['r2']:.3f}) — on raw units λ = 1e6 is enormous next to
a dummy column's X'X diagonal (~350) and negligible next to income's
(~1e14), which is why the CV below standardises first.

## The λ → 0 limit is pinv

As λ → 0, ridge converges to the minimum-norm least-squares solution
— exactly what the pseudo-inverse returns. Reason: in the SVD basis
ridge multiplies each component by s²/(s²+λ) relative to the
least-squares coefficient; components with s > 0 tend to their
least-squares values, and the null-space component (s = 0) is
multiplied by 0 for every λ > 0, so the limit has no null-space
component at all. Among all equally-fitting β, that is the one of
smallest norm. Part B3's "only pinv gives coefficients you could show
anyone" and ridge's small-λ limit are the same choice seen from two
sides; neither makes the individual dummy coefficients identified —
only contrasts between regions are.

## Choosing λ by cross-validation (written here)

5-fold CV, seed 9 fold assignment, columns standardised inside each
fold with training-fold statistics only, λ over 1e-8…1e4, scored by
held-out RMSE. Best λ = **{best['lambda']:.3g}** at CV RMSE
{best['cv_rmse_mean']:,.3f} PKR — effectively the smallest λ tried:
shrinkage does not help prediction here, because the singular
direction is prediction-irrelevant (every β along it gives identical
fitted values) and the identified directions are estimated from
n = 1,400 rows with p = 14, so variance is already small. CV RMSE is
flat to within a few PKR for λ up to about 1 and degrades thereafter
(CSV). The honest summary: ridge's gift on this matrix is algebraic —
a unique, stable, minimum-norm-flavoured answer where inv() returned
noise — not predictive. If a single λ had to ship for the singular
design, a small standardised λ (say 1e-4…1e-2, CV-indistinguishable
from the optimum) buys uniqueness and numerical calm at no measurable
cost; reporting must still say the intercept/dummy split is a
penalty convention, not an estimate.
"""
    (OUT / "partF_note.md").write_text(md)
    print("Wrote partF_ridge.csv, partF_ridge.png, partF_note.md")


if __name__ == "__main__":
    main()
