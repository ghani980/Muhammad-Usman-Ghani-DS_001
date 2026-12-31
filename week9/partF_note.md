# Part F (bonus 1) — ridge and the singular matrix (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Matrix 2: 1400×14,
rank 13, cond(X) = 2.6962e+21 — the dummy-trap design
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

| λ | \|\|β\|\| | max\|β\| | R² | max\|β − β_pinv\| | intercept |
|---|---|---|---|---|---|
| 1e-08 | 8,046.70 | 6,605.63 | 0.83068147 | 0.05 | 6,605.6 |
| 1e-06 | 8,046.70 | 6,605.58 | 0.83068147 | 0.000288 | 6,605.6 |
| 1e-04 | 8,046.68 | 6,605.56 | 0.83068147 | 0.0202 | 6,605.6 |
| 1e-02 | 8,044.60 | 6,603.56 | 0.83068147 | 2.02 | 6,603.6 |
| 1e+00 | 7,843.04 | 6,409.92 | 0.83065086 | 196 | 6,409.9 |
| 1e+02 | 3,341.04 | 2,612.59 | 0.80942433 | 4.98e+03 | 1,621.1 |
| 1e+04 | 1,126.00 | 805.28 | 0.61056264 | 6.56e+03 | 41.6 |
| 1e+06 | 279.10 | 206.91 | -1.03814163 | 6.6e+03 | 6.1 |

At λ = 1e-8 the ridge coefficients already sit within
0.05 PKR of pinv's, at the same
R² = 0.830681. As λ grows the norm shrinks monotonically,
the intercept/dummy split is squeezed toward zero together, and by
λ = 1e6 the shrinkage has destroyed the fit (R² =
-1.038) — on raw units λ = 1e6 is enormous next to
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
held-out RMSE. Best λ = **1e-08** at CV RMSE
2,532.419 PKR — effectively the smallest λ tried:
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
