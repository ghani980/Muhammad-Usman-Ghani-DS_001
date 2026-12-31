# Part D1 — PCA by hand on five patients

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 worked example
(`pca_five.csv`, no defects). Arithmetic below is shown in full and
generated/checked by `partD_pca.py` against `edalib.pca_fit()` and
scikit-learn (tolerances at the end). Sign convention: w1 both-positive,
w2 = (-, +); flipping either eigenvector flips its scores and changes
nothing else.

| Patient | bmi | sbp | bmi-28 | sbp-126 | z(bmi) | z(sbp) | PC1 score | PC2 score |
|---|---|---|---|---|---|---|---|---|
| PH-00001 | 24 | 118 | -4 | -8 | -1.26491 | -1.26491 | -1.78885 | +0.00000 |
| PH-00002 | 26 | 126 | -2 | +0 | -0.63246 | +0.00000 | -0.44721 | +0.44721 |
| PH-00003 | 28 | 122 | +0 | -4 | +0.00000 | -0.63246 | -0.44721 | -0.44721 |
| PH-00004 | 30 | 130 | +2 | +4 | +0.63246 | +0.63246 | +0.89443 | -0.00000 |
| PH-00005 | 32 | 134 | +4 | +8 | +1.26491 | +1.26491 | +1.78885 | -0.00000 |

**Step 1 — Centre.** bmi mean = (24+26+28+30+32)/5 = 140/5 = **28.0**.
sbp mean = (118+126+122+130+134)/5 = 630/5 = **126.0**. Deviations are
the bmi-28 and sbp-126 columns above; each sums to 0, as it must.

**Step 2 — Standardise (ddof=1).** bmi squared deviations
16+4+0+4+16 = 40, variance 40/(5-1) = 10, sd = sqrt(10) = **3.162278**.
sbp squared deviations 64+0+16+16+64 = 160, variance 160/4 = 40,
sd = sqrt(40) = **6.324555**. Divide each deviation by its sd:
z(bmi) = -1.26491, -0.63246, +0.00000, +0.63246, +1.26491; z(sbp) = -1.26491, +0.00000, -0.63246, +0.63246, +1.26491 (table above).

**Step 3 — Covariance of the standardised columns.** Cross-products of
deviations: (-4)(-8)+(-2)(0)+(0)(-4)+(2)(4)+(4)(8) = 32+0+0+8+32 = 72,
raw covariance 72/4 = 18. Standardised covariance
18/(sqrt(10) x sqrt(40)) = 18/20 = **0.9**, and each standardised
variance is 1, so **S = [[1.0, 0.9], [0.9, 1.0]]** exactly.

**Step 4 — Characteristic equation.** |S - lambda I| =
(1-lambda)^2 - 0.9^2 = lambda^2 - 2 lambda + 0.19 = 0.

**Step 5 — Eigenvalues.** Factor: (lambda - 1.9)(lambda - 0.1) = 0, so
**lambda1 = 1.9, lambda2 = 0.1** exactly. (Equivalently for this
[[1, r], [r, 1]] form, lambda = 1 +/- r = 1 +/- 0.9.)

**Step 6 — Checks before going further.** lambda1 + lambda2 = 2.0 =
trace(S) = 1 + 1. That had to happen: the trace is the total variance,
eigenvalues partition total variance, and with p standardised columns
each contributing variance 1 the total is p = 2 (see closing sentences).
lambda1 x lambda2 = 0.19 = det(S) = 1 - 0.81. Both checks pass.

**Step 7 — Eigenvectors.** For lambda1 = 1.9: (1-1.9)a + 0.9b = 0 gives
a = b; unit length gives **w1 = (0.707107, 0.707107)** = (1/sqrt2, 1/sqrt2).
For lambda2 = 0.1: 0.9a + 0.9b = 0 gives b = -a; unit length, choosing
the brief's sign, **w2 = (-0.707107, +0.707107)**.

**Step 8 — Perpendicular?** w1 . w2 = (0.707107)(-0.707107) +
(0.707107)(0.707107) = -0.5 + 0.5 = **0**. It had to be true: S is
symmetric, and eigenvectors of a symmetric matrix for distinct
eigenvalues are orthogonal — PC2 is by construction the direction of
most remaining variance at right angles to PC1, so the components
carry non-overlapping information.

**Step 9 — Scores** (z . w, patient by patient; table above).
PC1 = -1.78885, -0.44721, -0.44721, +0.89443, +1.78885.
E.g. patient 1: (-1.26491 - 1.26491)/sqrt2 = -2.52982/1.41421 = -1.78885.
PC2 = +0.00000, +0.44721, -0.44721, -0.00000, -0.00000.
E.g. patient 2: (0.63246 + 0)/sqrt2 = +0.44721, with w2's first entry
negative: -(-0.63246)/sqrt2 + 0 = +0.44721.

**Step 10 — Explained variance.** PC1: 1.9/2 = **0.95**; PC2: 0.1/2 =
**0.05**, exactly. Check: var(PC1 scores, ddof=1) =
1.90000 = lambda1 and var(PC2, ddof=1) =
0.10000 = lambda2 — the eigenvalues are the
score variances, which is what 'variance explained' means.

**Required sentences.** (1) lambda1 + lambda2 = 2, the number of
columns, because standardising gives every column variance 1, total
variance is therefore p, and eigenvalues partition that total without
creating or destroying any of it. (2) S came out as [[1, 0.9], [0.9, 1]],
the correlation matrix, because covariance of standardised variables
*is* correlation — the two matrices coincide exactly when every column
has been divided by its own sd. Had step 2 been skipped, S would have
been the raw covariance [[10, 18], [18, 40]] (kg/m2)^2, mmHg^2 and
mixed units on the off-diagonal; PC1 would tilt toward sbp simply
because mmHg are bigger numbers than BMI units — Part D2 at full scale.

**Oracle agreement.** edalib.pca_fit evr +0.95000, +0.05000 and sklearn PCA
(on the same standardised matrix) evr +0.95000, +0.05000;
max |evr difference| vs hand: edalib 1.11e-16, sklearn 3.47e-17;
max |loading| difference 0.00e+00. All within the stated 1e-8
tolerance, up to the arbitrary sign of each axis.
