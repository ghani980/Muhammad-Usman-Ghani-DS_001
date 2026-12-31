"""mylib — Week 9 solvers and metrics, written from scratch by the student.

Mohammad Usman Ghani (DS_001).  Linear and logistic regression using numpy
for linear algebra and nothing above it: no modelling library is imported
anywhere in this file, and every coefficient, metric and curve in the
submission is produced by the functions below.

Cost functions (stated before the solvers, as the brief requires):

    linear    J(beta) = (1 / 2n) * sum (y_i - x_i'beta)^2
    logistic  J(beta) = -(1 / n) * sum [y_i log p_i + (1-y_i) log(1-p_i)],
              p_i = sigmoid(x_i'beta)

Stopping rules (declared parameters, not defaults smuggled in):
batch gradient descent and IRLS stop when max|delta beta| < tol
(tol = 1e-12 for the linear solver, whose standardised coefficients are
in PKR and run to thousands; tol = 1e-10 for the logistic solvers, whose
coefficients are unitless and run to about ten), or when max_iter steps
have been taken, or when the linear cost exceeds 1e30 / is not finite
(verdict "diverged").  A run that hits max_iter without meeting tol is
reported as not converged; nothing here calls that convergence.

The course toolkits (vizlib / edalib / reglib, copied into this folder
with their original headers) supply plotting and diagnostics only; they
contain no solver and no metric, and this file does not import them.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SEED = 9
SOURCE_URL = "https://github.com/UsmarHaider/data-visualization"


# =====================================================================
# locating the data (the raw files are not re-committed)
# =====================================================================
def data_dir() -> Path:
    """Return the folder holding the Week 9 CSVs, or fail naming the source.

    Resolution order: $DV_DATA_DIR/week9/assignments/data, then ./data
    beside this file, then ../../source/week9/assignments/data relative
    to this file.  Assumes the published file names; raises
    FileNotFoundError naming the course repository if none exists.
    """
    here = Path(__file__).resolve().parent
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week9" / "assignments" / "data")
    candidates += [here / "data",
                   here / ".." / ".." / "source" / "week9" / "assignments" / "data"]
    for cand in candidates:
        if (cand / "clinic_costs.csv").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Week 9 data not found (looked in $DV_DATA_DIR/week9/assignments/data, "
        "./data, ../../source/week9/assignments/data). The raw files are not "
        f"re-committed in this submission; get them from {SOURCE_URL} "
        "(week9/assignments/data) and either place them in ./data or set "
        "DV_DATA_DIR to the folder containing week9/.")


def data_path(name: str) -> Path:
    """Return the path of one named data file inside data_dir().

    Assumes `name` is a bare file name such as 'clinic_costs.csv'.
    """
    return data_dir() / name


def split_indices(n: int, seed: int = SEED, frac_train: float = 0.70):
    """Return (train_idx, test_idx) by the published split rule.

    perm = default_rng(seed).permutation(n); the first int(0.70*n) rows
    train, the rest test.  With seed 9 this gives 979/421 on the 1,400
    clinic rows and 1680/720 on the 2,400 screening rows.  Anything that
    learns (a mean, an sd, a threshold) must learn from train_idx only.
    """
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(frac_train * n)
    return perm[:n_train], perm[n_train:]


# =====================================================================
# the design matrix: build it, audit it, scale it
# =====================================================================
def build_design(df, numeric=(), categorical=(), intercept: bool = True,
                 drop_first: bool = True):
    """Build (X, names) from a dataframe: intercept, numerics, dummies.

    Categorical levels are sorted; with drop_first=True the first level
    is the reference and gets no column, so k levels beside an intercept
    contribute k-1 columns and X can be full rank.  drop_first=False
    beside an intercept is the dummy trap (rank-deficient by one) and is
    used in this submission only to demonstrate that failure.  Rows are
    never dropped here: a blank in a used column comes through as NaN
    for audit_design() to report.
    """
    cols, names = [], []
    if intercept:
        cols.append(np.ones(len(df)))
        names.append("intercept")
    for c in numeric:
        cols.append(df[c].to_numpy(dtype=float))
        names.append(c)
    for c in categorical:
        levels = sorted(df[c].dropna().unique())
        for lv in (levels[1:] if drop_first else levels):
            cols.append((df[c] == lv).to_numpy(dtype=float))
            names.append(f"{c}={lv}")
    return np.column_stack(cols), names


def audit_design(X, names=None) -> dict:
    """Audit a design matrix before anything is solved with it.

    Returns n, p, rank, rank deficiency, cond(X), cond(X'X) (= cond(X)
    squared, which is what forming the normal equations sees), decimal
    digits of a float64's ~16 that cond(X) consumes, the names of any
    constant columns, and the names of any columns containing NaN.
    Assumes X is a 2-D numeric array; rank uses numpy's SVD tolerance.
    A matrix with deficiency > 0 has no unique least-squares solution,
    however quietly a solver may return one.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    names = list(names) if names is not None else [f"x{j}" for j in range(p)]
    sv = np.linalg.svd(X, compute_uv=False)
    rank = int(np.linalg.matrix_rank(X))
    cond_x = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return {
        "n": n, "p": p, "rank": rank, "deficiency": p - rank,
        "cond_X": cond_x,
        "cond_XtX": cond_x ** 2 if np.isfinite(cond_x) else float("inf"),
        "digits_lost": float(np.log10(cond_x)) if np.isfinite(cond_x) else float("inf"),
        "constant_columns": [names[j] for j in range(p)
                             if np.all(X[:, j] == X[0, j])],
        "nan_columns": [names[j] for j in range(p)
                        if np.isnan(X[:, j]).any()],
        "nan_rows": int(np.isnan(X).any(axis=1).sum()),
        "safe_to_invert": bool(rank == p and cond_x < 1e8),
    }


def dependent_combination(X, names, tol: float = 1e-9) -> list:
    """Return exact linear dependencies among the columns of X, as strings.

    Reads the right singular vectors belonging to (near-)zero singular
    values: each is a recipe for a combination of columns summing to
    zero, normalised so its largest coefficient is 1.  This sees
    multi-way dependencies (four dummies summing to the intercept) that
    no pairwise correlation check can.  Assumes names labels the columns.
    """
    X = np.asarray(X, dtype=float)
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    cut = sv.max() * tol if sv.size else 0.0
    out = []
    for v in vt[sv <= cut]:
        v = v / np.abs(v).max()
        terms = [f"{c:+.3f}*{nm}" for c, nm in zip(v, names) if abs(c) > 1e-6]
        out.append(" ".join(terms) + "  =  0")
    return out


def standardise_columns(X, mu=None, sd=None):
    """Centre and scale columns to mean 0 / sd 1; return (Xs, mu, sd).

    Uses the population sd (ddof=0).  A constant column (the intercept)
    is left untouched (mu recorded as 0, sd as 1) so it survives.  Pass
    mu/sd fitted on training rows to transform test rows with training
    statistics only.  Coefficients fitted on Xs are in "per standard
    deviation" units until back_transform() returns them to raw units.
    """
    X = np.asarray(X, dtype=float)
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0, ddof=0)
        const = sd == 0
        mu = np.where(const, 0.0, mu)
        sd = np.where(const, 1.0, sd)
    return (X - mu) / sd, mu, sd


def back_transform(beta_tilde, mu, sd):
    """Convert coefficients fitted on standardised columns to raw units.

    With Xs_j = (X_j - mu_j)/sd_j and intercept left alone,
    sum_j beta_tilde_j * Xs_j = beta_0 + sum_j beta_j X_j where
    beta_j = beta_tilde_j / sd_j (j >= 1) and
    beta_0 = beta_tilde_0 - sum_j beta_tilde_j * mu_j / sd_j.
    Assumes column 0 is the intercept and mu/sd came from
    standardise_columns() on the same matrix.
    """
    beta_tilde = np.asarray(beta_tilde, dtype=float)
    beta = beta_tilde / sd
    beta[0] = beta_tilde[0] - np.sum(beta_tilde[1:] * mu[1:] / sd[1:])
    return beta


# =====================================================================
# linear regression: five solvers, then gradient descent
# =====================================================================
def linear_cost(X, y, beta) -> float:
    """Return J(beta) = (1/2n)||y - X beta||^2, the linear cost.

    The 1/2 is there so the gradient is exactly -(1/n) X'(y - X beta)
    with no stray factor of two.
    """
    r = np.asarray(y, dtype=float) - np.asarray(X, dtype=float) @ beta
    return float(r @ r / (2 * len(r)))


def ols_inv(X, y):
    """Solve OLS by explicitly inverting the normal equations.

    beta = inv(X'X) X'y.  The worst of the five routes: forming X'X
    squares the condition number, and inv() on a singular X'X does not
    raise — it returns noise.  Included because the memo used it.
    Assumes X has full column rank; nothing here checks that for you.
    """
    X = np.asarray(X, dtype=float)
    return np.linalg.inv(X.T @ X) @ X.T @ y


def ols_solve(X, y):
    """Solve OLS by solving the normal equations without forming an inverse.

    beta = solve(X'X, X'y).  Still squares the condition number, but a
    solve is more accurate and faster than an explicit inverse, and on
    a singular matrix it at least returns a least-squares-fitting
    vector.  Assumes X has full column rank for a unique answer.
    """
    X = np.asarray(X, dtype=float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def _forward_substitution(L, b):
    """Solve L z = b for lower-triangular L by forward substitution.

    Assumes L is square with a non-zero diagonal.  Written out because
    the Cholesky route is only "yours" if the triangular solves are too.
    """
    n = len(b)
    z = np.zeros(n)
    for i in range(n):
        z[i] = (b[i] - L[i, :i] @ z[:i]) / L[i, i]
    return z


def _back_substitution(U, b):
    """Solve U z = b for upper-triangular U by back substitution.

    Assumes U is square with a non-zero diagonal.
    """
    n = len(b)
    z = np.zeros(n)
    for i in range(n - 1, -1, -1):
        z[i] = (b[i] - U[i, i + 1:] @ z[i + 1:]) / U[i, i]
    return z


def ols_cholesky(X, y):
    """Solve OLS via Cholesky: X'X = L L', then two triangular solves.

    Faster than a general solve and needs no inverse, but still forms
    X'X (squaring the condition number) and requires X'X positive
    definite; on a rank-deficient X it may raise LinAlgError or, worse,
    succeed on rounding noise.  Assumes full column rank.
    """
    X = np.asarray(X, dtype=float)
    L = np.linalg.cholesky(X.T @ X)
    return _back_substitution(L.T, _forward_substitution(L, X.T @ y))


def ols_qr(X, y):
    """Solve OLS via QR: X = Q R, then solve R beta = Q'y.

    Never forms X'X, so it works at cond(X) rather than cond(X)^2 —
    the route to prefer.  On a rank-deficient X, R has a (near-)zero
    diagonal and the back substitution returns enormous coefficients
    that still fit: a definite fit, an unidentified coefficient vector.
    Assumes n >= p.
    """
    X = np.asarray(X, dtype=float)
    Q, R = np.linalg.qr(X)
    return _back_substitution(R, Q.T @ y)


def ols_svd(X, y):
    """Solve OLS via the SVD / pseudo-inverse: beta = V S^+ U'y.

    Singular values at or below max(n, p) * eps * s_max are treated as
    zero and not inverted.  On a rank-deficient X this returns the
    minimum-norm least-squares solution — the defensible choice when
    the solution is not unique, because it adds no component in the
    null space that the data cannot see.  Assumes n >= p.
    """
    X = np.asarray(X, dtype=float)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = max(X.shape) * np.finfo(float).eps * s[0]
    s_inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    return Vt.T @ (s_inv * (U.T @ y))


OLS_SOLVERS = {
    "inv(X'X)": ols_inv,
    "solve(X'X)": ols_solve,
    "Cholesky": ols_cholesky,
    "QR": ols_qr,
    "SVD/pinv": ols_svd,
}


def ols_gradient_descent(X, y, eta, max_iter=20000, tol=1e-12, beta0=None,
                         record_path=False):
    """Batch gradient descent on J(beta) = (1/2n)||y - X beta||^2.

    Update: beta <- beta - eta * (-(1/n) X'(y - X beta)), starting from
    beta0 (default zeros).  Stops when max|delta beta| < tol
    (converged), when J exceeds 1e30 or is not finite (diverged), or at
    max_iter (not converged — "stalled" if J barely moved).  Returns a
    dict with beta, history (J at beta0, then after each step), n_iter
    (steps taken), converged, verdict, and optionally the beta path.
    Assumes eta > 0; whether any eta works depends on the column scales
    of X, which is the caller's problem to fix by standardising.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.array(beta0, float)
    resid = y - X @ beta
    history = [float(resid @ resid / (2 * n))]
    path = [beta.copy()] if record_path else None
    verdict, n_iter = "max_iter", max_iter
    for i in range(1, max_iter + 1):
        grad = -(X.T @ resid) / n
        step = -eta * grad
        beta = beta + step
        resid = y - X @ beta
        j = float(resid @ resid / (2 * n))
        history.append(j)
        if record_path:
            path.append(beta.copy())
        if not np.isfinite(j) or j > 1e30:
            verdict, n_iter = "diverged", i
            break
        if np.abs(step).max() < tol:
            verdict, n_iter = "converged", i
            break
    out = {"beta": beta, "history": history, "n_iter": n_iter,
           "converged": verdict == "converged", "verdict": verdict,
           "eta": eta, "tol": tol}
    if record_path:
        out["path"] = np.array(path)
    return out


def coef_standard_errors(X, y, beta):
    """Return standard errors se(beta) = sqrt(diag(sigma^2 (X'X)^-1)).

    sigma^2 = SSE/(n-p).  The inverse is obtained by solving against
    the identity, never by inv().  Assumes X full column rank and
    n > p; the errors describe sampling variation under the usual
    linear-model assumptions and are reported without p-values.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    resid = y - X @ beta
    sigma2 = float(resid @ resid / (n - p))
    xtx_inv = np.linalg.solve(X.T @ X, np.eye(p))
    return np.sqrt(np.diag(sigma2 * xtx_inv)), sigma2


def ridge_ols(X, y, lam):
    """Solve ridge regression beta = (X'X + lam I)^-1 X'y via a solve.

    Any lam > 0 makes X'X + lam I positive definite, so the solution is
    unique even when X is rank-deficient; as lam -> 0 it tends to the
    minimum-norm (pseudo-inverse) solution.  All columns including the
    intercept are penalised, matching the formula as stated; because
    the penalty is in raw units, columns should be standardised first
    if the shrinkage is to mean the same thing for every coefficient.
    Assumes lam >= 0.
    """
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)


# =====================================================================
# regression metrics, from scratch
# =====================================================================
def r2(y, yhat) -> float:
    """Return R^2 = 1 - SSE/SST against the mean of y as baseline.

    Can be negative (worse than predicting the mean, e.g. on test data
    or from a singular-matrix solver).  On training data it never falls
    when a column is added, which is exactly what makes it gameable.
    Assumes y is not constant.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    sse = float(((y - yhat) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - sse / sst


def adj_r2(y, yhat, p) -> float:
    """Return adjusted R^2 = 1 - (1-R^2)(n-1)/(n-p), p incl. intercept.

    Exists because plain R^2 rises whenever any column is added, even
    pure noise; the adjustment charges for each parameter, so a useless
    column can make it fall.  Assumes n > p.
    """
    n = len(y)
    return 1.0 - (1.0 - r2(y, yhat)) * (n - 1) / (n - p)


def rmse(y, yhat) -> float:
    """Return the root mean squared error, in the units of y.

    Penalises large errors quadratically; compare it with sd(y) before
    calling it small.  Assumes y and yhat are the same length.
    """
    y = np.asarray(y, dtype=float)
    return float(np.sqrt(np.mean((y - np.asarray(yhat, dtype=float)) ** 2)))


def mae(y, yhat) -> float:
    """Return the mean absolute error, in the units of y.

    The typical miss, robust to a few large residuals in a way RMSE is
    not.  Assumes y and yhat are the same length.
    """
    y = np.asarray(y, dtype=float)
    return float(np.mean(np.abs(y - np.asarray(yhat, dtype=float))))


def mape(y, yhat) -> float:
    """Return the mean absolute percentage error as a fraction (not %).

    Undefined or explosive when y is near zero; assumes no y is zero.
    Reported because the brief asks for it, not because it is trusted.
    """
    y = np.asarray(y, dtype=float)
    return float(np.mean(np.abs((y - np.asarray(yhat, dtype=float)) / y)))


def residual_std_error(y, yhat, p) -> float:
    """Return sigma = sqrt(SSE/(n-p)), the residual standard error.

    The model's typical residual after charging for the p fitted
    parameters; the sigma that enters se(beta).  Assumes n > p.
    """
    y = np.asarray(y, dtype=float)
    resid = y - np.asarray(yhat, dtype=float)
    return float(np.sqrt(resid @ resid / (len(y) - p)))


# =====================================================================
# logistic regression: gradient descent and Newton / IRLS
# =====================================================================
def sigmoid(z):
    """Return the logistic function 1/(1+exp(-z)), stably for large |z|.

    Uses exp(-|z|) on both branches so no overflow occurs however
    separable the data or however large the weights grow.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def logistic_cost(X, y, beta) -> float:
    """Return mean log-loss J(beta) = -(1/n) sum[y log p + (1-y) log(1-p)].

    Computed in the algebraically identical stable form
    mean(log(1+exp(z)) - y z), z = X beta, so saturated probabilities
    give their true (large) loss instead of a value set by wherever p
    was clipped.  At beta = 0 the cost is exactly ln 2.
    """
    z = np.asarray(X, dtype=float) @ beta
    return float(np.mean(np.logaddexp(0.0, z) - np.asarray(y, float) * z))


def logistic_gradient(X, y, beta):
    """Return grad J = (1/n) X'(p - y) for the logistic cost above.

    Same shape as the linear gradient with residuals (p - y) in place
    of (X beta - y): both models are "X' times error, averaged".
    """
    X = np.asarray(X, dtype=float)
    return X.T @ (sigmoid(X @ beta) - np.asarray(y, dtype=float)) / len(y)


def predict_proba(X, beta):
    """Return predicted probabilities sigmoid(X beta) for rows of X.

    Assumes beta was fitted on a design matrix with the same columns in
    the same order and units (back-transform first if it was fitted on
    standardised columns).
    """
    return sigmoid(np.asarray(X, dtype=float) @ beta)


def logistic_gradient_descent(X, y, eta, max_iter=30000, tol=1e-10,
                              beta0=None):
    """Batch gradient descent on the logistic log-loss.

    Update: beta <- beta - eta * (1/n) X'(p - y), from beta0 (default
    zeros, where every p is 0.5 and J = ln 2).  Stops when
    max|delta beta| < tol (converged) or at max_iter (not converged).
    Returns beta, history (J at beta0, then after each step), n_iter,
    converged, verdict, eta and tol.  On raw columns with mixed scales
    no single eta serves every axis; standardise first.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.array(beta0, float)
    z = X @ beta
    history = [float(np.mean(np.logaddexp(0.0, z) - y * z))]
    verdict, n_iter = "max_iter", max_iter
    for i in range(1, max_iter + 1):
        step = -eta * (X.T @ (sigmoid(z) - y)) / n
        beta = beta + step
        z = X @ beta
        history.append(float(np.mean(np.logaddexp(0.0, z) - y * z)))
        if np.abs(step).max() < tol:
            verdict, n_iter = "converged", i
            break
    return {"beta": beta, "history": history, "n_iter": n_iter,
            "converged": verdict == "converged", "verdict": verdict,
            "eta": eta, "tol": tol}


def logistic_irls(X, y, max_iter=100, tol=1e-10, beta0=None):
    """Newton-Raphson / IRLS for logistic regression, from beta0 = 0.

    Each step solves (X' W X) delta = X'(y - p) with W = diag(p(1-p))
    — a solve, never an inverse — and sets beta <- beta + delta.
    Because (X'WX)^-1 rescales every axis by its own curvature, the
    step is indifferent to column units and converges in a handful of
    iterations on raw columns; the price is forming and solving a p x p
    system each step.  Stops when max|delta| < tol or at max_iter; on
    perfectly separable data it never meets tol, because the MLE does
    not exist and the weights grow without bound until W underflows to
    a numerically singular X'WX, which is caught and reported with
    verdict "singular" and the last finite beta.  Returns the same
    dict shape as logistic_gradient_descent().
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.array(beta0, float)
    history = [logistic_cost(X, y, beta)]
    verdict, n_iter = "max_iter", max_iter
    for i in range(1, max_iter + 1):
        p = sigmoid(X @ beta)
        w = p * (1.0 - p)
        try:
            delta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        except np.linalg.LinAlgError:
            verdict, n_iter = "singular", i - 1
            break
        beta = beta + delta
        history.append(logistic_cost(X, y, beta))
        if np.abs(delta).max() < tol:
            verdict, n_iter = "converged", i
            break
    return {"beta": beta, "history": history, "n_iter": n_iter,
            "converged": verdict == "converged", "verdict": verdict,
            "eta": None, "tol": tol}


# =====================================================================
# classification metrics, ROC / PR curves, AUC — from scratch
# =====================================================================
def confusion_counts(y, y_pred) -> dict:
    """Return TP/FN/FP/TN counts for 0/1 truth y and 0/1 predictions.

    TP: diagnosed and flagged; FN: diagnosed and missed; FP: clear and
    flagged; TN: clear and passed.  The four counts, with the class
    balance, are the smallest honest summary of a classifier.
    """
    y = np.asarray(y).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y == 1) & (y_pred == 1)).sum()),
        "fn": int(((y == 1) & (y_pred == 0)).sum()),
        "fp": int(((y == 0) & (y_pred == 1)).sum()),
        "tn": int(((y == 0) & (y_pred == 0)).sum()),
    }


def accuracy(c: dict) -> float:
    """Return (TP+TN)/(all) from a confusion_counts dict.

    Meaningless without the prevalence beside it: at prevalence 0.076,
    predicting "clear" for everyone scores 0.924.
    """
    return (c["tp"] + c["tn"]) / (c["tp"] + c["fn"] + c["fp"] + c["tn"])


def precision(c: dict) -> float:
    """Return TP/(TP+FP): of those flagged, the share truly positive.

    Defined as 0.0 when nothing is flagged (the denominator is a
    choice the threshold made, and 0 is the honest report of it).
    """
    d = c["tp"] + c["fp"]
    return c["tp"] / d if d else 0.0


def recall(c: dict) -> float:
    """Return TP/(TP+FN): of the truly positive, the share found.

    Also the true positive rate.  Its denominator is the diagnosed,
    not the flagged — precision and recall are rates over different
    populations and must never be averaged into one another.
    """
    d = c["tp"] + c["fn"]
    return c["tp"] / d if d else 0.0


def specificity(c: dict) -> float:
    """Return TN/(TN+FP): of the truly negative, the share passed.

    One minus the false positive rate; near 1 whenever positives are
    rare and the threshold is high, which is not by itself a virtue.
    """
    d = c["tn"] + c["fp"]
    return c["tn"] / d if d else 0.0


def f1(c: dict) -> float:
    """Return the harmonic mean of precision and recall from counts.

    2TP/(2TP+FP+FN).  Ignores true negatives entirely, which is why it
    cannot be flattered by a rare positive class the way accuracy can.
    """
    d = 2 * c["tp"] + c["fp"] + c["fn"]
    return 2 * c["tp"] / d if d else 0.0


def classification_metrics(y, p, threshold: float = 0.50) -> dict:
    """Return confusion counts and PRF/accuracy/specificity at a threshold.

    Predicts positive when p >= threshold.  The threshold is a decision
    (0.50 is a choice, not a law) and is echoed in the result together
    with n and the prevalence, so no metric travels without its class
    balance.  Assumes y is 0/1 and p in [0, 1].
    """
    y = np.asarray(y).astype(int)
    c = confusion_counts(y, (np.asarray(p, dtype=float) >= threshold).astype(int))
    return {**c, "n": len(y), "prevalence": float(y.mean()),
            "threshold": threshold, "accuracy": accuracy(c),
            "precision": precision(c), "recall": recall(c),
            "specificity": specificity(c), "f1": f1(c)}


def roc_curve(y, p):
    """Return (fpr, tpr, thresholds) sweeping every distinct score.

    Thresholds are +inf (flag nobody: the origin) then each distinct
    predicted probability in descending order, predicting positive when
    p >= t; with 720 distinct test scores that is 721 thresholds and
    the last point is (1, 1).  Assumes both classes are present.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thresholds = np.concatenate([[np.inf], np.sort(np.unique(p))[::-1]])
    pos, neg = (y == 1).sum(), (y == 0).sum()
    fpr, tpr = [], []
    for t in thresholds:
        c = confusion_counts(y, (p >= t).astype(int))
        tpr.append(c["tp"] / pos)
        fpr.append(c["fp"] / neg)
    return np.array(fpr), np.array(tpr), thresholds


def pr_curve(y, p):
    """Return (recall, precision, thresholds) sweeping every distinct score.

    Same thresholds as roc_curve() without the +inf point (precision is
    undefined when nobody is flagged); read against the prevalence
    baseline, not 0.5.  Assumes both classes are present.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thresholds = np.sort(np.unique(p))[::-1]
    rec, prec = [], []
    for t in thresholds:
        c = confusion_counts(y, (p >= t).astype(int))
        rec.append(recall(c))
        prec.append(precision(c))
    return np.array(rec), np.array(prec), thresholds


def auc_trapezoid(fpr, tpr) -> float:
    """Return the area under an ROC curve by the trapezoid rule.

    Assumes fpr is non-decreasing (as roc_curve() returns it).  Each
    trapezoid is the share of positive-negative pairs ordered correctly
    at that step, which is why this equals auc_concordant().
    """
    fpr = np.asarray(fpr, dtype=float)
    tpr = np.asarray(tpr, dtype=float)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def auc_concordant(y, p) -> float:
    """Return AUC as P(score of a positive > score of a negative).

    Counts concordant pairs over all positive-negative pairs, ties
    scoring one half (the Mann-Whitney form).  Computed by ranking:
    AUC = (sum of positive ranks - P(P+1)/2) / (P*N) with average ranks
    for ties, which is the same count without the quadratic loop.
    Assumes both classes are present.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p), dtype=float)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # average rank, 1-based
        i = j + 1
    pos, neg = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def average_precision(y, p) -> float:
    """Return average precision: sum over thresholds of (dRecall * precision).

    The step-function area under the PR curve, computed from pr_curve()
    points.  Compare with the prevalence, its no-skill baseline.
    Assumes both classes are present.
    """
    rec, prec, _ = pr_curve(y, p)
    d_rec = np.diff(np.concatenate([[0.0], rec]))
    return float(np.sum(d_rec * prec))
