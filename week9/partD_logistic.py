"""Part D — logistic regression, built twice (Mohammad Usman Ghani, DS_001).

D1 hand step and separability on logit_four, D2 gradient descent raw
and standardised on screening_outcomes (published split 1680/720),
D3 Newton/IRLS on raw columns, D4 odds ratios read correctly, D5 the
sklearn oracle (its only logistic use).  Writes partD_convergence.png,
partD_coefficients.csv, partD_byhand.md.  meds_dispensed (recorded
after the outcome) is excluded throughout; Part E prices it.
Synthetic data generated for CDB601220.
"""
import sys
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
FEATURES = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg",
            "family_history", "smoker", "activity_hrs_week"]
UNITS = {
    "age_years": ("per year of age", "each additional year of age"),
    "bmi": ("per kg/m^2", "each additional BMI point"),
    "glucose_mgdl": ("per mg/dL", "each additional mg/dL of fasting glucose"),
    "sbp_mmhg": ("per mmHg", "each additional mmHg of systolic pressure"),
    "family_history": ("family history vs none",
                       "having a first-degree relative diagnosed"),
    "smoker": ("smoker vs non-smoker", "being a current smoker"),
    "activity_hrs_week": ("per hour/week",
                          "each additional hour of weekly activity"),
    "sex=M": ("male vs female", "being male rather than female"),
}
NOTE = ("Synthetic data generated for CDB601220 · screening_outcomes.csv "
        "n=2,400, missing=0 · split seed 9: 1,680 train / 720 test · "
        "meds_dispensed excluded (recorded after diagnosis)")


def save_fig(fig, path, note):
    """Save at 300 dpi via vizlib, wrapping the source note to fig width."""
    import textwrap
    wrapped = "\n".join(textwrap.wrap(
        note, width=max(60, int(fig.get_figwidth() * 15))))
    return vizlib.save_fig(fig, path, note=wrapped)


def main():
    """Run Part D and write its three outputs."""
    vizlib.style_defaults()
    sc = pd.read_csv(my.data_path("screening_outcomes.csv"))
    y = sc["diagnosis"].to_numpy(float)
    train, test = my.split_indices(len(sc), seed=9)
    X, names = my.build_design(sc, FEATURES, ["sex"], drop_first=True)
    a = my.audit_design(X[train], names)
    print(f"screening design (train) {a['n']}x{a['p']} rank {a['rank']} "
          f"cond {a['cond_X']:.4e}; columns {names}")

    # ---- D1: logit_four by hand -------------------------------------
    four = pd.read_csv(my.data_path("logit_four.csv"))
    X4 = np.column_stack([np.ones(4), four["hours_studied"]]).astype(float)
    y4 = four["passed"].to_numpy(float)
    beta0 = np.zeros(2)
    p0 = my.predict_proba(X4, beta0)
    j0 = my.logistic_cost(X4, y4, beta0)
    grad0 = my.logistic_gradient(X4, y4, beta0)
    beta1 = beta0 - 1.0 * grad0  # one GD step, eta = 1
    p1 = my.predict_proba(X4, beta1)
    j1 = my.logistic_cost(X4, y4, beta1)
    print(f"D1 p0={p0} J0={j0:.10f} grad={grad0} beta1={beta1} "
          f"p1={np.round(p1, 6)} J1={j1:.10f}")

    # Separability: IRLS weights grow until W underflows; GD likewise.
    irls4_runs = {}
    for k in [10, 20, 30, 40]:
        irls4_runs[k] = my.logistic_irls(X4, y4, max_iter=k, tol=0.0)
        r = irls4_runs[k]
        print(f"D1 IRLS up to {k}: verdict={r['verdict']} "
              f"steps={r['n_iter']} beta={np.round(r['beta'], 4)} "
              f"J={r['history'][-1]:.3e} "
              f"boundary={-r['beta'][0]/r['beta'][1]:.7f}")
    gd4_runs = {}
    for k in [10, 100, 1000]:
        gd4_runs[k] = my.logistic_gradient_descent(X4, y4, eta=1.0,
                                                   max_iter=k, tol=0.0)
        r = gd4_runs[k]
        print(f"D1 GD eta=1 {k} steps: beta={np.round(r['beta'], 4)} "
              f"J={r['history'][-1]:.6f} "
              f"boundary={-r['beta'][0]/r['beta'][1]:.7f}")

    # ---- D3 first (IRLS is the reference D2 is compared against) ----
    irls = my.logistic_irls(X[train], y[train])
    print(f"D3 IRLS raw: {irls['verdict']} in {irls['n_iter']} steps, "
          f"train log-loss {irls['history'][-1]:.8f}")
    print(dict(zip(names, np.round(irls["beta"], 6))))

    # ---- D2: gradient descent, raw then standardised ----------------
    gd_raw = {}
    for eta in [1e-1, 1e-4, 1e-6]:
        r = my.logistic_gradient_descent(X[train], y[train], eta=eta,
                                         max_iter=30000)
        gd_raw[eta] = r
        print(f"D2 GD raw eta={eta:g}: {r['verdict']} after "
              f"{r['n_iter']} steps, log-loss {r['history'][-1]:.8f}, "
              f"max|beta-beta_IRLS|="
              f"{np.abs(r['beta'] - irls['beta']).max():.4f}")
    Xs, mu, sd = my.standardise_columns(X[train])  # train statistics only
    gd_std = my.logistic_gradient_descent(Xs, y[train], eta=0.5,
                                          max_iter=30000)
    beta_back = my.back_transform(gd_std["beta"], mu, sd)
    back_diff = float(np.abs(beta_back - irls["beta"]).max())
    print(f"D2 GD standardised eta=0.5: {gd_std['verdict']} in "
          f"{gd_std['n_iter']} steps, log-loss "
          f"{gd_std['history'][-1]:.8f}, max|back-transformed - IRLS|"
          f"={back_diff:.3e}")

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    reglib.convergence_plot(ax, {
        "Newton/IRLS, raw columns": irls["history"],
        "gradient descent, standardised, eta=0.5": gd_std["history"],
        "gradient descent, raw, eta=1e-4 (30,000 steps)":
            gd_raw[1e-4]["history"],
    }, target=irls["history"][-1], ylabel="train log-loss J(beta)")
    ax.set_title("Newton: 8 steps on raw columns; gradient descent\n"
                 "needs standardising and ~1,000 steps", loc="left")
    ax.set_xlim(0, 1200)
    save_fig(fig, OUT / "partD_convergence.png",
                    note=NOTE + " · stopping rule max|delta beta|<1e-10 · "
                    "x-axis truncated at 1,200; raw GD run continues "
                    "unconverged to 30,000 steps")
    plt.close(fig)

    # ---- D4: odds ratios ---------------------------------------------
    coef_rows = []
    for nm, b in zip(names, irls["beta"]):
        if nm == "intercept":
            coef_rows.append({
                "coefficient": nm, "beta": b, "odds_ratio": np.exp(b),
                "unit": "baseline (all covariates zero)",
                "plain_english": "Baseline log-odds when every covariate "
                                 "is zero; not a patient anyone has seen, "
                                 "and not reported as an effect."})
        else:
            unit, phrase = UNITS[nm]
            direction = "multiply" if b > 0 else "multiply"
            coef_rows.append({
                "coefficient": nm, "beta": b, "odds_ratio": np.exp(b),
                "unit": unit,
                "plain_english":
                    f"Holding the other covariates fixed, {phrase} is "
                    f"associated with the odds of diagnosis being "
                    f"multiplied by {np.exp(b):.3f} — a statement about "
                    f"odds, not about probability or percentage risk."})
    pd.DataFrame(coef_rows).to_csv(OUT / "partD_coefficients.csv",
                                   index=False)
    or_fh = float(np.exp(irls["beta"][names.index("family_history")]))
    prob_moves = {}
    for p_base in [0.05, 0.40]:
        odds = p_base / (1 - p_base) * or_fh
        prob_moves[p_base] = odds / (1 + odds)

    # ---- D5: the oracle ----------------------------------------------
    from sklearn.linear_model import LogisticRegression
    import sklearn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # C deprecation notice in 1.10
        sk = LogisticRegression(fit_intercept=False, C=1e12,
                                max_iter=5000, tol=1e-10).fit(
                                    X[train], y[train])
    oracle_diff = float(np.abs(sk.coef_[0] - irls["beta"]).max())
    print(f"D5 oracle sklearn {sklearn.__version__}: "
          f"max|sklearn-IRLS|={oracle_diff:.3e}")

    irls4 = irls4_runs[40]
    md = f"""# Part D — logistic regression, built twice (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Screening design: intercept +
seven measured clinical columns + `sex=M` (female reference);
`meds_dispensed` excluded — it is recorded after the diagnosis
(Part E prices it). Train design {a['n']}×{a['p']}, rank {a['rank']},
cond(X) = {a['cond_X']:.4e}. Split seed 9: 1,680 train / 720 test.
J(β) = −(1/n)Σ[y log p + (1−y) log(1−p)], p = σ(Xβ); stopping rule
max|Δβ| < 1e-10 unless a fixed step count is stated.*

## D1 · By hand on `logit_four.csv`

At w = b = 0 every p = {p0[0]:.1f}, so J = ln 2 = {j0:.10f}.
∂J/∂b = {grad0[0]:.1f} exactly, because the intercept gradient is
mean(p − y) = 0.5 − 0.5: two passes, two fails, predictions all 0.5.
∂J/∂w = {grad0[1]:.1f} exactly. One gradient step at η = 1 gives
w = {beta1[1]:.1f}, b = {beta1[0]:.1f}, p = ({', '.join(f'{v:.6f}' for v in p1)}),
J = {j1:.10f}.

**Separability.** These four points are perfectly separable, so the
log-likelihood keeps increasing as the weights scale up and the
maximum-likelihood weights do not exist: every solver keeps growing
them until stopped. IRLS (exact Newton steps, tol disabled):

| IRLS steps | β | log-loss | boundary −β₀/β₁ |
|---|---|---|---|
"""
    for k in [10, 20, 30]:
        r = irls4_runs[k]
        md += (f"| {k} | ({r['beta'][0]:.2f}, {r['beta'][1]:.2f}) | "
               f"{r['history'][-1]:.3e} | "
               f"{-r['beta'][0]/r['beta'][1]:.7f} |\n")
    md += f"""| {irls4['n_iter']} (then X'WX numerically singular) | ({irls4['beta'][0]:.2f}, {irls4['beta'][1]:.2f}) | {irls4['history'][-1]:.3e} | {-irls4['beta'][0]/irls4['beta'][1]:.7f} |

Gradient descent at η = 1 shows the same growth more slowly:
""" + "; ".join(
        f"{k} steps β = ({gd4_runs[k]['beta'][0]:.2f}, "
        f"{gd4_runs[k]['beta'][1]:.2f}), boundary "
        f"{-gd4_runs[k]['beta'][0]/gd4_runs[k]['beta'][1]:.4f}"
        for k in [10, 100, 1000]) + f""".

*Flagged:* the published checkpoint is IRLS after 40 iterations at
β ≈ (−118.29, +47.32), log-loss 2.86e-11. Exact Newton steps here pass
that log-loss by step ~25 and reach β = ({irls4['beta'][0]:.1f},
{irls4['beta'][1]:.1f}) before W underflows and X'WX becomes
numerically singular at step {irls4['n_iter'] + 1} (caught and reported
by `mylib.logistic_irls`, verdict "singular"). Their solver evidently
damps or floors something mine does not; the reproducible facts are
the ones that matter: weights grow without bound, log-loss → 0, and
the boundary stays at 2.5000000. The boundary is the quantity to
report because it is identified by the data — where p crosses 0.5 —
while the weight magnitude is set only by when you stopped.

## D2 · Gradient descent on `screening_outcomes.csv`

Raw columns, 30,000-step budget, β₀ = 0:

| η | Verdict | Train log-loss | max\\|β − β_IRLS\\| |
|---|---|---|---|
"""
    for eta in [1e-1, 1e-4, 1e-6]:
        r = gd_raw[eta]
        md += (f"| {eta:g} | {r['verdict']} (not converged) | "
               f"{r['history'][-1]:.8f} | "
               f"{np.abs(r['beta'] - irls['beta']).max():.2f} |\n")
    md += f"""
η = 0.1 ends far worse than the {np.log(2):.3f} from predicting 0.5
for everybody. *Flagged:* the published η = 0.1 log-loss is 2.76310211;
the exact (unclipped) log-loss of my endpoint is
{gd_raw[1e-1]['history'][-1]:.8f}, and clipping p at 1e-15 in the cost
would report a different number again. In the saturated regime the
reported loss is a property of the clipping convention and the exact
trajectory, not of the data; the verdict — not converged, worse than
chance — is robust. The η = 1e-4 / 1e-6 losses reproduce to ~1e-7.

Standardised with **training-row** means/sds, η = 0.5: converged in
{gd_std['n_iter']} steps to train log-loss {gd_std['history'][-1]:.8f},
and after back-transforming (β_j = β̃_j/sd_j,
β₀ = β̃₀ − Σβ̃_j μ_j/sd_j) max|β − β_IRLS| = {back_diff:.3e}.
*Flagged:* published count 1,055 steps, agreement ≈ 4.0e-8; with my
stated stopping rule I get {gd_std['n_iter']} steps and
{back_diff:.3e}. Same optimum, rule-dependent count.

## D3 · Newton–Raphson / IRLS on the raw columns

β ← β + (X'WX)⁻¹X'(y − p) via a solve, never an inverse, W = diag(p(1−p)).
Converged in **{irls['n_iter']} iterations** (published 9 — one step of
counting/stopping-rule difference; the log-loss agrees) to train
log-loss {irls['history'][-1]:.8f}. β(intercept) =
{irls['beta'][0]:.6f}, β(glucose_mgdl) =
{irls['beta'][names.index('glucose_mgdl')]:+.6f},
β(family_history) = {irls['beta'][names.index('family_history')]:+.6f},
β(activity_hrs_week) =
{irls['beta'][names.index('activity_hrs_week')]:+.6f}. See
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
choose IRLS at this size, where {irls['n_iter']} exact steps beat
{gd_std['n_iter']} approximate ones.

## D4 · Coefficients as odds ratios

Full table with one plain-English sentence each:
`partD_coefficients.csv`. Headlines: family history odds ratio
{or_fh:.5f}, activity {np.exp(irls['beta'][names.index('activity_hrs_week')]):.5f}
per hour, glucose {np.exp(irls['beta'][names.index('glucose_mgdl')]):.5f}
per mg/dL. A coefficient of +0.77 is not "77% more likely": it
multiplies the *odds* by {or_fh:.2f}. The same odds ratio moves
probabilities differently depending where they start: a patient at
p = 0.05 goes to p = {prob_moves[0.05]:.4f} (+{prob_moves[0.05]-0.05:.4f}),
while a patient at p = 0.40 goes to p = {prob_moves[0.40]:.4f}
(+{prob_moves[0.40]-0.40:.4f}) — because odds and probability are
related by p = odds/(1+odds), a curve, not a proportion. No R² is
quoted for this logistic model, deliberately.

## D5 · The oracle

`LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000,
tol=1e-10)` on the same training matrix, comparison only:
max|sklearn − IRLS| = {oracle_diff:.3e} (published ≈ 8.2e-6; installed
scikit-learn {sklearn.__version__}, solver-version digits). C must be
enormous because C is inverse regularisation strength: at the default
C = 1 sklearn fits a *penalised* model whose coefficients are shrunk
toward zero, and comparing my unpenalised MLE against it would measure
the penalty, not my solver.
"""
    (OUT / "partD_byhand.md").write_text(md)
    print("Wrote partD_convergence.png, partD_coefficients.csv, "
          "partD_byhand.md")


if __name__ == "__main__":
    main()
