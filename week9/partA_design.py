"""Part A — the design matrix, before solving anything (Week 9, DS_001).

Audits three matrices from clinic_costs.csv with mylib.audit_design(),
finds the dummy trap and the component columns, and writes
partA_audit.txt and partA_rules.md.  Nothing is fitted for reporting
here except the R^2 = 1 demonstration on the component columns.
Data are synthetic, generated for CDB601220.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edalib  # course toolkit, copied with attribution; diagnostics only
import mylib as my
import reglib  # course toolkit, copied with attribution; comparison only

OUT = Path(__file__).resolve().parent
NUMERIC = ["age_years", "bmi", "severity_index", "chronic_conditions",
           "visits_year", "days_inpatient", "distance_km", "insured",
           "income_household_pkr"]
COMPONENTS = ["cost_outpatient_pkr", "cost_inpatient_pkr",
              "cost_pharmacy_pkr"]


def audit_block(title, X, names):
    """Format one audit_design() result as text lines."""
    a = my.audit_design(X, names)
    lines = [
        title,
        f"  shape {a['n']} x {a['p']}   rank {a['rank']}   "
        f"deficiency {a['deficiency']}",
        f"  cond(X)    {a['cond_X']:.4e}",
        f"  cond(X'X)  {a['cond_XtX']:.4e}   (the square: what forming "
        "the normal equations sees)",
        f"  digits of float64 consumed by cond(X): {a['digits_lost']:.1f} "
        "of ~16",
        f"  constant columns: {a['constant_columns'] or 'none'}",
        f"  columns containing NaN: {a['nan_columns'] or 'none'} "
        f"(rows with any NaN: {a['nan_rows']})",
        f"  safe to form (X'X)^-1? {'yes' if a['safe_to_invert'] else 'NO'}",
        f"  columns: {names}",
    ]
    return a, lines


def main():
    """Run Part A and write partA_audit.txt / partA_rules.md."""
    cc = pd.read_csv(my.data_path("clinic_costs.csv"))
    y = cc["annual_cost_pkr"].to_numpy(float)
    missing = int(cc.isna().sum().sum())

    X1, n1 = my.build_design(cc, NUMERIC, ["region"], drop_first=True)
    X2, n2 = my.build_design(cc, NUMERIC, ["region"], drop_first=False)
    X3, n3 = my.build_design(cc, COMPONENTS, [], drop_first=True)

    a1, l1 = audit_block("Matrix 1: nine measured numerics + intercept + "
                         "region (drop_first=True, East is reference)",
                         X1, n1)
    a2, l2 = audit_block("Matrix 2: the same with ALL FOUR region dummies "
                         "(the dummy trap)", X2, n2)
    a3, l3 = audit_block("Matrix 3: intercept + the three cost component "
                         "columns", X3, n3)

    # Cross-check my audit against the course toolkit's condition_report.
    rep1 = reglib.condition_report(X1, n1, verbose=False)
    assert rep1["rank"] == a1["rank"] and abs(
        rep1["cond_X"] - a1["cond_X"]) / a1["cond_X"] < 1e-12

    dep = my.dependent_combination(X2, n2)
    dep_reglib = reglib.dependent_sets(X2, n2)

    # What does inv(X'X) do on the singular matrix? It does not raise.
    beta_inv = my.ols_inv(X2, y)
    r2_inv = my.r2(y, X2 @ beta_inv)
    inv_entries = np.linalg.inv(X2.T @ X2)

    # edalib.twin_columns cannot see a four-way dependency.
    dummies = pd.DataFrame({nm: X2[:, n2.index(nm)] for nm in n2
                            if nm.startswith("region=") or nm == "intercept"})
    twins = edalib.twin_columns(dummies)
    dummy_corr = dummies[[c for c in dummies if c != "intercept"]].corr()
    off_diag = dummy_corr.to_numpy()[~np.eye(4, dtype=bool)]

    # Component columns sum to the target, to the rupee, on every row.
    comp_sum_err = float(np.abs(cc[COMPONENTS].sum(axis=1) - y).max())
    beta3 = my.ols_svd(X3, y)
    r2_3 = my.r2(y, X3 @ beta3)

    sd_income = float(cc["income_household_pkr"].std(ddof=1))
    sd_bmi = float(cc["bmi"].std(ddof=1))
    sds = {c: float(cc[c].std(ddof=1)) for c in NUMERIC}
    ratio = sd_income / sd_bmi  # the published widest/narrowest pairing

    lines = [
        "Part A — design-matrix audit (Mohammad Usman Ghani, DS_001)",
        "Synthetic data generated for CDB601220; clinic_costs.csv, "
        f"n={len(cc)}, missing cells={missing}, no rows dropped.",
        "",
        *l1, "", *l2, "", *l3, "",
        "Dependent set in Matrix 2 (SVD null space, mylib):",
        *[f"  {d}" for d in dep],
        "  i.e. intercept - region=East - region=North - region=South "
        "- region=West = 0",
        f"  (reglib.dependent_sets agrees: {dep_reglib})",
        "",
        "What np.linalg.inv(X.T @ X) does on Matrix 2:",
        "  It does not raise. It returns a matrix whose largest entry is "
        f"{np.abs(inv_entries).max():.3e}, built by inverting a singular "
        "matrix whose smallest singular value is at rounding level "
        f"({np.linalg.svd(X2, compute_uv=False)[-1]:.3e}). The resulting "
        f"coefficients reach max|beta| = {np.abs(beta_inv).max():.4e} and "
        f"fit their own training data at R^2 = {r2_inv:.6f} — worse than "
        "predicting the mean. Nothing stopped this because inv() checks "
        "for an exactly zero pivot, not for rank deficiency: cond(X'X) "
        f"here is {a2['cond_XtX']:.3e}, so the 'inverse' is arithmetic "
        "noise with complete confidence. The audit (rank + condition "
        "number, reported before solving) is the only warning there is.",
        "  Note on reproducibility: the published checkpoint for Matrix 2 "
        "is cond(X) = 2.4535e21 and inv-route R^2 = -111.023525. On this "
        f"machine cond(X) = {a2['cond_X']:.4e} and R^2 = {r2_inv:.6f}. "
        "Both quantities are ratios involving a singular value of order "
        "1e-15 — pure floating-point rounding — so their exact values "
        "are platform/BLAS noise, not data. The reproducible facts are "
        "rank 13 of 14, cond(X) > 1e21, and an inv-route fit far worse "
        "than the mean. See CHECKLIST.md.",
        "",
        "Why a pairwise check misses the trap:",
        f"  edalib.twin_columns() on the intercept + four dummies: "
        f"pairs={twins['pairs']} (no pairwise twins), "
        f"dependent={twins['dependent']}.",
        f"  Dummy-dummy correlations run {off_diag.min():.3f} to "
        f"{off_diag.max():.3f} (about -0.33): no pair looks like a twin, "
        "because the dependency is four-way, and a correlation matrix "
        "cannot see it. (Flagged: the brief says twin_columns() will "
        "not find this; its pairwise `pairs` indeed does not, but its "
        "regression-based `dependent` check does flag each dummy, since "
        "each is 1 minus the other three. The SVD null space remains "
        "the check that names the exact combination.)",
        "",
        "Component columns (Matrix 3):",
        f"  max |cost_outpatient + cost_inpatient + cost_pharmacy "
        f"- annual_cost| over {len(cc)} rows = {comp_sum_err:.1f} PKR.",
        f"  R^2 of annual_cost_pkr on the three components = {r2_3:.10f} "
        f"(coefficients {np.round(beta3, 6)}). That is not a model; it "
        "is the answer, added up. Any one component alone is likewise a "
        "piece of the target, not a predictor of it (Part C prices the "
        "memo's version).",
        "",
        "Scale spread (needed in Part B):",
        f"  sd(income_household_pkr) = {sd_income:,.2f} PKR (ddof=1)",
        f"  sd(bmi)                  = {sd_bmi:.4f} kg/m^2 (ddof=1)",
        f"  ratio sd(income)/sd(bmi) = {ratio:,.0f}x (the binary "
        f"`insured`, sd={sds['insured']:.3f}, is narrower still)",
        "  One learning rate cannot serve axes 53,000x apart; Part B "
        "shows both failures and the one-line fix.",
        "",
        "Fix chosen for the dummy trap: drop_first=True (East reference), "
        "Matrix 1, used throughout Parts B-C. The alternatives — drop the "
        "intercept, or pinv with unidentified coefficients — are priced "
        "in Part B3 and the ridge bonus (Part F).",
    ]
    (OUT / "partA_audit.txt").write_text("\n".join(lines) + "\n")

    rules = f"""# Part A3 — what may enter X (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Audit numbers: `partA_audit.txt`
(n={len(cc)}, missing cells={missing}).*

**The rule.** A column may enter `X` only if it was known before the
outcome, is not part of the outcome, and is not arithmetic on other
columns already in `X` (or on the target). Concretely: a *component* of
the target — here `cost_outpatient_pkr`, `cost_inpatient_pkr`,
`cost_pharmacy_pkr`, which sum to `annual_cost_pkr` to the rupee on all
{len(cc)} rows (max error {comp_sum_err:.0f} PKR, R² of the target on
them = {r2_3:.10f}) — is excluded even singly, because a piece of the
answer is not evidence about the answer. A *derived* column is excluded
when its parents are present (it makes `X` singular: Matrix 2 is
{a2['n']}×{a2['p']} of rank {a2['rank']}, cond(X) ≈ {a2['cond_X']:.3e},
because intercept − East − North − South − West = 0), and a column
*recorded after* the outcome (`meds_dispensed` in the screening file)
is excluded however well it predicts, because at prediction time it
does not exist yet.

**Surviving an unlabelled column.** The `kind` labels will not always
be written down, so the rule is applied by provenance, not by label:
for every candidate column ask *when was this recorded, relative to
the outcome, and what was it computed from?* — then verify mechanically
where possible: exact-sum checks against the target (the component
test above), the rank/condition audit and SVD dependent-set check on
the assembled `X` (which caught the four-way dummy dependency that
pairwise correlations of about −0.33 cannot), and a univariate
association so large it indicts itself (Part E prices one at an odds
ratio of 614). A column that cannot be placed in time before the
outcome, or whose formula cannot be stated, stays out until it can.

**Scale is part of the audit.** sd(`income_household_pkr`) =
{sd_income:,.0f} PKR against sd(`bmi`) = {sd_bmi:.2f} kg/m², a ratio of
{ratio:,.0f}×. Any method that uses variance or a step size (gradient
descent in Part B) inherits those units, so columns are standardised
with training-row statistics only and coefficients are back-transformed
before they are reported.
"""
    (OUT / "partA_rules.md").write_text(rules)
    print("\n".join(lines))
    print("\nWrote partA_audit.txt, partA_rules.md")


if __name__ == "__main__":
    main()
