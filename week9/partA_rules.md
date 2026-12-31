# Part A3 — what may enter X (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Audit numbers: `partA_audit.txt`
(n=1400, missing cells=0).*

**The rule.** A column may enter `X` only if it was known before the
outcome, is not part of the outcome, and is not arithmetic on other
columns already in `X` (or on the target). Concretely: a *component* of
the target — here `cost_outpatient_pkr`, `cost_inpatient_pkr`,
`cost_pharmacy_pkr`, which sum to `annual_cost_pkr` to the rupee on all
1400 rows (max error 0 PKR, R² of the target on
them = 1.0000000000) — is excluded even singly, because a piece of the
answer is not evidence about the answer. A *derived* column is excluded
when its parents are present (it makes `X` singular: Matrix 2 is
1400×14 of rank 13, cond(X) ≈ 2.696e+21,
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
248,695 PKR against sd(`bmi`) = 4.69 kg/m², a ratio of
53,027×. Any method that uses variance or a step size (gradient
descent in Part B) inherits those units, so columns are standardised
with training-row statistics only and coefficients are back-transformed
before they are reported.
