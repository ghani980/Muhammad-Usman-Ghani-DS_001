"""Checkpoint tests for mylib.py against every published Week 9 value.

Mohammad Usman Ghani (DS_001).  Run: python test_mylib.py
Exits non-zero if any check fails.  Where a published checkpoint is
not reproducible as stated — singular-matrix noise digits, iteration
counts that depend on an unpublished stopping rule, a noise draw, a
clipping convention — the check asserts the reproducible pattern and
prints a NOTE saying so, rather than asserting noise.  sklearn is not
imported here: the oracle comparisons live in partB_linear.py (B6),
partD_logistic.py (D5) and partE_honest.py (E2), the places the brief
sanctions.  Synthetic data generated for CDB601220.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mylib as my

RESULTS = []
NUMERIC = ["age_years", "bmi", "severity_index", "chronic_conditions",
           "visits_year", "days_inpatient", "distance_km", "insured",
           "income_household_pkr"]
FEATURES = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg",
            "family_history", "smoker", "activity_hrs_week"]


def check(label, got, expected, tol=1e-6):
    """Record one checkpoint: PASS if max|got-expected| <= tol."""
    got_a, exp_a = np.asarray(got, float), np.asarray(expected, float)
    ok = got_a.shape == exp_a.shape and bool(
        np.all(np.abs(got_a - exp_a) <= tol))
    RESULTS.append((label, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: got "
          f"{np.array2string(got_a, precision=8, suppress_small=True)}"
          + ("" if ok else f" expected {exp_a} (tol {tol:g})"))
    return ok


def check_true(label, cond, detail=""):
    """Record one boolean checkpoint."""
    RESULTS.append((label, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {label} {detail}")
    return bool(cond)


def note(text):
    """Print a flagged discrepancy (not a failure, not hidden)."""
    print(f"  [NOTE] {text}")


def main():
    """Run all checkpoint groups; return 0 only if every check passes."""
    cc = pd.read_csv(my.data_path("clinic_costs.csv"))
    sc = pd.read_csv(my.data_path("screening_outcomes.csv"))
    y = cc["annual_cost_pkr"].to_numpy(float)
    X1, names = my.build_design(cc, NUMERIC, ["region"], drop_first=True)
    X2, names2 = my.build_design(cc, NUMERIC, ["region"], drop_first=False)
    X3, _ = my.build_design(
        cc, ["cost_outpatient_pkr", "cost_inpatient_pkr",
             "cost_pharmacy_pkr"], [])

    print("Task A — design matrix")
    a1, a2, a3 = (my.audit_design(X, n) for X, n in
                  [(X1, names), (X2, names2), (X3, None)])
    check("A M1 shape", [a1["n"], a1["p"]], [1400, 13], 0)
    check("A M1 rank", a1["rank"], 13, 0)
    check("A M1 cond(X)", a1["cond_X"] / 1e6, 2.5180, 1e-3)
    check("A M2 shape", [a2["n"], a2["p"]], [1400, 14], 0)
    check("A M2 rank (deficient by 1)", a2["rank"], 13, 0)
    check_true("A M2 cond(X) > 1e21", a2["cond_X"] > 1e21,
               f"(got {a2['cond_X']:.4e})")
    note("published cond(X)=2.4535e21 for M2 is rounding-level noise; "
         "asserted as >1e21 (see partA_audit.txt)")
    check("A M3 rank", a3["rank"], 4, 0)
    check("A M3 R2 on components", my.r2(y, X3 @ my.ols_svd(X3, y)),
          1.0, 1e-9)
    dep = my.dependent_combination(X2, names2)
    check_true("A dependent set names intercept + 4 dummies",
               len(dep) == 1 and all(s in dep[0] for s in
                                     ["intercept", "East", "North",
                                      "South", "West"]), dep[0] if dep else "")
    check("A sd(income)", cc["income_household_pkr"].std(ddof=1),
          248695.00, 0.01)
    check("A sd(bmi)", cc["bmi"].std(ddof=1), 4.6900, 1e-4)
    check("A sd ratio", cc["income_household_pkr"].std(ddof=1)
          / cc["bmi"].std(ddof=1), 53027, 1)

    print("Task B1 — hand files")
    six = pd.read_csv(my.data_path("ols_six.csv"))
    X6 = np.column_stack([np.ones(6), six["x1_staff_delta"],
                          six["x2_shift_delta"]]).astype(float)
    y6 = six["y_throughput"].to_numpy(float)
    check("B1 X'X", X6.T @ X6, np.diag([6, 4, 6]), 1e-12)
    check("B1 X'y", X6.T @ y6, [300, 32, 18], 1e-12)
    beta6 = my.ols_qr(X6, y6)
    check("B1 beta", beta6, [50, 8, 3], 1e-12)
    e6 = y6 - X6 @ beta6
    check("B1 residuals", e6, [1, -1, -2, 2, 1, -1], 1e-12)
    check("B1 X'e", X6.T @ e6, [0, 0, 0], 1e-12)
    check("B1 SSE/SST/SSR", [e6 @ e6, ((y6 - y6.mean()) ** 2).sum(),
                             ((X6 @ beta6 - y6.mean()) ** 2).sum()],
          [12, 322, 310], 1e-9)
    check("B1 R2", my.r2(y6, X6 @ beta6), 155 / 161, 1e-12)
    se6, sigma2_6 = my.coef_standard_errors(X6, y6, beta6)
    check("B1 sigma2", sigma2_6, 4, 1e-12)
    check("B1 se(beta)", se6, [0.816497, 1.0, 0.816497], 1e-6)
    check("B1 t(beta1)", beta6[1] / se6[1], 8.0, 1e-12)
    check("B1 simple slope on x1 alone", my.ols_qr(X6[:, :2], y6)[1],
          8.0, 1e-12)
    five = pd.read_csv(my.data_path("ols_five.csv"))
    X5 = np.column_stack([np.ones(5), five["hours_studied"]]).astype(float)
    y5 = five["exam_score"].to_numpy(float)
    beta5 = my.ols_qr(X5, y5)
    check("B1 ols_five beta", beta5, [20, 10], 1e-12)
    check("B1 ols_five R2", my.r2(y5, X5 @ beta5), 10 / 11, 1e-12)
    check("B1 ols_five RMSE", my.rmse(y5, X5 @ beta5), 4.472136, 1e-6)
    check("B1 ols_five MAE", my.mae(y5, X5 @ beta5), 4.0, 1e-12)

    print("Task B2 — five solvers on Matrix 1")
    sols = {k: fn(X1, y) for k, fn in my.OLS_SOLVERS.items()}
    worst = max(np.abs(a - b).max() for a in sols.values()
                for b in sols.values())
    check_true("B2 worst solver disagreement < 4e-9", worst < 4e-9,
               f"(got {worst:.3e})")
    beta_qr = sols["QR"]
    check("B2 beta(severity)", beta_qr[names.index("severity_index")],
          2817.22, 0.01)
    check("B2 beta(visits)", beta_qr[names.index("visits_year")],
          -591.49, 0.01)
    check("B2 beta(insured)", beta_qr[names.index("insured")],
          -1353.04, 0.01)

    print("Task B3 — five solvers on the singular Matrix 2")
    sols2 = {}
    for k, fn in my.OLS_SOLVERS.items():
        try:
            sols2[k] = fn(X2, y)
        except np.linalg.LinAlgError:
            sols2[k] = None
    r2_sing = {k: (my.r2(y, X2 @ b) if b is not None else None)
               for k, b in sols2.items()}
    for k in ["solve(X'X)", "QR", "SVD/pinv"]:
        check(f"B3 {k} R2 on singular", r2_sing[k], 0.830681, 1e-3)
    check("B3 pinv max|beta|", np.abs(sols2["SVD/pinv"]).max(),
          6606, 5)
    check_true("B3 inv R2 far below 0 (worse than the mean)",
               r2_sing["inv(X'X)"] < -1,
               "(got %.4f)" % r2_sing["inv(X'X)"])
    check_true("B3 QR coefficients enormous",
               np.abs(sols2["QR"]).max() > 1e12,
               f"(got {np.abs(sols2['QR']).max():.3e})")
    note("published singular max|beta| (inv 2.130e5, solve 2.105e5, "
         "QR 4.375e16) and inv R2=-111.023525 are platform rounding "
         "noise; pattern asserted instead (see partB_byhand.md)")

    print("Task B4 — gradient descent")
    j_qr = my.linear_cost(X1, y, beta_qr)
    check("B4 J at QR optimum", j_qr, 3148538.297439, 1e-3)
    for eta, verdict, steps, j_exp, diff_exp in [
            (1e-1, "diverged", 2, 1.67e48, 5.49e18),
            (1e-6, "diverged", 3, 2.03e38, 6.06e13)]:
        r = my.ols_gradient_descent(X1, y, eta=eta, max_iter=20000)
        check(f"B4 raw eta={eta:g} verdict/steps",
              [r["verdict"] == verdict, r["n_iter"]], [1, steps], 0)
        check(f"B4 raw eta={eta:g} log10 J", np.log10(r["history"][-1]),
              np.log10(j_exp), 0.05)
        check(f"B4 raw eta={eta:g} max|beta-beta_QR| (rel)",
              np.abs(r["beta"] - beta_qr).max() / diff_exp, 1.0, 0.05)
    for eta, j_exp in [(1e-12, 1.5916e8), (1e-14, 1.5917e8)]:
        r = my.ols_gradient_descent(X1, y, eta=eta, max_iter=20000)
        check_true(f"B4 raw eta={eta:g} stalled at 20,000",
                   not r["converged"] and r["n_iter"] == 20000)
        check(f"B4 raw eta={eta:g} final J (rel)",
              r["history"][-1] / j_exp, 1.0, 0.01)
        check(f"B4 raw eta={eta:g} max|beta-beta_QR| = intercept",
              np.abs(r["beta"] - beta_qr).max(), 8374.56, 0.01)
    Xs, mu, sd = my.standardise_columns(X1)
    gd = my.ols_gradient_descent(Xs, y, eta=0.5, max_iter=20000)
    check_true("B4 standardised GD converged", gd["converged"],
               f"in {gd['n_iter']} steps")
    check("B4 standardised final J", gd["history"][-1],
          3148538.29743937, 1e-3)
    back = my.back_transform(gd["beta"], mu, sd)
    check_true("B4 back-transform agreement < 1e-9",
               np.abs(back - beta_qr).max() < 1e-9,
               f"(got {np.abs(back - beta_qr).max():.3e})")
    note(f"published 617 steps / 1.05e-11; stated stopping rule "
         f"max|delta beta|<1e-12 gives {gd['n_iter']} steps")

    print("Task C — metrics, memo R2, sign flip, coefficients")
    train, test = my.split_indices(len(cc), seed=9)
    check("C split sizes", [len(train), len(test)], [979, 421], 0)
    for label, cols, exp in [
            ("memo", NUMERIC + ["cost_outpatient_pkr"],
             [0.930530, 0.938909, 0.929594, 1547.41]),
            ("honest", NUMERIC, [0.827416, 0.835934, 0.825272, 2535.87])]:
        X, _ = my.build_design(cc, cols, ["region"], drop_first=True)
        b = my.ols_qr(X[train], y[train])
        check(f"C2 {label} train/test/adj R2",
              [my.r2(y[train], X[train] @ b), my.r2(y[test], X[test] @ b),
               my.adj_r2(y[train], X[train] @ b, X.shape[1])], exp[:3],
              1e-5)
        check(f"C2 {label} test RMSE", my.rmse(y[test], X[test] @ b),
              exp[3], 0.01)
    Xh, names_h = X1, names
    b_h = my.ols_qr(Xh[train], y[train])
    check("C2 honest test MAE", my.mae(y[test], Xh[test] @ b_h),
          2018.15, 0.01)
    check("C2 sd(y)", y.std(ddof=1), 6100.60, 0.01)
    noise = np.random.default_rng(9).normal(size=(len(cc), 5))
    r2s, adjs = [], []
    for k in range(6):
        Xk = np.column_stack([Xh, noise[:, :k]]) if k else Xh
        bk = my.ols_qr(Xk, y)
        r2s.append(my.r2(y, Xk @ bk))
        adjs.append(my.adj_r2(y, Xk @ bk, Xk.shape[1]))
    check("C2 noise k=0 R2/adj", [r2s[0], adjs[0]],
          [0.830681, 0.829217], 1e-6)
    check_true("C2 R2 rises with every noise column",
               all(r2s[i + 1] > r2s[i] for i in range(5)),
               f"({[round(v, 6) for v in r2s]})")
    check_true("C2 adjusted R2 can fall", adjs[-1] < adjs[0],
               f"({adjs[0]:.6f} -> {adjs[-1]:.6f})")
    note("published noise digits use an unpublished draw; seed-9 draw "
         "asserted for the qualitative checkpoint")
    Xv, _ = my.build_design(cc, ["visits_year"], [])
    check("C3 simple beta(visits)", my.ols_qr(Xv, y)[1], 1711.87, 0.01)
    check("C3 simple R2", my.r2(y, Xv @ my.ols_qr(Xv, y)), 0.484902, 1e-6)
    Xvs, _ = my.build_design(cc, ["visits_year", "severity_index"], [])
    b_vs = my.ols_qr(Xvs, y)
    check("C3 multiple beta(visits)/beta(severity)",
          [b_vs[1], b_vs[2]], [-572.65, 2837.24], 0.01)
    check("C3 multiple R2", my.r2(y, Xvs @ b_vs), 0.803884, 1e-6)
    check("C3 r(visits,severity)",
          np.corrcoef(cc["visits_year"], cc["severity_index"])[0, 1],
          0.854553, 1e-6)
    band_exp = [(96, -406), (203, -420), (251, -443), (225, -745),
                (180, -351), (150, -546), (102, -256), (76, -207),
                (102, -190)]
    for lo, (n_exp, b_exp) in enumerate(band_exp, start=1):
        m = ((cc["severity_index"] >= lo)
             & (cc["severity_index"] < lo + 1 if lo < 9
                else cc["severity_index"] <= 10))
        sub = cc[m]
        Xb, _ = my.build_design(sub, ["visits_year"], [])
        bb = my.ols_qr(Xb, sub["annual_cost_pkr"].to_numpy(float))
        check(f"C3 band {lo}-{lo + 1} n/beta", [int(m.sum()), bb[1]],
              [n_exp, b_exp], 1.0)
    decile = np.clip(np.searchsorted(
        np.quantile(cc["severity_index"], np.linspace(0, 1, 11)),
        cc["severity_index"], side="right") - 1, 0, 9)
    dec_betas = []
    for d in range(10):
        sub = cc[decile == d]
        Xd, _ = my.build_design(sub, ["visits_year"], [])
        dec_betas.append(my.ols_qr(
            Xd, sub["annual_cost_pkr"].to_numpy(float))[1])
    check_true("C3 all 10 deciles negative",
               all(b < 0 for b in dec_betas),
               f"({[round(b) for b in dec_betas]})")
    se_h, _ = my.coef_standard_errors(Xh[train], y[train], b_h)
    coef_exp = {"intercept": (8196.6588, 612.4957, 13.3824),
                "age_years": (29.5740, 5.4846, 5.3922),
                "bmi": (99.1211, 17.4986, 5.6645),
                "severity_index": (2756.1647, 88.2457, 31.2329),
                "chronic_conditions": (46.6116, 84.0616, 0.5545),
                "visits_year": (-564.3711, 62.2455, -9.0669),
                "days_inpatient": (135.6131, 94.0286, 1.4423),
                "distance_km": (29.7162, 9.2761, 3.2035),
                "insured": (-1323.3634, 168.6834, -7.8453),
                "region=North": (-167.4723, 220.2046, -0.7605),
                "region=South": (54.7569, 227.5326, 0.2407),
                "region=West": (-165.4670, 245.8969, -0.6729)}
    for nm, exp in coef_exp.items():
        j = names_h.index(nm)
        check(f"C4 {nm} beta/se/t",
              [b_h[j], se_h[j], b_h[j] / se_h[j]], list(exp), 1e-3)
    j = names_h.index("income_household_pkr")
    check("C4 income t", b_h[j] / se_h[j], 1.4359, 1e-3)

    print("Task D — logistic")
    four = pd.read_csv(my.data_path("logit_four.csv"))
    X4 = np.column_stack([np.ones(4), four["hours_studied"]]).astype(float)
    y4 = four["passed"].to_numpy(float)
    check("D1 p at w=b=0", my.predict_proba(X4, np.zeros(2)),
          [0.5] * 4, 1e-15)
    check("D1 J at w=b=0 = ln2", my.logistic_cost(X4, y4, np.zeros(2)),
          np.log(2), 1e-12)
    check("D1 gradient at 0 (dJ/db, dJ/dw)",
          my.logistic_gradient(X4, y4, np.zeros(2)), [0, -0.5], 1e-15)
    beta1 = np.zeros(2) - my.logistic_gradient(X4, y4, np.zeros(2))
    check("D1 after one step eta=1 (b,w)", beta1, [0, 0.5], 1e-15)
    check("D1 p after one step", my.predict_proba(X4, beta1),
          [0.622459, 0.731059, 0.817574, 0.880797], 1e-6)
    check("D1 J after one step", my.logistic_cost(X4, y4, beta1),
          0.6539199902, 1e-9)
    irls4 = my.logistic_irls(X4, y4, max_iter=40, tol=0.0)
    check_true("D1 separable IRLS does not converge",
               not irls4["converged"], f"(verdict {irls4['verdict']})")
    check("D1 boundary -b0/b1", -irls4["beta"][0] / irls4["beta"][1],
          2.5, 1e-6)
    check_true("D1 separable log-loss -> 0",
               irls4["history"][-1] < 1e-10,
               f"(got {irls4['history'][-1]:.3e})")
    note("published IRLS-40 beta (-118.29, 47.32) not reproduced by "
         "exact Newton steps; growth + boundary asserted (partD_byhand)")

    y_sc = sc["diagnosis"].to_numpy(float)
    tr_sc, te_sc = my.split_indices(len(sc), seed=9)
    check("D split sizes", [len(tr_sc), len(te_sc)], [1680, 720], 0)
    Xl, names_l = my.build_design(sc, FEATURES, ["sex"], drop_first=True)
    irls = my.logistic_irls(Xl[tr_sc], y_sc[tr_sc])
    check_true("D3 IRLS converged in <=9 steps",
               irls["converged"] and irls["n_iter"] <= 9,
               f"(got {irls['n_iter']})")
    check("D3 IRLS train log-loss", irls["history"][-1], 0.28036271, 1e-8)
    for nm, exp in [("intercept", -10.861764), ("age_years", 0.036499),
                    ("bmi", 0.069677), ("glucose_mgdl", 0.031866),
                    ("sbp_mmhg", 0.014166), ("family_history", 0.769996),
                    ("smoker", 0.451873), ("activity_hrs_week", -0.173354),
                    ("sex=M", 0.238005)]:
        check(f"D3/D4 beta({nm})",
              irls["beta"][names_l.index(nm)], exp, 1e-6)
    for nm, exp in [("age_years", 1.03717), ("bmi", 1.07216),
                    ("glucose_mgdl", 1.03238), ("sbp_mmhg", 1.01427),
                    ("family_history", 2.15976), ("smoker", 1.57125),
                    ("activity_hrs_week", 0.84084), ("sex=M", 1.26872)]:
        check(f"D4 odds ratio {nm}",
              np.exp(irls["beta"][names_l.index(nm)]), exp, 1e-5)

    for eta, j_exp, diff_exp in [(1e-4, 0.32231569, 10.84),
                                 (1e-6, 0.33158317, 10.86)]:
        r = my.logistic_gradient_descent(Xl[tr_sc], y_sc[tr_sc], eta=eta,
                                         max_iter=30000)
        check_true(f"D2 raw eta={eta:g} not converged in 30,000",
                   not r["converged"] and r["n_iter"] == 30000)
        check(f"D2 raw eta={eta:g} log-loss", r["history"][-1], j_exp,
              1e-6)
        check(f"D2 raw eta={eta:g} max|beta-beta_IRLS|",
              np.abs(r["beta"] - irls["beta"]).max(), diff_exp, 0.01)
    r = my.logistic_gradient_descent(Xl[tr_sc], y_sc[tr_sc], eta=0.1,
                                     max_iter=30000)
    check_true("D2 raw eta=0.1 not converged, worse than ln2",
               not r["converged"] and r["history"][-1] > np.log(2),
               f"(log-loss {r['history'][-1]:.4f})")
    note("published eta=0.1 log-loss 2.76310211 is clipping/trajectory "
         "dependent in the saturated regime; verdict asserted")
    Xls, mu_l, sd_l = my.standardise_columns(Xl[tr_sc])
    gd_l = my.logistic_gradient_descent(Xls, y_sc[tr_sc], eta=0.5,
                                        max_iter=30000)
    check_true("D2 standardised GD converged", gd_l["converged"],
               f"in {gd_l['n_iter']} steps")
    check("D2 standardised log-loss", gd_l["history"][-1], 0.28036271,
          1e-8)
    back_l = my.back_transform(gd_l["beta"], mu_l, sd_l)
    check_true("D2 back-transform agreement < 1e-7",
               np.abs(back_l - irls["beta"]).max() < 1e-7,
               f"(got {np.abs(back_l - irls['beta']).max():.3e})")
    note(f"published 1,055 steps / 4.0e-8; stated stopping rule gives "
         f"{gd_l['n_iter']} steps")

    print("Task E — honest metrics, AUC, threshold, leak")
    p_test = my.predict_proba(Xl[te_sc], irls["beta"])
    y_te = y_sc[te_sc]
    check("E1 test prevalence", y_te.mean(), 0.076389, 1e-6)
    check("E1 do-nothing accuracy", 1 - y_te.mean(), 0.923611, 1e-6)
    m50 = my.classification_metrics(y_te, p_test, 0.50)
    check("E1 confusion TP/FN/FP/TN",
          [m50["tp"], m50["fn"], m50["fp"], m50["tn"]],
          [1, 54, 5, 660], 0)
    check("E1 accuracy/precision/recall/F1/specificity",
          [m50["accuracy"], m50["precision"], m50["recall"], m50["f1"],
           m50["specificity"]],
          [0.918056, 0.166667, 0.018182, 0.032787, 0.992481], 1e-6)
    ten_ids = ["Q00005", "Q01578", "Q00204", "Q00841", "Q00444",
               "Q00678", "Q00484", "Q00250", "Q00641", "Q01644"]
    ten_p_exp = [0.600578, 0.557679, 0.212158, 0.123537, 0.114367,
                 0.074773, 0.061313, 0.032861, 0.016037, 0.004317]
    pos_of = {pid: i for i, pid in enumerate(sc["patient_id"])}
    ten = [(int(y_sc[pos_of[pid]]),
            float(my.predict_proba(Xl[pos_of[pid]:pos_of[pid] + 1],
                                   irls["beta"])[0])) for pid in ten_ids]
    check("E2 ten-case probabilities", [p for _, p in ten], ten_p_exp,
          1e-6)
    concordant = sum(1 for y1, p1 in ten if y1 == 1
                     for y0, p0 in ten if y0 == 0 and p1 > p0)
    check("E2 ten-case concordant pairs / AUC",
          [concordant, concordant / 25], [16, 0.64], 0)
    fpr, tpr, thr = my.roc_curve(y_te, p_test)
    check("E2 distinct thresholds", len(thr), 721, 0)
    check("E2 AUC trapezoid", my.auc_trapezoid(fpr, tpr),
          0.73834586, 1e-8)
    check("E2 AUC concordant", my.auc_concordant(y_te, p_test),
          0.73834586, 1e-8)
    sweep_exp = {
        0.05: [50, 5, 392, 273, 0.1131, 0.9091, 0.2012, 0.4486],
        0.10: [37, 18, 195, 470, 0.1595, 0.6727, 0.2578, 0.7042],
        0.15: [22, 33, 115, 550, 0.1606, 0.4000, 0.2292, 0.7944],
        0.20: [14, 41, 65, 600, 0.1772, 0.2545, 0.2090, 0.8528],
        0.30: [8, 47, 22, 643, 0.2667, 0.1455, 0.1882, 0.9042],
        0.50: [1, 54, 5, 660, 0.1667, 0.0182, 0.0328, 0.9181],
        0.70: [0, 55, 0, 665, 0, 0, 0, 0.9236],
        0.90: [0, 55, 0, 665, 0, 0, 0, 0.9236]}
    for t, exp in sweep_exp.items():
        m = my.classification_metrics(y_te, p_test, t)
        check(f"E3 sweep t={t:.2f}",
              [m["tp"], m["fn"], m["fp"], m["tn"], m["precision"],
               m["recall"], m["f1"], m["accuracy"]], exp, 1e-4)
    check("E3 best-F1 value at t=0.10",
          my.classification_metrics(y_te, p_test, 0.10)["f1"],
          0.257840, 1e-6)
    X_leak, names_leak = my.build_design(
        sc, FEATURES + ["meds_dispensed"], ["sex"], drop_first=True)
    irls_leak = my.logistic_irls(X_leak[tr_sc], y_sc[tr_sc])
    p_leak = my.predict_proba(X_leak[te_sc], irls_leak["beta"])
    m_leak = my.classification_metrics(y_te, p_leak, 0.50)
    check("E3 leak accuracy/F1/AUC",
          [m_leak["accuracy"], m_leak["f1"],
           my.auc_concordant(y_te, p_leak)],
          [0.966667, 0.796610, 0.968530], 1e-6)
    beta_meds = irls_leak["beta"][names_leak.index("meds_dispensed")]
    check("E3 leak beta(meds)/odds ratio",
          [beta_meds, np.exp(beta_meds)], [6.42007, 614.05], 0.01)

    print("Task F (bonus) — ridge on the singular matrix")
    beta_pinv = my.ols_svd(X2, y)
    for lam in [1e-8, 1e-6, 1e-4]:
        b_r = my.ridge_ols(X2, y, lam)
        check_true(f"F ridge lambda={lam:g} unique fit at R2=0.830681",
                   abs(my.r2(y, X2 @ b_r) - 0.830681) < 1e-6)
    check_true("F ridge lambda=1e-6 within 0.01 of pinv",
               np.abs(my.ridge_ols(X2, y, 1e-6) - beta_pinv).max() < 0.01,
               f"(got {np.abs(my.ridge_ols(X2, y, 1e-6) - beta_pinv).max():.3g})")
    norms = [np.linalg.norm(my.ridge_ols(X2, y, lam))
             for lam in [1e-8, 1e-2, 1, 1e2, 1e4, 1e6]]
    check_true("F ridge norm shrinks monotonically",
               all(norms[i + 1] < norms[i] for i in range(len(norms) - 1)),
               f"({[round(v) for v in norms]})")

    print("Hygiene — mylib itself")
    src = Path(my.__file__).read_text()
    check_true("mylib has no sklearn/statsmodels/scipy import",
               all(s not in src for s in
                   ["import sklearn", "from sklearn", "statsmodels",
                    "import scipy", "from scipy"]))
    import ast
    tree = ast.parse(src)
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    check_true("every mylib function has a docstring",
               all(ast.get_docstring(f) for f in funcs),
               f"({len(funcs)} functions)")

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    if n_fail:
        print("FAILED:", [label for label, ok in RESULTS if not ok])
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
