"""Part C — is it any good, and the memo's two claims (DS_001).

C1 six metrics from scratch verified on ols_five, C2 the memo's R^2
reproduced and refuted on the published split plus the noise-column
demonstration, C3 the sign flip held fixed two ways and drawn, C4 the
residual panel and coefficient table with standard errors.  Writes
partC_metrics.csv, partC_residuals.png, partC_signflip.png,
partC_note.md.  Synthetic data generated for CDB601220.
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
import reglib
import vizlib

OUT = Path(__file__).resolve().parent
NUMERIC = ["age_years", "bmi", "severity_index", "chronic_conditions",
           "visits_year", "days_inpatient", "distance_km", "insured",
           "income_household_pkr"]
NOTE = ("Synthetic data generated for CDB601220 · clinic_costs.csv "
        "n=1,400, missing=0 · split seed 9: 979 train / 421 test")


def save_fig(fig, path, note):
    """Save at 300 dpi via vizlib, wrapping the source note to fig width."""
    import textwrap
    wrapped = "\n".join(textwrap.wrap(
        note, width=max(60, int(fig.get_figwidth() * 15))))
    return vizlib.save_fig(fig, path, note=wrapped)


def main():
    """Run Part C and write its four outputs."""
    vizlib.style_defaults()
    cc = pd.read_csv(my.data_path("clinic_costs.csv"))
    y = cc["annual_cost_pkr"].to_numpy(float)
    train, test = my.split_indices(len(cc), seed=9)
    rows = []

    # ---- C1: metrics verified on ols_five ---------------------------
    five = pd.read_csv(my.data_path("ols_five.csv"))
    X5 = np.column_stack([np.ones(5), five["hours_studied"]]).astype(float)
    y5 = five["exam_score"].to_numpy(float)
    b5 = my.ols_qr(X5, y5)
    m5 = {"r2": my.r2(y5, X5 @ b5), "adj_r2": my.adj_r2(y5, X5 @ b5, 2),
          "rmse": my.rmse(y5, X5 @ b5), "mae": my.mae(y5, X5 @ b5),
          "mape": my.mape(y5, X5 @ b5),
          "residual_std_error": my.residual_std_error(y5, X5 @ b5, 2)}
    print("C1 ols_five metrics:", {k: round(v, 6) for k, v in m5.items()})

    # ---- C2: memo vs honest on the published split ------------------
    models = {}
    for label, cols in [("memo_with_cost_outpatient",
                         NUMERIC + ["cost_outpatient_pkr"]),
                        ("honest_nine_measured", NUMERIC)]:
        X, names = my.build_design(cc, cols, ["region"], drop_first=True)
        beta = my.ols_qr(X[train], y[train])
        models[label] = (X, names, beta)
        row = {"section": "C2_model", "item": label, "n": len(cc),
               "n_train": len(train), "n_test": len(test), "p": X.shape[1],
               "train_r2": my.r2(y[train], X[train] @ beta),
               "test_r2": my.r2(y[test], X[test] @ beta),
               "adj_r2_train": my.adj_r2(y[train], X[train] @ beta,
                                         X.shape[1]),
               "test_rmse": my.rmse(y[test], X[test] @ beta),
               "test_mae": my.mae(y[test], X[test] @ beta),
               "test_mape": my.mape(y[test], X[test] @ beta)}
        rows.append(row)
        print(label, {k: (round(v, 6) if isinstance(v, float) else v)
                      for k, v in row.items() if k != "section"})
    sd_y = float(y.std(ddof=1))

    # R^2 cannot fall: five pure-noise columns, seed 9, added one at a time.
    Xh, names_h, beta_h_train = models["honest_nine_measured"]
    noise = np.random.default_rng(9).normal(size=(len(cc), 5))
    noise_rows = []
    for k in range(6):
        Xk = np.column_stack([Xh, noise[:, :k]]) if k else Xh
        bk = my.ols_qr(Xk, y)  # full sample, as the checkpoint table is
        noise_rows.append((k, my.r2(y, Xk @ bk),
                           my.adj_r2(y, Xk @ bk, Xk.shape[1])))
        rows.append({"section": "C2_noise_columns", "item": f"noise_{k}",
                     "n": len(cc), "p": Xk.shape[1],
                     "train_r2": noise_rows[-1][1],
                     "adj_r2_train": noise_rows[-1][2]})
    print("C2 noise (k, R2, adjR2):",
          [(k, round(a, 6), round(b, 6)) for k, a, b in noise_rows])

    # ---- C3: the sign flip ------------------------------------------
    flip = {}
    for label, cols in [("cost~visits", ["visits_year"]),
                        ("cost~visits+severity",
                         ["visits_year", "severity_index"])]:
        X, names = my.build_design(cc, cols, [])
        beta = my.ols_qr(X, y)
        flip[label] = (names, beta, my.r2(y, X @ beta))
        rows.append({"section": "C3_signflip", "item": label, "n": len(cc),
                     "p": X.shape[1], "train_r2": flip[label][2],
                     "beta_visits": beta[names.index("visits_year")]})
        print(label, dict(zip(names, np.round(beta, 2))),
              "R2", round(flip[label][2], 6))
    r_vs = float(np.corrcoef(cc["visits_year"], cc["severity_index"])[0, 1])

    bands = []
    for lo in range(1, 10):
        m = ((cc["severity_index"] >= lo)
             & (cc["severity_index"] < lo + 1 if lo < 9
                else cc["severity_index"] <= 10))
        sub = cc[m]
        Xb, _ = my.build_design(sub, ["visits_year"], [])
        bb = my.ols_qr(Xb, sub["annual_cost_pkr"].to_numpy(float))
        bands.append((lo, int(m.sum()), float(bb[1]), float(bb[0])))
        rows.append({"section": "C3_severity_band",
                     "item": f"severity_{lo}-{lo + 1}", "n": int(m.sum()),
                     "beta_visits": float(bb[1])})
    # Equal-count deciles of severity (rank-based, ties kept together
    # as far as the 2-decimal index allows).
    decile = np.clip(np.searchsorted(
        np.quantile(cc["severity_index"], np.linspace(0, 1, 11)),
        cc["severity_index"], side="right") - 1, 0, 9)
    deciles = []
    for d in range(10):
        sub = cc[decile == d]
        Xd, _ = my.build_design(sub, ["visits_year"], [])
        bd = my.ols_qr(Xd, sub["annual_cost_pkr"].to_numpy(float))
        deciles.append((d + 1, len(sub), float(sub["severity_index"].min()),
                        float(sub["severity_index"].max()), float(bd[1])))
        rows.append({"section": "C3_severity_decile",
                     "item": f"decile_{d + 1}", "n": len(sub),
                     "beta_visits": float(bd[1])})
    print("bands:", [(f"{lo}-{lo+1}", n, round(b)) for lo, n, b, _ in bands])
    print("deciles:", [(d, n, round(b)) for d, n, _, _, b in deciles])

    # Sign-flip figure: pooled line vs within-band lines.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    ax = axes[0]
    ax.scatter(cc["visits_year"], y, s=14, alpha=0.45,
               color=vizlib.PALETTE["series"][0], edgecolor="none")
    xs = np.array([cc["visits_year"].min(), cc["visits_year"].max()])
    b_pool = flip["cost~visits"][1]
    ax.plot(xs, b_pool[0] + b_pool[1] * xs, lw=2.4,
            color=vizlib.PALETTE["highlight"],
            label=f"pooled slope {b_pool[1]:+,.0f} PKR/visit")
    ax.set_xlabel("clinic visits in the year")
    ax.set_ylabel("annual cost (PKR)")
    ax.set_title("(a) Pooled: more visits, higher cost", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    sc = ax.scatter(cc["visits_year"], y, s=14, alpha=0.55,
                    c=cc["severity_index"], cmap="Blues", edgecolor="none")
    for lo, n, slope, intercept in bands:
        ax.plot(xs, intercept + slope * xs, lw=1.3, alpha=0.75,
                color=vizlib.PALETTE["ink"])
        ax.annotate(f"{lo}–{lo + 1}", (xs[1], intercept + slope * xs[1]),
                    fontsize=7.5, color=vizlib.PALETTE["ink"],
                    xytext=(3, {3: -9, 4: 5}.get(lo, 0)),  # 3-4/4-5 collide
                    textcoords="offset points")
    fig.colorbar(sc, ax=ax, label="severity index")
    ax.set_xlabel("clinic visits in the year")
    ax.set_title("(b) Within every severity band the slope is negative",
                 loc="left")
    fig.suptitle("The pooled slope is about severity, not about visits: "
                 f"{b_pool[1]:+,.0f} pooled, "
                 f"{flip['cost~visits+severity'][1][1]:,.0f} holding "
                 "severity fixed", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    save_fig(fig, OUT / "partC_signflip.png",
                    note=NOTE + " · right: nine 1-point severity bands, "
                    "each labelled, own line each · Week 7's reversal / "
                    "Week 8's pooled-vs-within, third time, as a coefficient")
    plt.close(fig)

    # ---- C4: residuals + coefficient table (979 training rows) ------
    yhat_train = Xh[train] @ beta_h_train
    se, sigma2 = my.coef_standard_errors(Xh[train], y[train], beta_h_train)
    coef_tab = reglib.coef_table(names_h, beta_h_train, se)
    print("\nC4 coefficients (979 training rows):")
    print(coef_tab.to_string(float_format=lambda v: f"{v:12.4f}"))
    for nm, b, s in zip(names_h, beta_h_train, se):
        rows.append({"section": "C4_coefficient_train979", "item": nm,
                     "n": len(train), "beta": float(b),
                     "std_error": float(s), "t": float(b / s)})
    resid = y[train] - yhat_train
    q = np.quantile(yhat_train, [0, .25, .5, .75, 1])
    quartile_sd = [float(resid[(yhat_train >= q[i])
                                & (yhat_train <= q[i + 1] if i == 3
                                   else yhat_train < q[i + 1])].std(ddof=1))
                   for i in range(4)]
    lev = reglib.leverage_report(Xh[train], y[train], yhat_train, top=5)
    print("residual sd by fitted quartile:",
          [round(v) for v in quartile_sd])
    print("top leverage/Cook rows:\n", lev.to_string())

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    reglib.residual_panel(axes.ravel(), y[train], yhat_train)
    fig.suptitle("Honest model residuals: centred, even spread, no "
                 "structure the R^2 is hiding", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, OUT / "partC_residuals.png",
                    note=NOTE + " · honest nine-column model fitted on "
                    "the 979 training rows; panel drawn by reglib from "
                    "mylib fitted values")
    plt.close(fig)

    pd.DataFrame(rows).to_csv(OUT / "partC_metrics.csv", index=False)

    memo = rows[0]
    honest = rows[1]
    md = f"""# Part C — is it any good? (Mohammad Usman Ghani, DS_001)

*Synthetic data generated for CDB601220. Split (published rule, seed 9):
979 train / 421 test; everything that learns, learns from train only.
Numbers: `partC_metrics.csv`.*

## C1 · Six metrics from scratch

`mylib.r2 / adj_r2 / rmse / mae / mape / residual_std_error`, verified
on `ols_five.csv` before use: R² = {m5['r2']:.10f} (= 10/11),
adjusted R² = {m5['adj_r2']:.6f}, RMSE = {m5['rmse']:.6f},
MAE = {m5['mae']:.6f}, MAPE = {m5['mape']:.6f},
residual SE = {m5['residual_std_error']:.6f}.

- The thing about R² that C2 exploits: on the data it was fitted to,
  R² **cannot fall** when a column is added — least squares can always
  set the new coefficient to zero, so SSE can only shrink — however
  useless, leaked or component-of-the-target that column is.
- Adjusted R² exists to charge for parameters: it rescales by
  (n−1)/(n−p), so a column that does not earn its degree of freedom
  makes it fall.

## C2 · The memo's R² = 0.931, reproduced and refuted

| Model (979 train / 421 test) | train R² | test R² | adj R² (train) | test RMSE | test MAE |
|---|---|---|---|---|---|
| Memo's: honest nine + `cost_outpatient_pkr` | {memo['train_r2']:.6f} | {memo['test_r2']:.6f} | {memo['adj_r2_train']:.6f} | {memo['test_rmse']:,.2f} | {memo['test_mae']:,.2f} |
| Honest: nine measured columns + region | {honest['train_r2']:.6f} | {honest['test_r2']:.6f} | {honest['adj_r2_train']:.6f} | {honest['test_rmse']:,.2f} | {honest['test_mae']:,.2f} |

sd(`annual_cost_pkr`) = {sd_y:,.2f} PKR (ddof=1), so the honest test
RMSE of {honest['test_rmse']:,.0f} PKR is about
{honest['test_rmse']/sd_y:.2f} of a standard deviation — a real model,
not a ready-to-use oracle. The memo's number is arithmetically real
and worthless: `cost_outpatient_pkr` is a *component* of the target
(the three components sum to `annual_cost_pkr` exactly, Part A), so
the model is partly adding up the answer, and it cannot answer the
Ministry's question — what a patient-year will cost, and what is
associated with it — because at prediction time the outpatient share
of a cost not yet incurred does not exist. It is not overfitting:
its test R² ({memo['test_r2']:.3f}) is *higher* than its train R²
({memo['train_r2']:.3f}); the leak generalises perfectly, which is
what makes it dangerous.

**R² cannot fall.** Five pure-noise columns (seed 9, standard normal,
added one at a time to the honest matrix, full n=1,400):

| Noise columns | {' | '.join(str(k) for k, _, _ in noise_rows)} |
|---|{'---|' * len(noise_rows)}|
| R² | {' | '.join(f'{a:.6f}' for _, a, _ in noise_rows)} |
| adjusted R² | {' | '.join(f'{b:.6f}' for _, _, b in noise_rows)} |

R² rose every time, on columns that are noise by construction;
adjusted R² fell overall ({noise_rows[0][2]:.6f} → {noise_rows[-1][2]:.6f}).
So "our R² went up when we added the new feature" is, on training
data, a statement about arithmetic, not about the feature.
*Flagged:* the published noise table (R² 0.830681 → 0.831618, adjusted
peaking at 4 columns) uses an unpublished noise draw; with the stated
seed 9 the exact digits differ and adjusted R² falls sooner. The
qualitative checkpoint — R² monotone up, adjusted R² able to fall —
reproduces; the digits cannot without their draw.

## C3 · The sign flip

| Model (n=1,400) | β(visits_year) | R² |
|---|---|---|
| cost ~ visits | {flip['cost~visits'][1][1]:+,.2f} | {flip['cost~visits'][2]:.6f} |
| cost ~ visits + severity | {flip['cost~visits+severity'][1][1]:+,.2f} | {flip['cost~visits+severity'][2]:.6f} |

with β(severity_index) = {flip['cost~visits+severity'][1][2]:+,.2f}
PKR per severity point and r(visits, severity) = {r_vs:+.6f}. Holding
severity fixed, equal-width 1-point bands (β(visits) in PKR):

| Band | {' | '.join(f'{lo}–{lo+1}' for lo, _, _, _ in bands)} |
|---|{'---|' * len(bands)}|
| n | {' | '.join(str(n) for _, n, _, _ in bands)} |
| β(visits) | {' | '.join(f'{b:,.0f}' for _, _, b, _ in bands)} |

All nine negative; equal-count severity deciles likewise
{sum(1 for *_, b in deciles if b < 0)} of 10 negative
({', '.join(f'{b:,.0f}' for *_, b in deciles)}). See
`partC_signflip.png` — Week 7's reversal and Week 8's pooled-vs-within
correlation for the third time, now as a regression coefficient.

What the Ministry should be told: among patients of similar severity,
more visits are associated with *lower* annual cost
({flip['cost~visits+severity'][1][1]:,.0f} PKR per visit holding
severity fixed, observational — associated, not shown to save); the
pooled +{flip['cost~visits'][1][1]:,.0f} mostly says sicker patients
both visit more and cost more. Acting on the memo — cutting visits to
"save" {flip['cost~visits'][1][1]:,.0f} PKR each — would have cut care
to the sickest patients on the strength of their severity, and on
these numbers would be associated with higher, not lower, cost per
patient-year.

## C4 · Residuals and the coefficient table

Fitted on the **979 training rows** (Part B2's coefficients were on all
1,400; the intercept differs for that reason). se = sqrt(diag(σ²(X'X)⁻¹)),
σ² = SSE/(n−p) = {sigma2:,.0f}, residual SE = {np.sqrt(sigma2):,.2f} PKR.
No p-values: this data came from a generator I have not seen.

| Column | β | se | t |
|---|---|---|---|
"""
    for nm, b, s in zip(names_h, beta_h_train, se):
        md += f"| {nm} | {b:,.4f} | {s:,.4f} | {b/s:+.4f} |\n"
    md += f"""
`partC_residuals.png`: residuals are centred near zero across the
fitted range with no curve, and — unusually cleanly — the spread does
not grow with fitted cost: residual sd by fitted quartile is
{', '.join(f'{v:,.0f}' for v in quartile_sd)} PKR and
corr(|e|, fitted) = {float(np.corrcoef(np.abs(resid), yhat_train)[0, 1]):+.4f}.
Skewness is {float(((resid-resid.mean())**3).mean()/resid.std()**3):+.3f}
and kurtosis {float(((resid-resid.mean())**4).mean()/resid.std()**4):.3f},
so the QQ plot sits on its line: on this synthetic file the linear,
homoscedastic, Gaussian-error story is close to true, and the standard
errors above are not obviously optimistic. That cleanliness is itself
information — real cost data rarely behave this well, and the same
panel on real data is where a transformation or a different model
would be argued for. Leverage: {int(lev['flag_2p_over_n'].sum())} of
the top-5 Cook's-distance rows exceed the 2p/n leverage flag, but max
Cook's D in that table is {lev['cooks_d'].max():.4f}, far below any
influence threshold — no single patient is carrying this model.

Three columns I would drop first: `chronic_conditions`
(t = {beta_h_train[names_h.index('chronic_conditions')]/se[names_h.index('chronic_conditions')]:+.2f}),
`region=South` (t = {beta_h_train[names_h.index('region=South')]/se[names_h.index('region=South')]:+.2f})
and `region=West` (t = {beta_h_train[names_h.index('region=West')]/se[names_h.index('region=West')]:+.2f})
— each estimated effect is smaller than its own standard error, so
they are costing degrees of freedom without measurable signal *in this
specification*; region would go as a block or not at all, since
dropping one dummy redefines the reference. |t| < 1 for
`chronic_conditions` does not say chronic conditions do not matter
clinically: severity, visits and inpatient days already carry much of
the same information (collinearity inflates its se), so the data
cannot separate its *additional* association from theirs. Absence of
a separable signal is not evidence of absence of an effect.
"""
    (OUT / "partC_note.md").write_text(md)
    print("Wrote partC_metrics.csv, partC_residuals.png, "
          "partC_signflip.png, partC_note.md")


if __name__ == "__main__":
    main()
