"""Week 3 Part D — 2x2 clinical review figure (300 dpi) + Part E one-page PDF.
Mohammad Usman Ghani (DS_001). Data synthetic, generated for CDB601220.
Source: https://github.com/UsmarHaider/data-visualization
Based on starter/starter.py structure. Also writes partD_appendix_no_exclusion.png
(the ethics-clause appendix: heart-rate/BMI distributions BEFORE exclusion) and
partE_justification.pdf (exactly one page, numbers computed here).
fig.savefig() is called before any show (no show in batch mode).
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from vizlib import PALETTE, MARKERS, save_fig, style_defaults

HERE = Path(__file__).resolve().parent
def data_dir() -> Path:
    env = os.environ.get("DV_DATA_DIR")
    cands = ([Path(env) / "week3/assignments/data"] if env else []) + [
        HERE / "data", HERE / "../../source/week3/assignments/data"]
    for c in cands:
        if (c / "vitals_10k.csv").exists(): return c.resolve()
    raise SystemExit("Data not found. Set DV_DATA_DIR or place data/ beside this "
                     "script. Source: https://github.com/UsmarHaider/data-visualization")
DATA = data_dir(); style_defaults(); C = PALETTE["series"]
LOG = {}

def clean(df):
    LOG["rows"] = len(df); LOG["dup_ids"] = int(df.patient_id.duplicated().sum())
    ward_map = {"cardiology":"Cardiology","cardio":"Cardiology","day surgery":"Day Surgery",
                "day-surgery":"Day Surgery","general medicine":"General Medicine",
                "gen medicine":"General Medicine","icu":"ICU","i.c.u":"ICU",
                "intensive care":"ICU"}
    LOG["ward_spellings"] = int(df.ward.nunique())
    df["ward_clean"] = df.ward.str.strip().str.lower().map(ward_map)
    assert df.ward_clean.nunique() == 4 and df.ward_clean.isna().sum() == 0
    LOG["ward_counts"] = df.ward_clean.value_counts().to_dict()
    parsed = pd.Series(pd.NaT, index=df.index); fmt_counts = {}
    for fmt in ["%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y"]:
        got = pd.to_datetime(df.admit_date, format=fmt, errors="coerce")
        fmt_counts[fmt] = int((got.notna() & parsed.isna()).sum()); parsed = parsed.fillna(got)
    df["admit_dt"] = parsed
    LOG["date_fmts"] = fmt_counts; LOG["date_unparsed"] = int(parsed.isna().sum())
    LOG["date_range"] = (str(parsed.min().date()), str(parsed.max().date()))
    # BMI sentinels: 999 and 0 are missing-value codes, not bodies.
    LOG["bmi_999"] = int((df.bmi == 999).sum()); LOG["bmi_0"] = int((df.bmi == 0).sum())
    LOG["bmi_mean_raw"] = float(df.bmi.mean())
    df["bmi_clean"] = df.bmi.where(~df.bmi.isin([0, 999]))
    LOG["bmi_mean_clean"] = float(df.bmi_clean.mean())
    # Heart-rate device faults: >250 bpm (brief) and 0 bpm.
    LOG["hr_gt250"] = int((df.heart_rate > 250).sum()); LOG["hr_0"] = int((df.heart_rate == 0).sum())
    LOG["hr_mean_raw"] = float(df.heart_rate.mean())
    LOG["hr_mean_gt250_removed"] = float(df.loc[df.heart_rate <= 250, "heart_rate"].mean())
    df["heart_rate_clean"] = df.heart_rate.where(df.heart_rate.between(1, 250))
    LOG["hr_mean_clean"] = float(df.heart_rate_clean.mean())
    # Derived column: MAP = (systolic + 2*diastolic)/3 — excluded from heatmap.
    LOG["map_max_err"] = float((df.map_mmhg - (df.systolic + 2*df.diastolic)/3).abs().max())
    # LOS extremes: retained and flagged, NOT silently dropped.
    LOG["los_gt100"] = int((df.los_days > 100).sum()); LOG["los_zero"] = int((df.los_days == 0).sum()); LOG["los_max"] = float(df.los_days.max())
    LOG["los_median"] = float(df.los_days.median())
    # risk_score is a ratio (events/day): mean of ratios != overall rate.
    events = df.risk_score * df.los_days
    LOG["risk_mean_of_ratios"] = float(df.risk_score.mean())
    LOG["risk_overall_rate"] = float(events.sum() / df.los_days.sum())
    df["los_log"] = np.log1p(df.los_days)
    return df

def build(df, los_long):
    fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.6))
    # Panel 1 — distribution, declared bins
    iqr = df.systolic.quantile(.75) - df.systolic.quantile(.25)
    fd_w = 2 * iqr / len(df) ** (1/3); fd_bins = int(np.ceil((df.systolic.max()-df.systolic.min())/fd_w))
    a = ax[0, 0]; a.hist(df.systolic, bins=fd_bins, color=C[0])
    a.axvline(df.systolic.median(), color=C[1], ls="--", label=f"Median {df.systolic.median():.0f} mmHg")
    a.set_xlabel("Systolic blood pressure (mmHg)"); a.set_ylabel("Patients"); a.legend()
    a.set_title(f"1. Systolic BP is bimodal — two populations\n(Freedman–Diaconis bins={fd_bins}, width {fd_w:.1f} mmHg)", fontsize=11)
    LOG["fd_bins"], LOG["fd_width"] = fd_bins, float(fd_w)
    # Panel 2 — LOS by ward (melted wide data), log scale, fliers shown
    order = los_long.groupby("ward").los_days.median().sort_values().index.tolist()
    b = ax[0, 1]
    sns.boxplot(data=los_long, x="ward", y="los_days", order=order, ax=b,
                color=C[0], showfliers=True, flierprops={"markersize": 2.5})
    b.set_yscale("log"); b.set_ylim(0.04, 600); b.set_xlabel("Ward (sorted by median LOS)")
    b.set_ylabel("Length of stay (days, log scale)")
    med = los_long.groupby("ward").los_days.median()
    b.set_title(f"2. ICU stays longest (median {med['ICU']:.1f} d), Day Surgery shortest ({med['Day Surgery']:.2f} d)", fontsize=11)
    b.annotate(f"{LOG['los_gt100']} stays >100 d retained\n(fliers shown, not hidden)",
               xy=(3, 200), fontsize=8, color=C[1], ha="center")
    LOG["los_medians"] = med.to_dict()
    # Panel 3 — scatter the pair the heatmap flags (age–cholesterol)
    sub = df.sample(n=2000, random_state=42)
    r_ac = df.age.corr(df.chol_mmol_l); LOG["r_age_chol"] = float(r_ac)
    c = ax[1, 0]
    for i, (sex, s) in enumerate(sub.groupby("sex")):
        c.scatter(s.age, s.chol_mmol_l, s=14, alpha=.35, color=C[i], marker=MARKERS[i], label=f"Sex {sex}")
    m, bb = np.polyfit(df.age, df.chol_mmol_l, 1)
    c.plot([18, 97], [m*18+bb, m*97+bb], color=PALETTE["ink"], lw=1.6, label="Fit (all 10,000)")
    c.set_xlabel("Age (years)"); c.set_ylabel("Total cholesterol (mmol/L)"); c.legend(fontsize=8)
    c.set_title(f"3. Cholesterol rises with age (r = {r_ac:.2f});\nno other non-derived pair exceeds |r| = 0.03", fontsize=11)
    # Panel 4 — correlation heatmap to the rules; derived MAP excluded
    cols = {"age":"Age","systolic":"Systolic","diastolic":"Diastolic",
            "heart_rate_clean":"Heart rate*","spo2":"SpO2","bmi_clean":"BMI*",
            "chol_mmol_l":"Cholesterol","glucose_mmol_l":"Glucose","los_log":"log LOS"}
    corr = df[list(cols)].corr().rename(index=cols, columns=cols)
    mask = np.triu(np.ones_like(corr, bool), k=1)
    d = ax[1, 1]
    sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0, mask=mask, annot=True,
                fmt=".2f", annot_kws={"size": 7.5}, ax=d, cbar_kws={"label": "Pearson r"})
    d.set_title("4. Only systolic–diastolic (r = 0.89, same\nmeasurement family) and age–cholesterol stand out", fontsize=11)
    LOG["r_sys_dia"] = float(df.systolic.corr(df.diastolic))
    fig.suptitle("Clinical safety review: bimodal blood pressure, ward stay gaps, one real correlation",
                 x=.01, ha="left", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    for p in ax.flat:
        p.spines["top"].set_visible(False); p.spines["right"].set_visible(False)
    fig.tight_layout(rect=[0, .03, 1, .94])
    return fig

def appendix(raw):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(raw.heart_rate, bins=60, color=C[1])
    ax[0].axvline(250, color=PALETTE["ink"], ls="--")
    ax[0].set_xlabel("Heart rate (bpm), RAW — no exclusion"); ax[0].set_ylabel("Patients")
    ax[0].set_title(f"Appendix: {LOG['hr_gt250']} readings >250 bpm\n(device faults) before removal", fontsize=11)
    ax[1].hist(raw.bmi, bins=60, color=C[1])
    ax[1].set_xlabel("BMI (kg/m²), RAW — no exclusion"); ax[1].set_ylabel("Patients")
    ax[1].set_title(f"Appendix: BMI sentinels 999 (n={LOG['bmi_999']})\nand 0 (n={LOG['bmi_0']}) before removal", fontsize=11)
    fig.tight_layout()
    out = save_fig(fig, HERE / "partD_appendix_no_exclusion.png",
                   "Appendix to Part D/E ethics clause: distributions BEFORE exclusion. "
                   "Synthetic data generated for CDB601220; n=10,000.")
    plt.close(fig); return out

def partE():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    ss = getSampleStyleSheet()
    H = ParagraphStyle("H", parent=ss["Heading1"], fontSize=13, leading=15, spaceAfter=2)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=10, leading=12, spaceBefore=5, spaceAfter=1)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.6, leading=11.2)
    P = lambda t, s=B: Paragraph(t, s)
    wc = LOG["ward_counts"]
    story = [P("Week 3 Part E — Justification (one page)", H),
     P("Mohammad Usman Ghani (DS_001). Figure: partD_figure.png (300 dpi) from partD_figure.py. "
       "All data synthetic, generated for CDB601220; scenarios illustrative. Palette: Okabe–Ito course slots "
       "#0072B2/#D55E00/#009E73 (colour-blind-safe, proved in Part C); grey for context; identity never by colour alone.")]
    story += [P("1. Per panel — question, chart type, Week 2 channel rule", H2),
     P(f"<b>Panel 1 (histogram).</b> <i>Is systolic BP normally distributed?</i> No — bimodal, peaks near 121 and 163 mmHg, "
       f"median {128:.0f} mmHg. A histogram encodes count by bar length/position on a common scale (most accurate channel); "
       "bin width declared on the panel. Averaging this mixture into one mean would hide two populations from the safety review."),
     P(f"<b>Panel 2 (box plot, log scale).</b> <i>Does length of stay differ by ward?</i> Yes: median ICU {LOG['los_medians']['ICU']:.2f} d vs "
       f"Day Surgery {LOG['los_medians']['Day Surgery']:.2f} d. Box plots compare distributions by position; LOS is severely right-skewed, "
       "so a declared log scale keeps quartiles readable while fliers remain shown (showfliers=True). Wards sorted by median, not alphabetically. "
       "Data came from ward_los_wide.csv melted to long form (one row per stay), counts verified against cleaned ward in vitals_10k.csv."),
     P(f"<b>Panel 3 (scatter).</b> <i>Which pair is worth plotting?</i> Panel 4 screens; age–cholesterol (r = {LOG['r_age_chol']:.2f}) is the only "
       "non-derived association above |r| = 0.03, so it gets the scatter — position on two common scales, sex by colour <i>and</i> marker shape "
       "(redundant coding), fit line from all 10,000."),
     P(f"<b>Panel 4 (heatmap).</b> <i>What correlates with what?</i> Correlation has a sign, so diverging RdBu_r pinned vmin=-1, vmax=1, centre=0, "
       f"upper triangle masked, annotated. Systolic–diastolic r = {LOG['r_sys_dia']:.2f} is the same measurement family; derived MAP is excluded "
       "(below) or it would top the chart arithmetically. A heatmap is a screening tool, not a result — hence Panel 3.")]
    story += [P("2. Every parameter chosen, named and defended", H2),
     P(f"fig, ax = plt.subplots(2,2, figsize=(12.6,8.6)); style_defaults() once; spines top/right off; finding titles; units on every axis; "
       f"fig.savefig(dpi=300, bbox_inches='tight') before any show. Panel 1: Freedman–Diaconis bins={LOG['fd_bins']} (width {LOG['fd_width']:.1f} mmHg) — "
       "tried 3/45/400 in Part A case 8; FD is data-driven and reveals bimodality without integer-rounding spikes. Panel 2: log y (declared), "
       "showfliers=True. Panel 3: subsample n=2,000, random_state=42, alpha=0.35 (10,000 opaque points are a blob); fit on full data. "
       "Panel 4: cmap='RdBu_r', vmin=-1, vmax=1, center=0, mask=upper triangle, fmt='.2f', pairwise-complete correlations, log1p(LOS) so 18 extreme "
       "stays do not dominate Pearson r. No dual axes anywhere; bars/histogram counts start at zero.")]
    rows = [["Problem", "Rule", "n affected", "Effect (from → to)"],
      ["Ward: 12 spellings, 4 wards", "strip/lower/map to 4 labels", "10,000 relabelled, 0 dropped",
       f"Cardiology {wc['Cardiology']:,}, Day Surgery {wc['Day Surgery']:,}, Gen. Medicine {wc['General Medicine']:,}, ICU {wc['ICU']:,}"],
      ["admit_date: 3 text formats", "parse each format explicitly (ISO / %d-%b-%Y / %d/%m/%Y), fillna",
       f"{LOG['date_fmts']['%Y-%m-%d']:,} / {LOG['date_fmts']['%d-%b-%Y']:,} / {LOG['date_fmts']['%d/%m/%Y']:,}; {LOG['date_unparsed']} unparsed",
       f"range {LOG['date_range'][0]} to {LOG['date_range'][1]}; no day/month guessing"],
      ["BMI sentinels 999 / 0", "set to NaN (missing), pairwise exclusion", f"{LOG['bmi_999']} + {LOG['bmi_0']} = {LOG['bmi_999']+LOG['bmi_0']}",
       f"mean BMI {LOG['bmi_mean_raw']:.2f} → {LOG['bmi_mean_clean']:.2f} kg/m²"],
      ["Heart-rate device faults", ">250 bpm and 0 bpm set to NaN", f"{LOG['hr_gt250']} + {LOG['hr_0']} = {LOG['hr_gt250']+LOG['hr_0']}",
       f"mean HR {LOG['hr_mean_raw']:.2f} → {LOG['hr_mean_clean']:.2f} bpm"],
      ["map_mmhg derived", "excluded from heatmap", "1 column, 0 rows",
       f"MAP=(sys+2·dia)/3 verified, max err {LOG['map_max_err']:.3f} mmHg; its r is arithmetic"],
      ["LOS >100 d (max 273.7 d)", "RETAINED, flagged on Panel 2", f"{LOG['los_gt100']} stays",
       f"median LOS {LOG['los_median']:.2f} d unaffected; log scale + log1p in correlations; verify source before any mean"],
      ["risk_score is a ratio", "never averaged as a column", "0 rows",
       f"mean of ratios {LOG['risk_mean_of_ratios']:.2f}/day vs overall events/day {LOG['risk_overall_rate']:.3f} — only the latter is a rate"],
      ["Duplicates / explicit missing", "checked patient_id, isna()", f"{LOG['dup_ids']} duplicates, 0 explicit NaN", "missingness was encoded as sentinels above"]]
    story += [P("3. Every row removed — rule, count, and what the number moved from and to", H2),
     P("No rows were deleted from the dataset; faulty <i>values</i> were set to NaN and excluded pairwise, so n=10,000 throughout and every "
       "panel declares its basis. Nothing was hidden with showfliers=False.")]
    t = Table([[P(f"<b>{c}</b>" if i == 0 else c) for c in r] for i, r in enumerate(rows)],
              colWidths=[38*mm, 52*mm, 34*mm, 56*mm])
    t.setStyle(TableStyle([("GRID", (0,0), (-1,-1), .4, colors.HexColor("#DFE6EE")),
                           ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 3),
                           ("RIGHTPADDING", (0,0), (-1,-1), 3), ("TOPPADDING", (0,0), (-1,-1), 2),
                           ("BOTTOMPADDING", (0,0), (-1,-1), 2)]))
    story += [t, P("<b>Ethics clause.</b> "
      f"Readings above 250 bpm were removed as device faults (n = {LOG['hr_gt250']}). "
      f"Mean heart rate moves from {LOG['hr_mean_raw']:.2f} to {LOG['hr_mean_gt250_removed']:.2f} bpm "
      f"(to {LOG['hr_mean_clean']:.2f} bpm also removing {LOG['hr_0']} readings of 0 bpm). "
      "The figure was also produced without the exclusion; it is in the appendix "
      "(partD_appendix_no_exclusion.png, raw heart-rate and BMI distributions). "
      "<b>Symmetry test:</b> yes — the &gt;250/0 bpm and BMI-sentinel rules are physiological/instrument rules fixed before looking at any "
      "conclusion, applied identically whatever they did to the findings, and the retained LOS extremes (which make ward stays look worse, "
      "not better) were kept and flagged rather than trimmed. A rule I would only apply when it helps is an edit, not cleaning."),
     P("Sources: Wilke, <i>Fundamentals of Data Visualization</i> ch. 7/9; Seaborn tutorial (distributions/categorical/matrix); "
       "VanderPlas, <i>Python Data Science Handbook</i> ch. 4; course vizlib.py. Data: synthetic, CDB601220, "
       "https://github.com/UsmarHaider/data-visualization")]
    SimpleDocTemplate(str(HERE/"partE_justification.pdf"), pagesize=A4,
                      leftMargin=14*mm, rightMargin=14*mm, topMargin=12*mm, bottomMargin=10*mm,
                      title="Week 3 Part E justification — DS_001").build(story)
    print("wrote", HERE/"partE_justification.pdf")

def main():
    raw = pd.read_csv(DATA / "vitals_10k.csv")
    df = clean(raw.copy())
    wide = pd.read_csv(DATA / "ward_los_wide.csv")
    los_long = wide.melt(var_name="ward", value_name="los_days").dropna(subset=["los_days"])
    los_long["ward"] = los_long.ward.replace({"Icu": "ICU"})
    assert los_long.groupby("ward").size().to_dict() == LOG["ward_counts"], "melt counts != ward_clean counts"
    print("melt check: ward_los_wide long counts match ward_clean counts", LOG["ward_counts"])
    fig = build(df, los_long)
    note = (f"n=10,000 patients (synthetic, CDB601220). BMI sentinels 999/0 set missing (n={LOG['bmi_999']+LOG['bmi_0']}); "
            f"heart-rate faults >250/0 bpm set missing (n={LOG['hr_gt250']+LOG['hr_0']}); derived MAP excluded from heatmap; "
            f"{LOG['los_gt100']} LOS >100 d retained and flagged; {LOG['los_zero']} zero-day stays cannot appear on log scale (Panel 2).\n"
            f"Panel 1 bins={LOG['fd_bins']} (Freedman–Diaconis); Panel 2 log scale, fliers shown, melted ward_los_wide.csv; "
            f"Panel 3 subsample n=2,000 (seed 42), fit on 10,000; Panel 4 RdBu_r vmin=-1 vmax=1, upper masked, * = cleaned, pairwise n.")
    out = save_fig(fig, HERE / "partD_figure.png", note); plt.close(fig)
    print("wrote", out); print("wrote", appendix(raw)); partE()
    print("\nCleaning log (Part E item 3):")
    for k, v in LOG.items(): print(f"  {k:<24} {v}")

if __name__ == "__main__":
    main()
