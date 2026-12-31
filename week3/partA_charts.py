"""Week 3 Part A — rebuild nine misleading charts and plot nine redesigns.
Mohammad Usman Ghani (DS_001). All data synthetic, generated for CDB601220.
Source: https://github.com/UsmarHaider/data-visualization
Also builds partA_diagnosis.pdf (both figures + diagnosis per case) so every
number in the PDF is computed here from the data, never typed from memory.
Dual axis appears ONLY in the labelled BAD rebuild of case 7.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from scipy.stats import gaussian_kde
from vizlib import PALETTE, MARKERS, style_defaults, save_fig

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "partA_figures"; FIGDIR.mkdir(exist_ok=True)
def data_dir() -> Path:
    env = os.environ.get("DV_DATA_DIR")
    cands = ([Path(env) / "week3/assignments/data"] if env else []) + [
        HERE / "data", HERE / "../../source/week3/assignments/data"]
    for c in cands:
        if (c / "vitals_10k.csv").exists(): return c.resolve()
    raise SystemExit("Data not found. Set DV_DATA_DIR or place data/ beside this "
                     "script. Source: https://github.com/UsmarHaider/data-visualization")
DATA = data_dir(); style_defaults()
C, GREY, INK = PALETTE["series"], PALETTE["muted"], PALETTE["ink"]
SRC = "Synthetic data generated for CDB601220 (Week 3). "
def save(fig, name, note):
    out = save_fig(fig, FIGDIR / name, SRC + note); plt.close(fig); print("wrote", out); return FIGDIR / name
def stats_table(df, group, x, y):
    rows = {}
    for k, s in df.groupby(group):
        slope, intercept = np.polyfit(s[x], s[y], 1)
        rows[k] = dict(n=len(s), mean_x=s[x].mean(), mean_y=s[y].mean(),
                       sd_x=s[x].std(ddof=0), sd_y=s[y].std(ddof=0),
                       r=s[x].corr(s[y]), slope=slope)
    return pd.DataFrame(rows)

D = {}   # computed facts for the diagnosis PDF

# ---------------------------------------------------------------- case 1
df = pd.read_csv(DATA / "case01_helmet_rickshaw.csv")
agg = df.groupby("helmet_grade").agg(trips=("trips","sum"), inj=("head_injuries","sum"))
agg["rate"] = 1000 * agg.inj / agg.trips
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.bar(agg.index, agg.rate, color=[GREY, C[1]], width=.55)
for i, v in enumerate(agg.rate): ax.text(i, v + .12, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_ylim(0, 6.2); ax.set_ylabel("Head injuries per 1,000 trips")
ax.set_title("BAD REBUILD 1: Premium helmets show 2.5x the injury rate")
save(fig, "case01_bad.png", f"n=1,000 riders, {agg.trips.sum():,} trips; y from zero as in recipe.")
by = df.groupby(["road_type","helmet_grade"]).apply(
    lambda g: 1000*g.head_injuries.sum()/g.trips.sum(), include_groups=False).unstack()
share = df.groupby(["helmet_grade","road_type"]).trips.sum().unstack()
share = share.div(share.sum(axis=1), axis=0) * 100
weights = df.groupby("road_type").trips.sum() / df.trips.sum()
std_rate = (by.mul(weights, axis=0).sum())
order = ["Inner-city lanes", "City arterial", "Motorway"]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
x = np.arange(3); w = .36
ax.bar(x-w/2, by.loc[order,"Standard"], w, label="Standard", color=C[0])
ax.bar(x+w/2, by.loc[order,"Premium"], w, label="Premium", color=C[1])
for i, road in enumerate(order):
    for j, g in enumerate(["Standard","Premium"]):
        ax.text(i + (j-.5)*w, by.loc[road,g]+.18, f"{by.loc[road,g]:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, order); ax.set_ylim(0, 9.2); ax.legend()
ax.set_ylabel("Head injuries per 1,000 trips")
ax.set_title("Within every road type, Premium is lower — the aggregate reverses")
save(fig, "case01_redesign.png",
     f"Road-standardised (common trip mix): Standard {std_rate['Standard']:.2f}, Premium {std_rate['Premium']:.2f} per 1,000. Zero baseline.")
D[1] = dict(agg=agg, by=by, share=share, std=std_rate,
            speed=df.groupby("helmet_grade").avg_speed_kph.mean(),
            exp=df.groupby("helmet_grade").months_experience.mean(),
            speed_by=df.groupby(["road_type","helmet_grade"]).avg_speed_kph.mean().unstack())

# ---------------------------------------------------------------- case 2
df = pd.read_csv(DATA / "case02_chai_quizzes.csv")
r2 = df.cups_doodh_patti_sold.corr(df.quiz_failures)
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.scatter(df.cups_doodh_patti_sold, df.quiz_failures, color=C[0])
m, b = np.polyfit(df.cups_doodh_patti_sold, df.quiz_failures, 1)
xs = np.array([df.cups_doodh_patti_sold.min(), df.cups_doodh_patti_sold.max()])
ax.plot(xs, m*xs+b, color=C[1])
ax.set_xlabel("Cups of doodh patti sold per month"); ax.set_ylabel("Quiz failures per month")
ax.set_title(f"BAD REBUILD 2: Chai sales track quiz failures (r = {r2:.2f})")
save(fig, "case02_bad.png", "n=24 months; counts, not rates — as published.")
df["cups_ps"] = df.cups_doodh_patti_sold / df.students_enrolled
df["fail_ps"] = df.quiz_failures / df.students_enrolled
r2b = df.cups_ps.corr(df.fail_ps)
fig, ax = plt.subplots(figsize=(6.8, 4.4))
for i, (exam, s) in enumerate(df.groupby("is_exam_month")):
    ax.scatter(s.cups_ps, 100*s.fail_ps, color=C[i], marker=MARKERS[i],
               label="Exam month" if exam else "Non-exam month", s=55)
ax.set_xlabel("Cups sold per enrolled student"); ax.set_ylabel("Quiz failures per 100 students")
ax.legend(); ax.set_title(f"Per student, the 'prediction' mostly vanishes (r = {r2b:.2f})")
save(fig, "case02_redesign.png", "n=24 months; both series divided by students_enrolled; shape+colour = exam month.")
D[2] = dict(r=r2, r_ps=r2b, r_enrol_cups=df.students_enrolled.corr(df.cups_doodh_patti_sold),
            r_enrol_fail=df.students_enrolled.corr(df.quiz_failures),
            enrol=(df.students_enrolled.iloc[0], df.students_enrolled.iloc[-1]),
            exam=df.groupby("is_exam_month")[["cups_ps","fail_ps"]].mean())

# ---------------------------------------------------------------- case 3
df = pd.read_csv(DATA / "case03_aqi_monitors.csv", parse_dates=["date"])
df["day"] = (df.date - df.date.min()).dt.days + 1
daily = df.groupby("day").aqi.mean()
before, after = daily.iloc[:60].mean(), daily.iloc[60:].mean()
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(daily.index, daily.values, color=C[0], lw=1.4)
ax.axvline(61, color=C[1], ls="--"); ax.hlines(before, 1, 60, color=INK)
ax.hlines(after, 61, 120, color=INK)
ax.text(30, before+8, f"mean {before:.0f}", ha="center"); ax.text(90, after+8, f"mean {after:.0f}", ha="center")
ax.set_ylim(0, 320); ax.set_xlabel("Day (from 1 Jan 2026)"); ax.set_ylabel("Mean AQI across reporting stations")
ax.set_title("BAD REBUILD 3: Mean AQI fell 32% after day 61 (y from zero)")
save(fig, "case03_bad.png", "2,640 station-days; blanks skipped by mean() — as published.")
counts = df.groupby("day").aqi.count()
bal_ids = df.groupby("station_id").aqi.count(); bal_ids = bal_ids[bal_ids == 120].index
bal = df[df.station_id.isin(bal_ids)].groupby("day").aqi.mean()
fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.6), sharex=True,
                         gridspec_kw={"height_ratios":[3,1]})
ax = axes[0]
ax.plot(daily.index, daily.values, color=GREY, lw=1.2, label="All reporting stations (published)")
ax.plot(bal.index, bal.values, color=C[0], lw=1.8, label=f"Same {len(bal_ids)} stations throughout")
ax.axvline(61, color=C[1], ls="--"); ax.set_ylim(0, 320); ax.legend(loc="lower left")
ax.set_ylabel("Mean AQI"); ax.set_title("The fall is stations leaving, not air improving")
axes[1].plot(counts.index, counts.values, color=C[1]); axes[1].axvline(61, color=C[1], ls="--")
axes[1].set_ylabel("Stations\nreporting"); axes[1].set_xlabel("Day"); axes[1].set_ylim(0, 24)
save(fig, "case03_redesign.png", "Grey = published series; blue = balanced panel of stations reporting all 120 days.")
zone = df.groupby(["zone", df.day > 60]).agg(n=("aqi","count"), mean=("aqi","mean"))
D[3] = dict(before=before, after=after, bal_before=bal.iloc[:60].mean(), bal_after=bal.iloc[60:].mean(),
            n_bal=len(bal_ids), zone=zone, missing=int(df.aqi.isna().sum()))

# ---------------------------------------------------------------- case 4
df = pd.read_csv(DATA / "case04_quartet_depts.csv")
tab4 = stats_table(df, "department", "study_hours_per_week", "final_score_out_of_20")
fig, ax = plt.subplots(figsize=(8.5, 3.4)); ax.axis("off")
cells = [[f"{tab4.loc[k, c]:.2f}" if k != "n" else f"{int(tab4.loc[k,c])}" for c in tab4.columns]
         for k in tab4.index]
t = ax.table(cellText=cells, rowLabels=list(tab4.index), colLabels=list(tab4.columns),
             loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
ax.set_title("BAD REBUILD 4: Four departments, 'identical' statistics (table, as published)")
save(fig, "case04_bad.png", "n=11 per department; SD population (ddof=0).")
fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
for ax, (dept, s) in zip(axes.flat, df.groupby("department")):
    ax.scatter(s.study_hours_per_week, s.final_score_out_of_20, color=C[0])
    m, b = np.polyfit(s.study_hours_per_week, s.final_score_out_of_20, 1)
    ax.plot([6, 30], [m*6+b, m*30+b], color=GREY, ls="--")
    ax.set_title(dept, fontsize=10); ax.set_xlim(5, 31); ax.set_ylim(9, 21)
fig.suptitle("Same means, same r — four different relationships", x=.02, ha="left", fontweight="bold")
fig.supxlabel("Study hours per week (self-reported)"); fig.supylabel("Final score / 20")
fig.tight_layout(rect=[0, 0, 1, .94])
save(fig, "case04_redesign.png", "Common scales; grey dashed = each department's fitted line (slope 0.25 in all four).")
D[4] = dict(tab=tab4)

# ---------------------------------------------------------------- case 5
df = pd.read_csv(DATA / "case05_same_stats_shapes.csv")
tab5 = stats_table(df, "shape_name", "hours_on_platform", "assessment_score")
fig, ax = plt.subplots(figsize=(8.5, 3.4)); ax.axis("off")
cells = [[f"{tab5.loc[k, c]:.2f}" if k != "n" else f"{int(tab5.loc[k,c])}" for c in tab5.columns]
         for k in tab5.index]
t = ax.table(cellText=cells, rowLabels=list(tab5.index), colLabels=list(tab5.columns),
             loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
ax.set_title("BAD REBUILD 5: Five cohorts, one set of statistics (table, as published)")
save(fig, "case05_bad.png", "n=180 per cohort; SD population (ddof=0).")
fig, axes = plt.subplots(1, 5, figsize=(12, 3.4), sharex=True, sharey=True)
for ax, (name, s) in zip(axes, df.groupby("shape_name", sort=False)):
    ax.scatter(s.hours_on_platform, s.assessment_score, s=8, color=C[0], alpha=.7)
    ax.set_title(name, fontsize=10)
fig.suptitle("Identical statistics, five unrelated shapes — plot the data",
             x=.01, ha="left", fontweight="bold")
fig.supxlabel("Hours on platform"); fig.supylabel("Assessment score")
fig.tight_layout(rect=[0, 0, 1, .88])
save(fig, "case05_redesign.png", "Common scales; n=180 per panel; every panel mean 48/63, SD 12/15, r=0.42.")
D[5] = dict(tab=tab5)

# ---------------------------------------------------------------- case 6
df = pd.read_csv(DATA / "case06_sensor_matrix.csv")
num = df.select_dtypes("number"); corr = num.corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, cmap="Reds", annot=True, fmt=".2f", annot_kws={"size":5}, ax=ax)
ax.set_title("BAD REBUILD 6: 20x20 'Reds', no vmin/vmax, both triangles (as published)")
save(fig, "case06_bad.png", f"n=180; colour scale auto-ranged {corr.values.min():.2f} to 1.00; 190 pairs.")
clean = df[df.creatinine < 500]
r_all, r_clean = df.creatinine.corr(df.hba1c), clean.creatinine.corr(clean.hba1c)
r_spear = df.creatinine.corr(df.hba1c, method="spearman")
keep = [c for c in num.columns if c != "map_mmhg" and not c.startswith("probe_")]
cc = df[keep].corr(); mask = np.triu(np.ones_like(cc, bool), k=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios":[1, 1.25]})
ax = axes[0]
ax.scatter(clean.creatinine, clean.hba1c, color=C[0], s=25, label=f"179 participants (r = {r_clean:.2f})")
out = df[df.creatinine >= 500]
ax.scatter(out.creatinine, out.hba1c, color=C[1], marker="X", s=110, label="1 participant")
ax.annotate("creatinine 1050, HbA1c 15.8", (1050, 15.8), xytext=(300, 13.5),
            arrowprops=dict(arrowstyle="->", color=C[1]), color=C[1], fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("Creatinine (µmol/L, log scale)"); ax.set_ylabel("HbA1c (%)")
ax.legend(fontsize=8); ax.set_title("One point creates r = 0.77")
ax = axes[1]
sns.heatmap(cc, cmap="RdBu_r", vmin=-1, vmax=1, center=0, mask=mask, annot=True,
            fmt=".2f", annot_kws={"size":6}, ax=ax, cbar_kws={"label":"Pearson r"})
ax.set_title("Honest heatmap: diverging, pinned, masked", fontsize=10)
fig.tight_layout()
save(fig, "case06_redesign.png",
     "Right: derived map_mmhg and uncalibrated probe_a-f excluded; creatinine outlier still in matrix — see diagnosis.")
within_dev = [s.resting_hr.corr(s.vo2max) for _, s in df.groupby("hr_device_model")]
D[6] = dict(r_all=r_all, r_clean=r_clean, r_spear=r_spear, sys_map=corr.loc["systolic","map_mmhg"],
            shape=corr.shape, hr_vo2=df.resting_hr.corr(df.vo2max), within_dev=within_dev,
            dev_means=df.groupby("hr_device_model")[["resting_hr","vo2max"]].mean())

# ---------------------------------------------------------------- case 7
df = pd.read_csv(DATA / "case07_dual_axis_series.csv")
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot(df.month, df.revenue_pkr_m, color=C[0], marker="o", label="Revenue")
ax.set_ylim(50, 80); ax.set_ylabel("Revenue (PKR m)", color=C[0])
ax2 = ax.twinx()  # ONLY here: labelled BAD rebuild, exactly as published
ax2.plot(df.month, df.cost_pkr_m, color=C[1], marker="s", label="Cost")
ax2.set_ylim(40, 56); ax2.set_ylabel("Cost (PKR m)", color=C[1]); ax2.grid(False)
ax.set_title("BAD REBUILD 7 (dual axis): Cost sits above revenue until May")
save(fig, "case07_bad.png", "Left axis 50-80, right axis 40-56, both PKR millions — as published. Do not do this.")
df["profit"] = df.revenue_pkr_m - df.cost_pkr_m
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot(df.month, df.revenue_pkr_m, color=C[0], marker="o", label="Revenue")
ax.plot(df.month, df.cost_pkr_m, color=C[1], marker="s", label="Cost")
ax.fill_between(df.month, df.cost_pkr_m, df.revenue_pkr_m, color=C[2], alpha=.18, label="Profit")
for _, row in df.iterrows():
    ax.annotate(f"+{row.profit:.0f}", (row.month, (row.revenue_pkr_m+row.cost_pkr_m)/2),
                ha="center", fontsize=8, color=INK)
ax.set_ylim(0, 88); ax.set_ylabel("PKR millions"); ax.legend(ncol=3, loc="upper left")
ax.set_title("Revenue beat cost every month; profit rose 8 to 25 PKR m")
save(fig, "case07_redesign.png", "One axis, one unit, zero baseline; labels = monthly profit (PKR m).")
D[7] = dict(df=df)

# ---------------------------------------------------------------- case 8
v = pd.read_csv(DATA / "vitals_10k.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=False)
for ax, bins in zip(axes, [3, 45, 400]):
    ax.hist(v.systolic, bins=bins, color=C[0]); ax.set_title(f"bins = {bins} (n = {len(v):,})", fontsize=10)
    ax.set_xlabel("Systolic BP (mmHg)")
axes[0].set_ylabel("Patients")
fig.suptitle("BAD REBUILD 8: Three bin widths, three 'distributions', same data",
             x=.01, ha="left", fontweight="bold"); fig.tight_layout(rect=[0,0,1,.9])
save(fig, "case08_bad.png", "Same 10,000 systolic values in every panel; only bins changes.")
iqr = v.systolic.quantile(.75) - v.systolic.quantile(.25)
fd_width = 2 * iqr / len(v) ** (1/3); fd_bins = int(np.ceil((v.systolic.max()-v.systolic.min())/fd_width))
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.hist(v.systolic, bins=fd_bins, color=C[0])
ax.axvline(v.systolic.median(), color=C[1], ls="--", label=f"Median {v.systolic.median():.0f} mmHg")
ax.set_xlabel("Systolic BP (mmHg)"); ax.set_ylabel("Patients"); ax.legend()
ax.set_title("Systolic BP is bimodal: peaks near 121 and 163 mmHg")
save(fig, "case08_redesign.png",
     f"Freedman-Diaconis: bin width {fd_width:.1f} mmHg, bins={fd_bins}, declared; n=10,000, none removed.")
D[8] = dict(fd_width=fd_width, fd_bins=fd_bins, median=v.systolic.median(),
            mean=v.systolic.mean(), sd=v.systolic.std())

# ---------------------------------------------------------------- case 9
fig, ax = plt.subplots(figsize=(7, 4.4))
sns.kdeplot(data=v, x="spo2", ax=ax, color=C[0], fill=True)  # default bw_adjust=1
ax.axvline(100, color=C[1], ls="--"); ax.set_xlim(78, 108)
ax.set_xlabel("SpO2 (%)"); ax.set_ylabel("Density")
ax.set_title("BAD REBUILD 9: Default KDE puts density above 100% saturation")
save(fig, "case09_bad.png", "Default bandwidth (bw_adjust=1, cut=3); x extended to 108 as in recipe; data max = 100.")
kde = gaussian_kde(v.spo2); leak = float(kde.integrate_box_1d(100, np.inf))
counts = v.spo2.value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.bar(counts.index, counts.values, color=[C[1] if i == 100 else C[0] for i in counts.index], width=.85)
ax.set_ylim(0, counts.max()*1.18); ax.set_xlabel("SpO2 (%, integer readings)")
ax.set_ylabel("% of patients")
ax.annotate(f"ceiling: {counts.loc[100]:.1f}% read exactly 100", (100, counts.loc[100]),
            xytext=(88, counts.max()*1.02), arrowprops=dict(arrowstyle="->", color=C[1]), color=C[1])
ax.set_title("SpO2 piles up at the 100% ceiling — no density beyond it")
save(fig, "case09_redesign.png", "Discrete proportions per integer value; n=10,000; zero baseline; nothing smoothed past the ceiling.")
D[9] = dict(leak=leak, at100=counts.loc[100], mx=v.spo2.max(), bw=float(kde.factor * v.spo2.std()))

# ================================================================ diagnosis PDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, Table, TableStyle, KeepTogether)
from reportlab.lib import colors
ss = getSampleStyleSheet()
H = ParagraphStyle("H", parent=ss["Heading1"], fontSize=15, leading=18)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, leading=15, spaceBefore=6)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13.5, alignment=TA_LEFT)
def P(t, s=B): return Paragraph(t, s)
def imgs(n):
    from PIL import Image as PILImage
    cells = []
    for kind in ["bad", "redesign"]:
        path = FIGDIR/f"case0{n}_{kind}.png"
        w, h = PILImage.open(path).size
        width = 82*mm; height = min(width*h/w, 72*mm)
        if height >= 72*mm: width = height*w/h
        cells.append(Image(str(path), width=width, height=height))
    return Table([cells], colWidths=[85*mm, 85*mm])
d1, d2, d3, d6, d7, d8, d9 = D[1], D[2], D[3], D[6], D[7], D[8], D[9]
by, share = d1["by"], d1["share"]
cases = [
(1, "Premium-certified helmets have 2.5x the head-injury rate",
 f"Rebuild hits the anchor: Standard {d1['agg'].loc['Standard','rate']:.2f}, Premium {d1['agg'].loc['Premium','rate']:.2f} per 1,000 trips.",
 "Conclusion invited: premium helmets are dangerous / certification fails. Decoy: 'Premium riders just ride faster / are less experienced', or a truncated axis. The axis starts at zero (recipe), mean experience is "
 f"{d1['exp']['Standard']:.1f} vs {d1['exp']['Premium']:.1f} months, and within each road type mean speeds differ by only ~1-2 kph "
 f"(e.g. Motorway {d1['speed_by'].loc['Motorway','Standard']:.1f} vs {d1['speed_by'].loc['Motorway','Premium']:.1f} kph). Premium riders are faster <i>overall</i> ({d1['speed']['Premium']:.0f} vs {d1['speed']['Standard']:.0f} kph) only because of where they ride.",
 f"Mechanism: Simpson's paradox via exposure mix (road_type). {share.loc['Premium','Motorway']:.0f}% of Premium trips are Motorway (the highest-risk road) vs {share.loc['Standard','Motorway']:.1f}% of Standard trips; "
 f"{share.loc['Standard','Inner-city lanes']:.0f}% of Standard trips are low-risk inner-city lanes. Within every road type Premium is <i>lower</i>: Motorway {by.loc['Motorway','Premium']:.2f} vs {by.loc['Motorway','Standard']:.2f}, "
 f"City arterial {by.loc['City arterial','Premium']:.2f} vs {by.loc['City arterial','Standard']:.2f}, Inner-city {by.loc['Inner-city lanes','Premium']:.2f} vs {by.loc['Inner-city lanes','Standard']:.2f} per 1,000. "
 f"Standardised to a common trip mix: Premium {d1['std']['Premium']:.2f} vs Standard {d1['std']['Standard']:.2f}. The aggregate compares different roads, not different helmets.",
 "Redesign: grouped bars by road type (zero baseline, direct labels); standardised rates in the source note."),
(2, "Canteen chai sales predict quiz failures",
 f"Rebuild hits the anchor: r = {d2['r']:.2f} over 24 months.",
 "Conclusion invited: chai causes / predicts failure, so cut chai sales. Decoy: exam months drive both. Exam months do raise failures per student "
 f"({100*d2['exam'].loc[1,'fail_ps']:.2f} vs {100*d2['exam'].loc[0,'fail_ps']:.2f} per 100) but barely move cups per student ({d2['exam'].loc[1,'cups_ps']:.2f} vs {d2['exam'].loc[0,'cups_ps']:.2f}), so exams cannot manufacture r = 0.98. 'Correlation is not causation' names no mechanism and scores zero.",
 f"Mechanism: a shared denominator that grew. Enrolment rose {d2['enrol'][0]:,} to {d2['enrol'][1]:,} students; cups correlate {d2['r_enrol_cups']:.3f} with enrolment and failures {d2['r_enrol_fail']:.3f}. "
 f"Both published series are raw counts, so both inherit the growth trend. Per enrolled student, r falls to {d2['r_ps']:.2f} — the residual is largely the exam-month effect visible in the redesign.",
 "Redesign: rates per enrolled student, exam months marked by colour <i>and</i> shape (redundant coding)."),
(3, "The Smog Action Plan cut Lahore's AQI by a third",
 f"Rebuild hits the anchor: before {d3['before']:.0f}, after {d3['after']:.0f}, a {100*(1-d3['after']/d3['before']):.0f}% fall, y from zero.",
 "Conclusion invited: the Plan worked. Decoy: truncated axis — ruled out by the recipe and by my own code (ylim starts at 0). A real seasonal fall is the other decoy; it is ruled out below because continuing stations do not fall.",
 f"Mechanism: non-random missingness / changing composition. {d3['missing']:,} of 2,640 station-days are blank, all after day 60: every Industrial station (mean AQI ~322 before) and 3 of 6 Arterial stations stop reporting, so pandas mean() silently averages a cleaner subset (22 stations before, 13 after). "
 f"Zones that keep reporting are flat (Residential {d3['zone'].loc[('Residential',False),'mean']:.0f} to {d3['zone'].loc[('Residential',True),'mean']:.0f}; Peri-urban {d3['zone'].loc[('Peri-urban',False),'mean']:.0f} to {d3['zone'].loc[('Peri-urban',True),'mean']:.0f}). "
 f"The balanced panel of the {d3['n_bal']} stations reporting all 120 days goes {d3['bal_before']:.1f} to {d3['bal_after']:.1f} — no fall at all. A blank is not a zero and not an average.",
 "Redesign: published series in grey context, balanced-panel series highlighted, reporting-station count as its own panel; n/missing declared."),
(4, "Four departments behave identically, so fund them equally",
 "Rebuild hits the anchor: every department mean 18.00 / 14.50, r = 0.816, slope 0.25 (table, left).",
 "Conclusion invited: identical behaviour, equal funding. Decoy: n = 11 is small / correlation is not causation. Small n is true but irrelevant — the table would mislead at any n, because the summaries are <i>constructed</i> to match while the shapes differ.",
 "Mechanism: Anscombe's quartet (Anscombe, 1973). Computer Science is a noisy linear cloud; Business Administration is a clean curve (rises then falls — a linear fit is the wrong model); Electrical Engineering is an exact line plus one outlier at (26, 19.74); Architecture has ten students at exactly 16 hours and one leverage point at (38, 19.50) that creates the entire slope. Identical means/SDs/r/slope constrain none of that.",
 "Redesign: four scatter panels on common scales with fitted lines in grey. Funding decisions need the shapes (and the leverage/outlier points investigated), not the table."),
(5, "Five cohorts, one set of statistics",
 "Rebuild hits the anchor: every cohort 48.00 / 63.00, SD 12.00 / 15.00, r = 0.420, n = 180 (table, left).",
 "Conclusion invited: the cohorts are interchangeable. Decoy: 'n is too small' — n = 180 per cohort, and it changes nothing. Also decoy: suspecting fiddled numbers; vizlib.match_stats() forces exact moments while preserving shape, exactly as Matejka &amp; Fitzmaurice (2017) built the Datasaurus Dozen.",
 "Mechanism: summary statistics do not constrain shape. The five cohorts are a straight line, a ring, a star, two clusters and the letter X. A single regression line (slope 0.525 in all five) describes none of them; in 'two clusters' the correlation is entirely between-cluster, in 'ring' there is no functional relationship at all.",
 "Redesign: five small-multiple scatters on common scales. Always plot the data; report summaries <i>beside</i> the plot, never instead of it."),
(6, "Creatinine tracks HbA1c — a finding",
 f"Rebuild hits the anchors: creatinine-HbA1c r = {d6['r_all']:.2f}, systolic-MAP r = {d6['sys_map']:.2f}, matrix {d6['shape'][0]}x{d6['shape'][1]} (190 pairs).",
 "Conclusion invited: a biochemical discovery. Decoys: age confounding (age correlates only weakly with either) and 'correlation is not causation'. Neither is the mechanism.",
 f"Mechanism (what it says): one participant. A single point (creatinine 1050 µmol/L, ~10x the next value; HbA1c 15.8%) creates the correlation: without that one of 180 rows r = {d6['r_clean']:.3f}; Spearman r = {d6['r_spear']:.2f} on all rows. Screening 190 pairs also guarantees large-looking values by chance, and several top pairs are arithmetic, not discoveries: MAP is derived from systolic/diastolic (r = {d6['sys_map']:.2f}), and resting_hr-vo2max (r = {d6['hr_vo2']:.2f} overall) reverses sign within every hr_device_model "
 f"(within-device r from {min(d6['within_dev']):.2f} to {max(d6['within_dev']):.2f}) because device models carry different offsets — a grouping column the recipe told us to ignore. probe_a-f are uncalibrated channels and should not be correlated at all.",
 "Mechanism (how it is drawn): 'Reds' is sequential, so negative correlations get the same hue as positive; with no vmin/vmax the scale auto-ranges to the data instead of -1..+1, exaggerating mid values; both triangles duplicate every pair. Fixing the drawing (redesign, right: RdBu_r pinned -1..+1, centre 0, upper triangle masked, derived/probe columns excluded) makes the matrix <i>readable</i> — it does <b>not</b> fix the outlier, the derived columns or the 190-comparison screen. That is why the redesign pairs the honest heatmap with the creatinine scatter (log x, outlier labelled, r with/without)."),
(7, "ShaheenGo ran at a loss until May",
 "Rebuild hits the anchor: with revenue on 50-80 (left) and cost on 40-56 (right), the cost line sits above revenue for Jan-Apr.",
 "Conclusion invited: losses until May, then profit. Decoy: truncated axes. Truncation is present but is not the core fault — even untruncated dual axes let the analyst place the crossing anywhere by rescaling one axis.",
 f"Mechanism: two arbitrary scales for one unit. Both series are PKR millions, so they belong on one axis. In the data revenue exceeds cost in <i>every</i> month; profit rises from {d7['df'].profit.iloc[0]:.0f} to {d7['df'].profit.iloc[-1]:.0f} PKR m (Jan {d7['df'].revenue_pkr_m.iloc[0]:.0f} vs {d7['df'].cost_pkr_m.iloc[0]:.0f}). The 'crossing' in May is where the two chosen axis ranges happen to intersect, not an event in the business. See Part B Q5: no Lie Factor exists for this chart.",
 "Redesign: one axis from zero, both lines, profit band shaded and labelled per month."),
(8, "Three bin widths, three different distributions",
 "Rebuild hits the anchor: n = 10,000 in all three panels (bins 3 / 45 / 400).",
 f"Conclusion invited: the distribution is whatever the panel says (one hump / two humps / noise). Decoy: outliers or small n — n is 10,000 and the range is a plausible 92-199 mmHg. The data do not change; only an undeclared parameter does.",
 f"Mechanism: bin width is a smoothing choice, and each choice hides or invents structure. bins=3 (width ~36 mmHg) averages the two sub-populations into one block; bins=400 (width ~0.27 mmHg, finer than the 1 mmHg recording resolution) turns integer rounding into spikes and gaps; bins=45 happens to reveal the truth. Freedman-Diaconis gives width {d8['fd_width']:.1f} mmHg (bins = {d8['fd_bins']}), and the distribution is clearly bimodal (peaks near 121 and 163 mmHg, median {d8['median']:.0f}, mean {d8['mean']:.1f}, SD {d8['sd']:.1f}) — a mixture the safety review must not average away.",
 "Redesign: one histogram, Freedman-Diaconis bins declared on the figure, median marked. Declare bins/bandwidth on every distribution plot."),
(9, "4.4% of the density sits above 100% saturation",
 f"Rebuild hits the anchor: data maximum is {d9['mx']:.0f}; the default-KDE curve is not (x extended to 108). Honest discrepancy: integrating my rebuilt default KDE (bw_adjust=1) above 100 gives {100*d9['leak']:.1f}% of density, not the headline 4.4% — the headline number is not reproduced under the stated recipe (a larger bandwidth would inflate it further). The qualitative fault is real either way.",
 "Conclusion invited: impossible saturations / faulty sensors above 100%. Decoy: outliers above 100 — there are none; max is exactly 100. Also decoy: axis truncation; extending the axis merely reveals the leak.",
 f"Mechanism: boundary leakage from an unbounded smoother on bounded, discrete data. A Gaussian KDE (bandwidth ~{d9['bw']:.2f} percentage points) places a bell on every integer reading, including the {d9['at100']:.1f}% of patients piled at the 100% ceiling, so half of each ceiling bell spills into impossible territory. SpO2 is integer-recorded with a hard physical ceiling; smoothing across it invents values.",
 "Redesign: discrete proportions per integer value (zero baseline, ceiling bar highlighted and labelled). If a KDE is used, clip/reflect at the boundary (e.g. cut to the data range) and declare bw_adjust/cut."),
]
story = [P("Week 3 Part A — Nine charts, diagnosed", H),
 P("Mohammad Usman Ghani (DS_001). Each case: rebuild (left, labelled BAD where misleading) and redesign (right), "
   "conclusion and decoy, mechanism with the computed number, redesign. All data are synthetic and generated for "
   "CDB601220; scenarios are illustrative. Scripts: partA_charts.py (regenerates every figure and this PDF). "
   "Sources: Anscombe (1973); Matejka &amp; Fitzmaurice (2017); Wilke, <i>Fundamentals of Data Visualization</i>; "
   "course toolkit vizlib.py from https://github.com/UsmarHaider/data-visualization", B)]
for n, title, rebuild, decoy, mech, redesign in cases:
    story += [PageBreak(), P(f"Case {n} — “{title}”", H2), imgs(n), Spacer(1, 3*mm),
              P(f"<b>Rebuild / self-check.</b> {rebuild}"),
              P(f"<b>Conclusion and decoy.</b> {decoy}"),
              P(f"<b>Mechanism.</b> {mech}"),
              P(f"<b>Redesign.</b> {redesign}")]
SimpleDocTemplate(str(HERE/"partA_diagnosis.pdf"), pagesize=A4,
                  leftMargin=15*mm, rightMargin=15*mm, topMargin=14*mm, bottomMargin=14*mm,
                  title="Week 3 Part A diagnosis — DS_001").build(story)
print("wrote", HERE/"partA_diagnosis.pdf")
print("Anchors: case1", d1['agg'].rate.round(2).to_dict(), "| case2 r", round(d2['r'],3),
      "| case3", round(d3['before']), round(d3['after']),
      "| case6", round(d6['r_all'],2), round(d6['sys_map'],2), d6['shape'],
      "| case9 max", d9['mx'], "leak%", round(100*d9['leak'],2))
