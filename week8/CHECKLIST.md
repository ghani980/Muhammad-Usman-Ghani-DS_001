# Week 8 checklist — Mohammad Usman Ghani (DS_001)

All data synthetic, generated for CDB601220. Scripts run in README order
from a foreign working directory; outputs regenerate (incl. `clean/`).

## Setup & hygiene
- [x] `README.md` exactly ten lines; `requirements.txt` with versions used
- [x] Seed 0 stated in every script; deterministic except stated CV folds
- [x] No absolute paths; data via `$DV_DATA_DIR/week8/assignments/data`,
      `./data`, or `../../source/week8/assignments/data`; failure message
      names https://github.com/UsmarHaider/data-visualization
- [x] Raw `data/` not re-committed; cleaned data written only by script
- [x] Toolkits copied with attribution: `vizlib.py`, `geolib.py`,
      `edalib.py` (dashlib read, not needed by any figure — not copied)

## Task A — process
- [x] `partA_process.py` audits 3 CSVs + GeoJSON: dtypes, keys, duplicates,
      codes, blanks+mechanism, impossible values, join misses, derived,
      near-constant, denominator ranges (`partA_audit.txt`, also printed)
- [x] `partA_decisions.md`: what / detected / rule / rows-columns affected
- [x] Anchors: 9,300x48, 9,000 patients, 240 exact dup, 60 conflicting
      keys, 14 text/34 numeric, sex 8 / smoking 12 / district_name 62
      spellings, codes and blanks as brief, joins 8,600 -> 9,300,
      lab 39->38, machines 6->4, district 25->24, population 57,857,000,
      clean sex F 4,604/M 4,396, smoking 5,221/2,062/1,717,
      prevalence 0.2590 (2,331/9,000)

## Task B — statistics
- [x] `partB_stats.csv`: 25 usable measured columns, n/missing/mean/median/
      mode/sd/IQR/min/max/skew/kurtosis/cv/quote + centre advice per column
- [x] Mechanism for every blank column with d; HbA1c not MCAR (glucose)
- [x] Imputation priced: complete 6.650/0.796/+0.909, mean 6.650/0.674/
      +0.758, median 6.653/0.674/+0.755, regression 6.485/0.786/+0.934
      vs audit 6.48/0.81; decision + hole-filled ethics in
      `partB_imputation.md`

## Task C — explore
- [x] Fig 1 distribution (CRP hist 2 bin widths + box, fences 520/161;
      age-band prevalence), Fig 2 reversal drawn (pooled +0.25, within
      -0.73..-0.75, n=8,570 declared), Fig 3 heatmap (24 core, derived
      off, |r|<0.30 masked, un-imputed), Fig 4 rate map (denominator in
      legend, Jenks breaks printed, count counterfactual D17/D09/D24 vs
      rate D04/D07/D01, zero overlap)
- [x] Finding titles, decision captions, zero bar baselines, no dual
      axes, no rainbow, CVD-checked palette + markers/labels, source
      notes, 300 dpi, fig/ax only

## Task D — reduce
- [x] `partD_pca_byhand.md`: ten steps with arithmetic; S=[[1,.9],[.9,1]],
      lambda 1.9/0.1, scores and EVR 0.95/0.05 exact; oracle agreement
      edalib + sklearn within 1e-8 (printed by script)
- [x] D2 memo refuted: unstandardised PC1 99.997% = income (99.9968% of
      raw variance); standardised 31-col PC1 17.13% (brief 17.15%, see
      flags), glucose twins +0.381 each
- [x] D3 scree with elbow k=4 chosen on figure vs 95% k=19; loadings
      PC1-PC4 with five-word names; score scatter captioned, not over-read
- [x] Scree 17.9/14.0/12.2/8.6/4.9...; k80=12, k90=17, k95=19

## Task E — honest number
- [x] After-column: meds alone 0.9686, core 0.8706, core+meds 0.9753
      (AUC 0.9938), baseline 0.7410 beside every accuracy
- [x] Selection vs extraction table (SelectKBest 0.8709, LDA-1 0.8703,
      PCA k=4 0.8539, k=19 0.8684); VT unit trap; recommendation stated
- [x] Leak: honest 0.5275, leaked 0.6610, gap +0.1335, chance 0.5250;
      fully-honest (imputer inside) 0.5290; full-n gap +0.0278;
      three required sentences + own Parts A-D pipeline paragraph
- [x] t-SNE not used for any claim; four warnings with PCA fidelity
      number (+0.687, sample stated) in note

## Task F — bonus F2 (break your own PCA)
- [x] Imputation / standardising / derived twins / extreme-row variants
      with k, PC1%, top-3 loadings (`partF_note.md`, `partF_figure.png`);
      standardising moves the answer most

## Flagged brief discrepancies (investigated, not matched silently)
- [ ] Age-band prevalence anchor reproduces only on the filed band, which
      disagrees with age on 159 rows; corrected prevalence shown in Fig 1
- [ ] Date anchor 194 = 179 silently moved + 15 day==month unchanged
- [ ] Negative hdl/vitd/ldl set missing per dictionary: vitd mean 20.98
      (brief 20.94 code-only), r(chol,ldl) 0.9652 (brief 0.9655),
      standardised 31-col PC1 17.13% (brief 17.15%)
- [ ] VarianceThreshold anchor mixes 31-col and 32-col (with consent)
      sets; both computed in Part E
- [ ] `geolib.corr_chain` fails on read-only corr arrays (pandas 3 /
      numpy 2); algorithm reimplemented in Part C, toolkit left unchanged
- [ ] Consent_flag=0 (6 rows) kept in registry per brief's 9,000-row
      anchors, with research-exclusion sensitivity reported (Parts A, E)
