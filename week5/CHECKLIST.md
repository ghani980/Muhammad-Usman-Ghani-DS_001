# Week 5 checklist — Mohammad Usman Ghani (DS_001)

Multivariate Data & Geospatial Visualization (L9–L10). All course data are
synthetic, generated for CDB601220; countries/districts/counties are
fictional. Source: https://github.com/UsmarHaider/data-visualization.
Scripts resolve data via `$DV_DATA_DIR/week5/assignments/data`, `./data`, or
`../../source/week5/assignments/data` (relative to the script), put the
script directory on `sys.path`, and write outputs next to themselves
regardless of working directory. All PNGs are 300 dpi (`vizlib.save_fig`).

**Overall status: DONE except the Part C reader run, which is
PENDING_HUMAN_READER (real readers required; none invented).**

## Toolkit copies

| File | Status | Notes |
|---|---|---|
| `vizlib.py` | DONE | Copied from course repo with attribution header; code unchanged below header |
| `geolib.py` | DONE | Copied from course repo with attribution header; code unchanged below header. Known issue: `geolib.corr_chain()` crashes in this environment (read-only corr matrix) and `geolib.pcp()` sets a truncating xlim; both worked around in my scripts and declared there |

## Part A — nine rebuilds + diagnoses (36 marks)

Script: `partA_charts.py` → `partA_figures/caseNN_bad.png` +
`caseNN_redesign.png` (18 figures, BAD rebuilds labelled) and
`partA_diagnosis.pdf` (10 pages: cover + one page per case, both figures,
conclusion+decoy, mechanism with number, redesign).

| Case | Mechanism | Files | Status |
|---|---|---|---|
| 1 | Area ∝ population² (`s=pop_m**2`) | `case01_bad.png`, `case01_redesign.png` | DONE — **anchor mismatch flagged**: brief says largest mark 589× area / 9 countries <1 pt²; computed 346,921× area (589× diameter) / 3 countries <1 pt² (9 under 2.0M). Brief conflates diameter with area |
| 2 | Raw-count choropleth = population map | `case02_bad.png`, `case02_redesign.png` | DONE — 30,564 cases, 57,857,000 pop, top-count D17/D13/D09, top-rate D19/D20/D21, overlap 0, r(cases,pop)=+0.986 |
| 3 | Min–max flattened by GDP outlier | `case03_bad.png`, `case03_redesign.png` | DONE — 58/60 below 0.10, median 0.017; redesign log-GDP (same chart, different decision) |
| 4 | PCP axis order separates related pair | `case04_bad.png`, `case04_redesign.png` | DONE — access/cases three apart in file order; greedy chain access→cases→urban→age→GDP, r=−0.799 |
| 5 | Five quantile classes over 7.2% spread | `case05_bad.png`, `case05_redesign.png` | DONE — rates 31.07–33.40, spread 7.2% of mean; redesign one class + strip plot |
| 6 | Small-denominator rate as hotspot | `case06_bad.png`, `case06_redesign.png` | DONE — pooled 8.72, U32 40.9 (4.7×) from 9 cases/22,000; redesign funnel + suppression rule |
| 7 | Correlation at wrong areal scale (MAUP) | `case07_bad.png`, `case07_redesign.png` | DONE — district r=−0.308; zone r=−0.889 (mean income) / −0.746 (pop-weighted), both reported |
| 8 | Land area read as people | `case08_bad.png`, `case08_redesign.png` | DONE — top-5 populous 12.6% land / 59.9% pop; redesign map + sorted bars |
| 9 | Radar enclosed area depends on axis order | `case09_bad.png`, `case09_redesign.png` | DONE — means 62.3/62.0, areas 9,933/9,433; A wins only 65% of 720 orders; redesign dumbbell |

## Part B — five decisions, computed (15 marks)

| Item | Files | Status |
|---|---|---|
| B1 size range sizes=(24,950), diameter ratio 6.29× | `partB_decisions.py`, `partB_output.txt` | DONE |
| B2 overplotting ×4 (alpha=0.08, hexbin gridsize=30, KDE Scott), cluster visibility + publish choice | `partB_overplotting.png` + output | DONE |
| B3 min–max/z-score/rank on gdp_pc + PCA (PC1 67.5%, PC2 16.2%, missing 16.3%) | output | DONE |
| B4 spherical vs degree area; north-4 share 10.51% vs 11.08%; Mercator inflation 1.112×→1.221× | output | DONE |
| B5 funnel: 1/40 outside (U32); min pop to distinguish 9 vs 18 ≈42,684 (funnel) / ≈248,783 (non-overlap) | `partB_funnel.png` + output | DONE |

## Part C — two-map activity (9 marks)

| Item | Files | Status |
|---|---|---|
| Map A crimes count / Map B crimes per 100,000 residents; same D01–D20 boundaries, five natural-break classes, same ramp, equal-area; D21–D24 omitted and stated; neutral titles to avoid priming | `partC_maps.py`, `partC_mapA.png`, `partC_mapB.png` | DONE — r=+0.935, top-count Dunmere/Pellbrook/Grimsby, top-rate Hollowfield/Netherby/Elmsworth, overlap 0, 7 counties move ≥3 places |
| Run on ≥5 real readers, A first then B, no revision | `partC_reader_results.csv` (blank template, 5 rows, correct columns), `PENDING_HUMAN_READER.md` (step-by-step protocol) | **PENDING_HUMAN_READER** — no results invented |
| Report mean overlap + what each map is a map of | `partC_maps.py --analyse` (handles blank template gracefully, prints PENDING) | **PENDING** on reader data; analysis code DONE |

## Part D — three health figures, 300 dpi (25 marks)

| Item | Files | Status |
|---|---|---|
| D1 bubble: log GDP × access, area=pop sizes=(24,950), hue+shape=region, size legend in real people, Aldonia kept+labelled, 4 direct labels | `partD_bubble.py`, `partD_bubble.png` | DONE |
| D2 PCP: rank scaling + greedy \|r\| order + grey/Fenwick brush, all declared on figure; two adjacent-axis relationships named | `partD_pcp.py`, `partD_pcp.png` | DONE |
| D3 choropleth: equal-area, join 24/24 (0 failures), cases per 100,000 residents in legend, 5 natural breaks printed (GVF 0.969), sequential ramp, full caption (units/source/date/projection/suppression=none), count back as proportional symbols + sorted bars | `partD_choropleth.py`, `partD_choropleth.png` | DONE — pooled 52.8/100k, top-rate D19/D20/D21 vs top-count D17/D13/D09 |

## Part E — one-page justification (15 marks)

| Item | Files | Status |
|---|---|---|
| Channels budget, PCP decisions + profile insight, spatial decisions, counterfactual/ethics incl. suppression rule and honest Part C pending statement | `partE_justification.pdf` (**exactly 1 page**, verified), generated by `partE_justification.py` | DONE |

## Part F — bonus normalized map (5 marks, separate)

| Item | Files | Status |
|---|---|---|
| Population-density choropleth (people/km²), 5 natural-break classes, equal-area, full caption, raw-count sentence | `partF_map.py`, `partF_map.png`, `partF_sources.md` | DONE as method demonstration — **uses the clearly-labelled public course dataset (synthetic, fictional), not independently sourced real data**; sourcing credit not claimed, stated on figure and in sources file. Extraction date 2026-12-31 for both data and boundaries |

## Verification

- Every script run end-to-end with the project venv Python from a
  different working directory (`/tmp`); outputs regenerated next to scripts.
- PNG dpi verified 300; `partE_justification.pdf` verified 1 page;
  `partA_diagnosis.pdf` 10 pages.
- All TASKS.md self-check anchors reproduced exactly except Case 1
  (flagged above) — see Part A table.
- No data files copied into `week5/`; no dual axes in redesigns; bars from
  zero; finding titles (except deliberately neutral Part C reader maps);
  n/missing/source on figures; synthetic CDB601220 disclaimer throughout.
