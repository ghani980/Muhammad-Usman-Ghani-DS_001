# Week 3 checklist — Mohammad Usman Ghani (DS_001)

All data synthetic, generated for CDB601220. Source (read-only, not copied):
https://github.com/UsmarHaider/data-visualization — scripts resolve data from
`$DV_DATA_DIR/week3/assignments/data`, `./data`, or
`../../source/week3/assignments/data` relative to this folder, and fail naming
the source repo if absent. `vizlib.py` copied here with attribution comment so
scripts run standalone. Every script was run end-to-end from a different cwd
with the project venv; outputs regenerate beside the script. All PNGs verified
300 dpi; `partE_justification.pdf` verified exactly 1 page;
`partA_diagnosis.pdf` 10 pages (cover + 9 cases).

| Part | Deliverable(s) | Status |
|---|---|---|
| A case 1 Helmets (Simpson) | `partA_charts.py`, `partA_figures/case01_bad.png`, `case01_redesign.png`, diagnosis p.2 | ✅ anchor 2.15 / 5.40 |
| A case 2 Chai (denominator) | `case02_bad/redesign.png`, diagnosis p.3 | ✅ anchor r = 0.98 |
| A case 3 AQI (missing stations) | `case03_bad/redesign.png`, diagnosis p.4 | ✅ anchor 202 → 137 (−32%) |
| A case 4 Quartet | `case04_bad/redesign.png`, diagnosis p.5 | ✅ anchor 18.00 / 14.50, r = 0.816 |
| A case 5 Same stats | `case05_bad/redesign.png`, diagnosis p.6 | ✅ anchor 48/63, SD 12/15, r = 0.420 |
| A case 6 Sensor matrix | `case06_bad/redesign.png`, diagnosis p.7 | ✅ anchors r = 0.77, 0.96, 20×20; drawing + content faults separated |
| A case 7 Dual axis | `case07_bad/redesign.png`, diagnosis p.8 | ✅ cost above revenue Jan–Apr in BAD rebuild only |
| A case 8 Bin widths | `case08_bad/redesign.png`, diagnosis p.9 | ✅ n = 10,000 all panels |
| A case 9 KDE ceiling | `case09_bad/redesign.png`, diagnosis p.10 | ✅ data max 100; ⚠️ headline 4.4% not reproduced — rebuilt default KDE leaks 1.6% above 100 (stated in diagnosis) |
| A overall | `partA_charts.py` (rebuilds 9 + 9 redesigns, builds PDF), `partA_diagnosis.pdf` | ✅ |
| B Lie Factor Q1–Q5 | `partB_lie_factor.py`, `partB_output.txt` | ✅ A 75.00, B 2.50, C 1.00 honest, D 0.25, E 5.00; F has no LF (explained) |
| C Palette Q1–Q4 | `partC_palette.py`, `partC_palette.png` (before/after swatches) | ✅ tab10 worst ΔE 0.7 protan / 4.1 deutan; course+4th worst ΔE 7.5 deutan |
| D Clinical figure | `partD_figure.py`, `partD_figure.png` (2×2, 300 dpi), `partD_appendix_no_exclusion.png` (ethics appendix) | ✅ ward/date/BMI/HR/MAP/LOS/risk handled; wide LOS melted + counts verified |
| E Justification | `partE_justification.pdf` (built by `partD_figure.py`) | ✅ exactly 1 page; ethics clause + symmetry test included |
| Bonus pop-out | `popout_experiment.py`, `popout_panels.png` (4 panels incl. size-only, colour+shape), `popout_recording_template.csv`, `popout_chart_template.png`, `PENDING_HUMAN_READER.md` | ⏳ PENDING — stimulus/template ready; needs 5 human timings, none invented |
| Toolkit | `vizlib.py` (copied, attribution comment) | ✅ |

Rules honoured: fig/ax API throughout; finding titles; zero bar baselines;
dual axis only in the labelled BAD rebuild (case 7); colour-blind-safe palette
with grey context and redundant shape+colour; n/missing/parameters declared on
figures; savefig before show; no `data/` copied into output.
