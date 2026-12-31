# Week 6 checklist — Mohammad Usman Ghani (DS_001)

Synthetic data generated for CDB601220. Status as submitted; every script
was run end-to-end in README order from a different working directory and
regenerated its outputs next to itself.

## Setup & hygiene (5)

| Requirement | File(s) | Status |
|---|---|---|
| Hand-in structure and names as specified | this folder | Done |
| Scripts run from a clean checkout, no machine paths | all `*.py` (data via `$DV_DATA_DIR/week6/assignments/data`, `./data`, or `../../source/week6/assignments/data`; clear failure naming the course repo) | Done |
| Libraries and versions | `requirements.txt` | Done |
| README, ten lines, run order | `README.md` (exactly 10 lines) | Done |
| Cleaned data written by script; raw unmodified, not re-committed | `partA_process.py` -> `clean/`; no `data/` in this folder | Done |
| Toolkits copied with attribution | `vizlib.py`, `tslib.py`, `geolib.py` (header in each); `selfcheck.py` adapted likewise | Done |

## Task A — process (5)

| Requirement | File(s) | Status |
|---|---|---|
| One script raw -> audit -> `clean/` | `partA_process.py`, `clean/district_grid_clean.csv` (24), `clean/grid_daily_clean.csv` (3,046), `clean/generation_mix_clean.csv` (144 parts), `clean/generation_monthly_totals.csv` (18) | Done |
| Printed audit: dtypes, key uniqueness, duplicate keys, calendar gaps (`tslib.audit_index` per zone), sentinels, join misses, denominator ranges | `partA_audit.txt` (printed and written by the script) | Done |
| Eleven defect kinds found and fixed (4 register, 6 daily, 1 generation) | `partA_decisions.md` rows 1-11 (+ row 12 partial-month handling) | Done |
| Decisions table: what / how detected / rule / rows affected | `partA_decisions.md` (generated with computed counts) | Done |
| Brief anchors reproduced | `partA_audit.txt` confirmations: 24 districts, 57,857,000 / 8,908,512, 5.70-7.36 persons/household, electrification 66.6-90.3 with 3 missing, 22/24 durations 77-214 min, 388,879 interruptions, 3,046 zone-days, 128 never reported, 46 sentinel peaks, 1 meter fall, 144 parts within 2 MWh, 200.0% if all rows summed, 24/0 join | Done, one flag below |
| P1 June 2026 energy anchor | Brief: 1,200,239 MWh. End-of-day attribution (per data dictionary) gives 1,199,207 MWh; 1,200,239 is reproduced exactly by start-date/forward-difference attribution. Flagged in `partA_audit.txt` and `partA_decisions.md`, not fudged; summed counter 574,845,315 MWh (479x) matches | Flagged honestly |

## Task B — three charts, three questions (5)

| Chart | Kind / data | File | Status |
|---|---|---|---|
| July peak load 1.7x January, all zones together | Trend / `grid_daily` monthly mean daily peak indexed Apr 2025=100, complete months, sentinel + gaps declared | `partB_1.png` | Done |
| Solar 4.1% -> 7.9% of mix while total fell 5.0% | Composition / `generation_mix` 100% stacked shares of 8 exclusive parts + solar line on same axis; total direction declared | `partB_2.png` | Done |
| Poorer districts get worse supply, r = -0.71 | Relationship / register income vs rate per 1,000 households, bubble area = households with size legend | `partB_3.png` | Done |
| Craft: finding titles, zero bar baseline, no second axis, colour-blind-safe palette (CVD check in audit; 4th hue only with direct labels), grey context, source + decision caption + n/missing on each, 300 dpi, `ax` methods | `partB_charts.py` | Done |

## Task C — board figure (5)

| Requirement | File(s) | Status |
|---|---|---|
| One figure, script, 300 dpi, source note | `partC_figure.py`, `partC_figure.png` | Done |
| Normalized, denominator in words in legend/axis | Interruptions per 1,000 households (legend + bar axis) | Done |
| Message in one sentence + named reader | `partC_note.md` (half page) | Done |
| Parameters with reasons: denominator, Jenks breaks (printed, GVF), Blues scheme, equal-area projection, bar panel vs map ink | `partC_note.md`, figure note | Done |
| Counterfactual raw-count districts + ethics (who loses: D12/D11; D13 on both lists and why) | `partC_note.md` | Done |
| Suppression rule/count | None suppressed/merged; funnel ±1.5 per 1,000 at smallest district, stated in note | Done |
| Anchors: r +0.991 / +0.175, top-3 count D17/D13/D24, top-3 rate D12/D11/D13, pooled 43.7, top-5 districts 12.6% land / 59.9% people | `partA_audit.txt`, `partC_note.md` | Done |

## Task D — bonus (5, reported separately)

| Requirement | File(s) | Status |
|---|---|---|
| D1 interactive rebuild of a Task B chart in Plotly (hover, zone filter, zoom) | `partD_interactive.py`, `partD_interactive.html` (self-contained) | Done |
| One sentence what interaction adds + one what it lets reader do that I would rather they did not | `partD_note.md` | Done |

## Gaps

- The single P1 June 2026 anchor discrepancy above (0.09%, one-day
  attribution); everything else matches the brief's numbers exactly.
- No reader experiment exists in this task, so nothing human-subject was
  invented or left pending.
