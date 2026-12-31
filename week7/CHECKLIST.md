# Week 7 checklist — Mohammad Usman Ghani (DS_001)

All data synthetic, generated for CDB601220. Status as submitted; every
script was run in README order from a foreign working directory and outputs
regenerated (including `clean/`).

| Task | Requirement | File(s) | Status |
|---|---|---|---|
| Hygiene | Ten-line README with run order; requirements with versions | `README.md`, `requirements.txt` | Done |
| Hygiene | No re-committed `data/`; clean data script-written only | `clean/` (4 CSVs, written by `partA_process.py`) | Done |
| Hygiene | Copied toolkits with attribution | `vizlib.py`, `tslib.py`, `geolib.py`, `dashlib.py` | Done |
| A | One script: raw → audit → clean, no hand-edited CSV | `partA_process.py`, `clean/` | Done |
| A | Printed audit: dtypes, keys, duplicates, calendar gaps, impossible values, join misses, denominator ranges | `partA_audit.txt` | Done |
| A | Audit incl. `channel_conflicts()` (no conflicts) and `cvd_report()` | `partA_audit.txt` (final sections) | Done |
| A | 14 defect kinds found/fixed (5 register, 3 routes, 5 daily, 1 fare) | `partA_audit.txt`, `partA_decisions.md` | Done — all published anchors reproduce exactly |
| A | Decisions table: what / detected / rule / rows affected | `partA_decisions.md` (14 rows) | Done |
| B | Four charts, four question types, one time axis, one fare hierarchy, one normalized map | `partB_charts.py`, `partB_1.png` (trend), `partB_2.png` (hierarchy), `partB_3.png` (map), `partB_4.png` (relationship) | Done, 300 dpi |
| B | Finding titles, zero-baseline bars, no dual axes, CVD-safe + labels/shapes, decision caption + parameters + source on each | `partB_1.png` .. `partB_4.png` | Done |
| C | Interactive view from a script + static default PNG | `partC_interactive.py` (LinkedBrush, `--interactive`), `partC_default.png` | Done; headless `simulate()` test + reset in script |
| C | Contract: default, controls + way back, wrong conclusion prevented | `partC_contract.md` (half page) | Done — no district sum offered (3.096×) |
| D | One screen, 3–6 panels, headline finding + standfirst (period/unit/denominator) | `partD_screen.py`, `partD_screen.png` (5 panels) | Done, 300 dpi |
| D | Reversal beside headline; channel plan + CVD report in audit | `partD_screen.png`, `partA_audit.txt` | Done — within −1.10, mix +2.82, reversal=True |
| E | Half-page note: message, reader, parameters with reasons | `partE_note.md` | Done |
| E | Counterfactual (count vs rate top-3) + ethics + suppression statement | `partE_note.md` | Done — none suppressed |
| F | Bonus F2: CVD simulation of rendered screen | `partF_cvd.py`, `partF_cvd_screen.png`, `partF_note.md` | Partial — simulation done; five-reader audit **not** done (needs five real people; none invented) |
