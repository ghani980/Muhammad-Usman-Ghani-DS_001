# Week 7 — dashboard — Mohammad Usman Ghani (DS_001)
All data is synthetic, generated for CDB601220; no real place or operator.
Install (Python 3.12 used): `pip install -r requirements.txt`
Raw data is read from `$DV_DATA_DIR/week7/assignments/data`, else `./data`, else `../../source/week7/assignments/data`; it is not re-committed here.
1. `python partA_process.py` — audits raw files; writes `clean/`, `partA_audit.txt`, `partA_decisions.md`.
2. `python partB_charts.py` — writes `partB_1.png` .. `partB_4.png` (300 dpi).
3. `python partC_interactive.py` — headless brush test + reset; writes `partC_default.png` (`--interactive` opens a window).
4. `python partD_screen.py` — writes `partD_screen.png` (300 dpi); read with `partE_note.md`.
5. Bonus: `python partF_cvd.py` — writes `partF_cvd_screen.png`; see `partF_note.md` (five-reader half not claimed).
`vizlib.py`/`tslib.py`/`geolib.py`/`dashlib.py` are copied course toolkits (attribution header in each); scripts write outputs next to themselves from any working directory.
