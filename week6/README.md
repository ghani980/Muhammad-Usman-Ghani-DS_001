# Week 6 — integration checkpoint — Mohammad Usman Ghani (DS_001)
All data is synthetic, generated for CDB601220; no real place or operator.
Install (Python 3.12 used): `pip install -r requirements.txt`
Raw data is read from `$DV_DATA_DIR/week6/assignments/data`, else `./data`, else `../../source/week6/assignments/data`; it is not re-committed here.
1. `python selfcheck.py` — confirms toolkits/data load; writes `_selfcheck.png`.
2. `python partA_process.py` — audits raw files; writes `clean/`, `partA_audit.txt`, `partA_decisions.md`.
3. `python partB_charts.py` — writes `partB_1.png`, `partB_2.png`, `partB_3.png` (300 dpi).
4. `python partC_figure.py` — writes `partC_figure.png` (300 dpi); read with `partC_note.md`.
5. Bonus: `python partD_interactive.py` — writes `partD_interactive.html`; see `partD_note.md`.
`vizlib.py`/`tslib.py`/`geolib.py` are copied course toolkits (attribution header in each); scripts write outputs next to themselves from any working directory.
