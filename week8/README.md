# Week 8 — wide file: preprocessing, EDA, dimensionality reduction — Mohammad Usman Ghani (DS_001)
All data is synthetic, generated for CDB601220; fictional federation, no real patients or places.
Install (Python 3.12 used): `pip install -r requirements.txt`
Raw data is read from `$DV_DATA_DIR/week8/assignments/data`, else `./data`, else `../../source/week8/assignments/data`; it is not re-committed here.
1. `python partA_process.py` — audits raw files; writes `clean/`, `partA_audit.txt`, `partA_decisions.md`.
2. `python partB_stats.py` — writes `partB_stats.csv`, `partB_imputation.md` (mechanism + imputation priced).
3. `python partC_figures.py` — writes `partC_1.png` .. `partC_4.png` (300 dpi; reversal and rate map drawn).
4. `python partD_pca.py` — writes `partD_pca_byhand.md`, `partD_scree.png`, `partD_scores.png`, `partD_loadings.md`.
5. `python partE_reduce.py` — writes `partE_note.md` (after-column, selection vs extraction, leak measured).
6. Bonus F2: `python partF_break_pca.py` — writes `partF_figure.png`, `partF_note.md`. Toolkits `vizlib/geolib/edalib.py` are copied course code (attribution in each); scripts write outputs next to themselves from any cwd, seed 0 throughout.
