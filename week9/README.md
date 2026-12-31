# Week 9 — linear & logistic regression from scratch · Mohammad Usman Ghani (DS_001) · synthetic data for CDB601220
Data are not re-committed: scripts resolve $DV_DATA_DIR/week9/assignments/data, ./data, then ../../source/week9/assignments/data, else fail naming https://github.com/UsmarHaider/data-visualization
Install: pip install -r requirements.txt (scikit-learn is oracle-only in B6/D5/E2; mylib.py never imports it). Seed 9 wherever random.
Run in order from any working directory: python partA_design.py → writes partA_audit.txt, partA_rules.md
Then: python partB_linear.py → partB_solvers.csv, partB_convergence.png, partB_path.png, partB_byhand.md
Then: python partC_evaluate.py → partC_metrics.csv, partC_residuals.png, partC_signflip.png, partC_note.md
Then: python partD_logistic.py → partD_convergence.png, partD_coefficients.csv, partD_byhand.md
Then: python partE_honest.py → partE_confusion.png, partE_roc.png, partE_pr.png, partE_calibration.png, partE_threshold.png, partE_note.md
Bonus: python partF_ridge.py → partF_ridge.csv, partF_ridge.png, partF_note.md (ridge on the singular matrix, CV-chosen lambda)
Verify: python test_mylib.py (157 published-checkpoint checks; flagged non-reproducible digits are noted, not hidden) · see CHECKLIST.md
