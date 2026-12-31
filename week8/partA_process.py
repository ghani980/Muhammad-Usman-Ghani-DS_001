"""Week 8 Task A — audit three raw files + GeoJSON, clean, write clean/.

Mohammad Usman Ghani (DS_001). All data is synthetic, generated for
CDB601220; no real patients or places. Reads raw data only; writes
clean/*.csv, partA_audit.txt (also printed) and partA_decisions.md next
to this script, from any working directory.

Data resolution, in order: $DV_DATA_DIR/week8/assignments/data, ./data
(next to this script), ../../source/week8/assignments/data (relative to
this script). Fails clearly, naming the course repository, if none exists.
Seed: no randomness in this script (deterministic rules only).
"""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import edalib  # noqa: E402  (course toolkit, copied with attribution)
import geolib  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"
SEED = 0  # stated for hygiene; nothing here is random


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week8" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week8" / "assignments" / "data"]
    for c in candidates:
        if (c / "screening_panel.csv").exists():
            return c.resolve()
    raise SystemExit(
        "Raw Week 8 data not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + f". Set $DV_DATA_DIR or fetch data/ from {REPO_URL} "
          "(week8/assignments/data). Raw data is not re-committed here.")


def parse_visit_dates(s: pd.Series) -> pd.Series:
    """Explicit per-pattern formats: ISO yyyy-mm-dd, else dd/mm/yyyy.

    A single dayfirst=True mixed parse would also reinterpret the ISO
    rows, and a month-first parse silently moves 179 slash rows to a
    different day (15 more have day == month, so they survive unchanged).
    """
    s = s.astype(str)
    slash = s.str.contains("/", regex=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[slash] = pd.to_datetime(s[slash], format="%d/%m/%Y", errors="coerce")
    out[~slash] = pd.to_datetime(s[~slash], format="%Y-%m-%d", errors="coerce")
    return out


def age_band_of(age: pd.Series) -> pd.Series:
    return pd.Series(np.select(
        [age < 30, age < 45, age < 60],
        ["18-29", "30-44", "45-59"], default="60+"), index=age.index)


def main() -> None:
    data = find_data_dir()
    panel = pd.read_csv(data / "screening_panel.csv")
    panel_raw = pd.read_csv(data / "screening_panel.csv",
                            keep_default_na=False, dtype=str)
    lab = pd.read_csv(data / "lab_batches.csv")
    dist = pd.read_csv(data / "district_health.csv")
    feats = geolib.read_geojson(data / "regions.geojson")
    geo_codes = [f["code"] for f in feats]
    geo_names = {f["code"]: f["name"] for f in feats}

    lines: list[str] = []

    def say(*args) -> None:
        lines.append(" ".join(str(a) for a in args))

    say("Week 8 Task A audit — Mohammad Usman Ghani (DS_001)")
    say("All data synthetic, generated for CDB601220; fictional federation,",
        "no real patients. Raw files read-only; clean/ written by this script.")
    say("Data directory resolved via $DV_DATA_DIR/week8/assignments/data, "
        "./data, or ../../source/week8/assignments/data (not re-committed).")
    say("")

    # ---------------------------------------------------------- panel audit
    text_cols = [c for c in panel.columns
                 if not pd.api.types.is_numeric_dtype(panel[c])]
    num_cols = [c for c in panel.columns
                if pd.api.types.is_numeric_dtype(panel[c])]
    say("== screening_panel.csv as filed ==")
    say(f"rows {len(panel)}, columns {panel.shape[1]}, "
        f"text columns {len(text_cols)}, numeric columns {len(num_cols)}")
    say("text columns:", ", ".join(text_cols))
    say("assay_counts_raw is text only because every value carries a "
        "thousands comma, e.g.", panel_raw["assay_counts_raw"].iloc[0])
    say("")
    say("-- edalib.audit_frame (dtypes, blanks, distinct, range, flags) --")
    say(edalib.audit_frame(panel, key="patient_id").to_string())
    say("")
    dup = edalib.duplicate_report(panel, "patient_id")
    say("-- duplicates (edalib.duplicate_report) --")
    for k, v in dup.items():
        say(f"{k}: {v}")
    say(f"diagnosis prevalence as filed {panel.diagnosis.mean():.4f} "
        f"({int(panel.diagnosis.sum())}/{len(panel)})")
    say("")
    say("-- operator codes (edalib.code_scan; never averaged) --")
    say(edalib.code_scan(panel).to_string(index=False))
    say(f"age_years == 0: {int((panel.age_years == 0).sum())} rows; "
        f"sbp_mmhg == 0: {int((panel.sbp_mmhg == 0).sum())} rows; "
        f"insurance literally 'N/A': "
        f"{int((panel_raw.insurance == 'N/A').sum())} cells, empty cells "
        f"{int((panel_raw.insurance == '').sum())}, read_csv NaN "
        f"{int(panel.insurance.isna().sum())}")
    hba_unusable = int(panel.hba1c_pct.isna().sum()
                       + (panel.hba1c_pct == -1).sum())
    say(f"hba1c_pct blank {int(panel.hba1c_pct.isna().sum())}, coded -1 "
        f"{int((panel.hba1c_pct == -1).sum())}, unusable total "
        f"{hba_unusable} = {hba_unusable / len(panel) * 100:.1f}% of rows")
    say("")
    say("-- blanks with mechanism (edalib.missingness_report, raw blanks) --")
    miss_cols = ["hba1c_pct", "activity_score", "insurance", "bmi",
                 "albumin_gdl"]
    say(edalib.missingness_report(panel, cols=miss_cols).to_string(index=False))
    say("Note: albumin_gdl d is just past the 0.20 line; with 154 blanks "
        "that is weak evidence, not proof of MNAR (see decisions).")
    # HbA1c blank rate by glucose band, as filed (brief's mechanism table)
    bands = pd.cut(panel.glucose_mgdl, [-np.inf, 100, 126, np.inf],
                   labels=["under 100", "100-125", "126 and over"],
                   right=False)
    say("hba1c_pct blank rate by glucose_mgdl band (as filed):")
    for lab_b, g in panel.groupby(bands, observed=True):
        say(f"  {lab_b}: rows {len(g)}, blank {int(g.hba1c_pct.isna().sum())} "
            f"({g.hba1c_pct.isna().mean() * 100:.1f}%)")
    say(f"mean glucose where hba1c present "
        f"{panel.loc[panel.hba1c_pct.notna(), 'glucose_mgdl'].mean():.1f}, "
        f"where blank "
        f"{panel.loc[panel.hba1c_pct.isna(), 'glucose_mgdl'].mean():.1f} mg/dL")
    say("")
    say("-- categorical spellings as filed --")
    for c in ["district_code", "district_name", "sex", "smoking",
              "diet_quality", "urban_rural", "insurance", "cohort",
              "panel_version", "age_band"]:
        vc = panel_raw[c].value_counts()
        say(f"{c}: {panel_raw[c].nunique()} spellings; "
            + ", ".join(f"{k!r}={v}" for k, v in vc.items()))
    say("")
    say("-- dates --")
    slash = panel_raw.visit_date.str.contains("/", regex=False)
    parts = panel_raw.loc[slash, "visit_date"].str.split("/", expand=True)
    day, mon = parts[0].astype(int), parts[1].astype(int)
    say(f"visit_date yyyy-mm-dd {int((~slash).sum())}, dd/mm/yyyy "
        f"{int(slash.sum())}; of the slash rows a month-first parse fails "
        f"on {int((day > 12).sum())} (day > 12), silently moves "
        f"{int(((day <= 12) & (day != mon)).sum())} to a different day, and "
        f"{int((day == mon).sum())} have day == month so survive unchanged "
        f"(brief's 194 = 179 moved + 15 unchanged).")
    visit_dt = parse_visit_dates(panel_raw.visit_date)
    say(f"parsed explicitly by pattern: {visit_dt.min().date()} to "
        f"{visit_dt.max().date()}, unparsed {int(visit_dt.isna().sum())}; "
        f"pilot {visit_dt[panel.cohort == 'pilot'].min().date()}.."
        f"{visit_dt[panel.cohort == 'pilot'].max().date()}, main "
        f"{visit_dt[panel.cohort == 'main'].min().date()}.."
        f"{visit_dt[panel.cohort == 'main'].max().date()}")
    say("")
    say("-- impossible / inconsistent values as filed --")
    usable_age = panel.age_years.between(18, 120)
    band_disagree = int((panel.loc[usable_age, "age_band"]
                         != age_band_of(panel.loc[usable_age, "age_years"])
                         ).sum())
    checks = {
        "dbp_mmhg >= sbp_mmhg": int((panel.dbp_mmhg >= panel.sbp_mmhg).sum()),
        "bmi outside 12-70": int(((panel.bmi < 12) | (panel.bmi > 70)).sum()),
        "hdl_mgdl < 0": int((panel.hdl_mgdl < 0).sum()),
        "vitd_ngml < 0 (excl. 9999 code)": int((panel.vitd_ngml < 0).sum()),
        "ldl_calc_mgdl < 0 (derived arithmetic)":
            int((panel.ldl_calc_mgdl < 0).sum()),
        "age_band disagrees with usable age_years":
            f"{band_disagree} of {int(usable_age.sum())}",
        "age_years == 18 (boundary pile-up)":
            int((panel.age_years == 18).sum()),
        "age_years == 88 (boundary pile-up)":
            int((panel.age_years == 88).sum()),
    }
    for k, v in checks.items():
        say(f"  {k}: {v}")
    say("Age pile-ups at 18/88 look like clipping at eligibility bounds; "
        "kept as recorded, flagged here, not 'corrected' by invention.")
    say("")
    say("-- derived columns (dictionary kind=derived; identities checked) --")
    say(f"max |glucose_mmol - glucose_mgdl/18.0182| = "
        f"{(panel.glucose_mmol - panel.glucose_mgdl / 18.0182).abs().max():.6f}")
    ldl_err = (panel.ldl_calc_mgdl - (panel.chol_total_mgdl - panel.hdl_mgdl
                                      - panel.trig_mgdl / 5)).abs().max()
    say(f"max |ldl_calc - (chol - hdl - trig/5)| = {ldl_err:.4f}")
    say(f"r(creatinine, egfr) = "
        f"{panel.creatinine_mgdl.corr(panel.egfr):.4f} (egfr is a power-law "
        "derivation: no linear check finds it; dictionary is the evidence)")
    twins = edalib.twin_columns(panel)
    say(f"edalib.twin_columns on {len(num_cols)} numeric columns: "
        f"pairs |r|>0.95 {twins['pairs']}; exactly dependent "
        f"{[c for c, _ in twins['dependent']]} "
        f"({twins['n_dependent']} columns, 2 sets: glucose pair and "
        "Friedewald set)")
    cm = panel[num_cols].corr().abs()
    pairs80 = [(a, b, round(float(cm.loc[a, b]), 4))
               for i, a in enumerate(num_cols) for b in num_cols[i + 1:]
               if cm.loc[a, b] > 0.80]
    say(f"numeric pairs |r|>0.80 as filed: {pairs80}")
    say("")
    say("-- near-constant columns (edalib.constant_columns, scale-free) --")
    cc = edalib.constant_columns(panel)
    say(cc.head(6).to_string(index=False))
    say(f"panel_version distinct {panel.panel_version.nunique()} "
        f"({panel.panel_version.iloc[0]}); consent_flag counts "
        f"{panel.consent_flag.value_counts().to_dict()}")
    say("")

    # ------------------------------------------------------------- lab audit
    say("== lab_batches.csv as filed ==")
    say(f"rows {len(lab)}, distinct batch_id {lab.batch_id.nunique()}, "
        f"exact duplicate rows {int(lab.duplicated().sum())} "
        f"({lab.loc[lab.batch_id.duplicated(keep=False), 'batch_id'].unique().tolist()})")
    say(f"machine spellings {lab.machine.nunique()}: "
        f"{lab.machine.value_counts().to_dict()}")
    lab_cal = pd.to_datetime(lab.calibration_date, format="%Y-%m-%d")
    future = lab[lab_cal > visit_dt.max()]
    say(f"calibration_date after last visit ({visit_dt.max().date()}): "
        f"{len(future)} row(s) {future.batch_id.tolist()} "
        f"{future.calibration_date.tolist()}")
    say(f"offset_units range {lab.offset_units.min()}..{lab.offset_units.max()}, "
        f"plate_rows range {lab.plate_rows.min()}..{lab.plate_rows.max()} "
        "(denominator-type columns: no zero/negative)")
    unknown = panel[~panel.batch_id.isin(lab.batch_id)]
    say(f"panel batch_id join misses: {len(unknown)} rows, "
        f"{unknown.batch_id.nunique()} unknown ids "
        f"{sorted(unknown.batch_id.unique())} "
        f"{unknown.batch_id.value_counts().sort_index().to_dict()}")
    say("")

    # -------------------------------------------------------- district audit
    say("== district_health.csv + regions.geojson as filed ==")
    say(f"register rows {len(dist)}, GeoJSON features {len(feats)} "
        f"codes {geo_codes[0]}..{geo_codes[-1]}")
    say(f"register codes as filed: {dist.code.tolist()}")
    say(f"panel district_code matching register as filed: "
        f"{int(panel.district_code.isin(dist.code).sum())} of {len(panel)}")
    extra = dist[~dist.code.str.replace(' ', '', regex=False).str.upper()
                 .isin(geo_codes)]
    say(f"register rows describing no GeoJSON district: {len(extra)} "
        f"{extra[['code', 'district', 'population']].to_dict('records')}")
    say(f"population all {len(dist)} register rows {dist.population.sum():,}; "
        f"24 districts only "
        f"{dist.loc[dist.code.str.replace(' ', '', regex=False).str.upper().isin(geo_codes), 'population'].sum():,}")
    say(f"screened range {dist.screened.min():,}..{dist.screened.max():,}, "
        f"population range {dist.population.min():,}..{dist.population.max():,} "
        "(denominators for rates: no zero); diagnosed <= screened everywhere: "
        f"{bool((dist.diagnosed <= dist.screened).all())}")
    say("")

    # ---------------------------------------------------------------- clean
    p = panel.copy()
    p["_orig_order"] = np.arange(len(p))
    p["visit_dt"] = visit_dt
    n_code_fixed = int((p.district_code.str.replace(' ', '', regex=False)
                        .str.upper() != p.district_code).sum())
    p["district_code"] = (p.district_code.str.replace(" ", "", regex=False)
                          .str.upper())
    n_name_changed = int((p.district_name != p.district_code.map(geo_names)).sum())
    p["district_name"] = p.district_code.map(geo_names)
    sex_map = {"f": "F", "female": "F", "m": "M", "male": "M"}
    p["sex"] = p.sex.str.strip().str.lower().map(sex_map)
    smoke_map = {"never": "never", "non-smoker": "never",
                 "current": "current", "smoker": "current",
                 "former": "former", "ex-smoker": "former"}
    p["smoking"] = p.smoking.str.strip().str.lower().map(smoke_map)
    p["diet_quality"] = p.diet_quality.str.strip().str.lower()
    p["insurance"] = p.insurance.where(panel_raw.insurance != "N/A", np.nan)
    p["assay_counts_raw"] = pd.to_numeric(
        panel_raw.assay_counts_raw.str.replace(",", "", regex=False))
    code_counts = {}
    for col, vals in [("hba1c_pct", [-1]), ("vitd_ngml", [9999]),
                      ("ferritin_ngml", [-9]), ("age_years", [999, 0]),
                      ("sbp_mmhg", [0])]:
        code_counts[col] = int(p[col].isin(vals).sum())
        p.loc[p[col].isin(vals), col] = np.nan
    neg_counts = {}
    for col in ["hdl_mgdl", "vitd_ngml", "ldl_calc_mgdl"]:
        neg_counts[col] = int((p[col] < 0).sum())
        p.loc[p[col] < 0, col] = np.nan
    bmi_bad = int(((p.bmi < 12) | (p.bmi > 70)).sum())
    p.loc[(p.bmi < 12) | (p.bmi > 70), "bmi"] = np.nan
    bp_bad = int((p.dbp_mmhg >= p.sbp_mmhg).sum())
    p.loc[p.dbp_mmhg >= p.sbp_mmhg, ["sbp_mmhg", "dbp_mmhg"]] = np.nan
    # age_band: recompute where age usable; retain filed band (flagged)
    # where age was coded, so no patient is silently dropped from banded
    # tables — but those bands are unverified and Part C says so.
    p["age_band_unverified"] = p.age_years.isna()
    ok_age = p.age_years.notna()
    p.loc[ok_age, "age_band"] = age_band_of(p.loc[ok_age, "age_years"])
    # De-duplicate: keep latest visit_date per patient (exact copies and
    # the 60 conflicting keys alike); original order breaks date ties.
    p = (p.sort_values(["patient_id", "visit_dt", "_orig_order"],
                       kind="mergesort")
           .drop_duplicates("patient_id", keep="last")
           .sort_values("patient_id", kind="mergesort")
           .reset_index(drop=True))
    p["visit_date"] = p.visit_dt.dt.strftime("%Y-%m-%d")
    p["batch_known"] = p.batch_id.isin(lab.batch_id)
    clean_panel = p.drop(columns=["visit_dt", "_orig_order"])

    lab_c = lab.drop_duplicates().copy()
    machine_map = {"cobas c501": "Cobas-c501", "COBAS-C501": "Cobas-c501"}
    n_machine_fixed = int(lab_c.machine.isin(machine_map).sum())
    lab_c["machine"] = lab_c.machine.replace(machine_map)
    lab_c["calibration_after_last_visit"] = (
        pd.to_datetime(lab_c.calibration_date, format="%Y-%m-%d")
        > visit_dt.max())
    lab_c = lab_c.sort_values("batch_id").reset_index(drop=True)

    dist_c = dist.copy()
    dist_c["code"] = (dist_c.code.str.replace(" ", "", regex=False)
                      .str.upper())
    dist_c = dist_c[dist_c.code.isin(geo_codes)].copy()
    dist_c["district"] = dist_c.code.map(geo_names)
    dist_c = dist_c.sort_values("code").reset_index(drop=True)

    say("== after the clean pass ==")
    say(f"panel rows {len(clean_panel)}, distinct patient_id "
        f"{clean_panel.patient_id.nunique()}, district_code "
        f"{clean_panel.district_code.nunique()}, district_name "
        f"{clean_panel.district_name.nunique()}")
    say(f"sex {clean_panel.sex.value_counts().to_dict()}; smoking "
        f"{clean_panel.smoking.value_counts().to_dict()}")
    say(f"diagnosis prevalence {clean_panel.diagnosis.mean():.4f} "
        f"({int(clean_panel.diagnosis.sum())}/{len(clean_panel)}); as filed "
        f"{panel.diagnosis.mean():.4f} — duplicates move it by "
        f"{(clean_panel.diagnosis.mean() - panel.diagnosis.mean()) * 100:.2f} "
        "percentage points, which is not a reason to keep them (Task E's "
        "pilot is where duplicates would bite)")
    say(f"district join to repaired register "
        f"{int(clean_panel.district_code.isin(dist_c.code).sum())} of "
        f"{len(clean_panel)}; batch join misses retained and flagged "
        f"{int((~clean_panel.batch_known).sum())} rows")
    say(f"lab rows {len(lab_c)}, machines {lab_c.machine.nunique()} "
        f"{sorted(lab_c.machine.unique())}; district rows {len(dist_c)}, "
        f"population {dist_c.population.sum():,}, screened "
        f"{dist_c.screened.sum():,}, diagnosed {dist_c.diagnosed.sum():,}, "
        f"pooled positive rate "
        f"{dist_c.diagnosed.sum() / dist_c.screened.sum() * 100:.2f}%")
    consent0 = clean_panel[clean_panel.consent_flag == 0]
    say(f"consent_flag == 0: {len(consent0)} patients kept in the Ministry "
        "registry file and flagged by the column itself; excluding them "
        f"for research use gives n={len(clean_panel) - len(consent0)}, "
        f"prevalence {clean_panel.loc[clean_panel.consent_flag == 1, 'diagnosis'].mean():.4f} "
        f"vs {clean_panel.diagnosis.mean():.4f} — reported, not hidden. "
        "Synthetic data: no real consent is at stake here, but the rule "
        "for real data would be exclusion from research extracts.")
    # Two totals that disagree, reported not smoothed over
    sample_by_dist = clean_panel.groupby("district_code").size()
    say("panel sample rows per district (sample, not programme totals): "
        + ", ".join(f"{k}={v}" for k, v in sample_by_dist.items()))
    say(f"programme screened total {dist_c.screened.sum():,} vs panel "
        f"sample {len(clean_panel):,} rows: different universes (dictionary), "
        "never compared without saying which is which.")
    say(f"clean blanks: " + ", ".join(
        f"{c}={int(clean_panel[c].isna().sum())}"
        for c in clean_panel.columns if clean_panel[c].isna().any()))

    out_dir = HERE / "clean"
    out_dir.mkdir(exist_ok=True)
    clean_panel.to_csv(out_dir / "screening_panel.csv", index=False)
    lab_c.to_csv(out_dir / "lab_batches.csv", index=False)
    dist_c.to_csv(out_dir / "district_health.csv", index=False)
    audit_text = "\n".join(lines) + "\n"
    (HERE / "partA_audit.txt").write_text(audit_text)
    print(audit_text, end="")

    # ------------------------------------------------------------- decisions
    def row(what, detected, rule, affected):
        return f"| {what} | {detected} | {rule} | {affected} |"

    dec = [
        "# Part A decisions — Mohammad Usman Ghani (DS_001)",
        "",
        "All data synthetic, generated for CDB601220. One row per decision:",
        "what, how detected, rule applied, rows/columns affected (computed",
        "by `partA_process.py` from the raw files; audit in `partA_audit.txt`).",
        "",
        "| Decision | How detected | Rule applied | Rows/columns affected |",
        "|---|---|---|---|",
        row("Repeated `patient_id`: exact re-submissions and conflicting repeats",
            f"duplicate_report: {dup['exact_duplicate_rows']} exact duplicate rows, "
            f"{dup['rows_with_repeated_key']} rows with repeated key, "
            f"{dup['keys_whose_rows_conflict']} keys whose rows disagree "
            f"(in {dup['conflict_columns']})",
            "Keep the row with the latest parsed `visit_date` per patient "
            "(original order breaks ties). Cost: the earlier conflicting "
            "glucose/sbp readings are discarded, not averaged — averaging "
            "two visits would invent a third",
            f"{dup['surplus_rows']} surplus rows removed; "
            f"{len(panel)} -> {len(clean_panel)} rows"),
        row("`district_code` spellings `d13`, `D 20`",
            "26 spellings for 24 districts; join to register only "
            "8,600/9,300 as filed",
            "Strip spaces, upper-case; validate against GeoJSON codes",
            f"{n_code_fixed} rows recoded; join then 9,300/9,300"),
        row("`district_name` 62 spellings (trailing spaces, case, hyphen, double space)",
            "value_counts; each code maps to one register/GeoJSON name",
            "Replace with canonical GeoJSON name for the repaired code "
            "(name is admin, code is the key)",
            f"{n_name_changed} rows renamed; 62 -> 24 names"),
        row("`visit_date` in two formats",
            "8,767 yyyy-mm-dd + 533 dd/mm/yyyy; month-first parse fails on "
            "339 slash rows and silently moves 179 (15 day==month survive; "
            "brief's 194 counts both)",
            "Parse each pattern with its explicit format; write ISO dates. "
            "Never one dayfirst/mixed parse (it would reinterpret ISO rows)",
            "533 rows reparsed; 0 unparsed"),
        row("`sex` 8 spellings", "value_counts (F/Female/f/' F', M/Male/m)",
            "Strip, lower-case, map to F/M; unmapped would stay missing, "
            "none occurred",
            f"9,300 rows checked; clean F "
            f"{int((clean_panel.sex == 'F').sum())} / M "
            f"{int((clean_panel.sex == 'M').sum())}"),
        row("`smoking` 12 spellings incl. synonyms",
            "value_counts (non-smoker, smoker, ex-smoker + case variants)",
            "Map non-smoker->never, smoker->current, ex-smoker->former",
            f"clean never {int((clean_panel.smoking == 'never').sum())}, "
            f"current {int((clean_panel.smoking == 'current').sum())}, "
            f"former {int((clean_panel.smoking == 'former').sum())}"),
        row("`diet_quality` trailing-space spellings",
            "6 spellings for 3 levels", "Strip and lower-case",
            "521 rows with trailing space repaired (as filed)"),
        row("`insurance` literal `N/A`",
            "keep_default_na=False: 338 cells literally 'N/A', 0 empty; "
            "read_csv shows them as NaN",
            "Treat 'N/A' as missing explicitly, not as a fourth category; "
            "not imputed in Part A",
            "338 cells -> missing"),
        row("`assay_counts_raw` text with thousands commas",
            "Only text-but-numeric column; all 9,300 values contain a comma",
            "Remove commas, convert to integer counts. It is instrument "
            "housekeeping: kept in clean/, excluded from patient analyses",
            "1 column, 9,300 values converted"),
        row("Operator codes in numeric columns",
            "code_scan + range checks: hba1c -1, vitd 9999, ferritin -9, "
            "age 999/0, sbp 0",
            "Set coded cells to missing (never averaged, never zero-filled); "
            "rows retained",
            "; ".join(f"{k} {v} cells" for k, v in code_counts.items())),
        row("Negative concentrations (hdl, vitd) and negative derived LDL",
            "Range audit: impossible in a living patient / Friedewald "
            "arithmetic below zero",
            "Set to missing. Note: this moves mean vitd from the brief's "
            "20.94 (9999 removed only, negatives kept) to "
            f"{clean_panel.vitd_ngml.mean():.2f} and r(chol,ldl) from "
            "0.9655 to "
            f"{clean_panel.chol_total_mgdl.corr(clean_panel.ldl_calc_mgdl):.4f}; "
            "flagged rather than matched by keeping impossible values",
            "; ".join(f"{k} {v} cells" for k, v in neg_counts.items())),
        row("`bmi` outside 12-70", "Range audit (3.2..118.5)",
            "Set bmi to missing outside [12, 70]; rows retained, other "
            "measurements kept",
            f"{bmi_bad} cells (as filed)"),
        row("`dbp_mmhg >= sbp_mmhg`", "Cross-column check; includes sbp=0 codes",
            "After removing sbp=0 codes, set BOTH pressures missing where "
            "dbp >= sbp (cannot tell which is wrong; swapping would invent "
            "data). This is what moves r(sbp,dbp) 0.82 -> 0.92",
            f"{bp_bad} further rows (as filed, post-code)"),
        row("`age_band` disagrees with `age_years`",
            f"{band_disagree} of {int(usable_age.sum())} usable-age rows; "
            "dictionary says band is derived from age",
            "Recompute band from usable age. Where age was coded, retain "
            "filed band but flag `age_band_unverified=True` so banded "
            "tables can exclude or disclose them. Consequence: corrected "
            "band prevalence differs from the brief's table, which "
            "reproduces only on the filed (uncorrected) band — Part C "
            "shows both",
            f"{band_disagree} bands corrected as filed; "
            f"{int(clean_panel.age_band_unverified.sum())} clean rows flagged"),
        row("Age pile-ups at 18 and 88",
            "value_counts: 400 rows aged 18 vs 56 aged 19; 22 aged 88",
            "Kept as recorded (looks like eligibility clipping/censoring); "
            "no invented redistribution. Age means are therefore means of "
            "clipped ages — stated wherever age is summarised",
            "400 + 22 rows noted, 0 changed"),
        row("Blanks: hba1c/activity/bmi/albumin/insurance",
            "missingness_report: hba1c depends on glucose (d=-0.97, not "
            "MCAR); activity/bmi consistent with MCAR; albumin d=-0.21 "
            "just past threshold on 154 blanks (weak)",
            "Part A fills NOTHING. Imputation is priced in Part B; "
            "descriptive work uses complete cases per column with n stated",
            f"clean blanks hba1c {int(clean_panel.hba1c_pct.isna().sum())}, "
            f"activity {int(clean_panel.activity_score.isna().sum())}, "
            f"bmi {int(clean_panel.bmi.isna().sum())}, albumin "
            f"{int(clean_panel.albumin_gdl.isna().sum())}, insurance "
            f"{int(clean_panel.insurance.isna().sum())}"),
        row("Derived columns glucose_mmol, ldl_calc_mgdl, egfr, age_band",
            "Dictionary kind=derived; identities verified (max errors in "
            "audit); twin_columns dependent sets",
            "Kept in clean/ for provenance, EXCLUDED from heatmap/PCA/model "
            "feature sets so one measurement never votes twice",
            "3 numeric columns + age_band excluded downstream"),
        row("Instrument columns plate_well_noise, machine_drift_units, assay_counts_raw",
            "Dictionary: measurements of the analyser, not the patient",
            "Kept in clean/, excluded from patient statistics/PCA/models "
            "(they remain in the 31-column scale/leak demonstrations "
            "where the brief specifies that set)",
            "3 columns excluded downstream"),
        row("`income_household_pkr` scale",
            "sd ~716k PKR vs creatinine sd 0.22; 99.9968% of raw variance",
            "Kept for statistics (median+IQR); excluded from core PCA/model "
            "set as a non-clinical nuisance column; standardisation "
            "demonstrated in Part D before any PCA claim",
            "1 column"),
        row("`panel_version` constant, `consent_flag` near-constant",
            "1 distinct value; consent 6 zeros of 9,300 (constant_columns)",
            "Both kept in clean/ (provenance/ethics), dropped from every "
            "analysis feature set. Consent zeros: research extracts must "
            "exclude them; sensitivity reported in audit (prevalence "
            "unchanged to 3 dp). Synthetic data, so no real consent at "
            "stake, but the rule is stated for real use",
            "2 columns; 6 rows flagged by consent_flag itself"),
        row("`meds_dispensed` (kind=after) and `questionnaire_arm` (randomised)",
            "Dictionary kind + r(diagnosis, meds)=+0.92 vs "
            "r(diagnosis, arm)=-0.0008",
            "Kept in clean/; meds NEVER a predictor of diagnosis (Part E); "
            "arm used only as the known-null leak test bench",
            "2 columns fenced off from modelling"),
        row("Unknown `batch_id` B900-B906 in panel",
            f"Join audit: {len(unknown)} rows, 7 ids absent from lab register",
            "Rows retained, `batch_known=False` flag added; no lab metadata "
            "invented and no offset correction applied to anyone (no "
            "stated rule links offset_units to patient values)",
            f"{int((~clean_panel.batch_known).sum())} clean rows flagged"),
        row("Lab register duplicate B008",
            "39 rows, 38 distinct ids, 1 exact duplicate row",
            "Drop the exact duplicate copy",
            "39 -> 38 rows"),
        row("Lab `machine` 6 spellings for 4 analysers",
            "value_counts: 'cobas c501', 'COBAS-C501' beside 'Cobas-c501'",
            "Normalise both variants to Cobas-c501",
            f"{n_machine_fixed} rows recoded; 6 -> 4 machines"),
        row("Calibration date in the future (B005, 2027-03-18)",
            f"After last visit {visit_dt.max().date()}; drive ended Sep 2026",
            "Row kept, `calibration_after_last_visit=True` flag; its "
            "calibration cannot have calibrated anything and must not be "
            "used as a quality covariate without re-registration",
            "1 lab row flagged"),
        row("District register extra row D00 Qilabad Capital Territory",
            "25 rows vs 24 GeoJSON districts; D00 has no polygon and its "
            "population would take the federation 57,857,000 -> 60,747,000",
            "Remove D00 from clean district register (it is an aggregate/"
            "capital row overlapping D17, not a 25th district); its totals "
            "are reported in the audit, not silently absorbed",
            "25 -> 24 rows"),
        row("District register codes `d13`, `D 20`",
            "Same spelling defect as panel, on the register side",
            "Strip spaces, upper-case; canonical name from GeoJSON",
            "2 register rows recoded"),
        row("Programme totals vs panel sample disagree in scale",
            f"screened {dist_c.screened.sum():,} programme-wide vs "
            f"{len(clean_panel):,} panel rows",
            "Reported as different universes (dictionary: panel is a "
            "sample); rates use screened as denominator, counts are never "
            "compared across the two without labels",
            "0 rows changed; interpretation fenced"),
        row("No rows dropped for missingness, codes, or unknown batch",
            "Dropping rows would compound the hba1c selection bias and "
            "discard valid measurements",
            "Cell-level missingness + flags instead of row deletion; the "
            "only row removals are duplicate patients, duplicate lab row, "
            "and the non-district register row above",
            "9,000 patients retained"),
    ]
    dec += [
        "",
        "Columns dropped from analysis sets (kept in `clean/` unless stated):",
        "derived twins, instrument housekeeping, income (core set),",
        "panel_version, consent_flag, meds_dispensed (as predictor),",
        "questionnaire_arm (except leak test), ids/dates/names (keys only).",
        "Every later script states its column set and n; no fill, scale or",
        "selection fitted in Parts A-D is presented as a predictive score",
        "(see Part E note on what would have to move inside a pipeline).",
        "",
    ]
    (HERE / "partA_decisions.md").write_text("\n".join(dec))
    print(f"Wrote clean/ ({len(clean_panel)} panel, {len(lab_c)} lab, "
          f"{len(dist_c)} district rows), partA_audit.txt, partA_decisions.md")


if __name__ == "__main__":
    main()
