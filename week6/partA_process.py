"""Week 6 Task A — audit the three raw files + GeoJSON, clean, write clean/.

Mohammad Usman Ghani (DS_001). All data synthetic, generated for CDB601220.
Reads raw data only (never writes to it); writes clean/*.csv,
partA_audit.txt (also printed) and partA_decisions.md next to this script.

Data resolution, in order: $DV_DATA_DIR/week6/assignments/data, ./data
(next to this script), ../../source/week6/assignments/data (relative to
this script). Fails clearly, naming the course repository, if none exists.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geolib  # noqa: E402  (course toolkit, copied with attribution)
import tslib  # noqa: E402
import vizlib  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"
FILES = ["district_grid.csv", "grid_daily.csv", "generation_mix.csv",
         "regions.geojson"]


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week6" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week6" / "assignments" / "data"]
    for cand in candidates:
        cand = cand.resolve()
        if all((cand / f).exists() for f in FILES):
            return cand
    raise SystemExit(
        "Raw Week 6 data not found. Looked in: "
        + "; ".join(str(c.resolve()) for c in candidates)
        + f". Set DV_DATA_DIR to a checkout of {REPO_URL} "
          "(data expected at $DV_DATA_DIR/week6/assignments/data), "
          "or place the course data/ folder next to this script.")


DATA = find_data_dir()
LINES: list[str] = []


def say(text: str = "") -> None:
    LINES.append(text)
    print(text)


def describe_frame(name: str, df: pd.DataFrame) -> None:
    say(f"[{name}] rows={len(df)} cols={len(df.columns)}")
    for col in df.columns:
        s = df[col]
        extra = ""
        if pd.api.types.is_numeric_dtype(s):
            extra = (f" min={s.min()} max={s.max()} "
                     f"missing={int(s.isna().sum())}")
        else:
            extra = (f" unique={s.nunique(dropna=True)} "
                     f"missing={int(s.isna().sum())}")
        say(f"  {col:<22} dtype={str(s.dtype):<10}{extra}")


def main() -> None:
    say("=" * 72)
    say("Week 6 Task A audit — Mohammad Usman Ghani (DS_001)")
    say("Synthetic data generated for CDB601220; no real place or operator.")
    say("Raw data resolved via DV_DATA_DIR, ./data, or ../../source/week6/assignments/data")
    say("=" * 72)

    # ---------------------------------------------------------- district
    dist_raw = pd.read_csv(DATA / "district_grid.csv")
    say("\n--- district_grid.csv (raw) ---")
    describe_frame("district_grid", dist_raw)
    dup_codes = dist_raw.loc[dist_raw["code"].duplicated(keep=False), "code"]
    say(f"key 'code': unique={dist_raw['code'].nunique()} of {len(dist_raw)} rows; "
        f"duplicated codes={sorted(dup_codes.unique())}")
    say(dist_raw[dist_raw["code"].isin(dup_codes.unique())].to_string(index=False))
    elec_raw = dist_raw["electrification_pct"].astype(str)
    say(f"electrification_pct: dtype is text; values with '%': "
        f"{int(elec_raw.str.contains('%').sum())}; blank/missing: "
        f"{int(dist_raw['electrification_pct'].isna().sum())} "
        f"({sorted(dist_raw.loc[dist_raw['electrification_pct'].isna(), 'code'])})")
    say(f"outage_minutes == -1 (operator code): "
        f"{int((dist_raw['outage_minutes'] == -1).sum())} rows "
        f"({sorted(dist_raw.loc[dist_raw['outage_minutes'] == -1, 'code'])})")
    pph_raw = dist_raw["population"] / dist_raw["households"]
    say("persons per household (raw) range: "
        f"{pph_raw.min():.2f}-{pph_raw.max():,.2f}; outside 4-10: "
        f"{dist_raw.loc[(pph_raw < 4) | (pph_raw > 10), ['code', 'population', 'households']].to_dict('records')}")
    say(f"denominators (raw): households {dist_raw['households'].min():,}-"
        f"{dist_raw['households'].max():,}; population "
        f"{dist_raw['population'].min():,}-{dist_raw['population'].max():,}; "
        f"area_km2 {dist_raw['area_km2'].min():,.1f}-{dist_raw['area_km2'].max():,.1f}")

    # GeoJSON join check before cleaning (names arbitrate the duplicate).
    feats = geolib.read_geojson(DATA / "regions.geojson")
    geo = {f["code"]: f for f in feats}
    say(f"\n[regions.geojson] features={len(feats)}; codes "
        f"{min(geo)}-{max(geo)}; duplicate codes="
        f"{len(feats) - len(geo)}")
    say(f"join raw register -> GeoJSON: codes with no polygon="
        f"{sorted(set(dist_raw['code']) - set(geo))}; polygons with no "
        f"register row={sorted(set(geo) - set(dist_raw['code']))}")
    say(f"D11 name in GeoJSON: {geo['D11']['name']!r} "
        f"(register rows: {dist_raw.loc[dist_raw['code'] == 'D11', 'district'].tolist()})")
    geo_area = {c: geolib.polygon_area_km2(f["ring"]) for c, f in geo.items()}

    # Clean district: keep first D11 ('Kotla', matches GeoJSON name; the
    # 'Kotla City' row is a near-duplicate with trivially different counts).
    dist = dist_raw.drop_duplicates("code", keep="first").copy()
    n_dup_district = len(dist_raw) - len(dist)
    # D21 households 182 against population 1,081,000: a dropped ',000'.
    # Rule: persons/household outside 4-10 AND x1000 lands inside the
    # observed band -> repair by x1000 (state the true value and why).
    pph = dist["population"] / dist["households"]
    bad_hh = (pph < 4) | (pph > 10)
    repaired = dist.loc[bad_hh, "code"].tolist()
    dist.loc[bad_hh, "households"] = dist.loc[bad_hh, "households"] * 1000
    # electrification: strip '%', coerce; blanks stay missing (never zero).
    dist["electrification_pct"] = pd.to_numeric(
        dist["electrification_pct"].astype(str).str.rstrip("%"),
        errors="coerce")
    # outage_minutes -1 is a code, not a duration: missing, row kept.
    n_sentinel_dist = int((dist["outage_minutes"] == -1).sum())
    dist.loc[dist["outage_minutes"] == -1, "outage_minutes"] = np.nan
    dist = dist.sort_values("code").reset_index(drop=True)
    # Derived, clearly named (denominators stated in the names).
    dist["persons_per_household"] = dist["population"] / dist["households"]
    dist["outages_per_1000_households"] = dist["outages"] / dist["households"] * 1000
    dist["mean_outage_minutes"] = dist["outage_minutes"] / dist["outages"]
    dist["solar_kw_per_household"] = dist["solar_kw_installed"] / dist["households"]

    # ------------------------------------------------------------- daily
    daily_raw = pd.read_csv(DATA / "grid_daily.csv")
    say("\n--- grid_daily.csv (raw) ---")
    describe_frame("grid_daily", daily_raw)
    slash = daily_raw["date"].str.contains("/", regex=False)
    say(f"date formats: ISO YYYY-MM-DD={int((~slash).sum())}, "
        f"DD/MM/YYYY={int(slash.sum())} "
        f"(slash months={sorted(daily_raw.loc[slash, 'date'].str[3:5].unique())}, "
        f"first field up to {daily_raw.loc[slash, 'date'].str[:2].astype(int).max()}, "
        f"so day-first); file is shuffled (not sorted by zone/date): "
        f"{not daily_raw[['zone', 'date']].values.tolist() == daily_raw.sort_values(['zone', 'date'])[['zone', 'date']].values.tolist()}")
    daily = daily_raw.copy()
    daily["date"] = pd.NaT
    daily.loc[~slash, "date"] = pd.to_datetime(
        daily_raw.loc[~slash, "date"], format="%Y-%m-%d")
    daily.loc[slash, "date"] = pd.to_datetime(
        daily_raw.loc[slash, "date"], format="%d/%m/%Y")
    assert daily["date"].notna().all()
    say(f"parsed span {daily['date'].min().date()} -> {daily['date'].max().date()} "
        f"({(daily['date'].max() - daily['date'].min()).days + 1} days x "
        f"{daily['zone'].nunique()} zones = "
        f"{((daily['date'].max() - daily['date'].min()).days + 1) * daily['zone'].nunique()} slots)")
    dup_mask = daily.duplicated(["zone", "date"], keep=False)
    exact_dup = int(daily_raw.duplicated().sum())
    say(f"duplicate (zone, date) keys: {int(daily.duplicated(['zone', 'date']).sum())} "
        f"extra rows ({exact_dup} exact duplicates, "
        f"{int(daily.duplicated(['zone', 'date']).sum()) - exact_dup} conflicting "
        f"in peak/outage but identical cumulative reading)")
    say(daily.loc[dup_mask].sort_values(["zone", "date"]).to_string(index=False))
    say(f"peak_load_mw == -1 (operator not-available code): "
        f"{int((daily['peak_load_mw'] == -1).sum())} rows; next smallest "
        f"reading {daily.loc[daily['peak_load_mw'] != -1, 'peak_load_mw'].min()} MW")

    daily = (daily.sort_values(["zone", "date"])
                  .drop_duplicates(["zone", "date"], keep="first")
                  .reset_index(drop=True))
    n_dup_daily = len(daily_raw) - len(daily)

    say("\ncalendar audit per zone (tslib.audit_index, freq='D'):")
    total_missing = 0
    for zone, sub in daily.groupby("zone"):
        a = tslib.audit_index(sub.set_index("date"), "D")
        total_missing += a["n_missing"]
        say(f"  {zone}: rows={a['n_rows']} dtype_ok={a['dtype_ok']} "
            f"monotonic={a['monotonic']} duplicated={a['n_duplicated']} "
            f"never_reported={a['n_missing']} partial_tail={a['partial_tail']} "
            f"(tail {a['tail_period']}: {a['tail_count']} rows)")
    say(f"  total never-reported zone-days = {total_missing} "
        f"(uneven: see per-zone counts; longest single gap is in P5, "
        f"Dec 2025)")

    # Meter: cumulative_mwh is a counter (level), never summed. Energy is
    # the change since the previous report, attributed to the later date
    # (reading is end-of-day per the data dictionary). A fall = new meter.
    daily["interval_days"] = daily.groupby("zone")["date"].diff().dt.days
    raw_diff = daily.groupby("zone")["cumulative_mwh"].diff()
    falls = daily.loc[raw_diff < 0, ["date", "zone", "cumulative_mwh"]]
    say(f"\nzone-days where the meter reading falls: {len(falls)}")
    say(falls.to_string(index=False))
    prev = daily.groupby("zone")["cumulative_mwh"].shift(1)
    say("  context (previous report -> fall -> next reports):")
    for _, row in falls.iterrows():
        ctx = daily[(daily["zone"] == row["zone"])
                    & (daily["date"].between(row["date"] - pd.Timedelta(days=2),
                                             row["date"] + pd.Timedelta(days=3)))]
        say(ctx[["date", "zone", "cumulative_mwh", "peak_load_mw"]]
            .to_string(index=False))
    # Segment id increments after each fall, so diffs never cross a reset.
    daily["meter_segment"] = (raw_diff < 0).groupby(daily["zone"]).cumsum() + 1
    daily["energy_mwh_since_prev_report"] = np.where(
        raw_diff < 0, np.nan, raw_diff)
    daily["energy_mwh_per_day"] = (daily["energy_mwh_since_prev_report"]
                                   / daily["interval_days"])
    n_sentinel_peak = int((daily["peak_load_mw"] == -1).sum())
    daily.loc[daily["peak_load_mw"] == -1, "peak_load_mw"] = np.nan
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    say(f"interval_days distribution: "
        f"{daily['interval_days'].value_counts(dropna=False).sort_index().to_dict()} "
        f"(NaN = first report per zone; energy over a gap is the interval "
        f"total, with energy_mwh_per_day = total / interval_days)")

    # -------------------------------------------------------- generation
    gen_raw = pd.read_csv(DATA / "generation_mix.csv")
    say("\n--- generation_mix.csv (raw) ---")
    describe_frame("generation_mix", gen_raw)
    say(f"months={gen_raw['month'].nunique()} "
        f"({gen_raw['month'].min()}..{gen_raw['month'].max()}); "
        f"source/subsource rows per month="
        f"{gen_raw.groupby('month').size().unique().tolist()}; "
        f"categories={gen_raw.groupby(['source', 'subsource']).size().to_dict()}")
    is_total = (gen_raw["source"] == "All sources") & (gen_raw["subsource"] == "Total")
    parts = gen_raw.loc[~is_total].copy()
    totals = gen_raw.loc[is_total, ["month", "mwh"]].rename(
        columns={"mwh": "published_total_mwh"})
    check = (parts.groupby("month")["mwh"].sum().rename("parts_sum_mwh")
             .reset_index().merge(totals, on="month"))
    check["parts_minus_total_mwh"] = check["parts_sum_mwh"] - check["published_total_mwh"]
    all_rows = gen_raw.groupby("month")["mwh"].sum()
    say("exclusivity check (parts vs published total, per month):")
    say(check.to_string(index=False))
    say(f"summing EVERY row gives "
        f"{(all_rows / check.set_index('month')['published_total_mwh'] * 100).min():.1f}-"
        f"{(all_rows / check.set_index('month')['published_total_mwh'] * 100).max():.1f}% "
        f"of generation: the 'All sources / Total' rows are the whole, "
        f"not a part. Parts kept: {len(parts)} rows "
        f"({parts['month'].nunique()} months x "
        f"{parts.groupby('month').size().iloc[0]} categories); "
        f"total rows removed from parts file: {int(is_total.sum())} "
        f"(preserved in generation_monthly_totals.csv)")
    parts = parts.merge(check[["month", "published_total_mwh"]], on="month")
    parts["share_of_month_pct"] = parts["mwh"] / parts["published_total_mwh"] * 100
    parts = parts.drop(columns="published_total_mwh").sort_values(
        ["month", "source", "subsource"]).reset_index(drop=True)

    # ------------------------------------------------------ confirmations
    say("\n--- confirmations against the brief's anchors ---")
    pooled = dist["outages"].sum() / dist["households"].sum() * 1000
    r_count = dist["outages"].corr(dist["households"])
    r_rate = dist["outages_per_1000_households"].corr(dist["households"])
    top_count = dist.nlargest(3, "outages")["code"].tolist()
    top_rate = dist.nlargest(3, "outages_per_1000_households")["code"].tolist()
    top5 = dist.nlargest(5, "population")
    p1_jun = daily[(daily["zone"] == "P1")
                   & daily["date"].str.startswith("2026-06")]
    p1 = daily[daily["zone"] == "P1"].set_index("date")["cumulative_mwh"]
    jun_endpoint = p1["2026-06-30"] - p1["2026-05-31"]
    jun_forward = p1["2026-07-01"] - p1["2026-06-01"]
    gen_tot = check.set_index("month")["published_total_mwh"]
    solar = parts[parts["subsource"] == "Solar"].set_index("month")["mwh"]
    conf = [
        ("cleaned register rows / unique codes",
         f"{len(dist)} / {dist['code'].nunique()}", "24 / 24"),
        ("population / households",
         f"{dist['population'].sum():,} / {dist['households'].sum():,}",
         "57,857,000 / 8,908,512"),
        ("persons per household min-max",
         f"{dist['persons_per_household'].min():.2f}-{dist['persons_per_household'].max():.2f}",
         "5.70-7.36"),
        ("electrification_pct range / missing",
         f"{dist['electrification_pct'].min():.1f}-{dist['electrification_pct'].max():.1f} / "
         f"{int(dist['electrification_pct'].isna().sum())}", "66.6-90.3 / 3"),
        ("usable outage_minutes / mean interruption range",
         f"{int(dist['mean_outage_minutes'].notna().sum())} of 24 / "
         f"{dist['mean_outage_minutes'].min():.0f}-{dist['mean_outage_minutes'].max():.0f} min",
         "22 of 24 / 77-214 min"),
        ("interruptions, all districts", f"{dist['outages'].sum():,}", "388,879"),
        ("zone-days kept / never reported",
         f"{len(daily):,} / {total_missing}", "3,046 / 128"),
        ("unusable peak_load_mw (-1 code)", f"{n_sentinel_peak}", "46"),
        ("zone-days meter falls", f"{len(falls)}", "1"),
        ("P1 June 2026 energy, differenced (end-of-day attribution: "
         "reading 2026-06-30 minus 2026-05-31)",
         f"{jun_endpoint:,.0f} MWh", "1,200,239 MWh -- SEE FLAG BELOW"),
        ("P1 June 2026, summing the counter column",
         f"{p1_jun['cumulative_mwh'].sum():,.0f} MWh "
         f"({p1_jun['cumulative_mwh'].sum() / jun_endpoint:,.0f}x the differenced value)",
         "574,845,315 MWh (479x)"),
        ("generation parts rows / parts-vs-total max |diff|",
         f"{len(parts)} / {check['parts_minus_total_mwh'].abs().max()} MWh",
         "144 / <=2 MWh"),
        ("GeoJSON join matched / unmatched",
         f"{len(set(dist['code']) & set(geo))} / "
         f"{len(set(dist['code']) ^ set(geo))}", "24 / 0"),
        ("area_km2 vs spherical polygon area, max |diff|",
         f"{max(abs(geo_area[c] - dist.set_index('code').loc[c, 'area_km2']) for c in geo):,.2f} km2",
         "(consistency check)"),
        ("r(interruptions, households)", f"{r_count:+.3f}", "+0.991"),
        ("r(rate per 1,000 households, households)", f"{r_rate:+.3f}", "+0.175"),
        ("top 3 by count / by rate",
         f"{', '.join(top_count)} / {', '.join(top_rate)}",
         "D17, D13, D24 / D12, D11, D13"),
        ("national pooled rate per 1,000 households", f"{pooled:.1f}", "43.7"),
        ("5 most populous: land / people",
         f"{top5['area_km2'].sum() / dist['area_km2'].sum() * 100:.1f}% / "
         f"{top5['population'].sum() / dist['population'].sum() * 100:.1f}%",
         "12.6% / 59.9%"),
        ("generation 2025-04 -> 2026-09",
         f"{(gen_tot.iloc[-1] / gen_tot.iloc[0] - 1) * 100:+.1f}%", "-5.0%"),
        ("solar MWh / share of mix, same span",
         f"{(solar.iloc[-1] / solar.iloc[0] - 1) * 100:+.1f}% / "
         f"{solar.iloc[0] / gen_tot.iloc[0] * 100:.1f}% -> "
         f"{solar.iloc[-1] / gen_tot.iloc[-1] * 100:.1f}%",
         "+82.1% / 4.1% -> 7.9%"),
    ]
    for label, got, expected in conf:
        say(f"  {label}: {got}   [brief: {expected}]")
    say("\nFLAG (honest mismatch, not fudged): the brief's P1 June 2026 "
        f"figure 1,200,239 MWh is reproduced exactly as reading(2026-07-01) "
        f"minus reading(2026-06-01) = {jun_forward:,.0f} MWh, i.e. forward "
        "differences attributed to the START date. The data dictionary says "
        "the reading is end-of-day, under which June energy is "
        f"reading(2026-06-30) minus reading(2026-05-31) = {jun_endpoint:,.0f} "
        f"MWh. Difference {jun_forward - jun_endpoint:,.0f} MWh "
        f"({(jun_forward / jun_endpoint - 1) * 100:.2f}%). This submission "
        "uses end-of-day attribution throughout and declares it; no chart "
        "conclusion depends on the one-day shift.")
    say("\ncolour check (vizlib.cvd_report, deutan) for the course palette:")
    for a, b in zip(vizlib.PALETTE["series"] + [vizlib.PALETTE["series_4th"]],
                    vizlib.simulate_cvd(
                        vizlib.PALETTE["series"] + [vizlib.PALETTE["series_4th"]],
                        "deutan")):
        say(f"  {a} -> {b}")
    wp = vizlib.worst_pair(vizlib.PALETTE["series"], "deutan")
    say(f"  worst deutan pair (3 series): deltaE {wp[-1]:.1f} "
        f"({vizlib.verdict(wp[-1])}); the 4th hue is used only with "
        f"direct labels (Task B chart 2).")

    # ------------------------------------------------------------ write
    clean_dir = HERE / "clean"
    clean_dir.mkdir(exist_ok=True)
    dist.to_csv(clean_dir / "district_grid_clean.csv", index=False)
    daily.to_csv(clean_dir / "grid_daily_clean.csv", index=False)
    parts.to_csv(clean_dir / "generation_mix_clean.csv", index=False)
    check.to_csv(clean_dir / "generation_monthly_totals.csv", index=False)
    say(f"\nwrote clean/district_grid_clean.csv ({len(dist)} rows), "
        f"clean/grid_daily_clean.csv ({len(daily)} rows), "
        f"clean/generation_mix_clean.csv ({len(parts)} rows), "
        f"clean/generation_monthly_totals.csv ({len(check)} rows)")

    decisions = f"""# Task A decisions — Mohammad Usman Ghani (DS_001)

Synthetic data generated for CDB601220. One row per decision; counts are
computed by `partA_process.py` from the raw files (see `partA_audit.txt`).
Repair = the true value can be stated and why; drop = it cannot; a code
becomes missing, never zero. Eleven defect kinds: 4 register + 6 daily +
1 generation (rows 1-4, 5-10, 11); row 12 is handling, not a defect.

| # | What | How detected | Rule applied | Rows affected |
|---|---|---|---|---|
| 1 | Duplicate district D11: 'Kotla' vs 'Kotla City', near-identical counts | `code` unique {dist_raw['code'].nunique()} of {len(dist_raw)} rows; GeoJSON name for D11 is 'Kotla' | Drop the 'Kotla City' near-duplicate, keep 'Kotla' (name matches the boundary file; keeping it also reproduces the brief's interruption total). Do not average or sum the two | {n_dup_district} dropped |
| 2 | `households` for {', '.join(repaired)} is 182 against population 1,081,000 (5,940 persons/household) | Persons-per-household range check: every other district 5.70-7.36 | Repair: a dropped ',000'; multiply by 1,000 -> 182,000 (5.94 persons/household, inside the band). Rule: ratio outside 4-10 and x1000 lands inside the observed band | {len(repaired)} repaired |
| 3 | `electrification_pct` is text: some values carry '%', 3 are blank (D06, D14, D23) | dtype is text; '%' count and blank count in audit | Strip '%', parse numeric; blanks stay missing (missing is not zero, no imputation). Charts using it must declare n=21 | 2 parsed, 3 missing kept |
| 4 | `outage_minutes` = -1 for D09, D20 | Negative duration; -1 is the operator code (cf. dictionary) | Set to missing, keep the rows; mean interruption length then has n=22 of 24, declared wherever used | {n_sentinel_dist} set missing |
| 5 | Mixed date formats in `grid_daily`: ISO plus DD/MM/YYYY (all Nov 2025) | Format-pattern count; slash first field reaches 30, second never exceeds 11, so day-first | Parse each format explicitly (`%Y-%m-%d` / `%d/%m/%Y`), never dayfirst-guess the ISO rows; sort by zone, date (file arrives shuffled) | {int(slash.sum())} reparsed, {len(daily_raw)} sorted |
| 6 | Duplicate (zone, date) returns | Key-uniqueness check on (zone, date) | Keep first report per zone-day, drop later duplicates ({exact_dup} exact; {n_dup_daily - exact_dup} conflict only in peak/outage, cumulative identical, so energy is unaffected either way) | {n_dup_daily} dropped |
| 7 | Zone-days never reported (gaps in the calendar) | `tslib.audit_index` per zone against the full 529-day calendar | Keep gaps as gaps: no zero-fill, no interpolation. Energy over a gap is the interval total with `interval_days` recorded; time charts use reported days only and declare n | {total_missing} missing of 3,174 slots (P1 12, P2 21, P3 15, P4 24, P5 36, P6 20) |
| 8 | `peak_load_mw` = -1, the SCADA not-available code | Negative peak; next smallest reading is 914 MW | Set to missing, keep rows; peak means exclude them and declare the count | {n_sentinel_peak} set missing |
| 9 | `cumulative_mwh` is a meter counter (a level), not energy | Dictionary + monotonic rise within zone; summing P1 June 2026 gives 479x the differenced value | Never sum/average the counter. Energy = change since previous report, attributed to the later (end-of-day) date; first report per zone has no energy value | {len(daily)} rows carry interval energy ({int(daily['energy_mwh_since_prev_report'].notna().sum())} usable) |
| 10 | Meter reset: P4 reading falls to 1,180 MWh on 2026-02-17, then climbs normally | Exactly 1 negative difference in {len(daily)} zone-days | New meter: start `meter_segment` 2 for P4; energy on 2026-02-17 is missing (install time unknown), later differences are valid within the segment. No offset invented to splice the levels | 1 interval set missing |
| 11 | Generation file contains its own total ('All sources / Total') among the parts | Exclusivity check: 8 parts sum to the published total within 2 MWh every month; all 9 rows sum to 200.0% | Parts file keeps the 8 mutually exclusive categories (144 rows); the 18 total rows move to `generation_monthly_totals.csv`, never stacked with parts | {int(is_total.sum())} total rows separated |
| 12 | Partial final month: daily file ends 2026-09-11 (11 days/zone) | Calendar audit `partial_tail` | Keep the rows in clean data; monthly charts stop at Aug 2026 and declare the exclusion, so a partial month is never drawn at full weight | 66 zone-days excluded from monthly charts only |

Flagged anchor mismatch: P1 June 2026 energy is {jun_endpoint:,.0f} MWh by
end-of-day attribution (dictionary) vs the brief's 1,200,239 MWh, which is
reproduced exactly by start-date (forward-difference) attribution. See
`partA_audit.txt`; the one-day shift changes no conclusion.
"""
    (HERE / "partA_decisions.md").write_text(decisions)
    say("wrote partA_decisions.md and partA_audit.txt")
    (HERE / "partA_audit.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
