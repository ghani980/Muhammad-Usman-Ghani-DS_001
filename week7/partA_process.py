"""Week 7 Task A — audit four raw files + GeoJSON, clean, write clean/.

Mohammad Usman Ghani (DS_001). All data synthetic, generated for CDB601220;
no real place, operator or person. Raw data is read only, never written;
clean/*.csv, partA_audit.txt and partA_decisions.md are written next to
this script. Boardings (daily returns, both boardings_annual columns) and
journeys (fare table trips) are different units and are never added or
drawn on one axis anywhere in this submission.

Data resolution, in order: $DV_DATA_DIR/week7/assignments/data, ./data
(next to this script), ../../source/week7/assignments/data (relative to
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

import dashlib  # noqa: E402  (course toolkit, copied with attribution)
import geolib  # noqa: E402
import vizlib  # noqa: E402

REPO_URL = "https://github.com/UsmarHaider/data-visualization"
FILES = ["district_transit.csv", "routes.csv", "ridership_daily.csv",
         "fare_revenue.csv", "regions.geojson"]

# One meaning per channel, screen-wide (Task D). Hue AND shape both mean
# mode (redundant coding: identity is never colour alone); lightness on the
# map means the boarding rate; position is panel-local. The KPI arrow/sign
# is text, not a colour code, so hue never also means "good/bad".
MODES = ["Metro", "BRT", "Bus", "Ferry"]
MODE_COLORS = {"Metro": vizlib.PALETTE["series"][0],    # #0072B2 blue
               "BRT": vizlib.PALETTE["series"][1],      # #D55E00 vermillion
               "Bus": vizlib.PALETTE["series"][2],      # #009E73 green
               "Ferry": vizlib.PALETTE["series_4th"]}   # #CC79A7 pink (4th slot)
MODE_MARKERS = dict(zip(MODES, vizlib.MARKERS))          # o s ^ D
SCREEN_PANELS = [
    {"panel": "kpi_headline", "y": "network_on_time_pct"},
    {"panel": "reversal_by_mode", "x": "quarter", "y": "on_time_pct",
     "hue": "mode", "shape": "mode"},
    {"panel": "map_rate", "lightness": "boardings_per_1000_residents"},
    {"panel": "departure_mix", "x": "quarter", "y": "share_of_operated_departures_pct",
     "hue": "mode"},
    {"panel": "fare_shares", "x": "share_of_journeys_or_revenue_pct",
     "y": "mode", "hue": "mode", "shape": "mode"},
]


def find_data_dir() -> Path:
    candidates = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env) / "week7" / "assignments" / "data")
    candidates += [HERE / "data",
                   HERE / ".." / ".." / "source" / "week7" / "assignments" / "data"]
    for cand in candidates:
        cand = cand.resolve()
        if all((cand / f).exists() for f in FILES):
            return cand
    raise SystemExit(
        "Raw Week 7 data not found. Looked in: "
        + "; ".join(str(c.resolve()) for c in candidates)
        + f". Set DV_DATA_DIR to a checkout of {REPO_URL} "
          "(data expected at $DV_DATA_DIR/week7/assignments/data), "
          "or place the course data/ folder next to this script.")


def load_clean(name: str) -> pd.DataFrame:
    """Read a script-written clean file; tell the reader to run Task A first."""
    path = HERE / "clean" / name
    if not path.exists():
        raise SystemExit(f"{path} missing — run partA_process.py first "
                         "(it writes clean/ from the raw files).")
    return pd.read_csv(path)


LINES: list[str] = []


def say(text: str = "") -> None:
    LINES.append(text)
    print(text)


def audit_frame(df: pd.DataFrame, key_cols: list[str]) -> None:
    say(f"  shape {df.shape[0]:,} rows x {df.shape[1]} cols; "
        f"dtypes: " + ", ".join(f"{c}={t}" for c, t in df.dtypes.items()))
    miss = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    say(f"  missing cells: {miss if miss else 'none (absence is coded, not blank)'}")
    for k in key_cols:
        say(f"  key {k}: {df[k].nunique()} distinct, "
            f"{int(df[k].duplicated().sum())} duplicated values")
    say(f"  exact duplicate rows: {int(df.duplicated().sum())}")


def main() -> None:
    data = find_data_dir()
    say("Week 7 Task A audit — Mohammad Usman Ghani (DS_001)")
    say("All data synthetic, generated for CDB601220; no real place or operator.")
    say("Raw data (read-only): resolved via $DV_DATA_DIR / ./data / ../../source/week7/assignments/data")
    say("Units: boardings != journeys (ratio ~1.30); never summed or co-plotted.")
    decisions: list[tuple[str, str, str, str]] = []

    def decide(what, detected, rule, rows):
        decisions.append((what, detected, rule, str(rows)))

    feats = geolib.read_geojson(str(data / "regions.geojson"))
    geo_codes = [f["code"] for f in feats]
    say(f"\nregions.geojson: {len(feats)} features, codes {geo_codes[0]}..{geo_codes[-1]}, "
        f"unique={len(set(geo_codes))}")

    # ------------------------------------------------ district register (5 kinds)
    say("\n== district_transit.csv (district register) ==")
    dist = pd.read_csv(data / "district_transit.csv", dtype={"code": str})
    audit_frame(dist, ["code"])
    say(f"  code values as filed: {sorted(dist.code)}")
    matched_raw = dist.code.isin(geo_codes).sum()
    say(f"  join to GeoJSON on code as filed: {matched_raw}/24 features matched; "
        f"unmatched register codes: {sorted(set(dist.code) - set(geo_codes))}")
    # (1) code formatting: case / internal space
    code_fixed = dist.code.str.replace(" ", "", regex=False).str.upper()
    n_code = int((code_fixed != dist.code).sum())
    say(f"  codes needing case/space repair: "
        f"{list(zip(dist.code[code_fixed != dist.code], code_fixed[code_fixed != dist.code]))}")
    dist["code"] = code_fixed
    decide("District codes `d13`, `D 20` do not join to the GeoJSON",
           "Join on `code` matched only 22/24 GeoJSON features; the two "
           "unmatched codes differ only by case / an internal space",
           "Repair: strip spaces and upper-case the code (the true value is "
           "unambiguous); re-join matches 24/24", n_code)
    # (2) extra aggregate/sub-area row D00: accurate, but must not be in any sum
    extra = dist[~dist.code.isin(geo_codes)]
    say(f"  rows with no GeoJSON district: {extra[['code','district','population']].to_dict('records')}")
    say(f"  population with extra row kept: {dist.population.sum():,}; "
        f"without: {dist[dist.code.isin(geo_codes)].population.sum():,}")
    decide("Extra register row `D00` Qilabad Capital Territory (25th row)",
           "25 rows for 24 GeoJSON districts; D00 has no boundary, sits inside "
           "D17 Qilabad (lon/lat), and keeping it inflates population to "
           f"{dist.population.sum():,} and double-counts its boardings",
           "Exclude from the clean register (not repaired into a district, not "
           "summed): a row can be accurate and still not belong in the total",
           len(extra))
    d = dist[dist.code.isin(geo_codes)].copy().sort_values("code").reset_index(drop=True)
    # (3) boardings_annual recorded in thousands for 3 districts
    per_res = d.boardings_annual / d.population
    thousands = per_res < 1
    say(f"  boardings per resident as filed: min {per_res.min():.4f}, "
        f"{int(thousands.sum())} districts under 1/year: "
        f"{list(zip(d.code[thousands], d.boardings_annual[thousands]))}")
    d.loc[thousands, "boardings_annual"] *= 1000
    decide("`boardings_annual` in thousands for 3 districts (D05, D15, D23)",
           "Boardings per resident < 1/year for exactly those 3, vs 4.7-30.7 "
           "for the other 21; x1000 puts them at 20,437 / 18,733 / 11,921 "
           "per 1,000 residents, inside the others' range",
           "Repair: multiply those 3 values by 1,000 (unit error, true value "
           "recoverable); no other boardings value touched", int(thousands.sum()))
    # (4) fare_concession_pct as a fraction for 4 districts
    frac = d.fare_concession_pct <= 1
    say(f"  fare_concession_pct as filed: range {d.fare_concession_pct.min()}-"
        f"{d.fare_concession_pct.max()}; {int(frac.sum())} values <= 1: "
        f"{list(zip(d.code[frac], d.fare_concession_pct[frac]))}")
    d.loc[frac, "fare_concession_pct"] *= 100
    decide("`fare_concession_pct` stored as a fraction (0-1) for 4 districts",
           "4 values <= 1 (0.326-0.426) beside 20 values of 20.9-38.5 in a "
           "column whose unit is %",
           "Repair: multiply those 4 by 100; repaired range "
           f"{d.fare_concession_pct.min():.1f}-{d.fare_concession_pct.max():.1f}%",
           int(frac.sum()))
    # (5) road_km operator code -1
    road_code = d.road_km <= 0
    say(f"  road_km <= 0: {list(zip(d.code[road_code], d.road_km[road_code]))}; "
        f"usable {int((~road_code).sum())}/24")
    d.loc[road_code, "road_km"] = np.nan
    decide("`road_km = -1` operator code (D06, D16)",
           "Negative road length is impossible; the dictionary warns absence "
           "is coded, not blank",
           "Set to NaN (missing is not zero); rows kept, road_km usable 22/24",
           int(road_code.sum()))
    d["boardings_per_1000_residents"] = d.boardings_annual / d.population * 1000
    say(f"  CLEAN register: {len(d)} rows, one per code; GeoJSON matched "
        f"{int(d.code.isin(geo_codes).sum())}/24")
    say(f"  population {d.population.sum():,}; households {d.households.sum():,}; "
        f"boardings_annual {d.boardings_annual.sum():,}")
    say(f"  boardings per 1,000 residents: {d.boardings_per_1000_residents.min():,.0f}-"
        f"{d.boardings_per_1000_residents.max():,.0f}, pooled "
        f"{d.boardings_annual.sum() / d.population.sum() * 1000:,.0f} "
        f"(denominator population range {d.population.min():,}-{d.population.max():,})")
    say(f"  fare_concession_pct {d.fare_concession_pct.min():.1f}-"
        f"{d.fare_concession_pct.max():.1f}; road_km usable {int(d.road_km.notna().sum())}/24")
    r_count = np.corrcoef(d.boardings_annual, d.population)[0, 1]
    r_rate = np.corrcoef(d.boardings_per_1000_residents, d.population)[0, 1]
    top_count = d.nlargest(3, "boardings_annual").code.tolist()
    top_rate = d.nlargest(3, "boardings_per_1000_residents").code.tolist()
    top5 = d.nlargest(5, "population")
    say(f"  r(boardings, population)={r_count:+.3f}; r(rate per 1,000, population)={r_rate:+.3f}")
    say(f"  top 3 by count {top_count}; top 3 by rate {top_rate}; "
        f"on both: {sorted(set(top_count) & set(top_rate))}")
    say(f"  5 most populous ({', '.join(top5.code)}): "
        f"{top5.area_km2.sum() / d.area_km2.sum() * 100:.1f}% of land, "
        f"{top5.population.sum() / d.population.sum() * 100:.1f}% of people")
    say(f"  impossible-value scan: population/households/area/stops/vehicles "
        f"all > 0: {bool((d[['population','households','area_km2','stops','vehicles_registered']] > 0).all().all())}; "
        f"lon {d.lon.min()}-{d.lon.max()}, lat {d.lat.min()}-{d.lat.max()} (degrees, never an area)")

    # ------------------------------------------------ routes (3 kinds)
    say("\n== routes.csv (route table) ==")
    routes = pd.read_csv(data / "routes.csv", dtype={"route_id": str, "mode": str})
    audit_frame(routes, ["route_id"])
    say(f"  mode labels as filed ({routes['mode'].nunique()}): "
        f"{routes['mode'].value_counts().to_dict()}")
    mode_map = {"metro": "Metro", "brt": "BRT", "bus rapid transit": "BRT",
                "bus": "Bus", "ferry": "Ferry"}
    routes["mode"] = routes["mode"].str.strip().str.lower().map(mode_map)
    assert routes["mode"].notna().all()
    say(f"  mode after repair ({routes['mode'].nunique()}): "
        f"{routes['mode'].value_counts().to_dict()}")
    decide("Route `mode` has 6 labels for 4 modes (`brt`, `Bus Rapid Transit`)",
           "value_counts() on mode: BRT 3 + brt 2 + Bus Rapid Transit 1 beside "
           "Bus 22, Metro 4, Ferry 4",
           "Repair: case-fold and map the long name to BRT; 36 routes = "
           "Bus 22, BRT 6, Metro 4, Ferry 4", 3)
    punct_code = routes.punctuality_pct > 100
    say(f"  punctuality_pct > 100: {list(zip(routes.route_id[punct_code], routes.punctuality_pct[punct_code]))}; "
        f"usable {int((~punct_code).sum())}/36, range "
        f"{routes.loc[~punct_code, 'punctuality_pct'].min()}-"
        f"{routes.loc[~punct_code, 'punctuality_pct'].max()}")
    routes.loc[punct_code, "punctuality_pct"] = np.nan
    decide("`punctuality_pct = 999` operator code on 3 routes",
           "A percentage above 100 cannot occur; exactly 999.0 three times",
           "Set to NaN; routes kept for boardings/crowding, punctuality "
           "usable 33/36 and every use states n=33", int(punct_code.sum()))
    cost_code = routes.cost_recovery_pct == 0
    say(f"  cost_recovery_pct == 0: {routes.route_id[cost_code].tolist()} "
        f"(all other values {routes.loc[~cost_code, 'cost_recovery_pct'].min()}-"
        f"{routes.loc[~cost_code, 'cost_recovery_pct'].max()})")
    routes.loc[cost_code, "cost_recovery_pct"] = np.nan
    decide("`cost_recovery_pct = 0` operator code on 2 routes (R022, R033)",
           "Zero fare revenue on routes carrying "
           f"{routes.loc[cost_code, 'boardings_annual'].sum():,} boardings is "
           "not a measurement; 0 is the dictionary's code case",
           "Set to NaN (missing is not zero); usable 34/36", int(cost_code.sum()))
    routes["n_districts_served"] = routes.districts_served.str.count(";") + 1
    served = sorted({c for s in routes.districts_served for c in s.split(";")})
    say(f"  districts_served codes all in register: {set(served) <= set(d.code)} "
        f"({len(served)} distinct); routes serving >1 district: "
        f"{int((routes.n_districts_served > 1).sum())}/36, mean "
        f"{routes.n_districts_served.mean():.2f}, max {routes.n_districts_served.max()}")
    ov = dashlib.overlap_factor(routes, "route_id", "districts_served", "boardings_annual")
    say(f"  overlap_factor(boardings by district served): true total "
        f"{ov['true_total']:,.0f}, attributed to every district served "
        f"{ov['attributed_total']:,.0f} = {ov['factor']:.3f}x "
        f"({ov['units_multi']}/{ov['units']} routes in >1 district, "
        f"exclusive={ov['exclusive']}) — a by-district filter must never be summed")
    say(f"  route boardings summed once each: {routes.boardings_annual.sum():,}; "
        f"register {d.boardings_annual.sum():,}; difference "
        f"{routes.boardings_annual.sum() - d.boardings_annual.sum():,} boardings "
        f"(reported, not smoothed over)")
    say(f"  crowding_index range {routes.crowding_index.min()}-{routes.crowding_index.max()} "
        f"(>1 = over capacity: {int((routes.crowding_index > 1).sum())}/36 routes); "
        f"length/fleet/stops all > 0: "
        f"{bool((routes[['length_km','stops','fleet']] > 0).all().all())}")

    # ------------------------------------------------ daily returns (5 kinds)
    say("\n== ridership_daily.csv (daily control-room returns) ==")
    daily = pd.read_csv(data / "ridership_daily.csv", dtype={"date": str, "mode": str})
    audit_frame(daily, [])
    say(f"  modes as filed: {daily['mode'].value_counts().to_dict()}; "
        f"rows are shuffled (not date-ordered: "
        f"{not daily.date.is_monotonic_increasing})")
    iso = daily.date.str.match(r"^\d{4}-\d{2}-\d{2}$")
    slash = daily.loc[~iso, "date"].str.split("/", expand=True).astype(int)
    fail_mf = int((slash[0] > 12).sum())
    silent = int(((slash[0] <= 12)).sum())
    silent_diff = int(((slash[0] <= 12) & (slash[0] != slash[1])).sum())
    say(f"  date formats: ISO YYYY-MM-DD {int(iso.sum())} rows; DD/MM/YYYY "
        f"{int((~iso).sum())} rows. A month-first parse would fail on {fail_mf} "
        f"of the slash rows and silently accept {silent} "
        f"({silent_diff} as a different day, {silent - silent_diff} where day=month)")
    parsed = pd.Series(pd.NaT, index=daily.index, dtype="datetime64[ns]")
    parsed.loc[iso] = pd.to_datetime(daily.loc[iso, "date"], format="%Y-%m-%d")
    parsed.loc[~iso] = pd.to_datetime(daily.loc[~iso, "date"], format="%d/%m/%Y")
    assert parsed.notna().all()
    daily["date"] = parsed
    decide("385 daily dates filed as DD/MM/YYYY beside ISO dates",
           "Regex split: 1,774 ISO + 385 slash dates; slash first field runs "
           "to 31, so it is day-first (230 would fail month-first, 155 would "
           "be silently misread)",
           "Parse each format explicitly (%Y-%m-%d / %d/%m/%Y), never a "
           "guessing parser; sort by parsed date, never plot as text/row number",
           int((~iso).sum()))
    dup_mask = daily.duplicated(subset=list(daily.columns), keep="first")
    dup_rows = daily[dup_mask]
    say(f"  exact re-submissions after date parsing (all values identical; "
        f"only 23 are byte-identical as filed because some copies carry the "
        f"other date format): {int(dup_mask.sum())} extra rows, "
        f"modes {dup_rows['mode'].unique().tolist()}, months "
        f"{sorted(dup_rows.date.dt.strftime('%Y-%m').unique())}, "
        f"boardings double-counted {dup_rows.boardings.sum():,}")
    daily = daily[~dup_mask].copy()
    decide("30 exact re-submitted daily rows (Bus, May 2026)",
           "30 rows duplicated on every column, all Bus, all May 2026; that "
           "month-mode boardings total is exactly 2.00x with them in",
           "Drop the second copy of each exact duplicate (keep first); "
           "2,159 -> 2,129 rows", int(dup_mask.sum()))
    impossible = daily.trips_on_time > daily.trips_operated
    say(f"  impossible rows (trips_on_time > trips_operated): {int(impossible.sum())}: "
        f"{[(str(r.date.date()), r.mode, int(r.trips_on_time), int(r.trips_operated)) for r in daily[impossible].itertuples()]}")
    say(f"  other impossible scans: operated>scheduled "
        f"{int((daily.trips_operated > daily.trips_scheduled).sum())}, "
        f"negative boardings/delay {int(((daily.boardings < 0) | (daily.delay_minutes < 0)).sum())}, "
        f"zero scheduled {int((daily.trips_scheduled <= 0).sum())}")
    daily["punctuality_usable"] = ~impossible
    daily.loc[impossible, "trips_on_time"] = np.nan
    decide("7 daily rows with on-time departures exceeding operated departures",
           "trips_on_time > trips_operated by 3-21 on 7 rows (BRT 3, Metro 2, "
           "Ferry 2); no other impossible combination occurs",
           "True on-time count is unknowable (only bounded above), so set "
           "trips_on_time to NaN and flag punctuality_usable=False; rows kept "
           "for boardings (which are plausible and reconcile below), excluded "
           "from every punctuality numerator AND denominator",
           int(impossible.sum()))
    daily = daily.sort_values(["date", "mode"]).reset_index(drop=True)
    span = pd.date_range("2025-04-01", "2026-09-30", freq="D")
    slots = pd.MultiIndex.from_product([span, MODES], names=["date", "mode"])
    present = set(zip(daily.date, daily["mode"]))
    missing = pd.DataFrame([s for s in slots if s not in present],
                           columns=["date", "mode"])
    say(f"  reporting span {daily.date.min().date()} -> {daily.date.max().date()}: "
        f"{len(span)} days x 4 modes = {len(slots):,} slots; filed {len(daily):,}; "
        f"never filed {len(missing)} "
        f"({missing['mode'].value_counts().reindex(MODES).to_dict()})")
    for mode, g in missing.groupby("mode"):
        runs = g.date.groupby((g.date.diff().dt.days != 1).cumsum()).agg(["min", "max", "count"])
        worst = runs.loc[runs["count"].idxmax()]
        say(f"    longest {mode} gap: {int(worst['count'])} days "
            f"({worst['min'].date()} -> {worst['max'].date()})")
    decide("63 mode-days never filed, incl. a 14-day Metro block and a partial tail",
           "Full calendar reindex (548 x 4 = 2,192 slots) minus filed rows: "
           "63 missing (Ferry 22, Bus 19, Metro 18, BRT 4); Metro "
           "2026-02-09->2026-02-22 unfiled; Bus and Ferry stop after "
           "2026-09-21 (18 of 36 slots filed from 2026-09-22)",
           "Missing is not zero: gaps stay missing (lines break / months "
           "flagged with days filed); Sep 2026 is a partial final period and "
           "is excluded from every trend, share and quarter comparison",
           len(missing))
    say(f"  slots filed from 2026-09-22: "
        f"{int((daily.date >= '2026-09-22').sum())}/36 "
        f"({daily[daily.date >= '2026-09-22']['mode'].value_counts().to_dict()}); "
        f"last filed per mode: "
        f"{ {m: str(g.date.max().date()) for m, g in daily.groupby('mode')} }")
    w12 = daily[(daily.date >= "2025-09-01") & (daily.date <= "2026-08-31")]
    say(f"  boardings, 12 months to 2026-08-31: {w12.boardings.sum():,} = "
        f"{w12.boardings.sum() / d.boardings_annual.sum() * 100:.1f}% of the "
        f"register's {d.boardings_annual.sum():,}; the missing "
        f"{100 - w12.boardings.sum() / d.boardings_annual.sum() * 100:.1f}% is "
        f"the unfiled days (a finding, not smoothed over)")
    say(f"  denominator range for punctuality: trips_operated "
        f"{daily.trips_operated.min():,}-{daily.trips_operated.max():,} per mode-day; "
        f"punctuality is always sum(on_time)/sum(operated), never a mean of %")

    # ------------------------------------------------ fare table (1 kind)
    say("\n== fare_revenue.csv (published fare table; unit = journeys) ==")
    fare = pd.read_csv(data / "fare_revenue.csv", dtype={"month": str})
    audit_frame(fare, [])
    say(f"  months {fare.month.min()}..{fare.month.max()} ({fare.month.nunique()}), "
        f"modes {sorted(fare['mode'].unique())}, ticket types "
        f"{fare.ticket_type.value_counts().to_dict()}")
    for value in ["trips", "revenue_pkr"]:
        dd = dashlib.drilldown_check(fare, "ticket_type", value,
                                     within=("month", "mode"),
                                     total_label="All tickets")
        say(f"  drilldown_check({value}): {dd['parts_rows']} part rows + "
            f"{dd['total_rows']} total rows; summing every row = "
            f"{dd['sum_all_pct']:.1f}% of the parts; parts reconcile with the "
            f"published 'All tickets' total in every month-mode: "
            f"{dd['reconciles']} (worst disagreement {dd['worst_abs']:,.0f})")
    fare_clean = fare[fare.ticket_type != "All tickets"].copy()
    decide("'All tickets' rows are published totals filed among the parts",
           "drilldown_check: 216 parts + 72 totals; summing every row gives "
           "exactly 200.0% of journeys and of revenue; parts agree with the "
           "declared total exactly in all 72 month-modes",
           "Exclude the 72 total rows from the clean parts table (kept only "
           "as the reconciliation check above); parts are mutually exclusive "
           "by ticket type within month-mode", 72)
    say(f"  CLEAN fare parts: {len(fare_clean)} rows; journeys (18 months) "
        f"{fare_clean.trips.sum():,}; revenue {fare_clean.revenue_pkr.sum():,} PKR; "
        f"mean fare {fare_clean.revenue_pkr.sum() / fare_clean.trips.sum():.1f} PKR/journey")
    say(f"  boardings (daily, all filed days) / journeys (fare parts) = "
        f"{daily.boardings.sum() / fare_clean.trips.sum():.3f} — about 1,300 "
        f"boardings per 1,000 journeys; the units are never co-plotted")
    complete = fare_clean[fare_clean.month <= "2026-08"]
    a = complete[complete.month == "2025-04"].groupby("mode")[["trips", "revenue_pkr"]].sum()
    b = complete[complete.month == "2026-08"].groupby("mode")[["trips", "revenue_pkr"]].sum()
    say(f"  complete months 2025-04 -> 2026-08 (Sep 2026 excluded with the "
        f"partial daily tail): journeys {(b.trips.sum() / a.trips.sum() - 1) * 100:+.1f}%, "
        f"revenue {(b.revenue_pkr.sum() / a.revenue_pkr.sum() - 1) * 100:+.1f}%, "
        f"mean fare {a.revenue_pkr.sum() / a.trips.sum():.2f} -> "
        f"{b.revenue_pkr.sum() / b.trips.sum():.2f} PKR")
    for mode in MODES:
        say(f"    {mode}: journeys {(b.loc[mode, 'trips'] / a.loc[mode, 'trips'] - 1) * 100:+.1f}%, "
            f"share {a.loc[mode, 'trips'] / a.trips.sum() * 100:.1f}% -> "
            f"{b.loc[mode, 'trips'] / b.trips.sum() * 100:.1f}% of journeys, "
            f"{b.loc[mode, 'revenue_pkr'] / b.revenue_pkr.sum() * 100:.1f}% of "
            f"2026-08 revenue; fare/journey "
            f"{a.loc[mode, 'revenue_pkr'] / a.loc[mode, 'trips']:.1f} -> "
            f"{b.loc[mode, 'revenue_pkr'] / b.loc[mode, 'trips']:.1f} PKR")
    aug_at_apr_fares = float((b.trips * (a.revenue_pkr / a.trips)).sum())
    say(f"  revenue counterfactual: 2026-08 journeys at 2025-04 mode fares = "
        f"{aug_at_apr_fares:,.0f} PKR ({(aug_at_apr_fares / a.revenue_pkr.sum() - 1) * 100:+.1f}% "
        f"vs 2025-04) vs actual {(b.revenue_pkr.sum() / a.revenue_pkr.sum() - 1) * 100:+.1f}% — "
        f"revenue outran journeys through mix toward Metro, not fare rises "
        f"(within-mode fares are near-flat)")

    # ------------------------------------------------ reversal + channel plan
    say("\n== headline decomposition (Task D anchor) ==")
    usable = daily[daily.punctuality_usable]
    q1 = usable[(usable.date >= "2025-04-01") & (usable.date <= "2025-06-30")]
    q2 = usable[(usable.date >= "2026-04-01") & (usable.date <= "2026-06-30")]
    dec = dashlib.rate_decomposition(q1, q2, "mode", "trips_on_time", "trips_operated")
    say(f"  network on-time 2025 Q2 {dec['rate_before']:.2f}% -> 2026 Q2 "
        f"{dec['rate_after']:.2f}% ({dec['change']:+.2f} pts); within "
        f"{dec['within']:+.2f} pts, mix {dec['mix']:+.2f} pts, "
        f"reversal={dec['reversal']}")
    say(dec["groups"].round(2).to_string())
    say("  (pooled counts, 7 impossible rows excluded from numerator and "
        "denominator; window = two complete quarters, declared on the screen)")

    say("\n== channel plan for the Task D screen (channel_conflicts) ==")
    cc = dashlib.channel_conflicts(SCREEN_PANELS)
    say(f"  panels: {[p['panel'] for p in SCREEN_PANELS]}")
    say(f"  channels_used: {cc['channels_used']}")
    say(f"  conflicts: {cc['conflicts']}  ok={cc['ok']}")
    say(f"  redundant (deliberate): {cc['redundant']}")
    say(f"  positional (reported, not flagged): {cc['positional']}")
    assert cc["ok"], "screen channel plan must have no conflicts"

    say("\n== palette check (cvd_report) ==")
    hexes = [MODE_COLORS[m] for m in MODES]
    say(f"  mode palette (Metro/BRT/Bus/Ferry): {hexes} "
        f"(Okabe-Ito series + 4th slot for Ferry)")
    for kind in ["deutan", "protan", "tritan"]:
        say(f"  vizlib.cvd_report(palette, {kind!r}):")
        # cvd_report prints; capture its lines into the audit as well
        sim = vizlib.simulate_cvd(hexes, kind)
        for mode, h, s in zip(MODES, hexes, sim):
            say(f"    {mode:<6} {h} -> {s}")
        i, j, hi, hj, de = vizlib.worst_pair(hexes, kind)
        say(f"    worst pair {MODES[i-1]}/{MODES[j-1]} deltaE {de:.1f} "
            f"({vizlib.verdict(de)})")
    i, j, hi, hj, de = vizlib.worst_pair(hexes)
    say(f"  worst pair, normal vision: {MODES[i-1]}/{MODES[j-1]} deltaE {de:.1f} "
        f"({vizlib.verdict(de)})")
    say("  The 4th (Ferry) slot drops the deutan margin into 'needs a second "
        "channel' territory, so every mode is ALSO direct-labelled and given "
        "its own marker shape (o/s/^/D) wherever identity matters; identity "
        "is never colour alone. Map lightness is a single-hue sequential "
        "(Blues), checked by class breaks printed on the figure.")

    # ------------------------------------------------ write outputs
    clean_dir = HERE / "clean"
    clean_dir.mkdir(exist_ok=True)
    d_out = d.sort_values("code")
    routes_out = routes.sort_values("route_id")
    daily_out = daily.copy()
    daily_out["date"] = daily_out.date.dt.strftime("%Y-%m-%d")
    fare_out = fare_clean.sort_values(["month", "mode", "ticket_type"])
    for name, frame in [("district_transit_clean.csv", d_out),
                        ("routes_clean.csv", routes_out),
                        ("ridership_daily_clean.csv", daily_out),
                        ("fare_revenue_clean.csv", fare_out)]:
        frame.to_csv(clean_dir / name, index=False)
        say(f"wrote clean/{name} ({len(frame):,} rows)")

    header = [
        "# Part A decisions — Week 7 (Mohammad Usman Ghani, DS_001)",
        "",
        "All data synthetic, generated for CDB601220. One row per decision; "
        "generated by `partA_process.py` from the raw files (no hand-edited CSV). "
        "Repair = the true value is stated and why; exclude/NaN = it cannot be "
        "stated. Boardings and journeys are different units throughout.",
        "",
        "| What | How detected | Rule applied | Rows affected |",
        "|---|---|---|---|",
    ]
    rows = [f"| {w} | {det} | {rule} | {n} |" for w, det, rule, n in decisions]
    footer = [
        "",
        f"Reconciliation (reported, not smoothed): register boardings "
        f"{d.boardings_annual.sum():,} vs route boardings {routes.boardings_annual.sum():,} "
        f"(difference {routes.boardings_annual.sum() - d.boardings_annual.sum():,}); "
        f"daily returns account for {w12.boardings.sum():,} boardings in the 12 months "
        f"to 2026-08-31 ({w12.boardings.sum() / d.boardings_annual.sum() * 100:.1f}% of the "
        f"register — the rest is unfiled days). Attributing each route's boardings to "
        f"every district it serves gives {ov['attributed_total']:,.0f} = {ov['factor']:.3f}x "
        f"the network total, so no by-district sum is ever shown. "
        f"Boardings/journeys = {daily.boardings.sum() / fare_clean.trips.sum():.3f}.",
        "",
    ]
    (HERE / "partA_decisions.md").write_text(
        "\n".join(header + rows + footer), encoding="utf-8")
    say("wrote partA_decisions.md")
    (HERE / "partA_audit.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print("wrote partA_audit.txt")


if __name__ == "__main__":
    main()
