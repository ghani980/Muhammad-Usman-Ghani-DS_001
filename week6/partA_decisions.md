# Task A decisions — Mohammad Usman Ghani (DS_001)

Synthetic data generated for CDB601220. One row per decision; counts are
computed by `partA_process.py` from the raw files (see `partA_audit.txt`).
Repair = the true value can be stated and why; drop = it cannot; a code
becomes missing, never zero. Eleven defect kinds: 4 register + 6 daily +
1 generation (rows 1-4, 5-10, 11); row 12 is handling, not a defect.

| # | What | How detected | Rule applied | Rows affected |
|---|---|---|---|---|
| 1 | Duplicate district D11: 'Kotla' vs 'Kotla City', near-identical counts | `code` unique 24 of 25 rows; GeoJSON name for D11 is 'Kotla' | Drop the 'Kotla City' near-duplicate, keep 'Kotla' (name matches the boundary file; keeping it also reproduces the brief's interruption total). Do not average or sum the two | 1 dropped |
| 2 | `households` for D21 is 182 against population 1,081,000 (5,940 persons/household) | Persons-per-household range check: every other district 5.70-7.36 | Repair: a dropped ',000'; multiply by 1,000 -> 182,000 (5.94 persons/household, inside the band). Rule: ratio outside 4-10 and x1000 lands inside the observed band | 1 repaired |
| 3 | `electrification_pct` is text: some values carry '%', 3 are blank (D06, D14, D23) | dtype is text; '%' count and blank count in audit | Strip '%', parse numeric; blanks stay missing (missing is not zero, no imputation). Charts using it must declare n=21 | 2 parsed, 3 missing kept |
| 4 | `outage_minutes` = -1 for D09, D20 | Negative duration; -1 is the operator code (cf. dictionary) | Set to missing, keep the rows; mean interruption length then has n=22 of 24, declared wherever used | 2 set missing |
| 5 | Mixed date formats in `grid_daily`: ISO plus DD/MM/YYYY (all Nov 2025) | Format-pattern count; slash first field reaches 30, second never exceeds 11, so day-first | Parse each format explicitly (`%Y-%m-%d` / `%d/%m/%Y`), never dayfirst-guess the ISO rows; sort by zone, date (file arrives shuffled) | 174 reparsed, 3061 sorted |
| 6 | Duplicate (zone, date) returns | Key-uniqueness check on (zone, date) | Keep first report per zone-day, drop later duplicates (12 exact; 3 conflict only in peak/outage, cumulative identical, so energy is unaffected either way) | 15 dropped |
| 7 | Zone-days never reported (gaps in the calendar) | `tslib.audit_index` per zone against the full 529-day calendar | Keep gaps as gaps: no zero-fill, no interpolation. Energy over a gap is the interval total with `interval_days` recorded; time charts use reported days only and declare n | 128 missing of 3,174 slots (P1 12, P2 21, P3 15, P4 24, P5 36, P6 20) |
| 8 | `peak_load_mw` = -1, the SCADA not-available code | Negative peak; next smallest reading is 914 MW | Set to missing, keep rows; peak means exclude them and declare the count | 46 set missing |
| 9 | `cumulative_mwh` is a meter counter (a level), not energy | Dictionary + monotonic rise within zone; summing P1 June 2026 gives 479x the differenced value | Never sum/average the counter. Energy = change since previous report, attributed to the later (end-of-day) date; first report per zone has no energy value | 3046 rows carry interval energy (3039 usable) |
| 10 | Meter reset: P4 reading falls to 1,180 MWh on 2026-02-17, then climbs normally | Exactly 1 negative difference in 3046 zone-days | New meter: start `meter_segment` 2 for P4; energy on 2026-02-17 is missing (install time unknown), later differences are valid within the segment. No offset invented to splice the levels | 1 interval set missing |
| 11 | Generation file contains its own total ('All sources / Total') among the parts | Exclusivity check: 8 parts sum to the published total within 2 MWh every month; all 9 rows sum to 200.0% | Parts file keeps the 8 mutually exclusive categories (144 rows); the 18 total rows move to `generation_monthly_totals.csv`, never stacked with parts | 18 total rows separated |
| 12 | Partial final month: daily file ends 2026-09-11 (11 days/zone) | Calendar audit `partial_tail` | Keep the rows in clean data; monthly charts stop at Aug 2026 and declare the exclusion, so a partial month is never drawn at full weight | 66 zone-days excluded from monthly charts only |

Flagged anchor mismatch: P1 June 2026 energy is 1,199,207 MWh by
end-of-day attribution (dictionary) vs the brief's 1,200,239 MWh, which is
reproduced exactly by start-date (forward-difference) attribution. See
`partA_audit.txt`; the one-day shift changes no conclusion.
