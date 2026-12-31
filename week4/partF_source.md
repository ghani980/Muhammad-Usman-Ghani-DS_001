# Part F (bonus) — source note

**Dataset:** Monthly mean atmospheric carbon dioxide concentration at
Mauna Loa Observatory, Hawaii (ppm), 1958–2001.

**This is a clearly labelled public dataset.** It is *not* course
synthetic data (unlike Parts A–E), it was *not* collected by me, and it
is *not* the Week 1 `flights.csv`. It is used to settle Week 1's open
question — *is the seasonal swing growing, or is the level growing?* —
on data other than the course files, as Part F requires.

- **Original source:** the Keeling Curve measurements, Scripps
  Institution of Oceanography, Mauna Loa Observatory (C. D. Keeling).
- **Copy used:** the version bundled with the Python `statsmodels`
  library, loaded in `partF_cycle.py` via
  `statsmodels.datasets.co2.load_pandas()` — so the script runs offline
  and reproducibly, with no download step that could change under the
  marker. **Access date: 2026-12-31.**
- **Shape as loaded:** 2,284 weekly readings, 1958-03-29 to 2001-12-29,
  59 missing. Aggregated in the script to 526 monthly means
  (mean of the weekly readings in each month); 5 months have no valid
  weekly reading and are interpolated **for the decomposition only**,
  declared on the figure and in the printed output.
- **Category column:** calendar month (Jan–Dec), derived from the
  timestamp in the script and stated as derived; it is the folding
  variable of the cycle plot. Span (43 years) far exceeds Part F's
  18-month minimum.
- **Audit:** `tslib.audit_index(monthly, "MS")` is run and printed by
  the script: sorted DatetimeIndex, 0 duplicates, 0 missing monthly
  periods in the resampled index (the 5 empty months are present as
  NaN values, counted above), no partial tail.
- **Caveat stated honestly:** the bundled copy ends in 2001, so the
  answer describes 1958–2001. The level rose +13.5% (1960s mean to
  1992–2001 mean) while the absolute seasonal swing was essentially
  unchanged (5.53 → 5.95 ppm, +7.6%), i.e. the swing *shrank* as a
  share of level (1.73% → 1.64%) — an additive seasonal pattern on a
  rising level, the opposite configuration from `flights.csv`.
