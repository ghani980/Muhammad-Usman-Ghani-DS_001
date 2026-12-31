# Part F (bonus) — sources

**Honesty note first:** this bonus map uses the clearly-labelled **public
course dataset**, not independently sourced real-world data. It demonstrates
the normalized-map method on a genuinely normalized rate, but it does not
claim the "data you found yourself" sourcing credit in TASKS.md Part F.
No real place is shown; the federation is fictional.

## Data source

- `district_health.csv` (population, area_km2 per district) from the
  CDB601220 Week 5 course repository:
  https://github.com/UsmarHaider/data-visualization
  (`week5/assignments/data/district_health.csv`).
- Synthetic data generated for CDB601220 from a fixed seed
  (see `DATA_DICTIONARY.md` in that folder).
- Extraction / download date: **2026-12-31**.

## Boundary source

- `districts.geojson` (24 fictional districts, codes D01–D24) from the
  same course repository (`week5/assignments/data/districts.geojson`).
- Extraction / download date: **2026-12-31**.
- No GADM / Natural Earth / OSM boundaries were used, so there is no
  boundary-version dispute to cite — another reason this is a method
  demonstration rather than a real-world bonus submission.

## Method (as printed on the figure)

- Rate: population density = `population / area_km2`
  (people per square kilometre) — a count normalized by land area.
- Classification: five natural-break (Jenks) classes; breaks printed in
  the legend. Chosen over quantile (forces equal counts) and
  equal-interval (dragged by the 327/km² maximum); GVF scores are printed
  by `partF_map.py`.
- Projection: Lambert cylindrical equal-area via `geolib` — a choropleth's
  coloured area is its encoding channel, so area must be preserved.
- Join on `code`: 24/24 matched, 0 failures. n=24, missing=0, nothing
  suppressed.

## What the raw-count version would have shown

A choropleth of raw population would simply darken the most populous
districts (D17, D09, D24, D13) and read as "where the people are" in
total, hiding crowding: D11 (4.09M people on 18,868 km², 217/km²) and
D13 (204/km²) are far more crowded than their headcounts suggest, while
the huge sparse districts D04 (95,678 km², 5.8/km²) and D16
(94,734 km², 6.5/km²) would borrow importance from their land area.
Density answers "how much pressure per unit land"; headcount does not.
