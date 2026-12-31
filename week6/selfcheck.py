"""Week 6 self-check, adapted from the course selfcheck.py
(https://github.com/UsmarHaider/data-visualization, week6/assignments).

Same checks as the original — toolkits import, data files readable,
matplotlib draws a projected map at 300 dpi — with data resolution via
$DV_DATA_DIR/week6/assignments/data, ./data, or
../../source/week6/assignments/data, so it runs from this folder.
Writes _selfcheck.png next to this script.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geolib  # noqa: E402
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
        if all((cand.resolve() / f).exists() for f in FILES):
            return cand.resolve()
    raise SystemExit(
        "Raw Week 6 data not found. Looked in: "
        + "; ".join(str(c.resolve()) for c in candidates)
        + f". Set DV_DATA_DIR to a checkout of {REPO_URL}.")


def main() -> None:
    data = find_data_dir()
    print("Week 6 self-check (adapted) — toolkits, data, one projected map")
    print("-" * 68)
    print(f"python {sys.version.split()[0]}  pandas {pd.__version__}  "
          f"numpy {np.__version__}  matplotlib {matplotlib.__version__}")
    print(f"vizlib palette {vizlib.PALETTE['series']}; "
          f"tslib {[n for n in ('audit_index', 'window_report', 'treemap')]}; "
          f"geolib {[n for n in ('breaks', 'choropleth', 'pcp')]}")
    for name in FILES:
        path = data / name
        if name.endswith(".csv"):
            cols = list(pd.read_csv(path, nrows=5).columns)
            print(f"{name:<20} readable, {len(cols)} columns: {', '.join(cols)}")
        else:
            n = len(json.loads(path.read_text())["features"])
            print(f"{name:<20} readable, {n} features")
    feats = geolib.read_geojson(data / "regions.geojson")
    area = {f["code"]: geolib.polygon_area_km2(f["ring"]) for f in feats}
    assert len(feats) == 24
    vizlib.style_defaults()
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    edges = geolib.choropleth(ax, feats, area, scheme="natural", k=5,
                              legend_title="land area (km²)")
    ax.set_title("Land area, not a finding — this map only proves\n"
                 "the toolkit draws on your machine", loc="left", fontsize=10)
    out = vizlib.save_fig(fig, HERE / "_selfcheck.png",
                          note="Self-check only. Synthetic data, CDB601220 Week 6.")
    plt.close(fig)
    print(f"geolib.choropleth 5 Jenks classes, {edges[0]:,.0f}-{edges[-1]:,.0f} km²")
    print(f"vizlib.save_fig wrote {Path(out).name} at 300 dpi")
    print("-" * 68)
    print("Self-check passed.")


if __name__ == "__main__":
    main()
