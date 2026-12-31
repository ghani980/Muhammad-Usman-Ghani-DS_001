"""Week 6 Task D (bonus D1) — Task B chart 3 rebuilt interactively in Plotly.

Hover any district for its exact values; use the buttons to filter by
supply zone; drag to zoom. Writes partD_interactive.html (self-contained,
Plotly.js inlined) next to this script. Reads clean/ from partA_process.py.
Mohammad Usman Ghani (DS_001). Synthetic data generated for CDB601220.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

clean = HERE / "clean" / "district_grid_clean.csv"
if not clean.exists():
    raise SystemExit("clean/district_grid_clean.csv missing — "
                     "run partA_process.py first.")
dist = pd.read_csv(clean)
r = dist["income_pc_usd"].corr(dist["outages_per_1000_households"])
pooled = dist["outages"].sum() / dist["households"].sum() * 1000
top3 = set(dist.nlargest(3, "outages_per_1000_households")["code"])

fig = go.Figure()
zones = ["All zones"] + sorted(dist["zone"].unique())
for i, zone in enumerate(zones):
    sub = dist if zone == "All zones" else dist[dist["zone"] == zone]
    fig.add_trace(go.Scatter(
        x=sub["income_pc_usd"], y=sub["outages_per_1000_households"],
        mode="markers+text",
        text=[c if c in top3 else "" for c in sub["code"]],
        textposition="top center",
        marker={
            "size": 42 * (sub["households"] / dist["households"].max()) ** 0.5,
            "color": ["#D55E00" if c in top3 else "#0072B2"
                      for c in sub["code"]],
            "opacity": 0.75, "line": {"color": "white", "width": 1},
            "sizemode": "diameter",
        },
        customdata=sub[["code", "district", "zone", "households", "outages",
                        "mean_outage_minutes", "solar_kw_per_household"]],
        hovertemplate=(
            "<b>%{customdata[0]} %{customdata[1]}</b> (zone %{customdata[2]})<br>"
            "Income: $%{x:,.0f}/person/year<br>"
            "Interruptions: %{y:.1f} per 1,000 households<br>"
            "Households: %{customdata[3]:,} · interruptions: %{customdata[4]:,}<br>"
            "Mean interruption: %{customdata[5]:.0f} min · "
            "rooftop solar: %{customdata[6]:.2f} kW/household<extra></extra>"),
        visible=(i == 0), name=zone,
    ))

buttons = []
for i, zone in enumerate(zones):
    visible = [j == i for j in range(len(zones))]
    buttons.append({"label": zone, "method": "update",
                    "args": [{"visible": visible},
                             {"title": f"Poorer districts get worse supply "
                                       f"(r = {r:+.2f}) — {zone}"}]})
fig.add_hline(y=pooled, line_dash="dash", line_color="#5B6573",
              annotation_text=f"pooled rate {pooled:.1f} per 1,000 households")
fig.update_layout(
    title=f"Poorer districts get worse supply (r = {r:+.2f}) — All zones",
    xaxis_title="Income per head (USD/person/year)",
    yaxis_title="Interruptions per 1,000 households (12 months)",
    updatemenus=[{"buttons": buttons, "direction": "down",
                  "x": 0.0, "y": 1.12, "showactive": True}],
    annotations=[{"text": "Bubble area = households; orange = 3 highest rates. "
                          "Hover for exact values, drag to zoom. n=24 districts; "
                          "mean duration missing for D09/D20 (code -1). "
                          "Synthetic data, CDB601220 Week 6.",
                  "xref": "paper", "yref": "paper", "x": 0, "y": -0.16,
                  "showarrow": False, "font": {"size": 11, "color": "#5B6573"}}],
    template="plotly_white", height=620,
)
out = HERE / "partD_interactive.html"
fig.write_html(out, include_plotlyjs="inline", full_html=True)
print(f"wrote {out.name} ({out.stat().st_size:,} bytes); r={r:+.3f}")
