"""Week 1 Task 1 — Prove why we visualize (datasaurus.csv).
Mohammad Usman Ghani (DS_001). Run: python task1_datasaurus.py
Outputs (next to this script): charts/task1_*.png, task1_summary_statistics.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _week1_common import BLUE, GREY, data_dir, footnote, save, title_block


def main():
    df = pd.read_csv(data_dir() / "datasaurus.csv")
    assert df["dataset"].nunique() == 13 and len(df) == 1846

    rows = []
    for name, g in df.groupby("dataset"):
        rows.append({
            "dataset": name, "n": len(g),
            "mean_x": g["x"].mean(), "mean_y": g["y"].mean(),
            "sd_x": g["x"].std(ddof=1), "sd_y": g["y"].std(ddof=1),
            "correlation_xy": g["x"].corr(g["y"]),
        })
    summary = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    from _week1_common import HERE
    summary.round(4).to_csv(HERE / "task1_summary_statistics.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print("\nRange (max-min) across the 13 datasets:")
    print((summary.drop(columns=["dataset", "n"]).max()
           - summary.drop(columns=["dataset", "n"]).min()).round(4).to_string())

    # Grid of 13 scatter plots, shared axes so shapes are directly comparable.
    names = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        g = df[df["dataset"] == name]
        ax.scatter(g["x"], g["y"], s=7, color=BLUE, alpha=0.75, linewidths=0)
        ax.set_title(name, fontsize=10)
        ax.set_xlim(0, 105); ax.set_ylim(0, 105)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(names):]:  # 2 spare panels: use one for the message
        ax.axis("off")
    axes.flat[len(names)].text(
        0.02, 0.85,
        "Every panel: n = 142\nmean x ≈ 54.27, mean y ≈ 47.84\n"
        "sd x ≈ 16.77, sd y ≈ 26.94\ncorrelation ≈ −0.06\n\n"
        "The table says these are\nthe same dataset.\nThe plots say otherwise.",
        fontsize=10.5, va="top", color="#222222")
    fig.suptitle("Identical summary statistics hide 13 completely different shapes",
                 fontsize=15, fontweight="bold", x=0.02, ha="left")
    fig.supxlabel("x"); fig.supylabel("y")
    footnote(fig, "Datasaurus Dozen (Matejka & Fitzmaurice, 2017), via course data. "
                  "n = 142 per panel, 1,846 total; no missing values. Shared axes on every panel.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    save(fig, "task1_datasaurus_scatter_grid.png")


if __name__ == "__main__":
    main()
