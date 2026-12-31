"""Week 1 Task 4 — Pick the right chart, five times (mpg.csv).
Mohammad Usman Ghani (DS_001). Run: python task4_mpg.py

horsepower is missing for 6 of 398 cars; none of the five questions uses
horsepower, so no rows are excluded anywhere in this task (stated on charts).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from _week1_common import (BLUE, GREY, LIGHT_GREY, ORANGE, VERMILLION,
                           data_dir, footnote, save, title_block)

NOTE = "Dataset n = 398 cars; horsepower missing for 6 cars but not used in this chart, so no rows excluded."


def main():
    df = pd.read_csv(data_dir() / "mpg.csv")
    df["year"] = 1900 + df["model_year"]
    assert len(df) == 398 and df["horsepower"].isna().sum() == 6
    by_year = df.groupby("year")["mpg"].agg(["mean", "median", "std", "count"])
    print(by_year.round(2).to_string())
    print(df.groupby("origin")["mpg"].agg(["count", "mean", "median", "std"]).round(2))

    # ---- Q1 Trend over time -> line of yearly means ------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(by_year.index, by_year["mean"], color=BLUE, lw=2.6, marker="o", ms=4)
    for yr in (1970, 1980, 1982):
        v = by_year.loc[yr, "mean"]
        ax.annotate(f"{yr}: {v:.1f} mpg", (yr, v), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    fontweight="bold", color=BLUE)
    title_block(ax, "Cars got much more fuel-efficient, with the big jump after 1979",
                "Mean fuel efficiency by model year (line = trend over ordered time)")
    ax.set_xlabel("Model year"); ax.set_ylabel("Mean mpg")
    footnote(fig, NOTE)
    save(fig, "task4a_q1_mpg_over_time_line.png")

    # ---- Q2 Group comparison with spread -> box plot, sorted by median ----
    order = df.groupby("origin")["mpg"].median().sort_values(ascending=False).index.tolist()
    labels = {"japan": "Japan", "europe": "Europe", "usa": "USA"}
    data = [df[df["origin"] == o]["mpg"] for o in order]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="#222222", lw=2))
    for patch, colour in zip(bp["boxes"], [BLUE, ORANGE, GREY]):
        patch.set_facecolor(colour); patch.set_alpha(0.75)
    ax.set_xticklabels([f"{labels[o]}\n(n = {len(d)}, median {d.median():.1f})"
                        for o, d in zip(order, data)])
    title_block(ax, "Japanese cars were most efficient and US cars least, with wide overlap",
                "Distribution of mpg by origin, sorted by median (box = quartiles, line = median)")
    ax.set_ylabel("mpg")
    footnote(fig, NOTE + " Origins sorted by median mpg, not alphabetically.")
    save(fig, "task4b_q2_mpg_by_origin_boxplot.png")

    # ---- Q3 Relationship between two numbers -> scatter -------------------
    r = df["weight"].corr(df["mpg"])
    coef = np.polyfit(df["weight"], df["mpg"], 1)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.scatter(df["weight"], df["mpg"], s=22, color=BLUE, alpha=0.65,
               edgecolors="white", linewidths=0.3)
    xs = np.linspace(df["weight"].min(), df["weight"].max(), 50)
    ax.plot(xs, np.polyval(coef, xs), color=VERMILLION, lw=2.4,
            label=f"Least-squares fit (r = {r:.2f})")
    title_block(ax, f"Heavier cars are far less fuel-efficient (r = {r:.2f})",
                "Each point is one car; the relationship is strong and slightly curved")
    ax.set_xlabel("Weight (lb)"); ax.set_ylabel("mpg")
    ax.legend()
    footnote(fig, NOTE)
    save(fig, "task4c_q3_weight_vs_mpg_scatter.png")
    print(f"\nweight-mpg Pearson r = {r:.3f}, Spearman = "
          f"{stats.spearmanr(df['weight'], df['mpg']).statistic:.3f}")

    # ---- Q4 Distribution of a discrete count -> bar chart -----------------
    cyl = df["cylinders"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colours = [BLUE if c == 4 else LIGHT_GREY for c in cyl.index]
    bars = ax.bar(cyl.index.astype(str), cyl.values, color=colours, width=0.62)
    for bar, v in zip(bars, cyl.values):
        ax.annotate(f"{v}\n({v / len(df) * 100:.1f}%)",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set_ylim(0, cyl.max() * 1.18)  # bars start at zero
    title_block(ax, "Half the fleet has 4 cylinders; 8-cylinder cars are a quarter of it",
                "Cars by number of cylinders (discrete counts, in numeric order; blue = the mode)")
    ax.set_xlabel("Cylinders"); ax.set_ylabel("Cars")
    footnote(fig, NOTE + " Bars start at zero.")
    save(fig, "task4d_q4_cylinders_bar.png")
    print("\ncylinders:\n", cyl.to_string())

    # ---- Q5 Is Q1 explained by Q3? Scatter coloured by era ---------------
    early = df[df["year"] <= 1974]; late = df[df["year"] >= 1980]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for sub, colour, lab in [
            (early, GREY, f"1970–74 (n = {len(early)}, mean {early['weight'].mean():,.0f} lb, "
                          f"{early['mpg'].mean():.1f} mpg)"),
            (late, VERMILLION, f"1980–82 (n = {len(late)}, mean {late['weight'].mean():,.0f} lb, "
                               f"{late['mpg'].mean():.1f} mpg)")]:
        ax.scatter(sub["weight"], sub["mpg"], s=26, alpha=0.7, color=colour,
                   label=lab, edgecolors="white", linewidths=0.3)
        c = np.polyfit(sub["weight"], sub["mpg"], 1)
        xs = np.linspace(sub["weight"].min(), sub["weight"].max(), 50)
        ax.plot(xs, np.polyval(c, xs), color=colour, lw=2.4)
    title_block(ax, "Cars got lighter AND more efficient at any given weight",
                "Weight vs mpg for early vs late cars — the late cloud is shifted left and up "
                "(no dual axis needed)")
    ax.set_xlabel("Weight (lb)"); ax.set_ylabel("mpg")
    ax.legend(fontsize=9)
    footnote(fig, f"1975–79 cars (n = {len(df) - len(early) - len(late)}) omitted from this "
                  "contrast chart only, to separate the eras. " + NOTE)
    save(fig, "task4e_q5_era_scatter.png")

    # Weight-adjusted check quoted in the written answers.
    import statsmodels.formula.api as smf
    fit = smf.ols("mpg ~ weight + C(year)", data=df).fit()
    print(f"\nmpg ~ weight + year dummies: R^2 = {fit.rsquared:.3f}; "
          f"1982 vs 1970 at equal weight = {fit.params['C(year)[T.1982]']:.1f} mpg; "
          f"weight coef = {fit.params['weight']:.5f} mpg/lb")
    print(f"Mean weight 1970 = {df[df.year == 1970]['weight'].mean():,.0f} lb, "
          f"1982 = {df[df.year == 1982]['weight'].mean():,.0f} lb")

    # ---- Weakest chart redrawn: Q1 with the spread shown ------------------
    rng = np.random.default_rng(42)
    by_year["se"] = by_year["std"] / np.sqrt(by_year["count"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(df["year"] + rng.normal(0, 0.13, len(df)), df["mpg"],
               s=16, color=LIGHT_GREY, alpha=0.8, edgecolors="none",
               label="Individual cars (jittered)", zorder=1)
    ax.errorbar(by_year.index, by_year["mean"], yerr=1.96 * by_year["se"],
                color=BLUE, lw=2.6, marker="o", ms=4.5, capsize=3, zorder=3,
                label="Yearly mean ± 95% CI")
    for yr in (1970, 1980, 1982):
        v = by_year.loc[yr, "mean"]
        ax.annotate(f"{yr}: {v:.1f}", (yr, v), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    fontweight="bold", color=BLUE)
    title_block(ax, "Redraw of Q1: the post-1979 jump is real, but yearly means hid wide spread",
                "Grey = every car; blue = yearly mean with 95% confidence interval")
    ax.set_xlabel("Model year"); ax.set_ylabel("mpg")
    ax.legend(fontsize=9)
    footnote(fig, NOTE + " Yearly n ranges "
             f"{int(by_year['count'].min())}–{int(by_year['count'].max())} cars.")
    save(fig, "task4f_q1_redrawn_weakest.png")


if __name__ == "__main__":
    main()
