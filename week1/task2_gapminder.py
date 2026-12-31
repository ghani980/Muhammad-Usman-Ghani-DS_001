"""Week 1 Task 2 — Trends and the spaghetti problem (gapminder.csv).
Mohammad Usman Ghani (DS_001). Run: python task2_gapminder.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _week1_common import (BLUE, GREEN, GREY, LIGHT_GREY, ORANGE, PINK,
                           VERMILLION, data_dir, footnote, save, title_block)

CONTINENT_COLOURS = {"Africa": VERMILLION, "Americas": GREEN, "Asia": ORANGE,
                     "Europe": BLUE, "Oceania": PINK}


def main():
    df = pd.read_csv(data_dir() / "gapminder.csv")
    assert len(df) == 1704 and df.isna().sum().sum() == 0
    countries = sorted(df["country"].unique())

    # ---- 2.1 Deliberate anti-example: all 142 countries + legend ----------
    fig, ax = plt.subplots(figsize=(11, 6))
    for c in countries:
        g = df[df["country"] == c]
        ax.plot(g["year"], g["lifeExp"], lw=1)
    ax.legend(countries, ncol=8, fontsize=5, loc="upper left",
              bbox_to_anchor=(0, -0.13), title="142 countries (deliberately unreadable)")
    title_block(ax, "Deliberate anti-example: 142 lines and a legend nobody can use",
                "Life expectancy by country, 1952–2007 — kept only to show what not to do")
    ax.set_xlabel("Year"); ax.set_ylabel("Life expectancy (years)")
    footnote(fig, "n = 142 countries × 12 years = 1,704 rows; no missing values.")
    save(fig, "task2a_spaghetti_messy.png")

    # ---- 2.2a Fix by aggregation: population-weighted continent means -----
    def wmean(g):
        return np.average(g["lifeExp"], weights=g["pop"])
    agg = (df.groupby(["continent", "year"]).apply(wmean, include_groups=False)
             .rename("lifeExp").reset_index())
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for cont, g in agg.groupby("continent"):
        ax.plot(g["year"], g["lifeExp"], lw=2.4, marker="o", ms=3.5,
                color=CONTINENT_COLOURS[cont])
        last = g.iloc[-1]
        ax.annotate(f"{cont} {last['lifeExp']:.1f}", (last["year"], last["lifeExp"]),
                    xytext=(6, 0), textcoords="offset points", fontsize=10,
                    color=CONTINENT_COLOURS[cont], fontweight="bold", va="center")
    ax.set_xlim(1952, 2016)
    title_block(ax, "Life expectancy rose on every continent, but Africa lags Europe by 23 years",
                "Population-weighted mean life expectancy by continent, 1952–2007 (direct labels, no legend)")
    ax.set_xlabel("Year"); ax.set_ylabel("Life expectancy (years)")
    footnote(fig, "Population-weighted within continent-year, so large countries count more; "
                  "Oceania is only Australia + New Zealand. n = 1,704; no missing values.")
    save(fig, "task2b_continent_aggregate.png")
    print(agg.pivot(index="year", columns="continent", values="lifeExp")
          .loc[[1952, 2007]].round(2).to_string())

    # ---- 2.2b Fix by highlighting: grey context, 3 coloured countries -----
    highlight = {"Japan": BLUE, "China": GREEN, "Rwanda": VERMILLION}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for c in countries:
        if c in highlight:
            continue
        g = df[df["country"] == c]
        ax.plot(g["year"], g["lifeExp"], color=LIGHT_GREY, lw=0.9, zorder=1)
    for c, colour in highlight.items():
        g = df[df["country"] == c]
        ax.plot(g["year"], g["lifeExp"], color=colour, lw=2.6, marker="o", ms=3.5, zorder=3)
        last = g.iloc[-1]
        ax.annotate(f"{c} {last['lifeExp']:.1f}", (last["year"], last["lifeExp"]),
                    xytext=(6, 0), textcoords="offset points", fontsize=10,
                    color=colour, fontweight="bold", va="center")
    rw = df[(df["country"] == "Rwanda") & (df["year"] == 1992)].iloc[0]
    ax.annotate(f"Rwanda 1992: {rw['lifeExp']:.1f} years",
                (1992, rw["lifeExp"]), xytext=(-175, 22), textcoords="offset points",
                fontsize=9.5, color=VERMILLION,
                arrowprops=dict(arrowstyle="->", color=VERMILLION))
    ax.set_xlim(1952, 2018)
    title_block(ax, "Japan leads steadily; Rwanda's 1992 collapse is invisible in any average",
                "All 142 countries in grey; three highlighted and labelled directly (no legend)")
    ax.set_xlabel("Year"); ax.set_ylabel("Life expectancy (years)")
    footnote(fig, "Grey = the other 139 countries (context). n = 1,704; no missing values.")
    save(fig, "task2c_highlight_three_countries.png")

    # ---- Watch out: gdpPercap skew, raw vs log histogram ------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].hist(df["gdpPercap"], bins=40, color=GREY, edgecolor="white", lw=0.3)
    axes[0].set_title("Raw scale: most countries crushed at the left", fontsize=11)
    axes[0].set_xlabel("GDP per capita (US$, inflation-adjusted)")
    axes[0].set_ylabel("Country-years")
    axes[1].hist(np.log10(df["gdpPercap"]), bins=40, color=BLUE, edgecolor="white", lw=0.3)
    axes[1].set_title("Log$_{10}$ scale: the bulk of countries becomes visible", fontsize=11)
    axes[1].set_xlabel("log$_{10}$ GDP per capita")
    axes[1].set_ylabel("Country-years")
    fig.suptitle("GDP per capita is so skewed that a log scale is needed to see most countries",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left")
    footnote(fig, f"All 1,704 country-years pooled. Skewness = {df['gdpPercap'].skew():.2f} raw, "
                  f"{np.log10(df['gdpPercap']).skew():.2f} on log10 scale; median "
                  f"${df['gdpPercap'].median():,.0f}, max ${df['gdpPercap'].max():,.0f}. No missing values.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    save(fig, "task2e_gdp_histogram_raw_vs_log.png")

    # ---- 2.4 Has the rich–poor gap narrowed? Percentiles on a log scale ---
    pct = (df.groupby("year")["gdpPercap"]
             .quantile([0.10, 0.50, 0.90]).unstack())
    pct.columns = ["p10", "p50", "p90"]
    pct["ratio_p90_p10"] = pct["p90"] / pct["p10"]
    print("\nGDP per capita percentiles by year:\n", pct.round(1).to_string())

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.fill_between(pct.index, pct["p10"], pct["p90"], color=LIGHT_GREY, alpha=0.55,
                    label="10th–90th percentile band")
    for col, colour, lab in [("p90", BLUE, "90th percentile (rich)"),
                             ("p50", VERMILLION, "Median country"),
                             ("p10", GREEN, "10th percentile (poor)")]:
        ax.plot(pct.index, pct[col], color=colour, lw=2.6, marker="o", ms=3.5)
        ax.annotate(f"{lab}\n${pct[col].iloc[-1]:,.0f}", (2007, pct[col].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", fontsize=9.5,
                    color=colour, fontweight="bold", va="center")
    ax.set_yscale("log")
    ax.set_yticks([300, 1000, 3000, 10000, 30000])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_xlim(1952, 2022)
    r52, r07 = pct["ratio_p90_p10"].iloc[0], pct["ratio_p90_p10"].iloc[-1]
    title_block(ax, "Countries got richer, but the relative rich–poor gap widened",
                f"GDP per capita percentiles across 142 countries (log scale): "
                f"90th/10th ratio {r52:.0f}× in 1952 → {r07:.0f}× in 2007")
    ax.set_xlabel("Year"); ax.set_ylabel("GDP per capita (US$, log scale)")
    footnote(fig, "Each country counts once (not population-weighted); percentiles are robust to "
                  "outliers such as Kuwait in the 1950s. n = 142 countries per year; no missing values.")
    save(fig, "task2d_rich_poor_gap.png")


if __name__ == "__main__":
    main()
