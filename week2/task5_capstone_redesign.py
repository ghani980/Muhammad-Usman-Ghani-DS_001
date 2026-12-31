"""Task 5 - Capstone: redesign the gapminder spaghetti chart.

Bad chart: all 142 countries as coloured lines. Redesign: one message,
exactly one pop-out (Pakistan), grey context, named Gestalt principle
(continuity + proximity direct label), life expectancy on position (the
highest-ranking channel), nothing carried by colour alone, n/exclusions
on the figure. Exports perception_redesign.png at 300 dpi,
bbox_inches="tight". The reader test (step 5) is PENDING - see
PENDING_HUMAN_READER.md; no reader sentence is invented here.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from week2_common import DARK_GREY, GREY, HERE, POP, clean_spines, load_csv, save_fig, write_template

FOCUS = "Pakistan"


def bad_example(gapminder: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    continents = sorted(gapminder["continent"].unique())
    cmap = plt.get_cmap("tab10")
    colour_of = {c: cmap(i) for i, c in enumerate(continents)}
    for country, grp in gapminder.groupby("country"):
        grp = grp.sort_values("year")
        ax.plot(grp["year"], grp["lifeExp"],
                color=colour_of[grp["continent"].iloc[0]], linewidth=1, alpha=0.8)
    handles = [plt.Line2D([], [], color=colour_of[c], label=c) for c in continents]
    ax.legend(handles=handles, title="Continent", frameon=True, loc="lower right")
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy (years)")
    ax.set_title("BAD EXAMPLE - life expectancy by year, all 142 countries",
                 loc="left", fontsize=13)
    ax.grid(True, color="black", linewidth=0.4, alpha=0.5)
    fig.text(0.01, -0.01,
             "Reader question this should answer: how has life expectancy changed since 1952, "
             "and where does Pakistan sit among all countries?\n"
             f"n = {gapminder['country'].nunique()} countries x {gapminder['year'].nunique()} years "
             f"= {len(gapminder)} rows, 0 excluded. Every line is coloured, so nothing pops out; "
             "the legend forces colour-matching in working memory.",
             fontsize=8, color="#444444")
    save_fig(fig, "task5_bad_example_spaghetti.png")


def redesign(gapminder: pd.DataFrame) -> None:
    focus = gapminder[gapminder["country"] == FOCUS].sort_values("year")
    first, last = focus.iloc[0], focus.iloc[-1]
    gain = last["lifeExp"] - first["lifeExp"]
    median_2007 = gapminder.loc[gapminder["year"] == 2007, "lifeExp"].median()
    rank_2007 = int((gapminder.loc[gapminder["year"] == 2007, "lifeExp"]
                     > last["lifeExp"]).sum()) + 1
    print(f"{FOCUS}: {first['lifeExp']:.1f} years in {int(first['year'])} -> "
          f"{last['lifeExp']:.1f} in {int(last['year'])} (gain {gain:.1f}); "
          f"2007 median of 142 countries = {median_2007:.1f}; "
          f"{FOCUS} ranks {rank_2007} of 142 in 2007")

    fig, ax = plt.subplots(figsize=(10, 6))
    # Context in grey: all 141 other countries, thin and identical.
    for country, grp in gapminder.groupby("country"):
        if country == FOCUS:
            continue
        grp = grp.sort_values("year")
        ax.plot(grp["year"], grp["lifeExp"], color=GREY, linewidth=0.7, alpha=0.55)
    # Reference: 2007 median, grey dashed, directly labelled (not a pop-out).
    ax.axhline(median_2007, color=DARK_GREY, linestyle="--", linewidth=1)
    ax.annotate(f"2007 median, all 142 countries: {median_2007:.1f} years",
                xy=(1953, median_2007), xytext=(0, 5),
                textcoords="offset points", fontsize=9, color=DARK_GREY)
    # Exactly ONE pop-out: Pakistan - strong colour AND thicker line AND
    # end dots AND direct labels, so colour is never the only carrier.
    ax.plot(focus["year"], focus["lifeExp"], color=POP, linewidth=3)
    ax.scatter([first["year"], last["year"]], [first["lifeExp"], last["lifeExp"]],
               color=POP, s=70, zorder=5)
    ax.annotate(f"{FOCUS} {int(first['year'])}: {first['lifeExp']:.1f}",
                xy=(first["year"], first["lifeExp"]), xytext=(4, -14),
                textcoords="offset points", fontsize=10, color=POP,
                fontweight="bold")
    ax.annotate(f"{FOCUS} {int(last['year'])}: {last['lifeExp']:.1f} years\n"
                f"(rank {rank_2007} of 142)",
                xy=(last["year"], last["lifeExp"]), xytext=(6, -6),
                textcoords="offset points", fontsize=10, color=POP,
                fontweight="bold")
    ax.set_xlim(1952, 2022)  # room for the direct label (proximity, no legend)
    ax.set_xticks(range(1952, 2008, 10))
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy (years) - position, highest-ranking channel")
    ax.set_title(f"{FOCUS} gained {gain:.1f} years of life expectancy since 1952, "
                 "yet stayed below the 2007 median",
                 loc="left", fontsize=13)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    fig.text(0.01, -0.01,
             "Gestalt principle: continuity (each line is followed as one country's path) with a "
             "proximity direct label instead of a legend. One pop-out only: Pakistan (colour + "
             "thickness + dots + labels).\n"
             f"Context: the other 141 countries in grey. n = {gapminder['country'].nunique()} countries "
             f"x {gapminder['year'].nunique()} years (1952-2007) = {len(gapminder)} rows, "
             "0 excluded, 0 missing lifeExp values. Cost: individual context countries can no "
             "longer be identified - see written_answers.md.",
             fontsize=8, color="#444444")
    save_fig(fig, "perception_redesign.png")  # 300 dpi, bbox_inches="tight"


def reader_template() -> None:
    template = pd.DataFrame([{
        "reader_name": "",
        "seen_data_before_yes_no": "",
        "reader_sentence_verbatim": "",
        "matches_title_yes_no": "",
        "what_misled_them_or_none": "",
        "change_next": "",
    }])
    write_template(template, "task5_reader_response_template.csv")


def main() -> None:
    gapminder = load_csv("gapminder.csv")
    print(f"gapminder.csv: {len(gapminder)} rows, "
          f"{gapminder['country'].nunique()} countries, years "
          f"{gapminder['year'].min()}-{gapminder['year'].max()}, "
          f"missing lifeExp: {int(gapminder['lifeExp'].isna().sum())}")
    bad_example(gapminder)
    redesign(gapminder)
    reader_template()
    print("Reader test PENDING: show perception_redesign.png (not the bad "
          "example) to someone who has not seen the data - see "
          "PENDING_HUMAN_READER.md.")


if __name__ == "__main__":
    main()
