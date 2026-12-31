"""Task 3 - Cognitive load and the data-ink ratio (car_crashes, tips).

Produces the deliberately overloaded BAD EXAMPLE, a mark-count data-ink
estimate with its working (printed and saved as CSV), the five-panel
de-clutter sequence, a 4-chunk regional redraw, the over-stripped
BAD EXAMPLE, and the tips chart where adding ink lowers load.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

from week2_common import BLUE, DARK_GREY, GREY, HERE, POP, clean_spines, load_csv, save_fig

# US Census Bureau regions (51 = 50 states + DC; DC sits in the South region).
REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA".split(),
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD".split(),
    "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX".split(),
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA".split(),
}


def bad_example(crashes: pd.DataFrame) -> dict:
    """Step 1: pile on extraneous load. Returns the mark inventory."""
    fig, ax = plt.subplots(figsize=(13, 7))
    colours = plt.get_cmap("hsv")(np.linspace(0, 1, len(crashes), endpoint=False))
    bars = ax.bar(crashes["abbrev"], crashes["total"], color=colours,
                  edgecolor="black", linewidth=0.6)
    for bar in bars:  # drop shadow: pure decoration
        bar.set_path_effects([pe.SimplePatchShadow(offset=(3, -3), alpha=0.5),
                              pe.Normal()])
    ax.set_title("BAD EXAMPLE - total vs state (axes named, no finding)", fontsize=14)
    ax.set_xlabel("State abbreviation")
    ax.set_ylabel("total")
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    ax.grid(True, which="both", color="black", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(False)
    for side in ("top", "right", "bottom", "left"):  # heavy box frame
        ax.spines[side].set_linewidth(2.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    ax.legend(handles, list(crashes["abbrev"]), ncol=6, fontsize=7,
              title="State (51 entries, duplicating the x labels)", loc="upper left")
    fig.canvas.draw()  # realise ticks/gridlines so they can be counted
    inventory = {
        "bars (height encodes total)": len(crashes),
        "drop-shadow copies of bars": len(crashes),
        "legend colour patches": len(crashes),
        "legend text entries": len(crashes),
        "x tick labels (state abbreviations)": len(crashes),
        "y tick labels": len(ax.get_yticklabels()),
        "vertical gridlines": len(ax.get_xgridlines()),
        "horizontal gridlines": len(ax.get_ygridlines()),
        "box-frame spines": 4,
        "axis labels": 2,
        "title": 1,
    }
    save_fig(fig, "task3_bad_example_overloaded.png")
    return inventory


def data_ink(inventory: dict) -> None:
    """Step 2 (numbers): mark-count estimate with working shown."""
    total = sum(inventory.values())
    strict = inventory["bars (height encodes total)"]
    with_labels = strict + inventory["x tick labels (state abbreviations)"]
    rows = [{"element": k, "marks": v} for k, v in inventory.items()]
    rows += [{"element": "TOTAL marks counted", "marks": total},
             {"element": "data marks, strict (bar heights only)", "marks": strict},
             {"element": "data-ink ratio, strict", "marks": round(strict / total, 3)},
             {"element": "data-ink ratio if state labels also count as data",
              "marks": round(with_labels / total, 3)}]
    pd.DataFrame(rows).to_csv(HERE / "task3_data_ink_working.csv", index=False)
    print("wrote task3_data_ink_working.csv")
    for k, v in inventory.items():
        print(f"  {k}: {v}")
    print(f"  TOTAL marks = {total}")
    print(f"  strict data-ink ratio = {strict}/{total} = {strict / total:.3f} "
          f"({strict / total:.0%} of marks encode a number)")
    print(f"  counting one set of state labels as data too: "
          f"{with_labels}/{total} = {with_labels / total:.3f}")


def five_panel(crashes: pd.DataFrame) -> None:
    """Step 3: same data, lighter at each step, removal + load type stated."""
    original = crashes.reset_index(drop=True)
    ranked = crashes.sort_values("total", ascending=False).reset_index(drop=True)
    rainbow = plt.get_cmap("hsv")(np.linspace(0, 1, len(crashes), endpoint=False))
    steps = [
        ("1. Legend removed", "removed: 51-entry legend\n(extraneous: duplicated x labels)"),
        ("2. Frame + vertical grid removed", "removed: box frame, vertical gridlines\n(extraneous)"),
        ("3. Single hue", "removed: 51 hues\n(extraneous: hue encoded nothing)"),
        ("4. Bars sorted", "removed: nothing - order added\n(extraneous search load; zero ink)"),
        ("5. Only extremes labelled", "removed: 48 labels; DC = one pop-out\n(extraneous; germane protected)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=True)
    for i, (ax, (title, caption)) in enumerate(zip(axes, steps)):
        data = ranked if i >= 3 else original
        if i < 2:
            ax.bar(range(len(data)), data["total"], color=rainbow,
                   edgecolor="black", linewidth=0.4)
        elif i < 4:
            ax.bar(range(len(data)), data["total"], color=GREY)
        else:
            colours = [POP if a == "DC" else GREY for a in data["abbrev"]]
            ax.bar(range(len(data)), data["total"], color=colours)
            offsets = {"ND": (-8, 4), "SC": (10, 4), "DC": (0, 3)}
            for pos, row in data.iterrows():
                if row["abbrev"] in offsets:
                    ax.annotate(f"{row['abbrev']} {row['total']:.1f}",
                                (pos, row["total"]), textcoords="offset points",
                                xytext=offsets[row["abbrev"]], ha="center", fontsize=8,
                                fontweight="bold" if row["abbrev"] == "DC" else "normal")
            ax.set_ylim(0, 27)
        if i == 0:
            ax.grid(True, which="both", color="black", linewidth=0.4, alpha=0.5)
            for side in ("top", "right", "bottom", "left"):
                ax.spines[side].set_linewidth(2)
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(data["abbrev"], rotation=90, fontsize=5)
        elif i == 1:
            ax.grid(axis="y", color="#cccccc", linewidth=0.6)
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(data["abbrev"], rotation=90, fontsize=5)
            clean_spines(ax)
        else:
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.set_xticks([])
            clean_spines(ax)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(caption, fontsize=8)
    axes[0].set_ylabel("Drivers in fatal collisions\nper billion miles (total)")
    fig.suptitle("Five removals take the chart from unreadable to one clear range: "
                 "5.9 (DC) to 23.9 (ND and SC)",
                 x=0.005, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.005, -0.02,
             "Gestalt principle in the final panel: similarity (grey bars read as one context group; "
             "the single coloured bar breaks it). Attribute: bar length/position, zero baseline. "
             f"n = {len(crashes)} (50 states + DC), 0 excluded. Sorting (step 4) is the highest-value "
             "edit and adds no ink at all.",
             fontsize=8, color="#444444")
    save_fig(fig, "task3_five_panel_declutter.png")


def chunked(crashes: pd.DataFrame) -> None:
    """Step 4: four Census regions = four chunks, distribution still visible."""
    region_of = {s: r for r, states in REGIONS.items() for s in states}
    df = crashes.assign(region=crashes["abbrev"].map(region_of))
    assert df["region"].notna().all() and len(df) == 51
    stats = df.groupby("region")["total"].agg(["count", "mean", "median", "min", "max"])
    order = ["Northeast", "West", "Midwest", "South"]  # ascending mean
    print("regional total:\n", stats.reindex(order).round(2).to_string())

    rng = np.random.default_rng(42)  # jitter only; not the stimulus SEED
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, region in enumerate(order):
        sub = df[df["region"] == region]
        # Context: every state as a grey dot (position = the value).
        ax.scatter(i + rng.normal(0, 0.07, len(sub)), sub["total"],
                   color=GREY, s=55, zorder=2, linewidths=0)
        # One pop-out in the whole chart: the South mean (highest region).
        is_south = region == "South"
        ax.scatter([i], [sub["total"].mean()], color=POP if is_south else DARK_GREY,
                   marker="_", s=900, linewidths=3, zorder=3)
        ax.annotate(f"mean {sub['total'].mean():.1f}\n(n = {len(sub)})",
                    (i, sub["total"].mean()), textcoords="offset points",
                    xytext=(14, -4), fontsize=9,
                    fontweight="bold" if is_south else "normal",
                    color=POP if is_south else DARK_GREY)
    dc = df[df["abbrev"] == "DC"].iloc[0]
    ax.annotate("DC 5.9", (order.index("South"), dc["total"]),
                textcoords="offset points", xytext=(12, -10), fontsize=8,
                color=DARK_GREY)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Drivers in fatal collisions per billion miles (total)")
    ax.set_ylim(0, 27)
    ax.set_title("Four regions, four chunks: the South averages highest, the Northeast lowest",
                 loc="left", fontsize=12)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    fig.text(0.01, -0.01,
             "Chunking: US Census regions (proximity grouping into 4 columns; similarity: grey dots = "
             "context states, thick tick = regional mean, labelled so colour is never the only carrier).\n"
             "n = 51 (50 states + DC, DC in the South), 0 excluded. Cost: state identity is hidden "
             "except DC; within-region spread (dots) must be read, not just the mean.",
             fontsize=8, color="#444444")
    save_fig(fig, "task3_chunked_four_regions.png")


def over_stripped(crashes: pd.DataFrame) -> None:
    """Step 5: remove too much, on purpose, and label it."""
    ranked = crashes.sort_values("total", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(len(ranked)), ranked["total"], color=GREY)
    ax.set_title("BAD EXAMPLE - over-stripped: no labels, no ticks, no units", loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    save_fig(fig, "task3_bad_example_overstripped.png")


def adding_ink(tips: pd.DataFrame) -> None:
    """The question: adding ink (a 15% reference line) lowers load."""
    tips = tips.assign(tip_pct=100 * tips["tip"] / tips["total_bill"])
    median_pct = tips["tip_pct"].median()
    share_ge15 = (tips["tip_pct"] >= 15).mean()
    print(f"tips: n={len(tips)}, median tip = {median_pct:.1f}% of bill, "
          f"{share_ge15:.0%} of tips are >= 15%, "
          f"corr(total_bill, tip) = {tips['total_bill'].corr(tips['tip']):.2f}")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(tips["total_bill"], tips["tip"], color=GREY, s=35, linewidths=0,
               label="one bill (grey context)")
    xs = np.array([0, tips["total_bill"].max()])
    # The added ink: one reference line, the single pop-out. Position/length
    # judgement (above/below the line) replaces a mental percentage division.
    ax.plot(xs, 0.15 * xs, color=POP, linewidth=2.5,
            label="15% of the bill (added reference line)")
    ax.annotate(f"median tip = {median_pct:.1f}% of bill;\n{share_ge15:.0%} of bills tip at least 15%",
                xy=(34, 0.15 * 34), xytext=(30, 8.6), fontsize=9, color=POP,
                arrowprops=dict(arrowstyle="->", color=POP))
    ax.set_xlabel("Total bill ($)")
    ax.set_ylabel("Tip ($)")
    ax.set_title("Most tips cluster around 15% of the bill - the added line does the division for you",
                 loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    fig.text(0.01, -0.01,
             "Gestalt principle: continuity (the eye follows the reference line and judges each dot "
             "against it by proximity). Attribute: 2-D position.\n"
             f"n = {len(tips)} bills, 0 excluded. The line and annotation are extra ink that remove "
             "extraneous calculation load - see written_answers.md.",
             fontsize=8, color="#444444")
    save_fig(fig, "task3_adding_ink_tips.png")


def main() -> None:
    crashes = load_csv("car_crashes.csv")
    print(f"car_crashes.csv: {len(crashes)} rows; total range "
          f"{crashes['total'].min():.1f} ({crashes.loc[crashes['total'].idxmin(), 'abbrev']}) "
          f"to {crashes['total'].max():.1f} "
          f"({', '.join(crashes.loc[crashes['total'] == crashes['total'].max(), 'abbrev'])}); "
          f"mean {crashes['total'].mean():.2f}, median {crashes['total'].median():.1f}")
    inventory = bad_example(crashes)
    data_ink(inventory)
    five_panel(crashes)
    chunked(crashes)
    over_stripped(crashes)
    adding_ink(load_csv("tips.csv"))


if __name__ == "__main__":
    main()
