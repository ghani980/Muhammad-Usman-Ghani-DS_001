"""Task 2 - Gestalt principles of grouping (stimuli + real-chart proximity).

Produces: the 2x3 six-panel figure, the connection with/without-lines pair,
the tips proximity grouped-bar pair, and the blank reader template.
The reader's group counts are NOT invented here - see
PENDING_HUMAN_READER.md and run_task2_gestalt_questions.py.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from week2_common import BLUE, DARK_GREY, GREY, POP, clean_spines, load_csv, save_fig, write_template

PANELS = ["proximity", "similarity", "enclosure", "continuity", "closure", "connection"]


def draw_panel(ax, gestalt: pd.DataFrame, panel: str, connectors: bool = True) -> None:
    """Draw one Gestalt panel exactly as the stimulus file specifies."""
    sub = gestalt[gestalt["panel"] == panel]
    if panel == "connection" and connectors:
        for _, pair in sub.groupby("connector"):
            if len(pair) == 2:
                ax.plot(pair["x"], pair["y"], color=DARK_GREY, linewidth=1, zorder=1)
    colours = [GREY if c == "grey" else c for c in sub["colour"]]
    ax.scatter(sub["x"], sub["y"], c=colours, s=sub["size"], zorder=2, linewidths=0)
    if panel == "enclosure":
        for _, grp in sub.groupby("group"):
            pad = 0.45
            ax.add_patch(Rectangle(
                (grp["x"].min() - pad, grp["y"].min() - pad),
                grp["x"].max() - grp["x"].min() + 2 * pad,
                grp["y"].max() - grp["y"].min() + 2 * pad,
                fill=False, edgecolor=DARK_GREY, linewidth=1.2))
    ax.set_aspect("equal")
    ax.set_axis_off()


def six_panels(gestalt: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for ax, panel in zip(axes.flat, PANELS):
        draw_panel(ax, gestalt, panel)
        n = int((gestalt["panel"] == panel).sum())
        groups = gestalt.loc[gestalt["panel"] == panel, "group"].nunique()
        ax.set_title(f"{panel}\n(n = {n} items, {groups} true groups)", fontsize=11)
    fig.suptitle("Same dots, six arrangements: grouping comes from layout, not data",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.005,
             "Stimulus figure for the reader test (show panels one at a time; do not show "
             "these titles/counts to the reader).\nEnclosure boundaries drawn with "
             "matplotlib.patches.Rectangle (no fill, grey edge); connection lines join each "
             "connector pair. Closure has 44 items, not 48 - the gap is the stimulus. "
             "0 items excluded.",
             fontsize=8, color="#444444")
    save_fig(fig, "task2_gestalt_panels.png")


def connection_fight(gestalt: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    draw_panel(axes[0], gestalt, "connection", connectors=True)
    axes[0].set_title("With connecting lines\n(connection vs similarity + proximity)",
                      fontsize=11)
    draw_panel(axes[1], gestalt, "connection", connectors=False)
    axes[1].set_title("Same dots, lines removed\n(similarity + proximity only)",
                      fontsize=11)
    fig.suptitle("Connection is set against colour and closeness - which grouping wins?",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01,
             "48 dots, 24 true pairs; the two ends of each pair are different colours and "
             "partners are usually not each other's nearest neighbour.\nShow the right panel "
             "and the left panel separately (order in PENDING_HUMAN_READER.md) and record "
             "how the reader groups each. 0 excluded.",
             fontsize=8, color="#444444")
    save_fig(fig, "task2_connection_with_without.png")


def tips_proximity(tips: pd.DataFrame) -> None:
    """Grouped bars: proximity gap vs equal gaps, same numbers both times."""
    order = ["Thur", "Fri", "Sat", "Sun"]
    means = (tips.groupby(["day", "sex"], observed=True)["tip"].mean()
             .unstack().reindex(order))
    counts = (tips.groupby(["day", "sex"], observed=True)["tip"].size()
              .unstack().reindex(order))
    print("tips mean tip ($) by day x sex:\n", means.round(2).to_string())
    print("counts:\n", counts.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    # Left: within-day gap (0.42 between bar centres) << between-day gap (1.6).
    # Right: every bar equally spaced (0.55), so proximity groups nothing.
    layouts = [(axes[0], 1.6, 0.42, "Proximity groups by day\n(small within-day gap, large between-day gap)"),
               (axes[1], 1.1, 0.55, "Equal gaps: proximity says nothing\n(same eight numbers)")]
    for ax, group_step, within, title in layouts:
        centres, labels = [], []
        for i, day in enumerate(order):
            for j, sex in enumerate(["Female", "Male"]):
                x = i * group_step + (j - 0.5) * within
                # Sex is carried by shade AND the F/M label under each bar,
                # never by colour alone. Sunday (highest mean tip) is the
                # single pop-out, in the strong colour, in both panels.
                colour = POP if day == "Sun" else (DARK_GREY if sex == "Female" else GREY)
                ax.bar(x, means.loc[day, sex], width=0.38, color=colour)
                ax.text(x, 0.12, "F" if sex == "Female" else "M",
                        ha="center", va="bottom", fontsize=9, color="white",
                        fontweight="bold")
                if j == 0:
                    centres.append(i * group_step)
                    labels.append(day)
        ax.set_xticks(centres)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 3.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        clean_spines(ax)
    axes[0].set_ylabel("Mean tip ($)")
    fig.suptitle("Sunday tips average highest - and proximity is what makes the days readable as groups",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
    fig.text(0.01, -0.02,
             "Gestalt principle: proximity. Preattentive attribute: bar length/position on a common "
             "zero baseline (high-ranking channel for quantity); sex by shade + F/M label, not colour alone.\n"
             f"n = {len(tips)} bills (Thur {int(counts.loc['Thur'].sum())}, Fri {int(counts.loc['Fri'].sum())}, "
             f"Sat {int(counts.loc['Sat'].sum())}, Sun {int(counts.loc['Sun'].sum())}), 0 excluded. "
             "Sunday bars are the one pop-out in each panel.",
             fontsize=8, color="#444444")
    save_fig(fig, "task2_tips_proximity.png")


def template(gestalt: pd.DataFrame) -> None:
    rows = []
    for panel in PANELS:
        sub = gestalt[gestalt["panel"] == panel]
        rows.append({"panel": panel, "principle": panel,
                     "true_groups": int(sub["group"].nunique()),
                     "reader_name": "", "perceived_groups": "",
                     "match_yes_no": "", "reader_words_verbatim": "", "notes": ""})
    # The fight test needs two extra rows: same dots, lines on vs off.
    for label in ("connection_with_lines", "connection_without_lines"):
        rows.append({"panel": label, "principle": "connection (fight test)",
                     "true_groups": 24, "reader_name": "", "perceived_groups": "",
                     "match_yes_no": "", "reader_words_verbatim": "",
                     "notes": "also record HOW they grouped: by line / by colour / by closeness"})
    write_template(pd.DataFrame(rows), "gestalt_results_template.csv")


def main() -> None:
    gestalt = load_csv("stimuli_gestalt.csv")
    print(f"stimuli_gestalt.csv: {len(gestalt)} rows, panels={sorted(gestalt['panel'].unique())}")
    six_panels(gestalt)
    connection_fight(gestalt)
    tips_proximity(load_csv("tips.csv"))
    template(gestalt)
    print("Human questions PENDING: see PENDING_HUMAN_READER.md / "
          "run_task2_gestalt_questions.py, then task2_analyse_gestalt_results.py.")


if __name__ == "__main__":
    main()
