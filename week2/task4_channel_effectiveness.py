"""Task 4 - Channel effectiveness stimuli + iris application.

Five tiny chart functions encode a pair of values by one channel each,
with no axis labels, tick values or numbers anywhere in the stimulus.
The reader's estimates are NOT invented here - see
PENDING_HUMAN_READER.md and run_task4_channel_experiment.py.

Encoding choices, stated as TASKS.md asks:
- area: ax.scatter s is AREA in points^2, so s is set proportional to the
  value itself (s = 40 * value). That encodes area correctly; s
  proportional to value**2 would be the classic area lie.
- colour: sequential lightness ramp only (greyscale, lightness =
  value/100), never a rainbow - a rainbow has no perceptual order.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle, Wedge

from week2_common import BLUE, DARK_GREY, GREY, POP, clean_spines, load_csv, save_fig, write_template

CHANNELS = ["position", "length", "angle", "area", "colour"]


def _blank(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw_position(ax, value_large: float, value_small: float) -> None:
    """Two dots on a common 0-100 scale (faint scale line, no ticks/numbers)."""
    for y, value in ((1, value_large), (0, value_small)):
        ax.plot([0, 100], [y, y], color="#dddddd", linewidth=2, zorder=1)
        ax.scatter([value], [y], color=DARK_GREY, s=260, zorder=2)
    ax.set_xlim(-4, 104)
    ax.set_ylim(-0.6, 1.6)
    ax.set_axis_off()  # no equal aspect: position is read along the scale


def draw_length(ax, value_large: float, value_small: float) -> None:
    """Two bars from a common zero baseline; length = value."""
    ax.barh([1, 0], [value_large, value_small], height=0.55, color=DARK_GREY)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 1.6)
    ax.set_axis_off()


def draw_angle(ax, value_large: float, value_small: float) -> None:
    """Two wedges; wedge angle = value/100 of a full circle."""
    for centre_x, value in ((0, value_large), (2.6, value_small)):
        ax.add_patch(Circle((centre_x, 0), 1.0, fill=False,
                            edgecolor="#dddddd", linewidth=1.5))
        ax.add_patch(Wedge((centre_x, 0), 1.0, 90, 90 + 360 * value / 100,
                           facecolor=DARK_GREY, edgecolor="none"))
    _blank(ax, (-1.2, 3.8), (-1.2, 1.2))


def draw_area(ax, value_large: float, value_small: float) -> None:
    """Two circles, AREA proportional to value (s proportional to value)."""
    ax.scatter([0, 2.6], [0, 0], s=[40 * value_large, 40 * value_small],
               color=DARK_GREY, linewidths=0)
    _blank(ax, (-1.2, 3.8), (-1.2, 1.2))


def draw_colour(ax, value_large: float, value_small: float) -> None:
    """Two squares, sequential lightness proportional to value (value/100)."""
    for x, value in ((0, value_large), (1.6, value_small)):
        lightness = value / 100  # larger value = lighter square
        ax.add_patch(Rectangle((x, 0), 1.2, 1.2,
                               facecolor=(lightness, lightness, lightness),
                               edgecolor=DARK_GREY, linewidth=1))
    _blank(ax, (-0.2, 3.0), (-0.2, 1.4))


DRAW = {"position": draw_position, "length": draw_length, "angle": draw_angle,
        "area": draw_area, "colour": draw_colour}


def examples(trials: pd.DataFrame) -> None:
    """One ratio (0.40) shown five ways - for the marker, NOT for the reader."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, channel in zip(axes, CHANNELS):
        row = trials[(trials["channel"] == channel)
                     & (trials["true_ratio"] == 0.40)].iloc[0]
        DRAW[channel](ax, row["value_large"], row["value_small"])
        ax.set_title(channel, fontsize=12)
    fig.suptitle("The same pair of values, five channels: position should be easiest to judge",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.06)
    fig.text(0.01, -0.02,
             "Marker's check figure only - never show this to the reader (channel names and the "
             "shared ratio would teach the task). Each stimulus itself has no labels, ticks or numbers.\n"
             "Area uses scatter s proportional to value (s is area); colour is a sequential "
             "lightness ramp. Theoretical ranking: position > length > angle > area > volume > colour.",
             fontsize=8, color="#444444")
    save_fig(fig, "task4_channel_stimuli_examples.png")


def contact_sheet(trials: pd.DataFrame) -> None:
    """All 30 stimuli for verification - DO NOT SHOW THE READER."""
    fig, axes = plt.subplots(5, 6, figsize=(14, 10))
    for ax, (_, row) in zip(axes.flat, trials.iterrows()):
        DRAW[row["channel"]](ax, row["value_large"], row["value_small"])
        ax.set_title(f"trial {int(row['trial'])}", fontsize=8)
    for ax, channel in zip(axes[:, 0], CHANNELS):
        ax.set_ylabel(channel, fontsize=11)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
    fig.suptitle("DO NOT SHOW THE READER - all 30 channel stimuli (true ratios withheld)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.005,
             "Verification sheet: 5 channels x 6 true ratios (0.15-0.85). The interactive runner "
             "shows one stimulus at a time in shuffled order with no title or numbers.",
             fontsize=8, color="#444444")
    save_fig(fig, "task4_channel_stimuli_contact_sheet.png")


def iris_application(iris: pd.DataFrame) -> None:
    """Step 5: same finding, high-ranking (position) vs low-ranking (area)."""
    stats = iris.groupby("species")["petal_length"].agg(["count", "mean", "std"])
    print("iris petal_length (cm) by species:\n", stats.round(2).to_string())
    species = ["setosa", "versicolor", "virginica"]
    markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}
    rng = np.random.default_rng(42)  # jitter only

    fig, axes = plt.subplots(1, 2, figsize=(11, 5),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    # High-ranking channel: position on a common scale (every flower + mean).
    ax = axes[0]
    for i, sp in enumerate(species):
        sub = iris[iris["species"] == sp]
        is_setosa = sp == "setosa"  # the one pop-out: the short-petalled species
        ax.scatter(i + rng.normal(0, 0.06, len(sub)), sub["petal_length"],
                   color=POP if is_setosa else GREY, marker=markers[sp],
                   s=45, linewidths=0, label=f"{sp} (n = {len(sub)})")
        ax.scatter([i], [sub["petal_length"].mean()], color="#222222",
                   marker="_", s=700, linewidths=2.5)
        ax.annotate(f"mean {sub['petal_length'].mean():.2f} cm",
                    (i, sub["petal_length"].mean()), textcoords="offset points",
                    xytext=(12, -4), fontsize=9)
    ax.set_xticks(range(len(species)))
    ax.set_xticklabels(species)
    ax.set_ylabel("Petal length (cm) - position on a common scale")
    ax.set_ylim(0, 7.6)
    ax.set_title("HIGH-ranking channel: position\n(setosa is the one pop-out)", fontsize=11)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Low-ranking channel: circle AREA proportional to mean petal length.
    # No numbers here on purpose: the reader must decode area alone.
    ax = axes[1]
    for i, sp in enumerate(species):
        mean = stats.loc[sp, "mean"]
        is_setosa = sp == "setosa"
        ax.scatter([i], [0], s=900 * mean, color=POP if is_setosa else GREY,
                   linewidths=0)
        ax.text(i, -0.62, sp, ha="center", fontsize=10)
    ax.set_xlim(-0.7, 2.7)
    ax.set_ylim(-0.85, 0.85)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("LOW-ranking channel: area\n(circle area = mean petal length)", fontsize=11)

    fig.suptitle("Setosa petals average about a quarter of virginica's - position shows it, area blurs it",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.03)
    fig.text(0.01, -0.02,
             "Same data, same message, two channels. Species is carried by label + marker shape + "
             "colour, never colour alone; Gestalt similarity groups each species column (left) and "
             "each labelled circle (right).\n"
             f"n = {len(iris)} flowers (50 per species), 0 excluded. Means: setosa "
             f"{stats.loc['setosa', 'mean']:.2f} cm, versicolor {stats.loc['versicolor', 'mean']:.2f} cm, "
             f"virginica {stats.loc['virginica', 'mean']:.2f} cm; setosa/virginica = "
             f"{stats.loc['setosa', 'mean'] / stats.loc['virginica', 'mean']:.2f}. "
             "Publish the position version - see written_answers.md.",
             fontsize=8, color="#444444")
    save_fig(fig, "task4_iris_position_vs_area.png")


def main() -> None:
    trials = load_csv("channel_trials.csv")
    print(f"channel_trials.csv: {len(trials)} trials, channels="
          f"{sorted(trials['channel'].unique())}, true ratios="
          f"{sorted(trials['true_ratio'].unique())}")
    examples(trials)
    contact_sheet(trials)
    iris_application(load_csv("iris.csv"))
    template = trials.copy()
    template["reader_name"] = ""
    template["reader_estimate"] = ""   # percent, e.g. 40 means "40%"
    template["absolute_error"] = ""    # computed by the analysis script
    template = template[["trial", "channel", "true_ratio", "value_large",
                         "value_small", "reader_name", "reader_estimate",
                         "absolute_error"]]
    write_template(template, "channel_results_template.csv")
    print("Human experiment PENDING: run run_task4_channel_experiment.py with a "
          "real reader, then task4_analyse_channel_results.py.")


if __name__ == "__main__":
    main()
