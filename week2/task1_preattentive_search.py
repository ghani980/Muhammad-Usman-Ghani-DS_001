"""Task 1 - Preattentive attributes and visual search (stimuli + trial plan).

Draws the verification figure (one trial per condition at set_size=25) and
writes the blank results template for the 18-trial human experiment.
NO human results are generated here: reaction times must come from a real
person (see PENDING_HUMAN_READER.md and run_task1_search_experiment.py).

Note on trial count: TASKS.md says "18 trials - two per (condition x
set_size) cell", but 3 conditions x 5 set sizes x 2 = 30. This plan keeps
the stated total of 18 by using set sizes 9, 25 and 49 (small / medium /
large, spanning the range so a slope can still be fitted), one
target-present and one target-absent trial per cell. The runner's
--all-set-sizes flag runs all 30 instead.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from week2_common import HERE, load_csv, save_fig, write_template

CONDITIONS = ["colour", "shape", "conjunction"]
TARGET_DESCRIPTION = {
    "colour": "a RED CIRCLE among blue circles (hue only)",
    "shape": "a BLUE SQUARE among blue circles (shape only)",
    "conjunction": "a RED CIRCLE among red squares and blue circles (hue AND shape)",
}
PLAN_SET_SIZES = [9, 25, 49]
COLOURS = {"red": "#cc3311", "blue": "#4477aa"}
MARKERS = {"circle": "o", "square": "s"}


def draw_trial(ax, trial_df: pd.DataFrame) -> None:
    """Draw one search trial on `ax`: items at x/y, no axes/ticks/title."""
    for (colour, shape), grp in trial_df.groupby(["colour", "shape"]):
        ax.scatter(grp["x"], grp["y"], c=COLOURS[colour], marker=MARKERS[shape],
                   s=180, linewidths=0)
    ax.set_aspect("equal")
    ax.set_axis_off()


def select_trials(stimuli: pd.DataFrame, set_sizes=PLAN_SET_SIZES) -> pd.DataFrame:
    """First trial in each (condition x set_size x target_present) cell."""
    meta = (stimuli.groupby("trial")[["condition", "set_size", "target_present"]]
            .first().reset_index())
    meta = meta[meta["set_size"].isin(set_sizes)]
    picked = (meta.sort_values("trial")
              .groupby(["condition", "set_size", "target_present"], as_index=False)
              .first())
    order = {c: i for i, c in enumerate(CONDITIONS)}
    picked = picked.assign(_o=picked["condition"].map(order))
    return (picked.sort_values(["_o", "set_size", "target_present"])
            .drop(columns="_o").reset_index(drop=True))


def main() -> None:
    stimuli = load_csv("stimuli_search.csv")
    print(f"stimuli_search.csv: {len(stimuli)} item rows, "
          f"{stimuli['trial'].nunique()} trials, conditions={sorted(stimuli['condition'].unique())}")

    # 1. Verification figure: one trial per condition at set_size=25.
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, condition in zip(axes, CONDITIONS):
        trial_no = int(stimuli[(stimuli["condition"] == condition)
                               & (stimuli["set_size"] == 25)
                               & (stimuli["target_present"] == "yes")]["trial"].min())
        draw_trial(ax, stimuli[stimuli["trial"] == trial_no])
        # Panel label is for the marker only; draw_trial itself adds no title,
        # and the interactive runner shows trials with no title at all.
        ax.set_title(f"{condition}\ntrial {trial_no}, set size 25, target present",
                     fontsize=10)
    fig.suptitle("One target differs by hue, one by shape, one by hue AND shape",
                 x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, -0.01,
             "Stimulus check only (not reader data). Preattentive attribute: hue (colour panel) "
             "and shape (shape panel) each pop out alone;\nthe conjunction target shares hue with "
             "some distractors and shape with others, so no single attribute isolates it. "
             "n = 25 items per panel, 0 excluded.",
             fontsize=8, color="#444444")
    save_fig(fig, "task1_stimuli_examples.png")

    # 2. Trial plan + blank template (human columns left empty on purpose).
    plan = select_trials(stimuli)
    assert len(plan) == 18, len(plan)
    plan.to_csv(HERE / "task1_trial_plan.csv", index=False)
    print("wrote task1_trial_plan.csv (18 trials: 3 conditions x set sizes 9/25/49 "
          "x present/absent)")
    template = plan[["trial", "condition", "set_size", "target_present"]].copy()
    template["reader_name"] = ""
    template["response_yes_no"] = ""      # what the reader pressed: yes / no
    template["response_time_ms"] = ""     # measured with time.perf_counter()
    template["correct"] = ""              # filled by the analysis script
    template["notes"] = ""
    write_template(template, "search_results_template.csv")
    print("Human experiment PENDING: run run_task1_search_experiment.py with a real "
          "reader, or fill search_results_template.csv by hand. "
          "Then run task1_analyse_search_results.py.")


if __name__ == "__main__":
    main()
