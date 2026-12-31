"""Task 4 - run all 30 channel trials on ONE real reader.

Usage (machine with a display):
    python run_task4_channel_experiment.py --reader "Ayesha"
    python run_task4_channel_experiment.py --demo
    python run_task4_channel_experiment.py --help

Trials are shuffled (fixed shuffle seed 42 for reproducibility of the
order only - the stimulus SEED in the source data is untouched) so the
reader cannot learn the pattern. Each stimulus is shown with no title,
labels or numbers; the reader answers in the terminal: "the smaller one
is what percentage of the larger?" True answers are never shown during
the run. Results, with absolute_error computed, go to channel_results.csv.
Nothing is simulated: no reader, no file.
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("DV_INTERACTIVE", "1")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from task4_channel_effectiveness import DRAW  # noqa: E402
from week2_common import HERE, load_csv  # noqa: E402

SHUFFLE_SEED = 42  # order only; does not change any stimulus value


def shuffled(trials: pd.DataFrame) -> pd.DataFrame:
    return trials.sample(frac=1, random_state=SHUFFLE_SEED).reset_index(drop=True)


def run(reader: str) -> None:
    trials = shuffled(load_csv("channel_trials.csv"))
    print(f"\nReader: {reader}. {len(trials)} pictures, shuffled. For each: "
          "'the smaller one is what percentage of the larger?' "
          "Type a number like 40 for 40%. Do not reveal true answers.\n")
    rows = []
    for i, (_, trial) in enumerate(trials.iterrows(), start=1):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        DRAW[trial["channel"]](ax, trial["value_large"], trial["value_small"])
        fig.show()
        fig.canvas.draw()
        while True:
            raw = input(f"[{i}/{len(trials)}] Smaller is what % of larger? ").strip()
            try:
                estimate = float(raw.rstrip("%"))
                if 0 < estimate <= 100:
                    break
                print("  Give a percentage between 1 and 100.")
            except ValueError:
                print("  Please type a number, e.g. 40")
        plt.close(fig)
        rows.append({
            "trial": int(trial["trial"]), "channel": trial["channel"],
            "true_ratio": trial["true_ratio"],
            "value_large": trial["value_large"], "value_small": trial["value_small"],
            "reader_name": reader, "reader_estimate": estimate,
            "absolute_error": abs(estimate / 100 - trial["true_ratio"]),
        })
    out = HERE / "channel_results.csv"
    pd.DataFrame(rows).sort_values("trial").to_csv(out, index=False)
    print(f"\nSaved {len(rows)} real estimates to {out}. Only now may you tell "
          "the reader the true answers. Next: python task4_analyse_channel_results.py")


def demo() -> None:
    trials = shuffled(load_csv("channel_trials.csv"))
    print("DEMO MODE - no reader, no estimates, no results written.")
    print(f"Would show {len(trials)} stimuli in this shuffled trial order:")
    print(", ".join(str(int(t)) for t in trials["trial"]))
    print("Channels in that order (never shown to the reader):")
    print(", ".join(trials["channel"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", help="first name of the real reader")
    parser.add_argument("--demo", action="store_true",
                        help="non-interactive: print the shuffled plan and exit")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.reader:
        run(args.reader)
    else:
        parser.print_help()
        sys.exit("\nGive --reader NAME to run the experiment, or --demo to check the plan.")
