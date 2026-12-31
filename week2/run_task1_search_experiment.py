"""Task 1 - interactive visual-search experiment for ONE real reader.

Usage (on a machine with a display):
    python run_task1_search_experiment.py --reader "Ayesha"
    python run_task1_search_experiment.py --reader "Ayesha" --all-set-sizes
    python run_task1_search_experiment.py --demo     # non-interactive check
    python run_task1_search_experiment.py --help

The reader is told the target before each condition block. Each trial is
shown with no title/axes; the reader presses Y (target there) or N (not
there) as fast as they can. Response time is measured with
time.perf_counter() from the moment the trial is drawn. Results are saved
to search_results.csv next to this script. Nothing is simulated: if no
reader runs this, no results file is produced.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("DV_INTERACTIVE", "1")  # before week2_common picks a backend

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from task1_preattentive_search import (  # noqa: E402
    CONDITIONS, TARGET_DESCRIPTION, draw_trial, select_trials)
from week2_common import HERE, load_csv  # noqa: E402


def run(reader: str, all_set_sizes: bool) -> None:
    stimuli = load_csv("stimuli_search.csv")
    plan = select_trials(stimuli, set_sizes=[9, 16, 25, 36, 49] if all_set_sizes
                         else [9, 25, 49])
    print(f"\nReader: {reader}. {len(plan)} trials. Press Y = target there, "
          "N = target not there. Answer as fast as you can without guessing wildly.\n")
    rows = []
    for condition in CONDITIONS:
        block = plan[plan["condition"] == condition]
        input(f"Block: find {TARGET_DESCRIPTION[condition]}. "
              f"Press Enter when the reader is ready...")
        for _, trial in block.iterrows():
            fig, ax = plt.subplots(figsize=(7, 7))
            draw_trial(ax, stimuli[stimuli["trial"] == trial["trial"]])
            answer: dict = {}

            def on_key(event):
                if event.key in ("y", "n"):
                    answer["key"] = event.key
                    answer["t"] = time.perf_counter()
                    plt.close(fig)

            fig.canvas.mpl_connect("key_press_event", on_key)
            fig.canvas.draw()
            start = time.perf_counter()
            plt.show(block=True)
            if "key" not in answer:
                print("Window closed without an answer - aborting, nothing saved.")
                sys.exit(1)
            response = "yes" if answer["key"] == "y" else "no"
            rows.append({
                "trial": int(trial["trial"]), "condition": condition,
                "set_size": int(trial["set_size"]),
                "target_present": trial["target_present"],
                "reader_name": reader, "response_yes_no": response,
                "response_time_ms": round((answer["t"] - start) * 1000, 1),
                "correct": "yes" if response == trial["target_present"] else "no",
                "notes": "",
            })
            print(f"  trial {int(trial['trial'])} ({condition}, "
                  f"set size {int(trial['set_size'])}): {response} in "
                  f"{rows[-1]['response_time_ms']:.0f} ms")
    out = HERE / "search_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} real trials to {out}. "
          "Now run: python task1_analyse_search_results.py")


def demo() -> None:
    """Non-interactive check: print the plan, draw nothing, invent nothing."""
    stimuli = load_csv("stimuli_search.csv")
    plan = select_trials(stimuli)
    print("DEMO MODE - no reader, no timings, no results written.")
    print(f"Would run {len(plan)} trials:")
    print(plan.to_string(index=False))
    for condition in CONDITIONS:
        print(f"  {condition}: find {TARGET_DESCRIPTION[condition]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", help="first name of the real reader, e.g. --reader Ayesha")
    parser.add_argument("--all-set-sizes", action="store_true",
                        help="run 30 trials (all five set sizes) instead of the default 18")
    parser.add_argument("--demo", action="store_true",
                        help="non-interactive: print the trial plan and exit")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.reader:
        run(args.reader, args.all_set_sizes)
    else:
        parser.print_help()
        sys.exit("\nGive --reader NAME to run the experiment, or --demo to check the plan.")
