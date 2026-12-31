"""Task 2 - ask ONE real reader "how many groups do you see?", panel by panel.

Usage (machine with a display):
    python run_task2_gestalt_questions.py --reader "Ayesha"
    python run_task2_gestalt_questions.py --demo
    python run_task2_gestalt_questions.py --help

Panels are shown one at a time WITHOUT titles or true counts. The fight
test shows the connection dots without lines first, then with lines, so
the lines cannot teach the reader the pairing in advance. Answers are
typed in the terminal and saved to gestalt_results.csv. Nothing is
simulated: no reader, no file.
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("DV_INTERACTIVE", "1")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from task2_gestalt_principles import PANELS, draw_panel  # noqa: E402
from week2_common import HERE, load_csv  # noqa: E402


def ask(gestalt, panel: str, connectors: bool, prompt: str) -> tuple[int, str]:
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_panel(ax, gestalt, panel, connectors=connectors)
    fig.show()
    fig.canvas.draw()
    print(prompt)
    while True:
        raw = input("  How many groups do you see? (whole number) ").strip()
        try:
            perceived = int(raw)
            break
        except ValueError:
            print("  Please type a whole number, e.g. 4")
    words = input("  Reader's own words for how they grouped it (verbatim, "
                  "Enter to skip): ").strip()
    plt.close(fig)
    return perceived, words


def run(reader: str) -> None:
    gestalt = load_csv("stimuli_gestalt.csv")
    rows = []

    def record(panel_label, principle, true_groups, perceived, words, notes=""):
        rows.append({"panel": panel_label, "principle": principle,
                     "true_groups": true_groups, "reader_name": reader,
                     "perceived_groups": perceived,
                     "match_yes_no": "yes" if perceived == true_groups else "no",
                     "reader_words_verbatim": words, "notes": notes})
        print(f"  recorded: {panel_label} perceived={perceived} true={true_groups}")

    print(f"\nReader: {reader}. Show each picture; do not hint at the principle "
          "or the true count.\n")
    for panel in PANELS:
        if panel == "connection":
            continue  # done as the fight test below
        true_groups = int(gestalt.loc[gestalt["panel"] == panel, "group"].nunique())
        perceived, words = ask(gestalt, panel, True, f"Panel: {panel} (do not say this aloud)")
        record(panel, panel, true_groups, perceived, words)

    print("\nFight test: same dots twice. Do not tell the reader it is the same dots.")
    perceived, words = ask(gestalt, "connection", False,
                           "Fight test A: dots only (no lines)")
    record("connection_without_lines", "connection (fight test)", 24, perceived, words,
           "shown FIRST; ask how they grouped: by colour / by closeness?")
    perceived, words = ask(gestalt, "connection", True,
                           "Fight test B: same dots WITH connecting lines")
    record("connection_with_lines", "connection (fight test)", 24, perceived, words,
           "shown SECOND; ask how they grouped: by line / by colour / by closeness?")
    # Keep the six-panel row too, using the with-lines answer.
    rows.append({**rows[-1], "panel": "connection", "principle": "connection",
                 "notes": "same answer as connection_with_lines"})

    out = HERE / "gestalt_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} real answers to {out}. "
          "Now run: python task2_analyse_gestalt_results.py")


def demo() -> None:
    gestalt = load_csv("stimuli_gestalt.csv")
    print("DEMO MODE - no reader, no answers, no results written.")
    for panel in PANELS:
        sub = gestalt[gestalt["panel"] == panel]
        print(f"  {panel}: {len(sub)} items, {sub['group'].nunique()} true groups "
              "(true count is for the marker, never shown to the reader)")
    print("  plus fight test: connection without lines first, then with lines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", help="first name of the real reader")
    parser.add_argument("--demo", action="store_true",
                        help="non-interactive: print the panel plan and exit")
    args = parser.parse_args()
    if args.demo:
        demo()
    elif args.reader:
        run(args.reader)
    else:
        parser.print_help()
        sys.exit("\nGive --reader NAME to run the questions, or --demo to check the plan.")
