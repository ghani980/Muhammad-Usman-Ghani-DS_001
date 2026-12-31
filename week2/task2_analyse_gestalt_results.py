"""Task 2 - summarise the reader's Gestalt group counts, once they exist.

Reads gestalt_results.csv or a filled gestalt_results_template.csv. If
perceived_groups is still blank everywhere it says so and invents nothing.
When filled, it prints the panel / principle / true / perceived / match
table and states which principle won the connection fight test, based
only on what the reader actually said.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from week2_common import HERE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="results CSV (default: gestalt_results.csv, else template)")
    args = parser.parse_args()

    candidates = [args.input] if args.input else [HERE / "gestalt_results.csv",
                                                  HERE / "gestalt_results_template.csv"]
    df = None
    for cand in candidates:
        if cand and cand.is_file():
            df = pd.read_csv(cand)
            print(f"reading {cand.name}: {len(df)} rows")
            break
    if df is None:
        print("NO DATA YET: no gestalt results file. Run "
              "task2_gestalt_principles.py for the template, then ask a real "
              "reader (see PENDING_HUMAN_READER.md).")
        return

    df["perceived_groups"] = pd.to_numeric(df["perceived_groups"], errors="coerce")
    done = df.dropna(subset=["perceived_groups"]).copy()
    done["reader_words_verbatim"] = done["reader_words_verbatim"].fillna("")
    if done.empty:
        print("NO DATA YET: perceived_groups is blank for every panel. "
              "No match table and no 'which principle won' claim can be made "
              "until a real reader has answered (see PENDING_HUMAN_READER.md). "
              "This is expected before the human session - it is not an error.")
        return

    done["match_yes_no"] = ["yes" if p == t else "no" for p, t in
                            zip(done["perceived_groups"], done["true_groups"])]
    print(done[["panel", "principle", "true_groups", "perceived_groups",
                "match_yes_no", "reader_name"]].to_string(index=False))
    six = done[done["panel"].isin(
        ["proximity", "similarity", "enclosure", "continuity", "closure", "connection"])]
    if len(six):
        print(f"\nSix panels: {(six['match_yes_no'] == 'yes').sum()}/{len(six)} matched "
              "the true group count (one reader - descriptive only).")

    fight = done.set_index("panel")
    if {"connection_with_lines", "connection_without_lines"} <= set(fight.index):
        with_lines = fight.loc["connection_with_lines"]
        without = fight.loc["connection_without_lines"]
        print(f"\nFight test: without lines the reader saw "
              f"{int(without['perceived_groups'])} groups; with lines "
              f"{int(with_lines['perceived_groups'])} (true pairs = 24).")
        print(f"Reader's words, without lines: {without.get('reader_words_verbatim', '')!r}")
        print(f"Reader's words, with lines:    {with_lines.get('reader_words_verbatim', '')!r}")
        if int(with_lines["perceived_groups"]) == 24:
            print("Connection won for this reader: the lines overrode colour "
                  "similarity and proximity.")
        else:
            print("Connection did NOT fully win for this reader - report this "
                  "honestly and discuss why (see written_answers.md).")


if __name__ == "__main__":
    main()
