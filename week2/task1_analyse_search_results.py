"""Task 1 - analyse the human visual-search results, once they exist.

Reads search_results.csv (written by run_task1_search_experiment.py) or a
filled-in search_results_template.csv. If every response_time_ms is still
blank it says so plainly and produces no chart and no slopes - reaction
times are never invented.

When data exist it: checks correctness, plots response time vs set size
(target-present trials only, one line per condition), fits numpy.polyfit
degree 1 per condition, and reports slopes in ms per additional item.
Target-absent trials are summarised separately, never averaged in.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from week2_common import BLUE, DARK_GREY, HERE, POP, clean_spines, save_fig

CONDITIONS = ["colour", "shape", "conjunction"]
STYLES = {  # colour + marker + line style: never colour alone
    "colour": dict(color=BLUE, marker="o", linestyle="-"),
    "shape": dict(color=DARK_GREY, marker="s", linestyle="--"),
    "conjunction": dict(color=POP, marker="^", linestyle="-"),
}


def load_results(path: Path | None) -> pd.DataFrame | None:
    candidates = [path] if path else [HERE / "search_results.csv",
                                      HERE / "search_results_template.csv"]
    for cand in candidates:
        if cand and cand.is_file():
            df = pd.read_csv(cand)
            print(f"reading {cand.name}: {len(df)} rows")
            return df
    print("NO DATA YET: neither search_results.csv nor "
          "search_results_template.csv exists. Run task1_preattentive_search.py "
          "for the template, then the experiment with a real reader "
          "(see PENDING_HUMAN_READER.md).")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="results CSV to analyse (default: search_results.csv, "
                             "else the template)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="where to write the chart (default: next to this script)")
    args = parser.parse_args()

    df = load_results(args.input)
    if df is None:
        return
    df["response_time_ms"] = pd.to_numeric(df["response_time_ms"], errors="coerce")
    done = df.dropna(subset=["response_time_ms"]).copy()
    if done.empty:
        print("NO DATA YET: response_time_ms is blank for every trial. "
              "No chart and no slopes can be reported until a real reader "
              "has run the experiment (see PENDING_HUMAN_READER.md). "
              "This is expected before the human session - it is not an error.")
        return

    done["correct"] = np.where(
        done["response_yes_no"].astype(str).str.lower().str.strip()
        == done["target_present"].astype(str).str.lower().str.strip(), "yes", "no")
    readers = sorted(done["reader_name"].dropna().unique()) if "reader_name" in done else []
    print(f"reader(s): {readers or 'not recorded'}; trials with timings: {len(done)}; "
          f"accuracy: {(done['correct'] == 'yes').mean():.0%}")

    present = done[done["target_present"] == "yes"]
    absent = done[done["target_present"] == "no"]
    print("\nTarget-ABSENT trials (kept separate, never averaged with present):")
    print(absent.groupby("condition")["response_time_ms"]
          .agg(["count", "mean"]).round(0).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    print("\nTarget-PRESENT slopes (numpy.polyfit, degree 1):")
    for condition in CONDITIONS:
        sub = present[present["condition"] == condition].sort_values("set_size")
        if len(sub) < 2:
            print(f"  {condition}: fewer than 2 present trials - no slope")
            continue
        slope, intercept = np.polyfit(sub["set_size"], sub["response_time_ms"], 1)
        ax.plot(sub["set_size"], sub["response_time_ms"],
                label=f"{condition} (slope {slope:+.1f} ms/item)",
                linewidth=2, markersize=7, **STYLES[condition])
        xs = np.array([sub["set_size"].min(), sub["set_size"].max()], dtype=float)
        ax.plot(xs, slope * xs + intercept, color=STYLES[condition]["color"],
                linestyle=":", linewidth=1)
        kind = ("flat -> parallel / preattentive" if abs(slope) < 10
                else "rising -> serial search")
        print(f"  {condition}: slope {slope:+.1f} ms per additional item "
              f"(intercept {intercept:.0f} ms, n={len(sub)} present trials) - {kind}")
    ax.set_xlabel("Set size (items on screen)")
    ax.set_ylabel("Response time (ms), target-present trials only")
    ax.set_title("Search time by condition: flat means preattentive, rising means serial",
                 loc="left", fontsize=12)
    ax.legend(frameon=False, title="Condition (colour + marker + line style)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    fig.text(0.01, -0.01,
             f"One real reader ({', '.join(map(str, readers)) or 'name not recorded'}), "
             f"n = {len(done)} timed trials ({len(present)} target-present plotted, "
             f"{len(absent)} target-absent summarised separately), 0 excluded. "
             "Small n: slopes describe this reader, not people in general.",
             fontsize=8, color="#444444", wrap=True)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / "task1_response_time_by_set_size.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")
    else:
        save_fig(fig, "task1_response_time_by_set_size.png")


if __name__ == "__main__":
    main()
