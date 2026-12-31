"""Task 4 - rank channels by mean absolute error, once a reader has run.

Reads channel_results.csv or a filled channel_results_template.csv.
absolute_error = abs(reader_estimate/100 - true_ratio). If every estimate
is still blank it says so and invents no ranking. When filled, it saves
the completed table back (channel_results.csv format) and plots one bar
per channel, sorted by mean absolute error, zero baseline, with the
individual trial errors shown as dots.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from week2_common import DARK_GREY, GREY, HERE, POP, clean_spines, save_fig

THEORY = ["position", "length", "angle", "area", "colour"]  # best -> worst (volume untested)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="results CSV (default: channel_results.csv, else template)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="where to write chart/table (default: next to this script)")
    args = parser.parse_args()
    out_dir = args.output_dir or HERE

    candidates = [args.input] if args.input else [HERE / "channel_results.csv",
                                                  HERE / "channel_results_template.csv"]
    df = None
    for cand in candidates:
        if cand and cand.is_file():
            df = pd.read_csv(cand)
            print(f"reading {cand.name}: {len(df)} rows")
            break
    if df is None:
        print("NO DATA YET: no channel results file. Run "
              "task4_channel_effectiveness.py for the template, then the "
              "experiment with a real reader (see PENDING_HUMAN_READER.md).")
        return

    df["reader_estimate"] = pd.to_numeric(df["reader_estimate"], errors="coerce")
    done = df.dropna(subset=["reader_estimate"]).copy()
    if done.empty:
        print("NO DATA YET: reader_estimate is blank for all 30 trials. "
              "No error ranking can be reported until a real reader has "
              "judged the stimuli (see PENDING_HUMAN_READER.md). The "
              "theoretical ranking to test is position > length > angle > "
              "area > volume > colour. This is expected before the human "
              "session - it is not an error.")
        return

    done["absolute_error"] = (done["reader_estimate"] / 100 - done["true_ratio"]).abs()
    readers = sorted(done["reader_name"].dropna().unique()) if "reader_name" in done else []
    summary = (done.groupby("channel")["absolute_error"]
               .agg(["count", "mean", "std", "min", "max"])
               .sort_values("mean"))
    print(f"reader(s): {readers or 'not recorded'}; estimates: {len(done)}")
    print(summary.round(3).to_string())
    print("\nReader's ranking (smallest mean error first): "
          + " > ".join(summary.index))
    print("Cleveland & McGill ranking:              "
          + " > ".join(THEORY) + "  (volume not tested here)")

    out_dir.mkdir(parents=True, exist_ok=True)
    completed = out_dir / "channel_results_completed.csv"
    done.sort_values("trial").to_csv(completed, index=False)
    print(f"wrote {completed}")

    fig, ax = plt.subplots(figsize=(8, 5))
    channels = list(summary.index)
    # Grey context bars; the single pop-out is the worst channel (the finding).
    colours = [POP if i == len(channels) - 1 else GREY for i in range(len(channels))]
    ax.bar(channels, summary["mean"], color=colours)
    for i, channel in enumerate(channels):  # every trial error, not just the mean
        errs = done.loc[done["channel"] == channel, "absolute_error"]
        ax.scatter([i] * len(errs), errs, color=DARK_GREY, s=35, zorder=3)
        ax.annotate(f"{summary.loc[channel, 'mean']:.3f}",
                    (i, summary.loc[channel, "mean"]),
                    textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)  # zero baseline, always
    ax.set_ylabel("Mean absolute error  |estimate/100 - true ratio|")
    ax.set_xlabel("Channel, sorted best (left) to worst (right) for this reader")
    ax.set_title("Channel ranking by this reader's mean absolute error (dots = single trials)",
                 loc="left", fontsize=12)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    clean_spines(ax)
    fig.text(0.01, -0.01,
             f"One real reader ({', '.join(map(str, readers)) or 'name not recorded'}), "
             f"n = {len(done)} estimates (6 ratios per channel), 0 excluded. "
             "Six ratios and one reader: descriptive only, no statistical power - "
             "compare with position > length > angle > area > volume > colour.",
             fontsize=8, color="#444444")
    if args.output_dir:
        out = out_dir / "task4_channel_ranking.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")
    else:
        save_fig(fig, "task4_channel_ranking.png")


if __name__ == "__main__":
    main()
