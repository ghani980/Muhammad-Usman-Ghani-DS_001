"""Part C — part-to-whole legality and the pie-ranking experiment (DS_001).

Mohammad Usman Ghani (DS_001), CDB601220 Data Visualization, Week 4.
1. The three slide-32 conditions tested in code for three share tables.
2. The two ranking stimuli (pie with no numbers; sorted horizontal bars
   with no numbers), saved as PNGs at 300 dpi.
3. Scoring of a REAL reader's responses from pie_ranking_results.csv.
   No reader results exist yet, so the CSV is a blank template and the
   scoring section reports PENDING — results are never invented.
   Run with --experiment on a machine with a display to run the ranking
   on a real reader interactively (timed with time.perf_counter());
   see PENDING_HUMAN_READER.md for the step-by-step protocol.
4. The rule for drawing a pie, in one sentence.

All data are synthetic, generated for CDB601220; no number here is a
finding about a real business.
Course source: https://github.com/UsmarHaider/data-visualization
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from vizlib import PALETTE, style_defaults, save_fig  # noqa: E402
import tslib  # noqa: E402

BLUE = PALETTE["series"][0]
# Eight distinguishable hues for the pie stimulus (Okabe-Ito extended);
# slices are direct-labelled A–H, so identity never rests on colour alone.
PIE_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
               "#E69F00", "#56B4E9", "#F0E442", "#999999"]
RESULTS = SCRIPT_DIR / "pie_ranking_results.csv"
COLUMNS = ["reader", "stimulus", "order", "seconds", "date", "notes"]


def find_data() -> Path:
    candidates = []
    if os.environ.get("DV_DATA_DIR"):
        candidates.append(Path(os.environ["DV_DATA_DIR"]) / "week4/assignments/data")
    candidates.append(SCRIPT_DIR / "data")
    candidates.append(SCRIPT_DIR / "../../source/week4/assignments/data")
    for c in candidates:
        if (c / "sessions_hourly.csv").exists():
            return c.resolve()
    raise SystemExit(
        "Course data not found. Set DV_DATA_DIR so that "
        "$DV_DATA_DIR/week4/assignments/data exists, or place the data in "
        "./data next to this script. Source: "
        "https://github.com/UsmarHaider/data-visualization")


DATA = find_data()
style_defaults()


def legality() -> None:
    print("Q1. The three part-to-whole conditions (slide 32), tested")
    print("    (1) exclusive parts  (2) a meaningful whole  "
          "(3) the share is the actual question\n")

    # (a) case08 touch flags
    df = pd.read_csv(DATA / "case08_channel_attrib.csv")
    flags = [c for c in df.columns if c.startswith("touch_")]
    ex = tslib.exclusivity_check(df, flags)
    print(f"(a) case08_channel_attrib touch_* columns, n={ex['n']:,}")
    print(f"    shares %: {ex['shares_pct']}  sum = {ex['sum_pct']}%")
    print(f"    exclusivity_check: exclusive={ex['exclusive']}, "
          f"{ex['n_multi']:,} customers ({ex['pct_multi']}%) touched by "
          f"2+ channels, {ex['n_zero']} by none.")
    print("    (1) FAIL — parts overlap. (2) FAIL — there is no whole "
          "they partition; 'customers' is the denominator of four "
          "separate reaches, not a total being split. (3) The question "
          "is reach per channel, not share of a whole.")
    print("    Verdict: BAR chart (sorted reach bars, Part A case 8). "
          "A pie is illegal; so is a stacked bar or treemap of these.\n")

    # (b) shares_eight
    sh = pd.read_csv(DATA / "shares_eight.csv")
    total = sh.share_pct.sum()
    print(f"(b) shares_eight.csv, 8 sub-categories, shares sum to "
          f"{total:.1f}%")
    assert abs(total - 100) < 1e-6
    print("    (1) PASS — each sub-category's revenue is in exactly one "
          "slice (exclusive and exhaustive over the eight). "
          "(2) PASS — the whole is the eight sub-categories' combined "
          "net revenue, a meaningful total (Part D panels 3–4). "
          "(3) PASS, if the question really is share of that whole.")
    print("    Verdict: PIE IS LEGAL but bars are better — 8 slices "
          "force angle/area judgements (Week 2 ranking: position > "
          "length > angle > area) and the middle slices (C 15.0%, "
          "H 13.1%, G 11.2%) are within ~2 points of each other. "
          "Legality is a floor, not a recommendation.\n")

    # (c) premium vs other, 2025Q4
    q = pd.read_csv(DATA / "case09_premium_share.csv")
    last = q.iloc[-1]
    premium = last.premium_revenue_pkr_m
    other = last.total_revenue_pkr_m - premium
    shares = np.array([premium, other]) / last.total_revenue_pkr_m * 100
    assert abs(shares.sum() - 100) < 1e-6
    print(f"(c) case09 premium vs other, {last.quarter}: premium "
          f"{premium:.0f} + other {other:.0f} = total "
          f"{last.total_revenue_pkr_m:.0f} PKR m "
          f"({shares[0]:.1f}% / {shares[1]:.1f}%)")
    print("    (1) PASS — exclusive and exhaustive by construction. "
          "(2) PASS — quarterly revenue is a meaningful whole. "
          "(3) ONLY SOMETIMES — if the question is literally 'what "
          "fraction is premium this quarter?', the share is the "
          "question; if the question is 'how is premium performing?', "
          "the share alone misleads (Part A case 9: premium flat, "
          "total -40%).")
    print("    Verdict: a two-slice pie is LEGAL, but a single stacked "
          "bar (or bars over time) is better — it shows the share and "
          "the shrinking whole together. Neither a pie nor a share "
          "line alone may be used to claim premium growth.")


def stimuli() -> pd.DataFrame:
    """Draw both stimuli exactly as specified; return the shares frame."""
    import matplotlib.pyplot as plt
    sh = pd.read_csv(DATA / "shares_eight.csv")  # file order A..H

    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.pie(sh.share_pct, labels=sh.slice, colors=PIE_COLOURS,
           startangle=90, counterclock=False,
           wedgeprops=dict(edgecolor="white", linewidth=1.5),
           textprops=dict(fontsize=15, fontweight="bold"))
    ax.set_title("Rank the slices A–H, largest first", fontsize=13)
    save_fig(fig, SCRIPT_DIR / "partC_stimulus_pie.png",
             note="Stimulus 1 (pie, no numbers). Synthetic CDB601220 data.")
    plt.close(fig)

    ordered = sh.sort_values("share_pct")  # ascending for barh display
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(ordered.slice, ordered.share_pct, color=BLUE)
    ax.set_xticks([])  # no numbers on the stimulus
    ax.set_xlabel("Share (axis numbers removed for the ranking task)")
    ax.set_title("Rank the bars A–H, largest first", fontsize=13)
    save_fig(fig, SCRIPT_DIR / "partC_stimulus_bars.png",
             note="Stimulus 2 (sorted bars, no numbers). Synthetic CDB601220 data.")
    plt.close(fig)
    print("Q2. Stimuli saved: partC_stimulus_pie.png (file order, "
          "startangle=90, counterclock=False, labels only) and "
          "partC_stimulus_bars.png (sorted horizontal bars, labels only).")
    return sh


def ensure_template() -> pd.DataFrame:
    """Blank one-row-per-stimulus template; never overwrite real results."""
    if RESULTS.exists():
        existing = pd.read_csv(RESULTS, dtype=str).fillna("")
        if (existing.get("order", pd.Series(dtype=str)).str.strip() != "").any():
            return existing
    template = pd.DataFrame([
        {"reader": "", "stimulus": "pie", "order": "", "seconds": "",
         "date": "", "notes": ""},
        {"reader": "", "stimulus": "bars", "order": "", "seconds": "",
         "date": "", "notes": ""},
    ], columns=COLUMNS)
    template.to_csv(RESULTS, index=False)
    return template


def score(sh: pd.DataFrame) -> None:
    print("\nQ3. Scoring the reader")
    results = ensure_template()
    filled = results[results["order"].astype(str).str.strip() != ""]
    if filled.empty:
        print("    PENDING — no real reader has been run yet, so there "
              "are no results to score and none are invented here.")
        print("    pie_ranking_results.csv is a blank template (one row "
              "per stimulus: reader, stimulus, order, seconds, date, "
              "notes). Follow PENDING_HUMAN_READER.md, or run "
              "`python partC_shares.py --experiment` with a real reader "
              "present; this section then scores automatically.")
        true_order = "".join(sh.sort_values("share_pct", ascending=False).slice)
        print(f"    (Scoring key, for the marker only — do not show the "
              f"reader: true order {true_order}; middle cluster "
              f"C 15.0 / H 13.1 / G 11.2.)")
        return
    true_order = "".join(sh.sort_values("share_pct", ascending=False).slice)
    print(f"    True order (largest first): {true_order}")
    for row in filled.itertuples():
        given = "".join(str(row.order).upper().split()).replace(",", "")
        wrong = [(i + 1, g, t) for i, (g, t) in enumerate(zip(given, true_order))
                 if g != t]
        print(f"    {row.reader} / {row.stimulus}: gave {given} in "
              f"{row.seconds}s — {len(wrong)} of 8 positions wrong"
              + (f" (positions {[w[0] for w in wrong]}: "
                 + ", ".join(f"put {g} where {t} belongs" for _, g, t in wrong)
                 + ")" if wrong else " (perfect)"))
    print("    Interpretation must stay modest: one reader is one "
          "reader. Report times and error positions, note whether "
          "errors fell in the middle cluster (C/H/G) as the deck "
          "predicts, and do not generalise beyond this reader.")


def run_experiment(sh: pd.DataFrame) -> None:
    """Interactive protocol for a real reader (needs a display)."""
    import matplotlib.pyplot as plt
    matplotlib.use("TkAgg", force=True)
    print("Reader: you will see a chart. Write the letters A–H in rank "
          "order, largest first, as fast as you accurately can.")
    reader = input("Reader name/initials: ").strip()
    rows = []
    for stimulus, path in [("pie", "partC_stimulus_pie.png"),
                           ("bars", "partC_stimulus_bars.png")]:
        img = plt.imread(SCRIPT_DIR / path)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(img)
        ax.axis("off")
        start = time.perf_counter()
        plt.show(block=False)
        order = input(f"[{stimulus}] Order largest-first (e.g. ABCDEFGH): ")
        seconds = time.perf_counter() - start
        plt.close(fig)
        rows.append({"reader": reader, "stimulus": stimulus,
                     "order": order.strip().upper().replace(" ", ""),
                     "seconds": f"{seconds:.2f}",
                     "date": pd.Timestamp.now().date().isoformat(),
                     "notes": "interactive --experiment run"})
        print(f"  recorded {stimulus}: {seconds:.2f}s")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS}. Re-run without --experiment to score.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="store_true",
                        help="run the ranking on a real reader (display needed)")
    args = parser.parse_args()
    legality()
    sh = stimuli()
    if args.experiment:
        run_experiment(sh)
        return
    score(sh)
    print("\nQ4. My rule: I will draw a pie only when the parts are "
          "exclusive and exhaustive, the whole is meaningful, the share "
          "itself (not the amounts or their ranking) is the question, "
          "and there are at most three slices whose shares differ "
          "enough to judge by angle — otherwise, sorted bars.")


if __name__ == "__main__":
    main()
