# PENDING — Part C pie-ranking experiment needs one real reader

**Status: PENDING_HUMAN_READER.** The stimuli are built and the scoring
code is ready, but no reader has been run yet, so
`pie_ranking_results.csv` is a blank template and Part C questions 2–3
(the ranking itself and its scoring) are **not complete**. No results
have been invented — invented results score zero (TASKS.md, Part C).

Everything else in Part C is done: the legality tests (Q1), both stimuli
(Q2 preparation) and the one-sentence pie rule (Q4) are in
`partC_shares.py` and its printed output.

## What you need

- One real reader who has **not** seen `shares_eight.csv`, the true
  order, or the scoring key printed by `partC_shares.py`. Do not show
  them this file's last section before the run.
- A screen (or printouts) showing the two stimulus PNGs at a readable
  size, and a stopwatch — or just run the interactive mode below, which
  times with `time.perf_counter()` as TASKS.md requires.

## Option 1 — interactive script (preferred, timing built in)

From this folder, on a machine with a display:

```bash
python partC_shares.py --experiment
```

1. Type the reader's name/initials when prompted.
2. The pie stimulus (`partC_stimulus_pie.png`) appears and timing starts.
   Say exactly: *"Write the letters A–H in rank order, largest slice
   first, as fast as you accurately can."* The reader types the eight
   letters (e.g. `ABCDEFGH` format — their order, not this example) and
   presses Enter; timing stops.
3. The bar stimulus (`partC_stimulus_bars.png`) appears; repeat with the
   same instruction.
4. The script writes both rows to `pie_ranking_results.csv`
   (columns: `reader, stimulus, order, seconds, date, notes`).
5. Re-run `python partC_shares.py` (no flag). Q3 now scores the reader
   automatically: positions wrong per stimulus, where the errors fell,
   and the times. It will not overwrite the filled CSV.

## Option 2 — manual timing

1. Show `partC_stimulus_pie.png` only. Start the stopwatch when it is
   visible; stop when the reader finishes writing A–H largest-first.
2. Then show `partC_stimulus_bars.png` and repeat. (Pie first, bars
   second — the order in TASKS.md; note in `notes` if you change it,
   because seeing the bars first would teach the order.)
3. Fill the two rows of `pie_ranking_results.csv` by hand:
   `reader` (name/initials), `stimulus` (`pie` / `bars`), `order`
   (eight letters, largest first, no spaces), `seconds` (one decimal
   is fine), `date` (YYYY-MM-DD), `notes` (anything odd: interruptions,
   glasses, prior exposure — prior exposure invalidates the run).
4. Run `python partC_shares.py` to score.

## After the run — write-up still owed (Part C Q3)

Using the script's scoring output, add a short paragraph (in the
submission, not by editing the CSV) covering:

- times and number/positions of errors on each stimulus;
- whether errors fell in the middle cluster (C 15.0%, H 13.1%, G 11.2%)
  as the deck predicts, with top two and bottom one correct;
- the limits, plainly: **one reader is one reader** — this can
  illustrate the channel-ranking prediction, it cannot confirm it, and
  a result that disagrees with the deck, explained honestly, is fine.

Then update `CHECKLIST.md`: Part C Q2–Q3 from PENDING to DONE.

## Scoring key (marker/author only — do not show the reader)

True order, largest first: **A B C H G D E F**
(A Phones 24.6, B Laptops 18.4, C Audio 15.0, H Accessories 13.1,
G Footwear 11.2, D Wearables 9.2, E Cameras 6.1, F Drones 2.4).
