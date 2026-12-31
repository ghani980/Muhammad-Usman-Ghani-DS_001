# PENDING — human reader required (Week 3 bonus)

The bonus experiment needs **five classmates** timed counting the 3s. No timings
exist yet and none have been invented.

## What is ready
- `popout_experiment.py` — builds all four panels (1 none, 2 colour, 3 size
  only, 4 colour + shape), the recording template, and the results chart.
- `popout_panels.png` — stimulus (same 9 targets, same positions, seed 1947).
- `popout_recording_template.csv` — 5 participants × 4 panels, presentation
  order randomised per participant (seed 7, declared in the script).
- `popout_chart_template.png` — empty chart template, labelled PENDING.

## What a human must do (~10 minutes)
1. Show each participant **one panel at a time**, in the order given for them
   in the template (print/crop panels, or cover the others — showing all four
   at once destroys the experiment).
2. Time how long they take to count the 3s; record `seconds`,
   `count_reported`, and `correct_9` (yes/no).
3. Save the filled sheet as `popout_results.csv` beside the script (same
   columns) and re-run `python popout_experiment.py`. It will produce
   `popout_chart.png`: panel on x, mean seconds on y, individual times as a
   strip plot over faded bars, zero baseline, finding title, source note with
   n = 5 and the randomisation.
4. Write the three sentences: fastest channel, slowest channel, and whether
   redundant coding (panel 4 vs panel 2) cost anything in speed. Report
   honestly even if it disagrees with the textbook.

Until then the bonus is **PENDING** in CHECKLIST.md.
