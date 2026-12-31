# Week 2 checklist — every task/sub-part mapped to files

Status key: **DONE** = complete and verified by running it.
**PENDING** = needs the real-reader session in `PENDING_HUMAN_READER.md`;
stimuli, runner, blank template and analysis code are ready and tested, but
no human result exists yet and none has been invented.

Student: Mohammad Usman Ghani (DS_001). All charts 300 dpi,
`bbox_inches="tight"`, object-oriented API only. Data are read from
`$DV_DATA_DIR/week2/assignments/data`, `./data`, or
`../../source/week2/assignments/data` — never copied into this folder.

## Task 1 — Preattentive attributes and visual search

| Sub-part | Status | File(s) |
|---|---|---|
| 1. `draw_trial` function; 1×3 verification at set_size=25 | DONE | `task1_preattentive_search.py`, `task1_stimuli_examples.png` |
| 2. 18-trial experiment on a real person, timed with `perf_counter`, saved as `search_results.csv` | PENDING (human) | runner `run_task1_search_experiment.py`; plan `task1_trial_plan.csv`; blank `search_results_template.csv`; instructions `PENDING_HUMAN_READER.md` Test 1 |
| 3. Response time vs set size, one line per condition, present only | PENDING (needs 2) | `task1_analyse_search_results.py` → `task1_response_time_by_set_size.png` (prints NO DATA YET on blank template) |
| 4. Slopes via `numpy.polyfit`, ms/item, flat vs rising | PENDING (needs 2) | same analysis script; method + prediction in `written_answers.md` Task 1.4 |
| 5. Explain conjunction; name a chart that forced conjunction search | DONE | `written_answers.md` Task 1.5 |
| Question: slopes vs theory, honest discussion | PENDING (needs 2) | `written_answers.md` Task 1, final paragraph |

Note: brief says 18 trials = two per (condition × set_size) cell, but
3 × 5 × 2 = 30. Plan keeps 18 (set sizes 9/25/49); runner flag
`--all-set-sizes` runs 30. Declared in `written_answers.md`.

## Task 2 — Gestalt principles

| Sub-part | Status | File(s) |
|---|---|---|
| 1. Six panels 2×3; enclosure `Rectangle`s; connection lines; principle titles | DONE | `task2_gestalt_principles.py`, `task2_gestalt_panels.png` |
| 2. Ask reader "how many groups?"; true vs perceived match table | PENDING (human) | runner `run_task2_gestalt_questions.py`; blank `gestalt_results_template.csv`; `task2_analyse_gestalt_results.py`; `PENDING_HUMAN_READER.md` Test 2 |
| 3. Connection fight: with vs without lines; which principle won | Figure DONE; verdict PENDING (human) | `task2_connection_with_without.png`; runner shows without-lines first; analysis states verdict from reader's answers |
| 4. Tips proximity grouped bars + equal-gaps redraw + explanation | DONE | `task2_tips_proximity.png`, `written_answers.md` Task 2.4 |
| 5. One sentence per principle in a known chart | DONE | `written_answers.md` Task 2.5 |
| Question: direct labelling vs legend, in load terms | DONE | `written_answers.md` Task 2, final paragraph |

## Task 3 — Cognitive load and data-ink

| Sub-part | Status | File(s) |
|---|---|---|
| 1. Overloaded `BAD EXAMPLE` (51 hues, rotated labels, heavy grid, box, 51-entry legend, shadows, axis title) | DONE | `task3_cognitive_load.py`, `task3_bad_example_overloaded.png` |
| 2. Every element classified intrinsic/extraneous/germane; data-ink ratio with working (51/327 = 0.156; 102/327 = 0.312 counting state labels) | DONE | `written_answers.md` Task 3.2, `task3_data_ink_working.csv` |
| 3. Five-panel de-clutter, removal + load type under each panel | DONE | `task3_five_panel_declutter.png` |
| 4. 4 ± 1 chunking (four Census regions), cost named | DONE | `task3_chunked_four_regions.png`, `written_answers.md` Task 3.4 |
| 5. Over-stripped `BAD EXAMPLE`; one-sentence stopping rule | DONE | `task3_bad_example_overstripped.png`, `written_answers.md` Task 3.5 |
| Question: tips chart where adding ink lowers load; heuristic vs rule | DONE | `task3_adding_ink_tips.png`, `written_answers.md` Task 3, final paragraph |

## Task 4 — Channel effectiveness

| Sub-part | Status | File(s) |
|---|---|---|
| 1. Five stimulus functions (position/length/angle/area/colour), no numbers; `s` = area stated; sequential lightness ramp | DONE | `task4_channel_effectiveness.py`, `task4_channel_stimuli_examples.png`, `task4_channel_stimuli_contact_sheet.png` (do not show reader) |
| 2. All 30 trials on a real person, shuffled, answers withheld | PENDING (human) | runner `run_task4_channel_experiment.py`; blank `channel_results_template.csv`; `PENDING_HUMAN_READER.md` Test 3 |
| 3. `absolute_error = abs(estimate/100 − true_ratio)`, completed file | Code DONE; numbers PENDING (needs 2) | runner + `task4_analyse_channel_results.py` → `channel_results.csv` / `channel_results_completed.csv` |
| 4. Rank by mean absolute error, sorted bar chart, compare with Cleveland & McGill | Code DONE; ranking PENDING (needs 2) | analysis script → `task4_channel_ranking.png` (prints NO DATA YET on blank template) |
| 5. Iris finding by high- vs low-ranking channel; which to publish and why | DONE | `task4_iris_position_vs_area.png`, `written_answers.md` Task 4.5 |
| Question: what 30 judgements can/cannot support; why follow published ranking | DONE | `written_answers.md` Task 4, final paragraph |

## Task 5 — Capstone redesign (gapminder)

| Sub-part | Status | File(s) |
|---|---|---|
| 1. Genuinely bad chart, `BAD EXAMPLE`, reader question stated | DONE | `task5_capstone_redesign.py`, `task5_bad_example_spaghetti.png` |
| 2. Perception audit of bad chart (6 rows) | DONE | `written_answers.md` Task 5 audit table, "before" column |
| 3. Rebuild: one pop-out, grey context, named Gestalt (continuity + proximity label), highest channel (position), no colour-alone, n/exclusions on figure | DONE | `perception_redesign.png` |
| 4. Same audit for redesign, side by side | DONE | `written_answers.md` Task 5 audit table, "after" column |
| 5. Human test: one-sentence reading, verbatim, match vs title | PENDING (human) | blank `task5_reader_response_template.csv`; `PENDING_HUMAN_READER.md` Test 4 |
| 6. Export `perception_redesign.png` 300 dpi, `bbox_inches="tight"` | DONE (dpi verified in PNG header) | `perception_redesign.png` |
| Self-audit checklist | DONE except reader sentence (PENDING, = step 5) | `written_answers.md` Task 5.3 |
| Question: one thing redesign makes harder to see | DONE | `written_answers.md` Task 5, final paragraph |

## Rules compliance (all tasks)

| Rule | Status |
|---|---|
| Object-oriented API only (no `plt.plot`/`plt.bar`) | DONE — grep-verified |
| Exactly one pop-out in final charts; grey context | DONE |
| Gestalt principle named for every grouping | DONE — on figures and in answers |
| Highest-ranking channel for key variable | DONE |
| No colour-alone encoding | DONE — labels/markers/shades duplicate colour |
| Finding titles; `BAD EXAMPLE` labelled | DONE |
| No rainbow for ordered data in final charts (bad examples only) | DONE |
| No dual axis; bars from zero | DONE |
| n / exclusions on figures | DONE |
| 300 dpi exports | DONE — PNG headers verified |
| `SEED = 42` unchanged; data not copied into output | DONE |
| Sources cited | DONE — `written_answers.md` Sources |
