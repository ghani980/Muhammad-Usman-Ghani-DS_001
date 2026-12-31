# PENDING — human reader session (Tasks 1, 2, 4, 5.5)

**Status: NOT RUN YET.** No human results exist in this folder, and none have
been invented. This file is the exact script for Usman to run one real person
(a classmate, flatmate or family member — first name only is enough) through
all four reader tests in one sitting of roughly **20–30 minutes**. The same
reader can do all four, in the order below. Do Task 5 **last** and do not
show the reader any chart, figure or answer in this folder beforehand —
especially not `task4_channel_stimuli_contact_sheet.png`,
`task4_channel_stimuli_examples.png`, `task2_gestalt_panels.png` (titles give
away true counts) or `written_answers.md`.

## Before you start

1. Use a computer with a display (the runners open matplotlib windows).
   From this `week2/` folder, with the project venv or any Python that has
   pandas/numpy/matplotlib:

   ```bash
   cd week2
   python run_task1_search_experiment.py --demo   # check the plan, no reader needed
   python run_task2_gestalt_questions.py --demo
   python run_task4_channel_experiment.py --demo
   ```

2. Sit the reader at the screen, keyboard in reach. Say, in your own words:
   *"I'm testing how charts are read, not testing you. There are no trick
   questions; answer quickly and honestly, and say what you see out loud if
   you like."*
3. Note the reader's **first name** (or "a classmate"). You will pass it to
   each runner with `--reader "Name"` and it is saved in every results file,
   as the brief requires recording who they were.
4. Do not explain preattentive attributes, Gestalt principles, the channel
   ranking, or any expected answer until **all four** tests are finished.

---

## Test 1 — Visual search timing (Task 1.2) · ~5 minutes

```bash
python run_task1_search_experiment.py --reader "Name"
```

- The runner works in three blocks and prompts you before each. **Tell the
  reader the target before the block, not during it**, exactly as the runner
  prints it:
  1. colour block — "find a **red circle** among blue circles";
  2. shape block — "find a **blue square** among blue circles";
  3. conjunction block — "find a **red circle** among red squares and blue
     circles".
- Press Enter when the reader is ready. Each trial appears full-window with
  no title. The reader presses **Y** (target there) or **N** (not there) as
  fast as they can. Timing is automatic (`time.perf_counter()`).
- 18 trials total (set sizes 9/25/49, present and absent). If you want all
  five set sizes (30 trials, closer to the brief's "two per cell" wording —
  see the discrepancy note in `written_answers.md`), add `--all-set-sizes`
  **instead**, and use that one run; do not merge two runs.
- Do not comment on speed or correctness during the run. If the reader
  presses the wrong key by accident, note it in the `notes` column of the
  results file afterwards — do not re-run single trials to "fix" times.
- Output: **`search_results.csv`** (written automatically). Then:

  ```bash
  python task1_analyse_search_results.py
  ```

  This prints accuracy, target-absent means (kept separate), the three
  slopes in ms/item, and writes `task1_response_time_by_set_size.png`.
  **Paste into `written_answers.md` Task 1.3–1.4 and the final question:**
  reader name, accuracy, the three slopes, which are flat/rising, and an
  honest explanation if any slope went the "wrong" way. Do not edit the CSV
  to tidy the times.

*Manual fallback (no display for the runner):* fill
`search_results_template.csv` by hand — same columns; time each trial with a
stopwatch from showing the trial to the yes/no answer, and write the
milliseconds in `response_time_ms`. The analysis script reads the filled
template too.

## Test 2 — Gestalt group counts (Task 2.2 + 2.3) · ~5 minutes

```bash
python run_task2_gestalt_questions.py --reader "Name"
```

- Panels appear one at a time with **no title**. For each, ask exactly:
  **"How many groups do you see?"** Type their whole-number answer into the
  terminal, then type their own words for how they grouped it (verbatim;
  Enter to skip only if they said nothing).
- Never say the principle name or the true count. If they ask "groups of
  what?", just repeat: "However it naturally groups for you."
- The fight test comes last: the same connection dots **without lines first,
  then with lines**. Do not tell them it is the same dots. Afterwards ask
  "how did you group that one — by the lines, by colour, or by closeness?"
  and record the answer in their words.
- Output: **`gestalt_results.csv`**. Then:

  ```bash
  python task2_analyse_gestalt_results.py
  ```

  **Paste into `written_answers.md` Task 2.2–2.3:** the match table
  (panel, principle, true, perceived, match), the reader's words, and which
  principle won the fight test — as it actually happened, even if connection
  lost.

*Manual fallback:* fill `gestalt_results_template.csv` (perceived_groups,
match_yes_no, reader_words_verbatim) while showing the panels from
`task2_gestalt_panels.png` one at a time with the titles covered, and
`task2_connection_with_without.png` right panel first, then left.

## Test 3 — Channel effectiveness estimates (Task 4.2) · ~8 minutes

```bash
python run_task4_channel_experiment.py --reader "Name"
```

- 30 pictures, shuffled order, no labels or numbers. For each ask exactly:
  **"The smaller one is what percentage of the larger?"** Type their number
  (e.g. `40` for 40%) into the terminal.
- Do not name the channel, do not say whether they are close, and **do not
  reveal any true answer until all 30 are done**. If they ask "smaller in
  what sense?" say "whichever looks smaller in the picture."
- Output: **`channel_results.csv`** with `absolute_error` already computed.
  Then:

  ```bash
  python task4_analyse_channel_results.py
  ```

  This prints mean absolute error per channel, the reader's ranking vs
  Cleveland & McGill's, writes `channel_results_completed.csv` and
  `task4_channel_ranking.png`. **Paste into `written_answers.md` Task
  4.3–4.4:** reader name, the ranking table, where it agrees/disagrees with
  `position > length > angle > area > volume > colour`, remembering the
  small-sample caveat already written there.

*Manual fallback:* fill `reader_estimate` in
`channel_results_template.csv` — but show stimuli one at a time via the
runner if at all possible; never show the contact sheet.

## Test 4 — Redesign reading (Task 5.5) · ~2 minutes

- Show **`perception_redesign.png`** only (not the bad example, not the
  audit table). The reader must not have seen the gapminder data before;
  if they have, note that in the template.
- Ask exactly: **"In one sentence, what does this chart show?"**
- Write their sentence **verbatim** — do not paraphrase or correct it — into
  `task5_reader_response_template.csv` (columns: reader_name,
  seen_data_before_yes_no, reader_sentence_verbatim, matches_title_yes_no,
  what_misled_them_or_none, change_next). Fill the last three columns
  yourself afterwards: does the sentence match the title ("Pakistan gained
  22.0 years… yet stayed below the 2007 median")? If not, which design
  element misled them, and what would you change next?
- **Paste into `written_answers.md` Task 5.5:** the verbatim sentence, the
  match verdict, and the change-next note. Tick the final self-audit box.

## After the session — finishing checklist

1. Confirm these real files now exist: `search_results.csv`,
   `gestalt_results.csv`, `channel_results.csv`, filled
   `task5_reader_response_template.csv`, plus the two analysis charts
   (`task1_response_time_by_set_size.png`, `task4_channel_ranking.png`).
2. Re-run the three analysis scripts and paste their printed numbers into
   the PENDING paragraphs of `written_answers.md`, replacing "PENDING" with
   the reader's name and the honest discussion.
3. Update `CHECKLIST.md`: flip each PENDING row to DONE with the results
   file name.
4. Only now may you explain the theory to the reader and show them the
   contact sheets — they have earned it.
5. Never edit a recorded time, count or estimate to make it tidier. Noisy
   real data, honestly discussed, is what the marking guide rewards.
