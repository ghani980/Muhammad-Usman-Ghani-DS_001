# Part C — PENDING: real readers required

**Status: PENDING_HUMAN_READER.** The two maps are built
(`partC_mapA.png`, `partC_mapB.png` via `partC_maps.py`) and
`partC_reader_results.csv` is a blank template. **No reader results have
been invented.** The reader sub-part of Part C (run on at least five real
readers, then report mean overlap) is the only pending item in Week 5;
everything else is done. Fabricated or implausible results score zero for
the whole part (TASKS.md), so this must be run on real people.

## Step-by-step protocol (per reader, one at a time)

You need: `partC_mapA.png`, `partC_mapB.png`, and
`partC_reader_results.csv` open for recording. At least **five** readers.
Do not explain the count-vs-rate point beforehand — that would prime them.

1. **Assign a reader ID** (`R01`, `R02`, …). Record the date. Do not record
   names; IDs only.
2. **Show Map A only** (`partC_mapA.png`). Make sure Map B is not visible
   (separate file/window/tab). Ask exactly:
   > "Which three counties would you send extra police to, and why?"
3. **Write down their three counties** (name or code, e.g. `Dunmere` /
   `D04`) in `mapA_choice1..3`, and a short version of their reason in
   `mapA_reason`. Do not comment on their choices.
4. **Then show Map B** (`partC_mapB.png`). Ask the same question, same
   wording:
   > "Which three counties would you send extra police to, and why?"
5. **Write down their three counties** in `mapB_choice1..3` and their
   reason in `mapB_reason`.
6. **Do not let them revise answer 1.** If they say they would change
   their Map A picks, note that in `notes` — do not overwrite the
   original choices.
7. **Compute the overlap**: how many of the three Map B counties were
   also in their Map A three (0–3). Put it in `overlap_count`.
8. Repeat for the next reader, starting again from Map A alone. Readers
   must not watch each other or discuss answers between sessions if that
   can be avoided; note it in `notes` if it happens.

## After at least five readers

```bash
python partC_maps.py --analyse
```

This reads `partC_reader_results.csv`, recomputes each overlap from the
recorded choices, and prints the mean overlap. On the blank template it
prints PENDING and computes nothing (by design). Then write the report
sentence: the mean overlap, and what each map is actually a map of
(Map A ≈ where people live, r(crimes, population) = +0.935; Map B = risk
per resident; the two top-three league tables share zero counties).
If all readers pick the same three from both maps, that is a result —
report it and say what you think happened.

## CSV columns

`reader_id, date, mapA_choice1, mapA_choice2, mapA_choice3, mapA_reason,
mapB_choice1, mapB_choice2, mapB_choice3, mapB_reason, overlap_count,
notes` — one row per reader; add rows beyond R05 if you run more readers.
