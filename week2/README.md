# Week 2 — Visual Perception (practice solutions)

Mohammad Usman Ghani (DS_001). Solutions to the five Week 2 tasks in
<https://github.com/UsmarHaider/data-visualization> (`week2/assignments/TASKS.md`):
preattentive search, Gestalt grouping, cognitive load / data-ink, channel
effectiveness, and a capstone redesign.

**Start here:** `written_answers.md` (every numbered question answered;
human-experiment parts marked PENDING), `CHECKLIST.md` (every sub-part mapped
to files + status), `PENDING_HUMAN_READER.md` (exact steps to run the four
real-reader tests — no human results have been invented).

## Run

Data are **not** copied into this folder. Scripts resolve them from
`$DV_DATA_DIR/week2/assignments/data`, else `./data`, else
`../../source/week2/assignments/data`, and fail with a clear message naming
the source repository if none exists. Every script regenerates its outputs
next to itself regardless of the current working directory. Blank human
templates are never overwritten once they exist.

```bash
python task1_preattentive_search.py        # stimuli + 18-trial plan + template
python task2_gestalt_principles.py         # six panels, connection fight, tips proximity
python task3_cognitive_load.py             # bad example, data-ink, five panels, chunking
python task4_channel_effectiveness.py      # five channel stimuli + iris position vs area
python task5_capstone_redesign.py          # spaghetti BAD EXAMPLE + perception_redesign.png

# Human session (see PENDING_HUMAN_READER.md first):
python run_task1_search_experiment.py --reader "Name"
python run_task2_gestalt_questions.py --reader "Name"
python run_task4_channel_experiment.py --reader "Name"

# Analysis (safe to run any time; reports NO DATA YET until results exist):
python task1_analyse_search_results.py
python task2_analyse_gestalt_results.py
python task4_analyse_channel_results.py
```

Requires pandas, numpy, matplotlib. Interactive runners also accept
`--demo` (non-interactive plan check) and `--help`.
