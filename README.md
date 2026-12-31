# Data Visualization Task

**Student:** Mohammad Usman Ghani
**ID:** DS_001
**GitHub:** [ghani980](https://github.com/ghani980)

Completed practice solutions for Weeks 1–9 of the data visualization course
material in [UsmarHaider/data-visualization](https://github.com/UsmarHaider/data-visualization),
which is credited as the source of the task briefs, datasets, and course
toolkits (`vizlib.py`, `tslib.py`, `geolib.py`, `dashlib.py`, `edalib.py`,
`reglib.py` — copied into the week folders that use them, with attribution
headers, so the scripts run standalone). Where a brief states that its data
are synthetic and generated for CDB601220, that disclaimer is repeated on the
figures and in the written work; numbers quoted from those files describe the
synthetic data, not the real world.

## Weeks

| Week | Topic | Folder |
|---|---|---|
| 1 | Why visualization, and choosing the right chart | [`week1/`](week1/) |
| 2 | Visual perception — preattentive attributes, Gestalt, cognitive load | [`week2/`](week2/) |
| 3 | Matplotlib & Seaborn — building figures, and nine charts that are wrong | [`week3/`](week3/) |
| 4 | Time-series, proportions & hierarchies — windows, shares and treemaps | [`week4/`](week4/) |
| 5 | Multivariate data & geospatial — channels, parallel coordinates, choropleths | [`week5/`](week5/) |
| 6 | Class task — the integration checkpoint: process an unchecked dataset, then visualize it | [`week6/`](week6/) |
| 7 | The dashboard — one screen, six weeks: interaction, drill-down and the aggregate that lies | [`week7/`](week7/) |
| 8 | The wide file — preprocessing, EDA & dimensionality reduction | [`week8/`](week8/) |
| 9 | The model you wrote yourself — linear & logistic regression from scratch | [`week9/`](week9/) |

Each week folder contains the hand-in deliverables named in that week's
`TASKS.md` (Weeks 1–2: solution scripts + 300 dpi charts + written answers),
the optional bonus task where feasible, and a `CHECKLIST.md` mapping every
task/part/bonus to the file(s) that satisfy it and its status.

## How to run

Requirements: Python 3.12 (3.9+ should work) and the packages in
[`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

The course datasets are **not** re-committed here (the briefs for Weeks 6–9
explicitly forbid it, and the same rule is applied to all weeks). Clone the
source repository next to this one, or point the scripts at a copy of it:

```bash
git clone https://github.com/UsmarHaider/data-visualization.git ../source
# or, if the source clone lives elsewhere:
export DV_DATA_DIR=/path/to/data-visualization-clone   # containing weekN/assignments/data
```

Every script resolves its data in this order:
`$DV_DATA_DIR/weekN/assignments/data`, then `./data` inside the week folder,
then `../../source/weekN/assignments/data` relative to the week folder. If
none exists it fails with a message naming the source repository above.

Then run each week's scripts in the order given in that week's `README.md`
(Weeks 6–9) or `CHECKLIST.md`/`ANSWERS.md` (Weeks 1–5). Scripts regenerate
their outputs (charts at 300 dpi, PDFs, `clean/` tables, audit text files)
next to themselves regardless of the working directory. Week 9 also ships
`test_mylib.py`, which checks the from-scratch solvers against the brief's
published checkpoints.

## Honest status — human-reader parts still pending

Some briefs require experiments on **real people**, and the marking guides
penalize invented results, so none were fabricated. The stimuli, recording
scripts, blank result templates, and analysis code are built and ready; the
following sub-parts are marked PENDING in their week's `CHECKLIST.md`, with
step-by-step instructions in that week's `PENDING_HUMAN_READER.md`:

- **Week 2, Tasks 1/2/4/5** — timed visual search, Gestalt group counts,
  channel-effectiveness estimates, and the redesign one-sentence reading.
- **Week 3, Bonus** — pop-out timings from 5 classmates.
- **Week 4, Part C** — pie-vs-bar ranking by a real reader.
- **Week 5, Part C** — two-map activity on at least 5 real readers.
- **Week 7, Bonus F2** — CVD simulation is done; the five-reader audit of the
  dashboard screen is not.

Everything else — all required parts and the remaining bonuses — is complete
and verified to run end-to-end. A few brief anchors could not be reproduced
exactly under the briefs' own stated recipes (e.g. Week 3 case 9 KDE leakage,
Week 5 case 1 bubble-area ratio, Week 6 June energy attribution); each is
flagged with the computed value in that week's checklist/diagnosis rather
than adjusted to fit.
