# Week 2 — Visual Perception: written answers

**Mohammad Usman Ghani (DS_001)** · Practice solutions to `week2/assignments/TASKS.md`
from <https://github.com/UsmarHaider/data-visualization> (data read, never copied
into this folder; stimulus `SEED = 42` untouched).

> **Honesty note on the human experiments.** Tasks 1, 2, 4 and 5.5 require a
> real reader. No reader has run them yet, so **no reaction times, group
> counts, percentage estimates or reader sentences are reported anywhere in
> this folder** — inventing them is worth zero in the marking guide, and
> rightly so. Everything that does not need a human is done in full below;
> each human sub-part is marked **PENDING** with the exact script, template
> and analysis code ready to run. See `PENDING_HUMAN_READER.md` for the
> step-by-step session plan and `CHECKLIST.md` for the status of every
> sub-part. After the session, the PENDING paragraphs are replaced with the
> reader's name, the numbers the analysis scripts print, and an honest
> discussion — including if the results disagree with theory.

All charts are built with the object-oriented API (`fig, ax = plt.subplots()`,
methods on `ax`; no `plt.plot()`/`plt.bar()`), exported at 300 dpi with
`bbox_inches="tight"`, bars start at zero, there are no dual axes, no rainbow
palette carries ordered data in any final chart (rainbows appear only inside
labelled `BAD EXAMPLE`s), and context is grey with at most one pop-out.

---

## Task 1 — Preattentive attributes and visual search

Code: `task1_preattentive_search.py` (stimuli + trial plan + blank template),
`run_task1_search_experiment.py` (timing runner),
`task1_analyse_search_results.py` (plot + slopes once data exist).
Figure: `task1_stimuli_examples.png`. Plan: `task1_trial_plan.csv`.
Template: `search_results_template.csv`.

### 1. Render the trials — DONE

`draw_trial(ax, trial_df)` draws the items of one trial at their `x`/`y`,
coloured red/blue and shaped circle/square exactly as the `colour`/`shape`
columns say, with `ax.set_axis_off()` — no axes, ticks or title.
`task1_stimuli_examples.png` verifies it with one target-present trial per
condition at set size 25 (colour trial 13, shape trial 43, conjunction
trial 73). The eye's experience is the whole lesson in one figure: the red
circle among blue circles and the blue square among blue circles are found
before you have consciously looked — hue and shape are each preattentive
attributes, processed in parallel across the field. In the conjunction panel
the red circle does **not** stand out, because redness is shared with the red
squares and circleness with the blue circles; no single attribute isolates it.

The stimulus file holds 2,430 item rows = 90 trials (3 conditions × 5 set
sizes {9, 16, 25, 36, 49} × present/absent × 3 repeats).

### 2. Run the experiment on a real person — PENDING (human)

Ready to run: `run_task1_search_experiment.py --reader "<first name>"` tells
the reader the target before each condition block, shows each trial with no
title, and records the Y/N keypress time with `time.perf_counter()` into
`search_results.csv` (columns: trial, condition, set_size, target_present,
reader_name, response_yes_no, response_time_ms, correct, notes).

**A discrepancy in the brief, and how it was resolved.** TASKS.md says "18
trials — two per (condition × set_size) cell, one target-present and one
target-absent", but 3 conditions × 5 set sizes × 2 = 30, not 18. This plan
keeps the stated total of **18** by using set sizes 9, 25 and 49 (small,
medium, large — spanning the range so a slope can still be fitted), one
present and one absent trial per cell: trials 1, 4, 13, 16, 25, 28 (colour),
31, 34, 43, 46, 55, 58 (shape), 61, 64, 73, 76, 85, 88 (conjunction). The
runner's `--all-set-sizes` flag runs all 30 if preferred; the analysis code
handles either. This choice is declared here rather than hidden.

### 3. Plot response time against set size — PENDING (needs step 2)

`task1_analyse_search_results.py` produces
`task1_response_time_by_set_size.png`: target-present trials only, one line
per condition, conditions distinguished by colour **and** marker **and** line
style (never colour alone), with the fitted line dotted and each slope in the
legend. Run on the still-blank template it prints "NO DATA YET" and draws
nothing — verified. (The plotting pipeline itself was tested on synthetic
data in `/tmp` only, never saved into this folder.)

### 4. Read your own slopes — PENDING (needs step 2); method and prediction

The analysis fits `numpy.polyfit(set_size, response_time_ms, 1)` per
condition on target-present trials and reports the slope in **milliseconds
per additional item**, plus accuracy and a separate target-absent summary
(absent trials are never averaged with present ones: saying "it isn't there"
requires satisfying yourself about every item, so absent trials are slower
even when the attribute is preattentive).

Prediction from theory, to be tested — not a result: colour and shape slopes
near 0 ms/item (parallel, preattentive search: doubling the distractors does
not slow you down), conjunction slope clearly positive (serial search: each
extra item costs time). With only three present trials per condition in the
18-trial plan (five in the 30-trial version) and one reader, the slopes will
be noisy; they describe this reader on this day, not people in general, and
will be reported as such.

### 5. Why "red" and "circle" are instant but "red and circle" is not — DONE

Preattentive feature maps are separate: the visual system registers "redness"
across the whole field in parallel, and "circleness" across the whole field
in parallel, before focused attention arrives (Treisman & Gelade's
feature-integration theory, 1980). A lone red item among blue ones, or a lone
square among circles, is therefore a single bump on one feature map — it pops
out in roughly constant time however many distractors surround it. But no
feature map registers the *combination* "red-and-circle". In the conjunction
display the red map lights up at every red square and the circle map at every
blue circle, so neither map points at the target. Attention must then visit
candidate items one at a time and bind their features together — serial
search — and the time grows with set size. (Guided-search refinements, e.g.
Wolfe 1994, let feature maps *guide* attention to likely candidates, which
is why conjunction search is faster than purely random serial search, but it
still is not parallel and its slope still rises.)

**A conjunction search I have asked of a reader:** the Task 5 `BAD EXAMPLE`
spaghetti chart in this very folder (`task5_bad_example_spaghetti.png`).
Asking "where is Pakistan?" there forces the reader to find the line that is
both the Asia colour *and* the one passing through Pakistan's values among
33 same-coloured Asian lines — colour alone does not isolate it and position
alone does not name it, so the reader must serially trace lines. The redesign
fixes exactly this: Pakistan becomes the single pop-out (colour + thickness +
direct label), so no search is needed at all. The general chart-design rule:
if the message needs two attributes to identify, give the target a third,
unique one — or label it directly.

**The question to answer** (slopes near zero vs positive, honest discussion
if not): PENDING the reader session; the analysis script prints the slopes
and this paragraph gets rewritten with the real numbers and, if a slope came
out the "wrong" way, the likely reason (few trials, learning the layouts,
display clutter) rather than a massaged story.

---

## Task 2 — Gestalt principles of grouping

Code: `task2_gestalt_principles.py`, `run_task2_gestalt_questions.py`,
`task2_analyse_gestalt_results.py`. Figures: `task2_gestalt_panels.png`,
`task2_connection_with_without.png`, `task2_tips_proximity.png`.
Template: `gestalt_results_template.csv`.

### 1. Draw all six panels — DONE

`task2_gestalt_panels.png` (2×3): proximity (48 items, 4 clumps, identical
grey styling), similarity (48 items, 4 colours in one uniform cloud — colours
deliberately **not** separated spatially, or it would test proximity),
enclosure (48 items, 4 clumps, boundaries added by me with
`matplotlib.patches.Rectangle`, no fill, grey edge), continuity (48 items, 2
crossing curves), closure (44 items, 2 arcs — the missing 4 items are the
deliberate gap, not an error to fix), connection (48 items, 24 pairs joined
by lines, partners in different colours). Each panel is titled with its
principle and its true group count — for the marker; the runner shows panels
to the reader with no title and no count.

What the eye does: grouping is decided before counting. Four clumps, four
colours, four boxes, two curves, two rings and 24 joined pairs are simply
*seen* as those numbers of things; the reader never decides to group them.

### 2. Ask a real person "how many groups do you see?" — PENDING (human)

`run_task2_gestalt_questions.py --reader "<first name>"` shows each panel
alone and records perceived vs true groups, match yes/no, and the reader's
own words verbatim into `gestalt_results.csv`. The blank template already
contains the six rows with true counts (4, 4, 4, 2, 2, 24).
`task2_analyse_gestalt_results.py` prints the match table once filled, and
"NO DATA YET" until then — verified. No perceived counts are claimed here.

### 3. Make the principles fight — figure DONE, reader verdict PENDING

`task2_connection_with_without.png` draws the connection dots twice, with and
without the joining lines. The stimulus is rigged against connection:
partners are always different colours (similarity says "group by colour",
which would give 2 groups) and partners are usually not each other's nearest
neighbour — measured on the stimulus file, mean partner distance is 1.09
units vs 0.75 units to the nearest non-partner, and the partner is the
nearest item for only 31% of dots (proximity therefore also points elsewhere).
Theory (Palmer & Rock, 1994) says connection — uniform connectedness — beats
both. The runner shows the **without-lines** version first (so the lines
cannot teach the pairing), then with-lines, and records both counts and how
the reader says they grouped. Which principle won for this reader is
PENDING; the analysis script states the verdict from the reader's answers
only, including if connection loses.

### 4. Proximity in a real chart (tips) — DONE

`task2_tips_proximity.png`: mean tip by day × sex (n = 244 bills: Thur 62,
Fri 19, Sat 87, Sun 76; 0 excluded). Left panel: within-day bar gap small,
between-day gap large, so proximity groups the eight bars into four days
before a single label is read. Right panel: identical eight numbers
(Thur F $2.58 / M $2.98; Fri F $2.78 / M $2.69; Sat F $2.80 / M $3.08;
Sun F $3.37 / M $3.22) with all gaps equal. Sunday — the highest mean tip —
is the one pop-out in each panel; sex is carried by shade **and** an F/M
label in each bar, never colour alone; bar length/position on a zero baseline
is the high-ranking channel for the quantity.

What the reader loses in the equal-gaps version: the day structure. With
proximity silenced, the eight bars read as one undifferentiated sequence and
the reader must reconstruct the pairing from the day labels underneath —
holding "these two belong to Friday" in working memory while scanning —
instead of seeing four groups for free. The within-day F-vs-M comparison and
the across-day trend both become deliberate work. No data changed; only the
grouping signal was removed, which is the point: spacing is information.

### 5. Where each principle already lives in a chart I know — DONE

- **Proximity:** grouped bars and small multiples — panels placed close
  together are read as one family; the gap between groups is the punctuation.
- **Similarity:** a legend's colour swatches matching same-coloured lines —
  same hue/shape/size is assumed to mean same category everywhere it appears.
- **Enclosure:** a shaded background band behind a recession period, or a
  panel border in small multiples — everything inside the boundary is one unit.
- **Closure:** a dashed trend line or a partly obscured axis — the eye
  completes the interrupted line/shape and reads it as continuous.
- **Continuity:** a line chart's line itself — points along a smooth path are
  read as one series, even where two lines cross.
- **Connection:** the line joining two dots in a slope chart / dumbbell chart
  (e.g. before → after) — joined marks are read as the same entity, which is
  why slope charts beat paired bars for showing change.

**The question to answer — why direct labelling beats a legend, in load
terms:** direct labelling uses **proximity** (the label sits next to its
line/bar, so label and data are grouped preattentively) instead of
**similarity**-matching via a legend. A legend imposes extraneous load: the
reader must encode a colour, hold it in working memory (capacity ≈ 4 ± 1
chunks; Cowan, 2001), carry it across the chart, and match it against every
candidate — repeatedly, once per series, with the held colour decaying and
competing with the actual message. That is pure decoding work added by the
design, exactly what Sweller's framework says to remove. A direct label
spends a little ink to delete that whole loop: proximity does the binding for
free, working memory stays empty for the germane work of understanding the
finding, and colour can then be demoted to grey-context-plus-one-pop-out
instead of carrying identity for every series.

---

## Task 3 — Cognitive load and the data-ink ratio

Code: `task3_cognitive_load.py`. Figures:
`task3_bad_example_overloaded.png`, `task3_five_panel_declutter.png`,
`task3_chunked_four_regions.png`, `task3_bad_example_overstripped.png`,
`task3_adding_ink_tips.png`. Working: `task3_data_ink_working.csv`.

Data: `car_crashes.csv`, 51 rows (50 states + DC). `total` = drivers involved
in fatal collisions per billion miles. Range 5.9 (DC) to 23.9 (ND and SC,
tied); mean 15.79, median 15.6. The percentage columns (`speeding`,
`alcohol`, …) and dollar columns (`ins_premium`, `ins_losses`) are in
different units from `total` and from each other, so they are never plotted
on the same axis — that would be a Week 1 violation, not a load problem.

### 1. Overloaded chart on purpose — DONE

`task3_bad_example_overloaded.png`, titled `BAD EXAMPLE`: all 51 states as
bars of `total`, every bar a different rainbow hue, all 51 labels rotated,
heavy gridlines both directions, a thick box frame, a 51-entry legend
duplicating the x labels, drop shadows, and a title that names the axes
instead of stating a finding.

### 2. Count the load; data-ink ratio with working — DONE

Every element, classified (Sweller: intrinsic = inherent in the data,
extraneous = added by design, germane = effort spent understanding):

| Element | Load | Why |
|---|---|---|
| 51 bar heights encoding `total` | germane (the data) | the comparisons the chart exists for |
| Spread of values 5.9–23.9, 51 categories | intrinsic | real complexity; can be sequenced/chunked, not deleted |
| State identity (one set of labels) | intrinsic | needed to say *which* state; but 51 is a lot to hold |
| 51 different hues | extraneous | hue encodes nothing; eye tries to decode it anyway |
| 51-entry legend | extraneous | duplicates the x labels; forces colour-matching in memory |
| Rotated labels | extraneous | reading rotated text is decoding work |
| Vertical gridlines | extraneous | bars already sit on categories; nothing to read off |
| Heavy horizontal gridlines | extraneous (mostly) | a faint one aids comparison; heavy black competes with bars |
| Box frame | extraneous | encloses, but the axes already do that |
| Drop shadows | extraneous | pure decoration; also fakes a second bar edge |
| Axis-naming title | extraneous (opportunity cost) | reader must derive the finding themselves |
| Unsorted (alphabetical) order | extraneous | finding max/min becomes a 51-item serial search |

**Data-ink estimate (mark-count convention, stated so it can be checked):**
count discrete marks; a mark is "data ink" in the strict count only if it
encodes a number.

| Marks counted | n |
|---|---|
| Bars (height encodes `total`) | 51 |
| Drop-shadow copies | 51 |
| Legend colour patches | 51 |
| Legend text entries | 51 |
| X tick labels (state abbreviations) | 51 |
| Y tick labels | 7 |
| Vertical gridlines | 51 |
| Horizontal gridlines | 7 |
| Box-frame spines | 4 |
| Axis labels | 2 |
| Title | 1 |
| **Total marks** | **327** |

Strict ratio = 51 / 327 = **0.156** — about 16% of the marks encode a
number. If one set of state labels is also counted as data (identity is
information), 102 / 327 = **0.312**. Either way, roughly two-thirds to
five-sixths of the ink is decoration or duplication. (This is a mark count,
not a pixel-area measure; the convention is declared because Tufte's ratio
has no unique operationalisation — an estimate with working, as required.)

### 3. Five-panel de-clutter — DONE

`task3_five_panel_declutter.png`, cumulative, each panel captioned with what
was removed and its load type: (1) legend removed (extraneous duplication);
(2) box frame and vertical gridlines removed (extraneous); (3) single grey
hue (extraneous hues gone; Gestalt similarity now groups all bars as one
context); (4) bars sorted descending — **nothing removed and no ink added**,
yet this is the highest-value edit on the chart: ranking, range and shape of
the distribution become preattentive instead of a serial search, which is
extraneous *search* load deleted by ordering alone; (5) only the extremes
labelled (ND 23.9, SC 23.9, DC 5.9) with DC as the single coloured pop-out,
protecting germane load. Finding title: the range 5.9 (DC) to 23.9
(ND and SC). n = 51, 0 excluded, on the figure.

### 4. Respect the 4 ± 1 limit — DONE

Chunking chosen: **four US Census regions** (Northeast n = 9, Midwest
n = 12, South n = 17 including DC, West n = 13) in
`task3_chunked_four_regions.png`. Four columns = four chunks, inside the
4 ± 1 working-memory limit (Cowan, 2001). Every state remains visible as a
grey dot (position = value, the highest-ranking channel); the thick tick is
the regional mean, directly labelled with its n; the South mean is the one
pop-out. Means: South 17.9, Midwest 15.6, West 15.5, Northeast 12.5
(medians 18.8, 14.7, 15.3, 11.6). Gestalt: proximity groups each column;
similarity makes grey dots one context class.

**What this chunking costs (named, as required):** state identity is hidden
(except DC, labelled at 5.9 because it drags the South mean and is the
national minimum); the regional mean conceals within-region spread — the
South contains both the joint-highest (SC 23.9) and the lowest (DC 5.9)
values, so "the South averages highest" must not be read as "Southern states
are uniformly high", which is why the dots stay on the chart; and Census
regions are a geographic convenience, not a causal grouping. The alternative
(top five + "other 46" pooled) was rejected partly because 5th place is tied
(MT and KY both 21.4), so any top-five cut would arbitrarily hide a tied
state.

### 5. Over-strip it; stopping rule — DONE

`task3_bad_example_overstripped.png` (`BAD EXAMPLE`): sorted grey bars with
no labels, no tick values, no units, no frame. Its data-ink ratio by the
mark count is near 1.0 — and it is useless: the reader can see a shape but
cannot say which state, what quantity, or whether the tallest bar is 24 or
24,000. Maximising data-ink blindly deletes the *scale* that makes the data
marks decodable; axis labels, tick values and units are not chart junk, they
are the key that turns ink into information.

**Stopping rule for a colleague:** *Remove ink until the next removal would
force the reader to guess, remember, or calculate something the chart could
have shown — then stop one step before that.*

**The question to answer — adding ink that lowers load (tips):**
`task3_adding_ink_tips.png` plots tip vs total bill for all 244 bills (grey
dots, position channel) and **adds** a 15%-of-bill reference line (the single
pop-out) plus a direct annotation. Without the line, judging "is this a
generous tip?" requires dividing tip by bill mentally for every dot —
extraneous calculation load. With it, the judgement becomes a preattentive
position judgement (above/below the line; Gestalt continuity along the line,
proximity of each dot to it). The data: median tip is 15.5% of the bill,
56% of bills tip at least 15%, 73% tip between 10% and 20%, and
corr(total_bill, tip) = 0.68. The line and annotation are extra ink that
*reduce* total cognitive load, which is why "maximise data-ink" is a
heuristic, not a rule: the real objective is minimising extraneous load per
unit of understanding, and sometimes the cheapest way to do that is to draw
the comparison the reader would otherwise have to compute (a reference line,
a direct label, an annotation). Tufte's ratio counts ink; the reader pays in
working memory. Optimise for the reader.

---

## Task 4 — Channel effectiveness, measured

Code: `task4_channel_effectiveness.py` (five stimulus functions + iris),
`run_task4_channel_experiment.py`, `task4_analyse_channel_results.py`.
Figures: `task4_channel_stimuli_examples.png`,
`task4_channel_stimuli_contact_sheet.png` (verification only — **do not show
the reader**), `task4_iris_position_vs_area.png`.
Template: `channel_results_template.csv` (30 trials).

### 1. Encode each trial five ways — DONE

Five functions, one channel each, no axis labels, tick values or numbers in
any stimulus: `position` (two dots on a common 0–100 scale, faint scale line
only), `length` (two bars from a common zero baseline), `angle` (two wedges,
angle = value/100 of a full circle, faint circle outline), `area` (two
circles), `colour` (two squares). Stated encoding choices, as the brief asks:
in `ax.scatter` the `s` argument is **area**, so `s` is set proportional to
the value itself (`s = 40 × value`) — area is encoded correctly; `s`
proportional to value² would be the classic area lie. Colour uses a
sequential greyscale **lightness** ramp (lightness = value/100, larger =
lighter), never a rainbow, because a rainbow has no perceptual order and
would test hue-naming instead of magnitude judgement. Note the honest
consequence of "lightness proportional to value": the larger square is the
paler one, which itself shows how unintuitive colour is for quantity.
`task4_channel_stimuli_examples.png` shows the true-ratio 0.40 pair in all
five channels for the marker only.

### 2. Run all 30 trials on a real person — PENDING (human)

`run_task4_channel_experiment.py --reader "<first name>"` shuffles the 30
trials (fixed shuffle seed for reproducible order only; stimulus values
untouched), shows one unlabelled stimulus at a time, asks "the smaller one
is what percentage of the larger?", records `reader_estimate`, and never
reveals true answers until the end. Output: `channel_results.csv` with
`absolute_error` computed. The six true ratios are 0.15, 0.25, 0.40, 0.55,
0.70, 0.85 for every channel.

### 3. Compute the error — code DONE, numbers PENDING

`absolute_error = abs(reader_estimate/100 − true_ratio)`, computed by both
the runner and `task4_analyse_channel_results.py`, which writes
`channel_results_completed.csv`. No estimates exist yet, so no errors are
reported here.

### 4. Rank the channels — code DONE, ranking PENDING

The analysis script ranks channels by mean absolute error and plots
`task4_channel_ranking.png` (sorted bars, zero baseline, every single-trial
error as a dot, worst channel as the one pop-out, n and reader on the
figure), then prints the reader's ranking next to Cleveland & McGill's
`position > length > angle > area > volume > colour` (volume is not tested
here — no volume stimulus exists in `channel_trials.csv`). On the blank
template it prints "NO DATA YET" plus the theoretical ranking — verified.
Where this reader agrees or disagrees is PENDING and will be reported
exactly as it comes out.

### 5. Apply it (iris) — DONE

`task4_iris_position_vs_area.png`: same finding, two channels. High-ranking:
petal length by **position** on a common scale, all 150 flowers (50 per
species, 0 excluded), species by label + marker shape + colour (never colour
alone), setosa the one pop-out, means directly labelled. Low-ranking: mean
petal length by circle **area** (`s` proportional to the mean), species
labelled, no numbers — the reader must decode area alone. Means: setosa
1.46 cm (SD 0.17), versicolor 4.26 cm (SD 0.47), virginica 5.55 cm
(SD 0.55); setosa/virginica = 0.26, versicolor/virginica = 0.77.

**Publish the position version.** In decoding terms: on a common scale the
reader reads each value, each mean, the overlap (versicolor and virginica
ranges overlap; setosa's does not touch either) and the ratio ~0.26 almost
exactly, because position judgement is the most accurate channel Cleveland &
McGill measured. In the area version the reader can get the order right but
systematically compresses ratios (area perception is compressive — a circle
with 0.26× the area looks much more than a quarter as big), cannot see
spread or overlap at all, and cannot recover a single number. Same message,
far worse fidelity: that is the channel ranking doing real work.

**The question to answer — what this experiment can and cannot support:**
with six ratios, five channels and one reader there are 30 judgements, six
per channel, and no statistical power: the mean absolute error per channel
has a wide uncertainty, one careless or one lucky judgement moves the
ranking, the reader may learn the ratio set {15, 25, 40, 55, 70, 85}% as the
session proceeds despite shuffling, and a single reader says nothing about
other readers, ages, or vision. So the experiment **can** support: a
descriptive statement about this reader ("for this person, colour judgements
were the least accurate"), a plausibility check of the theory, and the
experience of *feeling* angle/area/colour judgements wobble. It **cannot**
support: a general ranking, a refutation of Cleveland & McGill, or any claim
with a p-value. The published ranking is still worth following even if this
small sample disagrees, because it rests on many readers, many ratios and
replication (Cleveland & McGill, 1984, and decades of confirmation since);
a noisy 30-judgement sample disagreeing is exactly what sampling variation
predicts, and designing charts by the best available evidence beats designing
by the noisiest. If my reader's ranking disagrees, the honest sentence is
"my small sample disagreed, as small samples do" — not "the ranking is wrong".

---

## Task 5 — Capstone: redesign one chart for the human visual system

Code: `task5_capstone_redesign.py`. Figures:
`task5_bad_example_spaghetti.png`, `perception_redesign.png` (300 dpi,
`bbox_inches="tight"`). Template: `task5_reader_response_template.csv`.
Data: `gapminder.csv` — 142 countries × 12 years (1952–2007) = 1,704 rows,
0 missing `lifeExp`, 0 excluded.

### 1. Start from a genuinely bad chart — DONE

`task5_bad_example_spaghetti.png` (`BAD EXAMPLE` in the title): all 142
countries as lines coloured by continent, with a continent legend.
**Reader question it should answer:** *How has life expectancy changed since
1952, and where does Pakistan sit among all countries?* As drawn, neither
half is answerable without serial line-tracing.

### 2 + 4. Perception audit, before and after, side by side — DONE

| Row | BAD EXAMPLE (before) | Redesign (after) |
|---|---|---|
| **Preattentive** | Hue (5 continent colours), position, line orientation all in play; hue does no useful work — 142 lines in 5 hues means hue identifies a continent, never a country. | Position (year × life expectancy) does the quantitative work; hue is reserved for one line. Pakistan's colour + thickness pop out preattentively. |
| **Pop-out** | Nothing pops out; the eye lands on the densest bundle and on whichever line is steepest (e.g. the 1992 crash to ~23 years). Neither is the title's subject. | Exactly one pop-out: Pakistan (strong colour, thicker line, end dots, direct labels). It is precisely what the finding title claims. |
| **Gestalt** | Similarity groups by continent colour, but the groups overlap completely, so the grouping is unusable; continuity helps follow a line only until crossings multiply. | **Continuity** (named principle): each line is followed as one country's path; similarity greys the 141 context lines into one class; **proximity** direct labels replace the legend. |
| **Cognitive load** | Intrinsic: 142 trajectories over 55 years. Extraneous: legend colour-matching, 5 hues to decode, dense crossings, axis-only title. Germane: squeezed out. | Intrinsic: unchanged data, sequenced by one message. Extraneous: legend, hues and label-hunting removed. Germane: protected — the reader's effort goes on the gain and the remaining gap. |
| **Channels** | Life expectancy on position (good, rank 1) but country identity on hue (worst channel for the reader's actual question, and 142 identities cannot fit in 5 hues). | Most important variable (life expectancy) on position, the highest-ranking channel; identity by direct label + thickness + colour together — no information by colour alone. |
| **Working memory** | Reader must hold legend colour → continent → candidate lines → target country: far beyond 4 ± 1 chunks, repeated per lookup. | Three chunks: Pakistan's line, the grey context bundle, the dashed 2007 median. Inside the limit. |

### 3. Rebuild it — DONE

`perception_redesign.png`. One figure, one message, finding title:
*"Pakistan gained 22.0 years of life expectancy since 1952, yet stayed below
the 2007 median."* Numbers from the data: Pakistan 43.4 years (1952) →
65.5 years (2007), a gain of 22.0 years; the 2007 median across all 142
countries is 71.9 years; Pakistan ranks 89th of 142 in 2007. Required
elements, checked: exactly one pop-out carrying the title's message; context
(the other 141 countries) in grey, message in one strong colour; named
Gestalt principle (**continuity**, with proximity direct labelling) stated on
the figure and here; most important variable on the highest-ranking channel
(position); no information carried by colour alone (thickness, end dots and
text labels duplicate the colour); n and exclusions on the figure
(142 × 12 = 1,704 rows, 0 excluded, 0 missing); the 2007 median is a grey
dashed, directly labelled reference — added ink that removes a calculation,
per Task 3. Self-audit: every box in TASKS.md is ticked except the reader
sentence (step 5, PENDING).

### 5. Test it on a human — PENDING (human)

Show `perception_redesign.png` only (not the bad example) to someone who has
not seen the data, ask for one sentence on what it shows, record it verbatim
in `task5_reader_response_template.csv`, and compare with the title. No
sentence is invented here. If it mismatches, the template has fields for
what misled them and what to change next.

### 6. Export — DONE

`perception_redesign.png`, 300 dpi (verified from the PNG header),
`bbox_inches="tight"`.

**The question to answer — what the redesign makes harder to see:** greying
the context deletes country identity for the other 141 countries: a reader
can no longer find India, compare Pakistan with its neighbours, see which
continent the lowest lines belong to, or identify the dramatic 1992 collapse
visible in the bundle. Choosing one message also hides the second story in
the data — the persistent low tail (several countries still under 45 years in
2007) is now anonymous texture. That is the trade, stated plainly: the chart
answers one question instantly by making several other questions unanswerable.
If the audience needed regional comparison, the right redesign would be small
multiples by continent instead — a different one-message chart, not this one
with more ink added back.

---

## Sources

- Cleveland, W. S., & McGill, R. (1984). Graphical perception: theory,
  experimentation, and application to the development of graphical methods.
  *Journal of the American Statistical Association*, 79, 531–554. (Channel
  ranking: position > length > angle > area > volume > colour.)
- Cowan, N. (2001). The magical number 4 in short-term memory.
  *Behavioral and Brain Sciences*, 24, 87–114. (Working memory ≈ 4 ± 1.)
- Palmer, S. E., & Rock, I. (1994). Rethinking perceptual organization: the
  role of uniform connectedness. *Psychonomic Bulletin & Review*, 1, 29–55.
  (Connection beats proximity/similarity.)
- Sweller, J. (1988). Cognitive load during problem solving.
  *Cognitive Science*, 12, 257–285. (Intrinsic / extraneous / germane load.)
- Treisman, A. M., & Gelade, G. (1980). A feature-integration theory of
  attention. *Cognitive Psychology*, 12, 97–136. (Why conjunctions need
  serial search.)
- Tufte, E. R. (1983). *The Visual Display of Quantitative Information*.
  Graphics Press. (Data-ink ratio.)
- Wolfe, J. M. (1994). Guided Search 2.0. *Psychonomic Bulletin & Review*,
  1, 202–238.
- Course source and data: <https://github.com/UsmarHaider/data-visualization>
  (`week2/assignments/TASKS.md`; stimulus files generated with `SEED = 42`,
  unchanged). Regional grouping: US Census Bureau four-region scheme.
  `car_crashes.total` is drivers in fatal collisions per billion miles
  (FiveThirtyEight "bad drivers" dataset, as distributed with seaborn).
