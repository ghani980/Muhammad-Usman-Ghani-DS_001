"""Week 3 Part B — Lie Factor audit, computed in code.
Mohammad Usman Ghani (DS_001). Data synthetic, generated for CDB601220.
Source: https://github.com/UsmarHaider/data-visualization
Prints the audit and saves the same text to partB_output.txt beside this script.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from vizlib import lie_factor, lie_verdict

HERE = Path(__file__).resolve().parent
def data_dir() -> Path:
    env = os.environ.get("DV_DATA_DIR")
    cands = ([Path(env) / "week3/assignments/data"] if env else []) + [
        HERE / "data", HERE / "../../source/week3/assignments/data"]
    for c in cands:
        if (c / "case07_lie_factor.csv").exists(): return c.resolve()
    raise SystemExit("Data not found. Set DV_DATA_DIR or place data/ beside this "
                     "script. Source: https://github.com/UsmarHaider/data-visualization")

lines = []
def out(s=""): lines.append(s); print(s)

df = pd.read_csv(data_dir() / "case07_lie_factor.csv")
out("Week 3 Part B — Lie Factor audit (Mohammad Usman Ghani, DS_001)")
out("LF = graphic effect / data effect, effect = (final-initial)/initial. "
    "Honest = 1.0; Tufte accepts 0.95-1.05.")
out("All data synthetic, generated for CDB601220.\n")
out("Q1. Table (vizlib.lie_factor called per graphic, with its ink_dimension)")
out(f"{'ID':<3}{'Subject':<34}{'Data eff':>9}{'Graphic eff':>12}{'LF':>8}  Verdict")
results = {}
for _, r in df.iterrows():
    lf, de, ge = lie_factor(r.value_start, r.value_end, r.ink_start, r.ink_end,
                            ink_dimension=int(r.ink_dimension))
    results[r.chart_id] = (lf, de, ge, r)
    out(f"{r.chart_id:<3}{r.subject:<34}{de:>+9.3f}{ge:>+12.3f}{lf:>8.2f}  {lie_verdict(lf)}")
    out(f"    working: data ({r.value_end:g}-{r.value_start:g})/{r.value_start:g} = {de:+.3f}; "
        f"ink ({r.ink_end:g}/{r.ink_start:g})^{int(r.ink_dimension)} - 1 = {ge:+.3f} "
        f"[{r.ink_unit}, ink_dimension={int(r.ink_dimension)}]; LF = {ge:+.3f}/{de:+.3f} = {lf:.2f}")
    out(f"    encoding: {r.how_the_graphic_encodes_it}")

out("\nQ2. Exactly one is honest: C (export earnings, LF = 1.00) — bars from zero, "
    "5.0 cm -> 6.0 cm for a 20% rise, so length is proportional to value.")
out("What the other four do wrong, in ink terms:")
out("  A (LF 75.00): bars drawn from a 29.6% baseline, so only the tips show. "
    "A 6.7% data rise becomes a 500% rise in visible bar length (4 mm -> 24 mm). "
    "The ink encodes distance from an arbitrary baseline, not the value.")
out("  B (LF 2.50): a coin icon scaled 1.5x in BOTH height and width for a 50% "
    "budget rise. The eye reads area, which grows 1.5^2 = 2.25x (+125% graphic "
    "effect vs +50% data). Length was scaled; area is what is seen.")
out("  D (LF 0.25): bars 8.0 cm -> 9.0 cm for a 50% rise in the index. Ink "
    "grows only 12.5%, so the graphic understates the change fourfold — the "
    "bar lengths are simply not proportional to the values.")
out("  E (LF 5.00): bubble RADIUS set proportional to population (1x -> 4x "
    "radius for 2m -> 8m). Area therefore grows 16x (+1500% graphic effect vs "
    "+300% data). Radius must scale with sqrt(value) if area is to encode value.")

out("\nQ3. ink_dimension=2 is needed for B and E — the two area encodings "
    "(scaled icon; bubble radius). Leaving it at 1 treats the measured linear "
    "scale as if it were the ink, so B and E both falsely compute LF = 1.00 "
    "'honest': the squaring that the reader's eye actually performs is omitted, "
    "and the two worst area distortions pass the audit undetected.")
for cid in ["B", "E"]:
    lf, de, ge, r = results[cid]
    wrong, _, _ = lie_factor(r.value_start, r.value_end, r.ink_start, r.ink_end, ink_dimension=1)
    out(f"    check {cid}: ink_dimension=1 gives LF {wrong:.2f} (wrong); "
        f"ink_dimension=2 gives LF {lf:.2f} (correct).")

out("\nQ4. D has LF 0.25 (< 1): it understates. That is still distortion because "
    "the reader's perceived effect (+12.5%) is a quarter of the real effect "
    "(+50%); honesty is proportionality, not merely 'not exaggerating'. "
    "Understatement benefits whoever wants the change to look small — here, "
    "anyone responsible for air quality (or arguing against spending on it): "
    "a 50% worsening of the pollution index is made to look like a minor drift, "
    "dampening alarm, scrutiny and remedial pressure. The symmetry test applies: "
    "shrinking an inconvenient rise is an edit, exactly as inflating a convenient one is.")

dual = pd.read_csv(data_dir() / "case07_dual_axis_series.csv")
dual["profit"] = dual.revenue_pkr_m - dual.cost_pkr_m
out("\nQ5. Chart F (Part A case 7, dual axis) has NO Lie Factor — it cannot be computed.")
out("The formula assumes one quantity encoded by one ink scale against one "
    "baseline, so 'effect shown in the graphic' is a single measurable ratio. "
    "A dual-axis chart has two incommensurable scales: the vertical gap/crossing "
    "between the lines is not ink encoding any data value, it is wherever the two "
    "chosen axis ranges (revenue 50-80, cost 40-56) happen to place them. Rescale "
    "either axis and the 'effect' (who is on top, when they cross) changes "
    "arbitrarily while the data do not — so the numerator of the Lie Factor is "
    "undefined, not merely hard to measure. That arbitrariness is precisely why "
    "the course rule is 'never a dual-axis chart'.")
out("What the data actually show (both series PKR millions, one unit):")
out(dual.to_string(index=False))
out(f"Revenue exceeds cost in every month; profit rises from {dual.profit.iloc[0]:.0f} "
    f"to {dual.profit.iloc[-1]:.0f} PKR m (Jan {dual.revenue_pkr_m.iloc[0]:.0f} vs "
    f"{dual.cost_pkr_m.iloc[0]:.0f}; Jun {dual.revenue_pkr_m.iloc[-1]:.0f} vs "
    f"{dual.cost_pkr_m.iloc[-1]:.0f}). ShaheenGo never ran at a loss in this period; "
    "the May 'crossing' is an artefact of the two axis ranges.")
out("\nSources: Tufte, The Visual Display of Quantitative Information (Lie Factor); "
    "vizlib.lie_factor (course toolkit); synthetic data generated for CDB601220.")

(HERE / "partB_output.txt").write_text("\n".join(lines) + "\n")
print(f"\nwrote {HERE / 'partB_output.txt'}")
