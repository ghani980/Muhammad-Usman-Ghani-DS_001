# Part E note — Mohammad Usman Ghani (DS_001)

**Message, in one sentence:** punctuality did not improve — every mode got
worse (−0.85 to −1.31 points, 2025 Q2 → 2026 Q2) while the pooled headline
rose +1.73 points because departures shifted to the punctual Metro (within
−1.10, mix +2.82), so the board should fund mode-level reliability and
BRT/Metro capacity, not celebrate the headline. **Reader:** the Secretary
(30 seconds, top-left tile — which therefore carries the reversal warning, not
just ▲ +1.73), then the finance director and journalist, who get the proof
panel beside it before any screenshot-able number.

**Parameters, each with a reason.** *Window:* two complete quarters (2025 Q2
vs 2026 Q2) and complete months to Aug 2026, because Sep 2026 is partial
(Bus/Ferry stopped filing 21 Sep) and a partial period at full weight lies.
*Unit:* boardings and journeys never share an axis (1.305 boardings per
journey); the fare panel is journeys/revenue shares, the map is boardings.
*Denominator:* punctuality is pooled Σon-time/Σoperated (never a mean of
daily %), the map is boardings **per 1,000 residents**, named in words.
*Breaks:* 5 Jenks classes with edges printed — the rate distribution is
skewed, so equal steps would empty classes. *Projection:* equal-area, because
polygon area is the encoding. *Aggregation:* monthly/quarterly pooling with
63 unfiled mode-days left missing (never zero) and 7 impossible rows excluded
from numerator and denominator; fare "All tickets" totals excluded (they
double-count to exactly 200%). Revenue grew +26.9% against journeys +12.1%
(Apr 2025 → Aug 2026) through mix toward Metro (49.4% of journeys, 58.8% of
revenue), not fare rises — within-mode fares are near-flat.

**Counterfactual and ethics.** The raw-count map would have been a population
map: r(boardings, population) = +0.945, against +0.249 for the rate. It
points at **D17 Qilabad, D09 Ilyaspur, D13 Mehrabad** — simply the largest
districts (the five most populous hold 59.9% of people on 12.6% of land) —
whereas the rate map points at **D12 Lashkar (30,655), D21 Ushkan (28,101),
D09 (25,546)** per 1,000 residents. Only D09 is on both lists, and that is the
finding: it is both huge *and* intensely used. Siting the corridor by counts
would take it away from D12 and D21, whose residents already board most, and
give it to D17/D13 for being populous — an allocation decision disguised as a
measurement. No district was suppressed or merged: all 24 populations exceed
468,000, so no rate rests on a small denominator. All data are synthetic,
generated for CDB601220; no number here describes a real place or operator.
