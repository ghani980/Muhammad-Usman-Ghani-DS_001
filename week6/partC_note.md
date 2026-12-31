# Task C note — Mohammad Usman Ghani (DS_001)

**Message, for the National Grid Authority board splitting the reliability
budget:** per household, supply is least reliable in Lashkar (D12, 50.9
interruptions per 1,000 households), Kotla (D11, 50.8) and Mehrabad (D13,
50.3), against a national pooled rate of 43.7 — fund those three first, and
note that Lashkar and Kotla also endure the longest interruptions (mean 208
and 205 minutes, vs Mehrabad's 102; duration n=22, D09/D20 missing).

**Parameters, each declared.** Denominator: billed households, because the
board's question is where service is worst for the people connected, and
interruptions are recorded on district feeders serving those households;
per 1,000 keeps the numbers readable. The map is coloured by that rate —
never by count — in five Jenks (natural-breaks) classes, breaks
30.4–33.5–36.2–42.7–45.8–50.9 printed in the legend (GVF 0.96), because
Jenks groups districts that genuinely resemble each other instead of
inventing a gradient (quantile) or emptying classes (equal interval).
Sequential Blues, one hue light-to-dark, colour-blind safe. Lambert
cylindrical equal-area projection, because a choropleth's ink is area and
the projection must not distort it. The sorted bar panel beside the map is
not decoration: the five most populous districts hold 59.9% of people on
12.6% of land, so the map alone gives most households a twelfth of the ink;
the bars (zero baseline, pooled-rate line) make every district readable.
No district was suppressed or merged: the smallest has 76,721 households,
and `geolib.funnel_limits()` puts its 95% Poisson band at only ±1.5 per
1,000, far narrower than the 30.4–50.9 spread.

**Counterfactual and ethics.** The raw-count version of this figure points
at Qilabad (D17, 63,237 interruptions), Mehrabad (D13, 55,879) and Zhobara
(D24, 43,710) — r(interruptions, households) = +0.991, so a count map is a
population map wearing an outage costume. Qilabad's rate (40.4) and
Zhobara's (42.5) are both *below* the pooled rate; funding by count would
take money away from Lashkar and Kotla, the two worst-served districts,
simply because fewer people live there. Only Mehrabad is on both lists, and
that is the finding: it is large (1,110,000 households) *and* badly served
(50.3 per 1,000; r(rate, households) = +0.175, so size no longer explains
it). It is also the joint-lowest-income district ($2,600/person/year) with
the least rooftop solar per household (0.19 kW) — the budget case there is
need, not headcount. (Synthetic data, CDB601220.)
