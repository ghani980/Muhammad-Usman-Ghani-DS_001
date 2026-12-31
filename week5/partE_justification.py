#!/usr/bin/env python3
"""
Week 5 Part E — one-page written justification.
Mohammad Usman Ghani (DS_001). Generates partE_justification.pdf (exactly
one page) next to this script. All numbers are from the synthetic CDB601220
course data (fictional places), https://github.com/UsmarHaider/data-visualization,
computed in Parts A-D of this submission.
"""
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

INK = colors.HexColor("#16202E")
SOFT = colors.HexColor("#5B6573")

title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=14.5,
                       leading=17, textColor=INK, spaceAfter=2)
sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=8.6, leading=11,
                     textColor=SOFT, spaceAfter=6)
h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=10.3, leading=12.5,
                   textColor=INK, spaceBefore=6, spaceAfter=2)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.35, leading=12.4,
                      textColor=INK, spaceAfter=3)

story = [
    Paragraph("Week 5 Part E — Justification of the three health figures",
              title),
    Paragraph("Mohammad Usman Ghani (DS_001) · All data synthetic, generated "
              "for CDB601220; countries and districts are fictional. "
              "Source: https://github.com/UsmarHaider/data-visualization. "
              "Toolkit: course vizlib/geolib (no geopandas); "
              "geolib.corr_chain() crashes in this environment, so its "
              "identical greedy rule was implemented locally.", sub),

    Paragraph("1 · Which variable got which channel, and why (the budget)",
              h),
    Paragraph(
        "Channels were spent in Week 2 ranking order, by how precisely the "
        "reader must compare each variable. The two <b>positions</b> carry "
        "the relationship the brief asks about: GDP per capita on x (log "
        "scale, because $283–$120,219 is a 425× multiplicative spread) and "
        "healthcare access on y (a bounded 0–100 index). <b>Area</b> carries "
        "population — a magnitude readers need only roughly (‘giant vs "
        "small’), which is all area can honestly deliver — with "
        "sizes=(24, 950) pt² linear in population above a declared floor "
        "(Part B1: diameter ratio 6.29× against a true 24.3×; the floor "
        "keeps the 0.6M country visible, and the legend shows real values "
        "1M/10M/50M/353.4M so area converts back into people). <b>Hue</b> "
        "carries region, an identity not an amount — six Okabe–Ito hues, "
        "each redundantly coded with a marker shape so colour is never the "
        "only carrier. Nothing was given a second y-axis, and the GDP "
        "outlier Aldonia ($120,219, 9.2× the second largest) was kept and "
        "labelled: on a log axis keeping it is honest, deleting it would "
        "hide a real kind of country. n=60, missing=0, no rows removed.", body),

    Paragraph("2 · Parallel coordinates: scaling, axis order, and what it "
              "revealed", h),
    Paragraph(
        "<b>Scaling:</b> percentile rank, declared on the figure. Min–max "
        "puts 58 of 60 countries below 0.10 on the GDP axis (median 0.017) "
        "and z-scores strand Aldonia at +7.50 while the middle half spans "
        "0.22 units (Part B3); rank is outlier-immune at the declared cost "
        "of discarding gap sizes, with real min/max printed at each axis "
        "end. <b>Axis order:</b> computed before plotting by the greedy "
        "|r| chain (slide 24): healthcare_access → cases_per_100k → "
        "urban_pct → median_age → gdp_pc. <b>Clutter:</b> all 60 lines grey, "
        "Fenwick brushed orange — one pop-out. Two adjacent-axis "
        "relationships are visible: access→cases cross in an X "
        "(r=−0.80) and urban→median_age run high-with-high (r=+0.64). "
        "What a pairwise scatter matrix would not show is the "
        "<i>profile</i>: the same countries that sit high on access stay "
        "low on cases <i>and</i> high on urbanisation and age as one "
        "continuous thread, so ‘developed profile’ is a single bundle, "
        "not four separate correlations — PCA agrees (PC1 67.5% of "
        "variance loads access/urban/age positive, cases negative).", body),

    Paragraph("3 · Spatial decisions: denominator, classification, "
              "projection", h),
    Paragraph(
        "<b>Denominator:</b> cases per 100,000 residents, in the legend "
        "title in words, because r(cases, population)=+0.986 makes a count "
        "choropleth a population map while r(rate, population)=−0.000. "
        "The count returns honestly as proportional symbols (area ∝ "
        "cases, size legend in real counts) beside a sorted bar chart. "
        "<b>Classification:</b> five natural-break (Jenks) classes, breaks "
        "30.4/33.8/47.5/54.4/64.8/76.5 printed in the legend; GVF 0.969 "
        "(tied with equal-interval here, well above quantile’s 0.908, "
        "which forces equal counts and would invent structure — Case 5). "
        "<b>Projection:</b> Lambert cylindrical equal-area, because on a "
        "choropleth coloured area <i>is</i> the channel; Mercator would "
        "inflate the north ~10% more than the south across this federation "
        "(Part B4), falsifying ink, not background. Join on code: 24/24, "
        "0 failures; pooled rate 52.8 per 100,000 from 30,564 cases. "
        "<b>Suppression:</b> none — the smallest district has 186 cases; "
        "my rule (suppress/aggregate any unit with &lt;5 cases, as in "
        "Case 6 where U32’s 9 cases in 22,000 people cannot support a "
        "published rate) suppresses nothing here, and is stated on the "
        "figure.", body),

    Paragraph("4 · Counterfactual: the raw-count map, and who it points at",
              h),
    Paragraph(
        "The raw-count version (Case 2) darkens Qilabad (D17, 5,588 cases), "
        "Mehrabad (D13, 4,048) and Ilyaspur (D09, 3,437) — the three "
        "largest populations — and sends the response, the cameras and the "
        "headline there, every week, whatever the risk. The districts "
        "actually running the highest rates, Sibbi East (D19, 76.5 per "
        "100,000), Tarmak (D20, 74.2) and Ushkan (D21, 68.8), stay pale "
        "because they are small; the two top-threes share <b>zero</b> "
        "districts. Published often enough, ‘dark on the map’ becomes a "
        "reputation the data never supported, and the cost falls on the "
        "people who live in the named place — for disease, crime or "
        "poverty maps alike (slide 48). Part C tests exactly this on "
        "readers: its maps are built (count vs rate, same boundaries and "
        "scheme; the two crime league tables also share zero counties, "
        "r(crimes, population)=+0.935), but the reader run is "
        "<b>pending real readers</b> — no results are claimed here, "
        "because invented readers would commit the same sin as the "
        "count map: pointing at people on evidence that does not exist. "
        "Aggregating small units up (Case 6) is the same ethic in "
        "miniature: four cases in one village is a health record with a "
        "map reference, and losing the ‘interesting pattern’ is the "
        "honest price.", body),
]

out = SCRIPT_DIR / "partE_justification.pdf"
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm,
                  rightMargin=15 * mm, topMargin=13 * mm,
                  bottomMargin=12 * mm,
                  title="Week 5 Part E justification — DS_001",
                  author="Mohammad Usman Ghani (DS_001)").build(story)
print(f"wrote {out.name}")
