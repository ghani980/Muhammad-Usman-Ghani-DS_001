# Part F bonus (F2, first half) — Mohammad Usman Ghani (DS_001)

**Done:** `partF_cvd.py` runs `vizlib.simulate_cvd()` on the rendered
`partD_screen.png` pixels (not just the hex codes) and writes
`partF_cvd_screen.png`, the deuteranopia simulation at 300 dpi. Palette
margins for the four mode colours (Metro/BRT/Bus/Ferry): worst deutan pair
Bus/Ferry ΔE 7.5 ("needs a second channel"), protan ΔE 9.5, tritan ΔE 8.4,
normal vision ΔE 16.4 — the same numbers printed by `cvd_report()` in
`partA_audit.txt`.

**What the simulation shows.** Under deuteranopia the BRT vermillion and Bus
green move toward each other, and Ferry pink greys — exactly the pair the ΔE
warns about. The screen survives because identity is never colour alone:
every mode is direct-labelled in the reversal, mix and fare panels, carries
its own marker shape (○/■/▲/◆) in the reversal and fare panels, and the map
uses single-hue lightness, which CVD simulation preserves as a light-to-dark
order. The KPI delta is arrow + sign in ink, not a good/bad colour. What I
would still change: Ferry's pink is the weakest slot, so if a fifth category
ever appears it must get a texture or a separate panel, not a fifth hue.

**Not done, and not claimed:** the five-reader half of F2. It requires
handing the static PNG to five real people for twenty seconds each and
reporting the sentence each took away, including wrong readings. That has not
been run, so no reader sentences are reported here — inventing them would be
exactly the kind of unverifiable claim this week marks down. To complete it:
show `partD_screen.png` to five readers, record each one-sentence takeaway
verbatim, and check in particular whether anyone quotes "+1.73, punctuality
improving" without the reversal. All data synthetic, CDB601220.
