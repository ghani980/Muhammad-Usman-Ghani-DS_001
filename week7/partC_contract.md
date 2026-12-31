# Part C interaction contract — Mohammad Usman Ghani (DS_001)

Interactive version of `partB_4.png` (route crowding vs punctuality), built with
matplotlib + `dashlib.LinkedBrush` in `partC_interactive.py`; static default in
`partC_default.png`. All data synthetic, generated for CDB601220.

**Default state (one sentence).** Before anybody touches it, the view shows all
33 usable routes (of 36; 3 with punctuality code 999 excluded and stated) in
mode colour + marker shape over grey context, with annual boardings by mode on
the right — so the untouched view already says "every BRT route is over
capacity, and Metro/BRT/Bus carry comparable boardings".

**Controls.** One brush: drag a rectangle on the left panel. It changes only
which routes are highlighted (colour+shape; unselected stay as grey context)
and the right panel's selected boardings, route counts (e.g. "BRT: 6/6
routes") and title count. It does **not** change either axis, any scale, the
capacity line, the grey all-route totals, or the data — the right panel's grey
bars are fixed, so a selection can never rescale itself into looking large.
The reader can always get back: a **Reset (all routes)** button restores the
default, and brushing the whole panel does the same. Headless runs prove the
brush with `simulate()` (crowding > 1 selects 11 of 33 routes: BRT 6, Bus 3,
Metro 2) and then reset before writing the default PNG; `--interactive` opens
the window where a display exists.

**The wrong conclusion this must not invite.** Brushing invites totalling the
selection — and the tempting total is by district served. That sum is a lie:
28 of 36 routes serve more than one district, and crediting each route's
boardings to every district it serves gives 2,704,739,571 = **3.096×** the
network total (`overlap_factor()`, in `partA_audit.txt`). So the control
offers no district filter and no district total at all: the only sum shown is
by **mode**, where each route belongs to exactly one category and selected
parts reconcile with the grey whole. The caption on the figure says so. A
second invited error is reading a tiny selection as a mode verdict (Ferry has
only 3 usable routes); the right panel therefore always prints the selected
route count beside every total, and boardings totals state they cover usable
routes only (777.0m of 873.6m route boardings; the 3 excluded code-999 routes
carry 96.6m).
