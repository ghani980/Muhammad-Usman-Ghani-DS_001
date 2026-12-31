"""Week 7 Task C — interactive version of partB_4 (route crowding vs punctuality).

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data.
Matplotlib + dashlib.LinkedBrush (no browser / Plotly needed).

  python partC_interactive.py                headless: tests the brush with
                                             simulate(), resets, writes
                                             partC_default.png (300 dpi)
  python partC_interactive.py --interactive  opens a window (needs a display):
                                             drag a rectangle on the left
                                             panel; Reset button restores all

Default state: all 33 usable routes selected; right panel shows annual
boardings by mode (each route counted once, under its one mode).
See partC_contract.md for what the control may and may not invite.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from partA_process import MODE_COLORS, MODE_MARKERS, MODES, load_clean  # noqa: E402


def build(interactive: bool):
    if not interactive:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    import dashlib
    import vizlib
    vizlib.style_defaults()
    ink, soft, muted = (vizlib.PALETTE[k] for k in ("ink", "ink_soft", "muted"))

    routes = load_clean("routes_clean.csv")
    usable = routes.dropna(subset=["punctuality_pct"]).reset_index(drop=True)
    totals = usable.groupby("mode").boardings_annual.sum().reindex(MODES)

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(12, 5.8),
                                  gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(bottom=0.22, wspace=0.28)
    ax.axvline(1.0, color=muted, lw=1.2, ls="--", zorder=1)
    ax.annotate("capacity (crowding = 1.0)", (1.0, 60.5), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color=soft)
    # grey context: every usable route, always visible
    ax.scatter(usable.crowding_index, usable.punctuality_pct, s=80, color=muted,
               alpha=0.45, edgecolor="white", lw=0.7, zorder=2)
    state = {"handles": [], "labels": []}

    def repaint(mask: pd.Series) -> None:
        for h in state["handles"]:
            h.remove()
        state["handles"] = []
        for t in state["labels"]:
            t.remove()
        state["labels"] = []
        sel = usable[mask]
        # selected routes keep mode colour + marker shape (never colour alone)
        handles = []
        for mode in MODES:
            s = sel[sel["mode"] == mode]
            if len(s):
                handles.append(ax.scatter(
                    s.crowding_index, s.punctuality_pct, s=95,
                    color=MODE_COLORS[mode], marker=MODE_MARKERS[mode],
                    edgecolor="white", lw=0.8, zorder=4))
        state["handles"] = handles
        # right panel: selected boardings (colour) against all-route total (grey)
        axr.clear()
        y = np.arange(len(MODES))[::-1]
        axr.barh(y, totals.values / 1e6, height=0.55, color=muted, alpha=0.35)
        sel_tot = sel.groupby("mode").boardings_annual.sum().reindex(MODES).fillna(0)
        sel_n = sel.groupby("mode").size().reindex(MODES).fillna(0).astype(int)
        all_n = usable.groupby("mode").size().reindex(MODES)
        for yi, mode in zip(y, MODES):
            axr.barh(yi, sel_tot[mode] / 1e6, height=0.55, color=MODE_COLORS[mode])
            axr.text(totals[mode] / 1e6 + 6, yi,
                     f"{mode}: {sel_n[mode]}/{all_n[mode]} routes, "
                     f"{sel_tot[mode] / 1e6:,.0f}m boardings",
                     va="center", fontsize=9, color=ink)
        axr.set_yticks([])
        axr.set_xlim(0, totals.max() / 1e6 * 1.55)
        axr.set_xlabel("Annual boardings, selected routes (millions)\ngrey = all usable routes of that mode")
        axr.set_title(f"Selected: {int(mask.sum())} of {len(usable)} routes", fontsize=11)
        ax.set_title("Drag to brush routes: crowding vs punctuality\n"
                     "(grey = all 33 usable routes; colour+shape = selected)",
                     fontsize=11)
        fig.canvas.draw_idle()

    ax.set_xlabel("Crowding index (peak passengers / capacity)")
    ax.set_ylabel("Route punctuality (% on time)")
    ax.set_xlim(0.3, 1.45)
    ax.set_ylim(58, 102)
    brush = dashlib.LinkedBrush(ax, usable, "crowding_index", "punctuality_pct",
                                on_select=repaint)
    repaint(pd.Series(True, index=usable.index))  # default: everything selected

    reset_ax = fig.add_axes([0.44, 0.045, 0.12, 0.045])
    button = Button(reset_ax, "Reset (all routes)")
    button.on_clicked(lambda _event: brush.clear())
    fig.text(0.01, 0.005,
             "Default = all 33 usable routes (3 code-999 routes excluded). Right panel sums by MODE only — each route has one mode. "
             "Never sum by district served: that counts 3.096x (see contract). Synthetic CDB601220 data.",
             fontsize=7.5, color=soft, ha="left", va="bottom")
    return fig, brush, usable, vizlib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interactive", action="store_true",
                    help="open an interactive window instead of writing the PNG")
    args = ap.parse_args()
    fig, brush, usable, vizlib = build(interactive=args.interactive)
    if args.interactive:
        import matplotlib.pyplot as plt
        plt.show()
        return
    # Headless proof the brush works, then back to the default state.
    mask = brush.simulate((1.0, 58, 1.45, 102))  # over-capacity routes only
    print(f"brush test: crowding>1 selected {int(mask.sum())} of {len(usable)} routes "
          f"({usable[mask]['mode'].value_counts().to_dict()})")
    brush.clear()
    print(f"reset: {int(brush.mask.sum())} of {len(usable)} routes selected (default)")
    vizlib.save_fig(fig, HERE / "partC_default.png")
    print("wrote partC_default.png (default state, 300 dpi)")


if __name__ == "__main__":
    main()
