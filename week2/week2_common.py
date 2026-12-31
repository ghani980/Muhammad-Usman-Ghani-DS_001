"""Shared helpers for Week 2 (visual perception) practice solutions.

Data are NOT copied into this folder. They are resolved, in order, from:
  1. $DV_DATA_DIR/week2/assignments/data
  2. ./data next to the script
  3. ../../source/week2/assignments/data relative to this week folder
Source repository: https://github.com/UsmarHaider/data-visualization
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

if not os.environ.get("DV_INTERACTIVE"):
    matplotlib.use("Agg")  # non-interactive default; runners set DV_INTERACTIVE=1 first
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE_URL = "https://github.com/UsmarHaider/data-visualization"

GREY = "#bbbbbb"
DARK_GREY = "#666666"
POP = "#cc3311"      # the single strong colour used for the one pop-out
BLUE = "#4477aa"
INK = "#222222"


def find_data_dir() -> Path:
    candidates: list[Path] = []
    env = os.environ.get("DV_DATA_DIR")
    if env:
        candidates.append(Path(env).expanduser() / "week2" / "assignments" / "data")
    candidates.append(HERE / "data")
    candidates.append((HERE / ".." / ".." / "source" / "week2" / "assignments" / "data").resolve())
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.csv")):
            return cand
    raise FileNotFoundError(
        "Week 2 data not found. Looked in: "
        + "; ".join(str(c) for c in candidates)
        + f". Set DV_DATA_DIR to a checkout of {SOURCE_URL} "
        "(so that $DV_DATA_DIR/week2/assignments/data exists), "
        "or place the CSVs in ./data next to these scripts."
    )


def load_csv(name: str) -> pd.DataFrame:
    path = find_data_dir() / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{name} not found in {find_data_dir()}. "
            f"Get the Week 2 data from {SOURCE_URL} (week2/assignments/data/)."
        )
    return pd.read_csv(path)


def save_fig(fig, name: str) -> Path:
    """Save next to the scripts at 300 dpi, regardless of the caller's cwd."""
    out = HERE / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.name}")
    return out


def clean_spines(ax, keep=("left", "bottom")) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def write_template(df: pd.DataFrame, name: str) -> Path:
    """Write a blank human-results template only if it does not exist yet.

    Never overwrites a template a human may already have filled in.
    """
    out = HERE / name
    if out.exists():
        print(f"kept existing {name} (not overwritten)")
        return out
    df.to_csv(out, index=False)
    print(f"wrote {name}")
    return out
