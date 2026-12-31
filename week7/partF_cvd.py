"""Week 7 Task F (bonus, F2 first half) — CVD simulation of the rendered screen.

Mohammad Usman Ghani (DS_001). Synthetic CDB601220 data. Runs
vizlib.simulate_cvd() on the actual partD_screen.png pixels (not just the
hex codes) and writes partF_cvd_screen.png (deuteranopia simulation,
300 dpi). The five-reader half of F2 needs five real people and is NOT
claimed here — see partF_note.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vizlib  # noqa: E402
from partA_process import MODE_COLORS, MODES  # noqa: E402


def main() -> None:
    src = HERE / "partD_screen.png"
    if not src.exists():
        raise SystemExit("partD_screen.png missing — run partD_screen.py first.")
    img = mpimg.imread(src)
    sim = vizlib.simulate_cvd(img, "deutan")
    out = HERE / "partF_cvd_screen.png"
    Image.fromarray((np.clip(sim, 0, 1) * 255).astype(np.uint8)).save(
        out, dpi=(300, 300))
    hexes = [MODE_COLORS[m] for m in MODES]
    for kind in ["deutan", "protan", "tritan"]:
        i, j, hi, hj, de = vizlib.worst_pair(hexes, kind)
        print(f"{kind}: worst mode pair {MODES[i-1]}/{MODES[j-1]} "
              f"deltaE {de:.1f} ({vizlib.verdict(de)})")
    print(f"wrote {out.name} (deuteranopia simulation of the rendered "
          f"partD_screen.png, {sim.shape[1]}x{sim.shape[0]} px, 300 dpi)")
    print("Five-reader audit: NOT done — needs five real readers; "
          "no reader sentences are claimed. See partF_note.md.")


if __name__ == "__main__":
    main()
