"""Shared plotting palette and matplotlib style for the Morphena paper figures.

Palette constraint from the paper spec: blue, red, yellow, green, orange, black,
white only, on a white background. Hue steps were snapped so the categorical set
passes the lightness band, chroma floor, normal-vision separation floor, and the
3:1 contrast check against a white surface. The red/orange/yellow adjacency sits
in the 6-8 protan floor band, which is why every figure also carries a legend,
distinct markers, and direct labels rather than relying on color alone.
"""

from __future__ import annotations

import matplotlib as mpl

BLUE = "#2453D4"
RED = "#C7261D"
GREEN = "#0E7C46"
ORANGE = "#E56A00"
YELLOW = "#8F6B00"
BLACK = "#141414"
WHITE = "#FFFFFF"

# Ink steps derived from BLACK for text, axes, and grid.
INK = "#141414"
INK_SOFT = "#4A4A4A"
INK_MUTED = "#7A7A7A"
GRID = "#DCDCDC"

# Fixed categorical order. Never cycle; a sixth series folds into "other".
CATEGORICAL = [BLUE, RED, GREEN, ORANGE, YELLOW]

# Semantic roles used across the figure set.
ROLE = {
    "frameforge": BLUE,
    "raw": RED,
    "packaged": GREEN,
    "dense": ORANGE,
    "threshold": YELLOW,
    "ink": INK,
    "surface": WHITE,
}

# Tints for fills that sit behind text or marks.
TINT = {
    "blue": "#DCE4FA",
    "red": "#F8DEDC",
    "green": "#D7EDE1",
    "orange": "#FBE3CC",
    "yellow": "#EFE7CC",
}

MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def apply_style() -> None:
    """Install the paper's matplotlib defaults. Call once per process."""
    mpl.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "figure.edgecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
            "axes.facecolor": WHITE,
            "axes.edgecolor": INK_MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 10.3,
            "ytick.labelsize": 10.3,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 10.2,
            "legend.labelcolor": INK,
            "font.family": "DejaVu Sans",
            "font.size": 11.3,
            "text.color": INK,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
            "patch.linewidth": 0.0,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            # Render SVG glyphs as paths so the PDF and the web bundle look
            # identical on machines without DejaVu Sans installed.
            "svg.fonttype": "path",
        }
    )


def role_color(name: str) -> str:
    """Map a baseline family name to its fixed hue."""
    n = name.lower()
    if "frameforge" in n:
        return ROLE["frameforge"]
    if "dense" in n:
        return ROLE["dense"]
    if n.endswith("_packaged") or "packaged" in n:
        return ROLE["packaged"]
    return ROLE["raw"]


def family_of(name: str) -> str:
    """Group a baseline into the family used for legends and tables."""
    n = name.lower()
    if "frameforge" in n:
        return "Morphena"
    if "dense" in n:
        return "Dense packaged stress"
    if "packaged" in n:
        return "Packaged baseline"
    return "Raw baseline"
