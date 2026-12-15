"""Journal figure style: Arial/Helvetica (DejaVu fallback), Okabe-Ito palette, fixed class colours, mm sizing."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

MM = 1 / 25.4
SINGLE = 85 * MM
DOUBLE = 180 * MM

OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
             "grey": "#999999"}
# fixed colour per class id (0 No flow, 1 Fast, 2 Moderate, 3 Slow)
CLASS_COLORS = {0: OKABE_ITO["vermillion"], 1: OKABE_ITO["blue"], 2: OKABE_ITO["green"], 3: OKABE_ITO["orange"]}
CLASS_LABELS = {0: "No flow", 1: "Fast flow", 2: "Moderate flow", 3: "Slow flow"}
CLASS_SHORT = {0: "No flow", 1: "Fast", 2: "Moderate", 3: "Slow"}
# display order by flowability (fast -> no flow)
CLASS_ORDER = [1, 2, 3, 0]


def setup():
    avail = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if f in avail), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "figure.dpi": 150,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.titleweight": "normal",
    })
    return family


def panel_label(ax, letter: str, x: float = -0.18, y: float = 1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
