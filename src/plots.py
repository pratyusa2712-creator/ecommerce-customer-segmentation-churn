"""Consistent, quiet chart style for the notebooks and README figures."""

import matplotlib.pyplot as plt

from .config import FIGURES_DIR

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
SUBTLE = "#666666"
GRID = "#e6e6e6"


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 11,
            "text.color": TEXT,
            "axes.labelcolor": SUBTLE,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )


def save(fig, name):
    """Save a figure to reports/figures/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")


def hbar(ax, labels, values, fmt="{:.0f}", color=BLUE):
    """Horizontal bars with value labels at the end of each bar."""
    ax.barh(labels, values, color=color, height=0.55)
    ax.grid(axis="y", visible=False)
    for y, v in enumerate(values):
        ax.text(v, y, "  " + fmt.format(v), va="center", color=TEXT, fontsize=10)
    ax.set_xlim(0, max(values) * 1.18)
    return ax
