"""Gemeinsames Aussehen aller Diagramme: Namen, Farben und Speichern."""

from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent.parent / "results"

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

# Reihenfolge, Beschriftung und Farbe der Köpfe sind in jedem Diagramm gleich.
HEADS = {
    "MLP (CNN)": ("MLP (Baseline)", "#257de0"),
    "SVM": ("SVM", "#f47230"),
    "kNN": ("kNN", "#00b894"),
    "MLP (neu trainiert)": ("MLP neu trainiert\n(Kontrolle)", "#9c9c9c"),
}

plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "xtick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def german(value: float, digits: int = 1) -> str:
    """Zahl in deutscher Schreibweise, z. B. 92,4 oder 1.919."""
    text = f"{value:,.{digits}f}".replace("-", "−")
    return text.translate(str.maketrans(",.", ".,"))


def annotate(ax: plt.Axes, text: str, x: float, row: int) -> None:
    """Schreibt einen Wert über seinen Punkt."""
    background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.annotate(
        text, (x, row), xytext=(0, 11), textcoords="offset points", ha="center", bbox=background
    )


def label_heads(ax: plt.Axes, heads: list[str]) -> None:
    """Schreibt die Köpfe von oben nach unten an die y-Achse."""
    ax.set_yticks(range(len(heads)), [HEADS[head][0] for head in heads])
    ax.set_ylim(len(heads) - 0.5, -0.5)


def save(fig: plt.Figure, script: str) -> None:
    """Speichert das Diagramm als PNG neben dem Skript."""
    target = Path(script).with_suffix(".png")
    fig.savefig(target, dpi=200, bbox_inches="tight", facecolor="white")
    print("Gespeichert:", target)
