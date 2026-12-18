"""Gemeinsames für alle Diagramme: Ergebnisse laden, Namen, Farben und Speichern.

Jedes Diagramm liest einen Lauf beider Aufgaben aus runs/<Aufgabe>/<Lauf>/seed_*/ und
speichert sein PNG unter plots/<Lauf>/. Start z. B.: python plots/loss.py --run final
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

# Reihenfolge und Titel der Aufgaben, wie in src/tasks.py
TASKS = {
    "binary_classification": "2 Klassen (Katze, Hund)",
    "multi_classification": "10 Klassen (Animals-10)",
}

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
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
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


# --- Ergebnisse laden ----------------------------------------------------------------


def run_name() -> str:
    """Liest den Namen des Laufs von der Kommandozeile (Standard: final)."""
    parser = argparse.ArgumentParser(description="Zeichnet ein Diagramm aus runs/")
    parser.add_argument("--run", default="final", help="Ordner unter runs/<Aufgabe>/")
    return parser.parse_args().run


def load(table: str, run: str) -> pd.DataFrame:
    """Alle Seeds beider Aufgaben aus einer Exportdatei, mit zusätzlicher Spalte `task`."""
    frames = [
        pd.read_csv(file).assign(task=task)
        for task in TASKS
        for file in sorted((RUNS / task / run).glob(f"seed_*/{table}.csv"))
    ]
    if not frames:
        raise SystemExit(f"Keine Ergebnisse unter runs/*/{run}/. Zuerst src/benchmark.py starten.")
    return pd.concat(frames, ignore_index=True)


def tasks_in(table: pd.DataFrame) -> list[str]:
    """Die Aufgaben, für die es Ergebnisse gibt, in fester Reihenfolge."""
    return [task for task in TASKS if task in set(table["task"])]


def num_classes(task: str, run: str) -> int:
    config = next((RUNS / task / run).glob("seed_*/config.json"))
    return len(json.loads(config.read_text(encoding="utf-8"))["settings"]["classes"])


def chance_loss(task: str, run: str) -> float:
    """Loss, wenn das Modell jede Klasse gleich wahrscheinlich findet: ln(Anzahl Klassen)."""
    return math.log(num_classes(task, run))


# --- Beschriften und Speichern -------------------------------------------------------


def german(value: float, digits: int = 1) -> str:
    """Zahl in deutscher Schreibweise, z. B. 92,4 oder 1.919."""
    text = f"{value:,.{digits}f}".replace("-", "−")
    return text.translate(str.maketrans(",.", ".,"))


def annotate(ax: plt.Axes, text: str, x: float, row: float) -> None:
    """Schreibt einen Wert über seinen Punkt."""
    background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.annotate(
        text, (x, row), xytext=(0, 11), textcoords="offset points", ha="center", bbox=background
    )


def label_heads(ax: plt.Axes, heads: list[str]) -> None:
    """Schreibt die Köpfe von oben nach unten an die y-Achse."""
    ax.set_yticks(range(len(heads)), [HEADS[head][0] for head in heads])
    ax.set_ylim(len(heads) - 0.5, -0.5)


def reference_line(ax: plt.Axes, value: float, text: str, horizontal: bool = True) -> None:
    """Dünne graue Linie für einen Vergleichswert, z. B. Raten, mit Beschriftung."""
    style = {"color": MUTED, "linewidth": 1, "zorder": 1}
    if horizontal:
        ax.axhline(value, **style)
        ax.annotate(
            text,
            (1, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            color=MUTED,
            fontsize=9,
        )
    else:
        ax.axvline(value, **style)
        ax.annotate(
            text,
            (value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            va="top",
            color=MUTED,
            fontsize=9,
        )


def save(fig: plt.Figure, script: str, run: str) -> None:
    """Speichert das Diagramm als plots/<Lauf>/<Skriptname>.png."""
    target = Path(script).parent / run / Path(script).with_suffix(".png").name
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=200, bbox_inches="tight", facecolor="white")
    print("Gespeichert:", target.relative_to(ROOT))
