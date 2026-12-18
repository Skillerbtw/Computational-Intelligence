"""Aufwand der Köpfe: Vorhersagezeit und Speicherbedarf (logarithmisch), 2 gegen 10 Klassen.

Mittelwert über die Seeds. Voller Punkt: 2 Klassen, Ring: 10 Klassen.
"""

import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import HEADS, MUTED, TASKS, german, label_heads, load, run_name, save, tasks_in

PANELS = {
    "predict_us_per_image": ("Vorhersagezeit pro Bild", "Mikrosekunden (logarithmisch)", "µs"),
    "size_kb": ("Speicherbedarf des Kopfs", "Kilobyte (logarithmisch)", "KB"),
}

run = run_name()
metrics = load("metrics", run)
tasks = tasks_in(metrics)
means = metrics.groupby(["task", "head"])[list(PANELS)].mean()
# Zwei Aufgaben: Punkte leicht versetzt, damit sie sich nicht verdecken
offset = dict(zip(tasks, [-0.16, 0.16] if len(tasks) == 2 else [0.0], strict=True))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
for ax, (column, (title, label, unit)) in zip(axes, PANELS.items(), strict=True):
    for position, (head, (_, color)) in enumerate(HEADS.items()):
        for task in tasks:
            value = means.loc[(task, head), column]
            filled = task == "binary_classification"
            y = position + offset[task]
            ax.scatter(
                value,
                y,
                s=90,
                color=color if filled else "white",
                edgecolors=color,
                linewidths=2,
                zorder=3,
            )
            text = f"{german(value, digits=1 if value < 10 else 0)} {unit}"
            ax.annotate(
                text, (value, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9
            )
    ax.set_xscale("log")
    # so viele Nachkommastellen wie nötig: 0,01 · 0,1 · 1 · 10
    ax.xaxis.set_major_formatter(
        lambda value, _: german(value, digits=max(0, -math.floor(math.log10(value))))
    )
    ax.margins(x=0.25)
    ax.grid(axis="x")
    ax.set_title(title)
    ax.set_xlabel(label)
label_heads(axes[0], list(HEADS))

legend = [
    Line2D([], [], ls="none", marker="o", ms=9, color=MUTED, label=TASKS["binary_classification"]),
    Line2D(
        [],
        [],
        ls="none",
        marker="o",
        ms=9,
        mfc="white",
        mew=2,
        color=MUTED,
        label=TASKS["multi_classification"],
    ),
]
fig.legend(
    handles=[h for h, task in zip(legend, TASKS, strict=True) if task in tasks],
    loc="outside lower center",
    ncols=2,
)
fig.suptitle("Aufwand der Köpfe (nur der Kopf, ein CPU-Kern)", x=0.01, ha="left")
save(fig, __file__, run)
