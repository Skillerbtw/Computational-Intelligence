"""Güte auf den Testdaten je Kopf: jeder Seed einzeln und der Mittelwert, 2 gegen 10 Klassen.

Balanced Accuracy ist der Mittelwert der Trefferquote je Klasse. Bei Animals-10 ist sie
ehrlicher, weil die Klassen unterschiedlich groß sind.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import HEADS, MUTED, TASKS, annotate, german, label_heads, load, run_name, save, tasks_in

METRICS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced Accuracy"}

run = run_name()
metrics = load("metrics", run)
tasks = tasks_in(metrics)

fig, axes = plt.subplots(
    len(METRICS),
    len(tasks),
    figsize=(5.4 * len(tasks), 3.2 * len(METRICS)),
    sharex="col",
    sharey=True,
    squeeze=False,
    layout="constrained",
)
for row, (metric, metric_name) in enumerate(METRICS.items()):
    for column, task in enumerate(tasks):
        ax = axes[row, column]
        for position, (head, (_, color)) in enumerate(HEADS.items()):
            values = metrics.loc[(metrics["task"] == task) & (metrics["head"] == head), metric]
            values = values * 100
            ax.scatter(values, [position] * len(values), s=50, color=color, alpha=0.4, lw=0)
            ax.scatter(
                values.mean(),
                position,
                s=120,
                marker="D",
                color=color,
                edgecolors="white",
                linewidths=2,
                zorder=3,
            )
            annotate(ax, f"{german(values.mean())} %", values.mean(), position)
        ax.margins(x=0.15)
        ax.grid(axis="x")
        ax.xaxis.set_major_formatter(lambda value, _: german(value, 0))
        ax.set_title(f"{metric_name} · {TASKS[task]}")
        ax.set_xlabel(f"{metric_name} in % (Ausschnitt)")
    label_heads(axes[row, 0], list(HEADS))

legend = [
    Line2D([], [], ls="none", marker="o", ms=7, color=MUTED, alpha=0.4, label="einzelner Seed"),
    Line2D([], [], ls="none", marker="D", ms=8, color=MUTED, label="Mittelwert"),
]
fig.legend(handles=legend, loc="outside lower center", ncols=2)
fig.suptitle("Güte auf den Testdaten", x=0.01, ha="left")
save(fig, __file__, run)
