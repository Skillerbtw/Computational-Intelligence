"""Abstand zur Baseline: Was ändert der neue Kopf beim selben Seed, bei 2 und bei 10 Klassen?

Beide Teile haben dieselbe Skala. So ist direkt zu sehen, ob der Abstand mit mehr Klassen wächst.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import (
    HEADS,
    MUTED,
    TASKS,
    TEXT,
    annotate,
    german,
    label_heads,
    load,
    run_name,
    save,
    tasks_in,
)

BASELINE = "MLP (CNN)"
METRIC = "accuracy"

run = run_name()
metrics = load("metrics", run)
tasks = tasks_in(metrics)
heads = [head for head in HEADS if head != BASELINE]

accuracy = metrics.pivot(index=["task", "seed"], columns="head", values=METRIC) * 100
difference = accuracy[heads].sub(accuracy[BASELINE], axis=0)

fig, axes = plt.subplots(
    1, len(tasks), figsize=(5.4 * len(tasks), 3.3), sharex=True, squeeze=False, layout="constrained"
)
for ax, task in zip(axes[0], tasks, strict=True):
    ax.axvline(0, color=TEXT, linewidth=1.2)
    for position, head in enumerate(heads):
        values, color = difference.loc[task, head], HEADS[head][1]
        mean = values.mean()
        ax.scatter(values, [position] * len(values), s=50, color=color, alpha=0.4, lw=0)
        ax.scatter(
            mean,
            position,
            s=120,
            marker="D",
            color=color,
            edgecolors="white",
            linewidths=2,
            zorder=3,
        )
        annotate(ax, f"{'+' if mean > 0 else ''}{german(mean)}", mean, position)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(lambda value, _: german(value))
    ax.set_title(TASKS[task])
    ax.set_xlabel("← schlechter      Prozentpunkte      besser →")
label_heads(axes[0, 0], heads)
for ax in axes[0, 1:]:
    ax.set_yticks(range(len(heads)), [])
    ax.set_ylim(len(heads) - 0.5, -0.5)

limit = difference.abs().max().max() * 1.25
axes[0, 0].set_xlim(-limit, limit)

legend = [
    Line2D([], [], ls="none", marker="o", ms=7, color=MUTED, alpha=0.4, label="einzelner Seed"),
    Line2D([], [], ls="none", marker="D", ms=8, color=MUTED, label="Mittelwert"),
]
fig.legend(handles=legend, loc="outside lower center", ncols=2)
fig.suptitle("Abstand zur Baseline (MLP im CNN), Test-Accuracy", x=0.01, ha="left")
save(fig, __file__, run)
