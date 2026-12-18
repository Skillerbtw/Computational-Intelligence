"""Trainingsverlauf des CNN: Accuracy auf den Validierungsdaten je Epoche, 2 gegen 10 Klassen."""

import matplotlib.pyplot as plt
from style import HEADS, TASKS, german, load, num_classes, reference_line, run_name, save, tasks_in

COLOR = HEADS["MLP (CNN)"][1]

run = run_name()
epochs = load("epochs", run)
epochs = epochs[epochs["model"] == "CNN"]
tasks = tasks_in(epochs)

fig, axes = plt.subplots(
    1, len(tasks), figsize=(5.4 * len(tasks), 3.8), squeeze=False, layout="constrained"
)
for ax, task in zip(axes[0], tasks, strict=True):
    accuracy = epochs[epochs["task"] == task].pivot(
        index="epoch", columns="seed", values="val_accuracy"
    )
    accuracy *= 100
    lines = ax.plot(accuracy, color=COLOR, alpha=0.35, linewidth=1.2)
    lines[0].set_label("einzelner Seed")
    ax.plot(accuracy.mean(axis=1), color=COLOR, linewidth=2.5, label="Mittelwert")
    ax.scatter(
        accuracy.idxmax(),
        accuracy.max(),
        s=60,
        color=COLOR,
        edgecolors="white",
        linewidths=2,
        zorder=3,
        label="verwendeter Stand (beste Epoche)",
    )
    chance = 100 / num_classes(task, run)
    reference_line(ax, chance, f"Raten: {german(chance, 0)} %")

    ax.set_ylim(min(chance, accuracy.min().min()) - 5, min(100, accuracy.max().max() + 5))
    last = accuracy.index.max()
    ax.set_xticks(range(1, last + 1) if last <= 10 else sorted({1, *range(5, last + 1, 5)}))
    ax.yaxis.set_major_formatter(lambda value, _: german(value, 0))
    ax.grid(axis="y")
    ax.set_title(TASKS[task])
    ax.set_xlabel("Epoche")
axes[0, 0].set_ylabel("Accuracy auf Validierungsdaten in %")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=3)
fig.suptitle("Trainingsverlauf des CNN", x=0.01, ha="left")
save(fig, __file__, run)
