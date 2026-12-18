"""Loss-Verlauf beim Lernen: CNN und frisch trainierter MLP, 2 gegen 10 Klassen.

Training: Loss je Iteration, geglättet über eine Viertelepoche, Mittelwert über die Seeds,
Fläche vom kleinsten bis zum größten Seed. Validierung: Loss nach jeder Epoche.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from style import (
    HEADS,
    MUTED,
    TASKS,
    chance_loss,
    german,
    load,
    num_classes,
    reference_line,
    run_name,
    save,
    tasks_in,
)

MODELS = {
    "CNN": ("CNN (Faltungs-Kernel + MLP)", HEADS["MLP (CNN)"][1]),
    "MLP (neu trainiert)": (
        "MLP neu trainiert auf festen Features",
        HEADS["MLP (neu trainiert)"][1],
    ),
}

run = run_name()
iterations = load("iterations", run)
epochs = load("epochs", run)
tasks = tasks_in(iterations)


def training_curve(rows: pd.DataFrame) -> pd.DataFrame:
    """Geglätteter Trainings-Loss: Mittelwert, Minimum und Maximum über die Seeds."""
    per_epoch = rows.groupby(["seed", "epoch"]).size().max()
    loss = rows.pivot(index="iteration", columns="seed", values="train_loss")
    loss = loss.rolling(max(per_epoch // 4, 1), min_periods=1).mean()
    curve = pd.DataFrame(
        {"mean": loss.mean(axis=1), "min": loss.min(axis=1), "max": loss.max(axis=1)}
    )
    curve.index = curve.index / per_epoch  # x-Achse in Epochen
    return curve


fig, axes = plt.subplots(
    len(MODELS),
    len(tasks),
    figsize=(5.4 * len(tasks), 3.3 * len(MODELS)),
    sharex="row",
    squeeze=False,
    layout="constrained",
)
for row, (model, (title, color)) in enumerate(MODELS.items()):
    for column, task in enumerate(tasks):
        ax = axes[row, column]
        selected = iterations[(iterations["task"] == task) & (iterations["model"] == model)]
        curve = training_curve(selected)
        validation = (
            epochs[(epochs["task"] == task) & (epochs["model"] == model)]
            .groupby("epoch")["val_loss"]
            .mean()
        )

        ax.fill_between(curve.index, curve["min"], curve["max"], color=color, alpha=0.2, lw=0)
        ax.plot(curve.index, curve["mean"], color=color, linewidth=1.5)
        ax.plot(
            validation.index,
            validation,
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
        )
        chance = chance_loss(task, run)
        reference_line(ax, chance, f"Raten: ln {num_classes(task, run)} = {german(chance, 2)}")

        last = validation.index[-1]
        ax.annotate(
            german(validation.iloc[-1], 2),
            (last, validation.iloc[-1]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        ax.set_ylim(0, max(chance, curve["max"].max(), validation.max()) * 1.12)
        ax.set_xlim(0, last + 0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(lambda value, _: german(value))
        ax.grid(axis="y")
        ax.set_title(f"{title}\n{TASKS[task]}")
        ax.set_xlabel("Epoche")
    axes[row, 0].set_ylabel("Cross-Entropy-Loss")

legend = [
    Line2D([], [], color=MUTED, linewidth=1.5, label="Training (je Iteration, geglättet)"),
    Line2D(
        [],
        [],
        color=MUTED,
        linewidth=2,
        marker="o",
        markeredgecolor="white",
        label="Validierung (je Epoche)",
    ),
    Patch(color=MUTED, alpha=0.2, linewidth=0, label="Spanne der Seeds"),
]
fig.legend(handles=legend, loc="outside lower center", ncols=3)
fig.suptitle("Loss-Verlauf beim Training", x=0.01, ha="left")
save(fig, __file__, run)
