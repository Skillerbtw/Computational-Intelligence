"""Parametersuche auf den Validierungsdaten: kNN je k und SVM je C und gamma, 2 gegen 10 Klassen.

Mittelwert über die Seeds. Liegt der beste Wert am Rand, sollte der Suchbereich größer werden.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from style import HEADS, TASKS, german, load, run_name, save, tasks_in

run = run_name()
tuning = load("tuning", run)
tuning = pd.concat([tuning, pd.json_normalize(tuning["params"].map(json.loads))], axis=1)
tuning["val_accuracy"] *= 100
tasks = tasks_in(tuning)


def edge_note(best: object, values: list) -> str:
    return " · Bestwert am Rand" if best in (values[0], values[-1]) else ""


fig, axes = plt.subplots(
    2, len(tasks), figsize=(5.6 * len(tasks), 8), squeeze=False, layout="constrained"
)
for column, task in enumerate(tasks):
    rows = tuning[tuning["task"] == task]

    # kNN: Accuracy je k, Spanne der Seeds als Fläche
    ax = axes[0, column]
    knn = (
        rows[rows["head"] == "kNN"]
        .astype({"n_neighbors": int})
        .groupby("n_neighbors")["val_accuracy"]
    )
    mean, color = knn.mean(), HEADS["kNN"][1]
    ax.fill_between(mean.index, knn.min(), knn.max(), color=color, alpha=0.2, lw=0)
    ax.plot(mean.index, mean, color=color, linewidth=2, marker="o", ms=5, mec="white")
    best = mean.idxmax()
    ax.scatter(best, mean[best], s=110, color=color, edgecolors="white", linewidths=2, zorder=3)
    ax.annotate(
        f"k = {best}: {german(mean[best])} %",
        (best, mean[best]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
    ax.set_xscale("log")
    ax.set_xticks(mean.index, [str(k) for k in mean.index])
    ax.yaxis.set_major_formatter(lambda value, _: german(value, 0))
    ax.grid(axis="y")
    ax.set_title(f"kNN · {TASKS[task]}{edge_note(best, list(mean.index))}")
    ax.set_xlabel("Anzahl Nachbarn k (logarithmisch)")
    ax.set_ylabel("Accuracy auf Validierungsdaten in %")

    # SVM: Accuracy je C und gamma als Wärmebild, bester Wert umrandet
    ax = axes[1, column]
    svm = rows[rows["head"] == "SVM"].pivot_table(
        index="gamma", columns="C", values="val_accuracy", aggfunc="mean"
    )
    # Farbe nur für die obersten 10 Prozentpunkte, damit Ausreißer nach unten nicht alles
    # andere gleich dunkel machen. Die Zahl steht ohnehin in jedem Feld.
    best_value = np.nanmax(svm.to_numpy())
    image = ax.imshow(svm, cmap="Oranges", aspect="auto", vmin=best_value - 10, vmax=best_value)
    for (y, x), value in np.ndenumerate(svm.to_numpy()):
        dark = image.norm(value) > 0.6
        ax.text(
            x,
            y,
            german(value),
            ha="center",
            va="center",
            fontsize=9,
            color="white" if dark else "black",
        )
    y, x = np.unravel_index(np.nanargmax(svm.to_numpy()), svm.shape)
    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="black", lw=2))
    on_edge = x in (0, svm.shape[1] - 1) or y in (0, svm.shape[0] - 1)
    ax.set_xticks(range(svm.shape[1]), [german(c, 0 if c >= 1 else 1) for c in svm.columns])
    ax.set_yticks(range(svm.shape[0]), [f"$10^{{{np.log10(g):.0f}}}$" for g in svm.index])
    ax.set_title(f"SVM · {TASKS[task]}{' · Bestwert am Rand' if on_edge else ''}")
    ax.set_xlabel("C")
    ax.set_ylabel("gamma")
    ax.grid(False)

fig.suptitle("Parametersuche auf den Validierungsdaten (Accuracy in %)", x=0.01, ha="left")
save(fig, __file__, run)
