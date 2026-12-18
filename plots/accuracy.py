"""Accuracy auf den Testdaten: jeder Seed einzeln und der Mittelwert."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator
from style import HEADS, MUTED, RESULTS, annotate, german, label_heads, save

results = pd.read_csv(RESULTS / "results.csv")

fig, ax = plt.subplots(figsize=(8, 3.6))
for row, (head, (_, color)) in enumerate(HEADS.items()):
    accuracy = results.loc[results["head"] == head, "accuracy"] * 100
    ax.scatter(accuracy, [row] * len(accuracy), s=55, color=color, alpha=0.4, linewidths=0)
    ax.scatter(accuracy.mean(), row, s=130, marker="D", color=color, edgecolors="white", zorder=3)
    annotate(ax, f"{german(accuracy.mean())} %", accuracy.mean(), row)

ax.scatter([], [], s=55, color=MUTED, alpha=0.4, linewidths=0, label="einzelner Seed")
ax.scatter([], [], s=90, marker="D", color=MUTED, label="Mittelwert")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)

label_heads(ax, list(HEADS))
ax.grid(axis="x")
ax.xaxis.set_major_locator(MultipleLocator(0.5))
ax.xaxis.set_major_formatter(lambda value, _: german(value))
ax.set_title("Accuracy auf den Testdaten")
ax.set_xlabel("Accuracy in % (Ausschnitt, Achse beginnt nicht bei 0)")
save(fig, __file__)
