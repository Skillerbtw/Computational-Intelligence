"""Abstand zur Baseline: Was ändert der neue Kopf beim selben Seed?"""

import matplotlib.pyplot as plt
import pandas as pd
from style import HEADS, MUTED, RESULTS, TEXT, annotate, german, label_heads, save

BASELINE = "MLP (CNN)"

results = pd.read_csv(RESULTS / "results.csv")
accuracy = results.pivot(index="seed", columns="head", values="accuracy") * 100
difference = accuracy.sub(accuracy[BASELINE], axis=0)
heads = [head for head in HEADS if head != BASELINE]

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.axvline(0, color=TEXT, linewidth=1.2)
for row, head in enumerate(heads):
    values, color = difference[head], HEADS[head][1]
    mean = values.mean()
    ax.scatter(values, [row] * len(values), s=55, color=color, alpha=0.4, linewidths=0)
    ax.scatter(mean, row, s=130, marker="D", color=color, edgecolors="white", zorder=3)
    annotate(ax, f"{'+' if mean > 0 else ''}{german(mean)}", mean, row)

ax.scatter([], [], s=55, color=MUTED, alpha=0.4, linewidths=0, label="einzelner Seed")
ax.scatter([], [], s=90, marker="D", color=MUTED, label="Mittelwert")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2)

limit = difference.abs().max().max() * 1.2
ax.set_xlim(-limit, limit)
label_heads(ax, heads)
ax.grid(axis="x")
ax.xaxis.set_major_formatter(lambda value, _: german(value))
ax.set_title("Abstand zur Baseline (MLP im CNN)")
ax.set_xlabel("← schlechter      Differenz in Prozentpunkten      besser →")
save(fig, __file__)
