"""Aufwand der Köpfe: Vorhersagezeit und Speicherbedarf (logarithmisch)."""

import matplotlib.pyplot as plt
import pandas as pd
from style import HEADS, RESULTS, annotate, german, label_heads, save

PANELS = {
    "predict_us_per_image": ("Vorhersagezeit pro Bild", "Mikrosekunden (logarithmisch)", "µs"),
    "size_kb": ("Speicherbedarf", "Kilobyte (logarithmisch)", "KB"),
}

means = pd.read_csv(RESULTS / "results.csv").groupby("head")[list(PANELS)].mean()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
for ax, (column, (title, label, unit)) in zip(axes, PANELS.items(), strict=True):
    for row, (head, (_, color)) in enumerate(HEADS.items()):
        value = means.loc[head, column]
        ax.scatter(value, row, s=130, color=color)
        annotate(ax, f"{german(value, digits=1 if value < 10 else 0)} {unit}", value, row)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda value, _: german(value, digits=0 if value >= 1 else 1))
    ax.margins(x=0.15)
    ax.grid(axis="x")
    ax.set_title(title)
    ax.set_xlabel(label)
label_heads(axes[0], list(HEADS))
save(fig, __file__)
