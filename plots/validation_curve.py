"""Trainingsverlauf der Baseline: Accuracy auf den Validierungsdaten je Epoche."""

import matplotlib.pyplot as plt
import pandas as pd
from style import HEADS, RESULTS, save

COLOR = HEADS["MLP (CNN)"][1]

curve = pd.read_csv(RESULTS / "validation_curve.csv")
accuracy = curve.pivot(index="epoch", columns="seed", values="accuracy") * 100

fig, ax = plt.subplots(figsize=(8, 4))
lines = ax.plot(accuracy, color=COLOR, alpha=0.35, linewidth=1.3)
lines[0].set_label("einzelner Seed")
ax.plot(accuracy.mean(axis=1), color=COLOR, linewidth=2.5, label="Mittelwert")
ax.scatter(
    accuracy.idxmax(),
    accuracy.max(),
    s=60,
    color=COLOR,
    edgecolors="white",
    zorder=3,
    label="verwendeter Stand (beste Epoche)",
)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
ax.grid(axis="y")
ax.set_xticks([1, *range(5, accuracy.index.max() + 1, 5)])
ax.set_title("Trainingsverlauf des CNN")
ax.set_xlabel("Epoche")
ax.set_ylim(50, 95)  # 50 % entspricht Raten
ax.set_ylabel("Accuracy auf Validierungsdaten in %")
save(fig, __file__)
