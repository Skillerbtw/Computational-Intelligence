"""Die austauschbare Ebene: alles, was nach den Faltungs-Kerneln kommt.

Jeder Kopf bekommt denselben Feature-Vektor (128 Zahlen pro Bild) und entscheidet
daraus die Klasse. Nur diese Datei unterscheidet das reine CNN von den hybriden Ansätzen.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import Tensor, nn


class MLP(nn.Module):
    """Standard-Kopf des CNN: eine versteckte Schicht."""

    def __init__(self, num_classes: int, in_features: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)  # (B, 128) -> (B, Anzahl Klassen)


def make_svm(C: float, gamma: float) -> Pipeline:
    """Ersatz 1: SVM mit RBF-Kernel."""
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma))


def make_knn(n_neighbors: int) -> Pipeline:
    """Ersatz 2: k-nächste-Nachbarn."""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors))


# Werte, die auf den Validierungsdaten durchprobiert werden.
SVM_GRID = {"C": [0.1, 1, 10, 100, 1000], "gamma": [1e-5, 1e-4, 1e-3, 1e-2]}
KNN_GRID = {"n_neighbors": [1, 5, 11, 21, 51, 101]}
