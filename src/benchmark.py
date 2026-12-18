"""Benchmark: CNN mit MLP-Kopf gegen Faltungs-Kernel + SVM und Faltungs-Kernel + kNN.

Ablauf pro Seed:
  1. Backbone (Faltungs-Kernel) und MLP gemeinsam trainieren  -> das normale CNN
  2. Backbone einfrieren und für jedes Bild 128 Features berechnen
  3. SVM, kNN und zur Kontrolle einen frischen MLP auf genau diesen Features trainieren
  4. Alle Köpfe auf denselben Testbildern vergleichen
  5. Modelle, Verläufe, Vorhersagen und Metriken unter runs/<Aufgabe>/<Name>/seed_<Nr>/ speichern

Datensatz und Klassen jeder Aufgabe: tasks.py. Die austauschbaren Köpfe: heads.py.

Start:       python src/benchmark.py binary_classification --name final
Schnelltest: python src/benchmark.py multi_classification --name test --epochs 1 --seeds 0
"""

import argparse
import copy
import hashlib
import json
import os
import pickle
import platform
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Image, load_dataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import label_binarize
from threadpoolctl import threadpool_limits
from torch import Tensor, nn

from heads import KNN_GRID, MLP, SVM_GRID, make_knn, make_svm
from tasks import TASKS, Task

IMAGE_SIZE = 128
MIN_IMAGE_SIZE = 32
SPLIT_SEED = 42  # Die Aufteilung bleibt für alle Trainings-Seeds gleich.
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
HEAD_EPOCHS = 30

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"


class Split(NamedTuple):
    """Ein Teil der Daten. `image` ist die Nummer des Bilds im bereinigten Datensatz."""

    x: Tensor
    y: Tensor
    image: np.ndarray


class Splits(NamedTuple):
    train: Split
    val: Split
    test: Split


# --- Daten ---------------------------------------------------------------------------


def prepare_images(task: type[Task]) -> tuple[Tensor, Tensor]:
    """Lädt den Datensatz, bereinigt ihn und skaliert alle Bilder auf eine Größe."""
    dataset = load_dataset(task.dataset, split="train", revision=task.revision)
    found = dataset.features[task.label_column].names
    if found != list(task.classes):
        raise SystemExit(f"{task.dataset} hat die Klassen {found}, erwartet: {task.classes}")

    # Mehrfach vorkommende Bilder ganz entfernen: Sie könnten sonst gleichzeitig in
    # Training und Test landen, manchmal sogar mit verschiedenen Labels.
    raw = [row["bytes"] for row in dataset.cast_column("image", Image(decode=False))["image"]]
    counts = Counter(raw)

    images, labels = [], []
    for content, row in zip(raw, dataset, strict=True):
        image = row["image"]
        if counts[content] > 1 or min(image.size) < MIN_IMAGE_SIZE:
            continue
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        images.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))  # HWC -> CHW
        labels.append(row[task.label_column])
    print(f"{len(raw) - len(labels)} von {len(raw)} Bildern entfernt (doppelt oder zu klein)")
    return torch.stack(images), torch.tensor(labels)


def load_splits(task: type[Task]) -> Splits:
    """Liefert Training, Validierung und Test (70/15/15, gleiche Klassenanteile)."""
    data_file = DATA_DIR / f"{task.dataset.replace('/', '__')}_{IMAGE_SIZE}.pt"
    if not data_file.exists():
        print("Bereite Bilder vor (nur beim ersten Start) ...", flush=True)
        DATA_DIR.mkdir(exist_ok=True)
        torch.save(prepare_images(task), data_file)
    x, y = torch.load(data_file, weights_only=True)

    train, rest = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=SPLIT_SEED
    )
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=SPLIT_SEED)
    return Splits(*(Split(x[index], y[index], index) for index in (train, val, test)))


def fingerprint(splits: Splits) -> str:
    """Prüfsumme der Bilder: Ist sie auf zwei Rechnern gleich, sind es auch die Daten."""
    digest = hashlib.sha256()
    for split in splits:
        digest.update(split.x.numpy())
        digest.update(split.y.numpy())
    return digest.hexdigest()


# --- Faltungs-Kernel -----------------------------------------------------------------


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),  # halbiert Höhe und Breite
    )


class Backbone(nn.Module):
    """Macht aus einem Bild 128 Features. Bleibt für alle Köpfe gleich."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 128),
            nn.AdaptiveAvgPool2d(1),  # Mittelwert je Kanal
            nn.Flatten(),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.layers(images.float() / 255)  # (B, 3, 128, 128) -> (B, 128)


# --- Training ------------------------------------------------------------------------


def random_flip(images: Tensor) -> Tensor:
    """Spiegelt jedes Bild mit 50 % Wahrscheinlichkeit horizontal."""
    flip = torch.rand(len(images)) < 0.5
    return torch.where(flip[:, None, None, None], images.flip(-1), images)


@torch.no_grad()
def forward_all(model: nn.Module, x: Tensor) -> Tensor:
    """Schickt alle Daten batchweise durch das Modell. Das Ergebnis liegt auf der CPU."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(batch.to(device)).cpu() for batch in x.split(256)])


def train(
    name: str,
    model: nn.Module,
    train_split: Split,
    val_split: Split,
    epochs: int,
    augment: Callable[[Tensor], Tensor] | None = None,
    verbose: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Trainiert das Modell und behält den Stand mit der besten Validierungs-Accuracy.

    Liefert den Verlauf je Iteration (ein Batch) und je Epoche.

    Alle Zufallszahlen entstehen auf der CPU. Dadurch sind Reihenfolge und Spiegelung der
    Bilder bei gleichem Seed auf jedem System gleich, egal welche GPU rechnet.
    """
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    iteration_rows, epoch_rows = [], []
    best_accuracy, best_state = -1.0, None

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        learning_rate = scheduler.get_last_lr()[0]
        model.train()
        losses = []
        for index in torch.randperm(len(train_split.x)).split(BATCH_SIZE):
            batch = train_split.x[index]
            if augment:
                batch = augment(batch)
            loss = loss_fn(model(batch.to(device)), train_split.y[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()

        losses = torch.stack(losses).tolist()  # erst jetzt auslesen: spart Wartezeit auf der GPU
        for value in losses:
            iteration = len(iteration_rows) + 1
            iteration_rows.append(
                {"model": name, "iteration": iteration, "epoch": epoch, "train_loss": value}
            )

        scores = forward_all(model, val_split.x)
        accuracy = (scores.argmax(1) == val_split.y).float().mean().item()
        epoch_rows.append(
            {
                "model": name,
                "epoch": epoch,
                "iteration": len(iteration_rows),
                "learning_rate": learning_rate,
                "train_loss": float(np.mean(losses)),
                "val_loss": loss_fn(scores, val_split.y).item(),
                "val_accuracy": accuracy,
                "seconds": time.perf_counter() - start,
            }
        )
        if accuracy > best_accuracy:
            best_accuracy, best_state = accuracy, copy.deepcopy(model.state_dict())
        if verbose:
            row = epoch_rows[-1]
            print(
                f"  Epoche {epoch:2d}/{epochs}: Loss {row['train_loss']:.4f}, "
                f"Validierung {row['val_loss']:.4f} / {accuracy:.4f} ({row['seconds']:.0f} s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    return iteration_rows, epoch_rows


# --- Köpfe vergleichen ---------------------------------------------------------------


def predict(head: object, features: np.ndarray) -> np.ndarray:
    """Sagt für jedes Bild die Klasse voraus."""
    if isinstance(head, MLP):
        return forward_all(head, torch.from_numpy(features)).argmax(1).numpy()
    return head.predict(features)


def class_scores(head: object, features: np.ndarray) -> np.ndarray:
    """Eine Spalte pro Klasse: je höher, desto eher diese Klasse.

    MLP: Wahrscheinlichkeit. kNN: Anteil der Nachbarn. SVM: Abstand zur Trennfläche.
    """
    if isinstance(head, MLP):
        return forward_all(head, torch.from_numpy(features)).softmax(1).numpy()
    if hasattr(head, "predict_proba"):
        return head.predict_proba(features)
    scores = head.decision_function(features)
    return np.column_stack([-scores, scores]) if scores.ndim == 1 else scores


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC, bei mehr als zwei Klassen als Mittelwert "eine Klasse gegen den Rest"."""
    if scores.shape[1] == 2:
        return roc_auc_score(labels, scores[:, 1])
    one_hot = label_binarize(labels, classes=range(scores.shape[1]))
    return roc_auc_score(one_hot, scores, average="macro")


@contextmanager
def single_thread() -> Iterator[None]:
    """Beschränkt Zeitmessungen auf einen CPU-Kern, damit sie vergleichbar sind."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(1):
            yield
    finally:
        torch.set_num_threads(threads)


def timed(function: Callable, *args: object) -> tuple[object, float]:
    """Ruft `function(*args)` auf einem CPU-Kern auf und misst die Dauer in Sekunden."""
    with single_thread():
        start = time.perf_counter()
        result = function(*args)
        return result, time.perf_counter() - start


def fit_and_score(make_head: Callable, params: dict, train_xy: tuple, val_xy: tuple) -> float:
    return make_head(**params).fit(*train_xy).score(*val_xy)


def tune(make_head: Callable, grid: dict, train_xy: tuple, val_xy: tuple) -> list[dict]:
    """Probiert alle Parameter auf den Validierungsdaten durch, parallel auf allen Kernen."""
    candidates = list(ParameterGrid(grid))
    accuracies = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(fit_and_score)(make_head, params, train_xy, val_xy) for params in candidates
    )
    return [
        {"params": params, "val_accuracy": accuracy}
        for params, accuracy in zip(candidates, accuracies, strict=True)
    ]


def measure(head: object, val: Split, test: Split) -> dict:
    """Güte, Vorhersagezeit und Größe eines fertigen Kopfs. Mehrere Klassen: Mittel je Klasse."""
    x, labels = test.x.numpy(), test.y.numpy()
    seconds = []
    for _ in range(5):
        predictions, duration = timed(predict, head, x)
        seconds.append(duration)
    return {
        "val_accuracy": accuracy_score(val.y.numpy(), predict(head, val.x.numpy())),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro"),
        "precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, average="macro"),
        "roc_auc": roc_auc(labels, class_scores(head, x)),
        "predict_us_per_image": min(seconds) / len(labels) * 1e6,
        "size_kb": len(pickle.dumps(head)) / 1024,
    }


def prediction_table(
    name: str, head: object, splits: Splits, classes: tuple[str, ...]
) -> pd.DataFrame:
    """Eine Zeile pro Validierungs- und Testbild, Grundlage für jede weitere Metrik."""
    tables = []
    for split_name, split in (("val", splits.val), ("test", splits.test)):
        x = split.x.numpy()
        table = pd.DataFrame(
            {
                "head": name,
                "split": split_name,
                "image": split.image,
                "label": split.y.numpy(),
                "prediction": predict(head, x),
            }
        )
        scores = pd.DataFrame(class_scores(head, x), columns=[f"score_{c}" for c in classes])
        tables.append(pd.concat([table, scores], axis=1))
    return pd.concat(tables)


# --- Ein Seed ------------------------------------------------------------------------


def run_seed(
    seed: int, task: type[Task], epochs: int, splits: Splits, device: str, folder: Path
) -> None:
    """Trainiert ein CNN, vergleicht darauf alle Köpfe und speichert alles in `folder`."""
    models = folder / "models"
    models.mkdir(parents=True, exist_ok=True)
    num_classes = len(task.classes)

    # 1. Das normale CNN. Die Startgewichte entstehen auf der CPU, also überall gleich.
    torch.manual_seed(seed)
    cnn = nn.Sequential(Backbone(), MLP(num_classes)).to(device)
    iterations, epochs_log = train(
        "CNN", cnn, splits.train, splits.val, epochs, random_flip, verbose=True
    )
    torch.save(cnn.state_dict(), models / "cnn.pt")

    # 2. Dieselben Features für alle Köpfe
    print("  Berechne Features und vergleiche Köpfe ...", flush=True)
    features = Splits(*(split._replace(x=forward_all(cnn[0], split.x)) for split in splits))
    np.savez_compressed(
        folder / "features.npz",
        **{
            f"{split_name}_{part}": value
            for split_name, split in features._asdict().items()
            for part, value in split._asdict().items()
        },
    )
    train_xy = (features.train.x.numpy(), features.train.y.numpy())
    val_xy = (features.val.x.numpy(), features.val.y.numpy())

    # 3. Köpfe trainieren. `info` sammelt, was nur für manche Köpfe gilt.
    heads = {"MLP (CNN)": cnn[1].cpu()}
    info = {"MLP (CNN)": {}}

    # Kontrolle: Das Backbone wurde zusammen mit dem ersten MLP trainiert. Dieser MLP
    # startet dagegen wie SVM und kNN erst auf den fertigen Features.
    torch.manual_seed(seed)
    fresh_mlp = MLP(num_classes)
    (mlp_iterations, mlp_epochs), fit_seconds = timed(
        train, "MLP (neu trainiert)", fresh_mlp, features.train, features.val, HEAD_EPOCHS
    )
    iterations += mlp_iterations
    epochs_log += mlp_epochs
    heads["MLP (neu trainiert)"] = fresh_mlp
    info["MLP (neu trainiert)"] = {"fit_seconds": fit_seconds}
    torch.save(fresh_mlp.state_dict(), models / "mlp_neu.pt")

    tuning = []
    for name, make_head, grid in (("SVM", make_svm, SVM_GRID), ("kNN", make_knn, KNN_GRID)):
        start = time.perf_counter()
        candidates = tune(make_head, grid, train_xy, val_xy)
        tune_seconds = time.perf_counter() - start
        tuning += [{"head": name, **row, "params": json.dumps(row["params"])} for row in candidates]

        params = max(candidates, key=lambda row: row["val_accuracy"])["params"]
        heads[name], fit_seconds = timed(make_head(**params).fit, *train_xy)
        info[name] = {
            "fit_seconds": fit_seconds,
            "tune_seconds": tune_seconds,
            "params": json.dumps(params),
        }
        joblib.dump(heads[name], models / f"{name.lower()}.joblib")

    # 4. Auswerten und speichern. metrics.csv kommt zuletzt und markiert den Seed als fertig.
    empty = {"fit_seconds": None, "tune_seconds": None, "params": None}
    metrics = [
        {"head": name, **measure(head, features.val, features.test), **empty, **info[name]}
        for name, head in heads.items()
    ]
    predictions = [
        prediction_table(name, head, features, task.classes) for name, head in heads.items()
    ]
    tables = {
        "iterations": pd.DataFrame(iterations),
        "epochs": pd.DataFrame(epochs_log),
        "tuning": pd.DataFrame(tuning),
        "predictions": pd.concat(predictions),
        "metrics": pd.DataFrame(metrics),
    }
    for file_name, table in tables.items():
        table.insert(0, "seed", seed)
        table.to_csv(folder / f"{file_name}.csv", index=False, encoding="utf-8")


# --- Einstellungen und Start ---------------------------------------------------------


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_deterministic() -> None:
    """Lässt PyTorch, wo möglich, nur Rechenwege mit wiederholbarem Ergebnis benutzen."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    # Kostet viel Zeit und ist unnötig: Das Skript liest keinen unbeschriebenen Speicher.
    torch.utils.deterministic.fill_uninitialized_memory = False


def describe_settings(task_name: str, epochs: int, data_fingerprint: str) -> dict:
    """Alles, was das Ergebnis bestimmt. Muss innerhalb eines Laufs gleich bleiben."""
    task = TASKS[task_name]
    return {
        "task": task_name,
        "dataset": task.dataset,
        "dataset_revision": task.revision,
        "classes": list(task.classes),
        "data_sha256": data_fingerprint,
        "image_size": IMAGE_SIZE,
        "split_seed": SPLIT_SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": epochs,
        "head_epochs": HEAD_EPOCHS,
        "svm_grid": SVM_GRID,
        "knn_grid": KNN_GRID,
    }


def describe_system(device: str) -> dict:
    packages = ("torch", "numpy", "scikit-learn", "datasets", "pillow", "pandas")
    return {
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CNN gegen Kernel + SVM und Kernel + kNN")
    parser.add_argument("task", choices=TASKS, help="welche Aufgabe (siehe tasks.py)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--name", help="Ordner unter runs/<Aufgabe>/ (Standard: Datum und Uhrzeit)")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default=pick_device())
    args = parser.parse_args()

    make_deterministic()
    task = TASKS[args.task]
    run_folder = RUNS_DIR / args.task / (args.name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    system = describe_system(args.device)
    print(f"Aufgabe: {args.task} ({task.dataset}, {len(task.classes)} Klassen)")
    print(f"Gerät: {args.device} ({system['device_name']}), Ergebnisse: {run_folder}")

    splits = load_splits(task)
    print("Bilder (Training/Validierung/Test):", *(len(split.y) for split in splits))
    settings = describe_settings(args.task, args.epochs, fingerprint(splits))

    for seed in args.seeds:
        folder = run_folder / f"seed_{seed}"
        config_file = folder / "config.json"
        if (folder / "metrics.csv").exists():
            if json.loads(config_file.read_text(encoding="utf-8"))["settings"] != settings:
                raise SystemExit(f"{folder} hat andere Einstellungen. Bitte neuen --name wählen.")
            print(f"\nSeed {seed}: schon fertig, wird übersprungen")
            continue
        print(f"\nSeed {seed}: trainiere CNN", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        config = {"seed": seed, "settings": settings, "system": system}
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
        run_seed(seed, task, args.epochs, splits, args.device, folder)

    results = pd.concat(pd.read_csv(run_folder / f"seed_{s}" / "metrics.csv") for s in args.seeds)
    shown = ["accuracy", "balanced_accuracy", "f1", "roc_auc", "predict_us_per_image", "size_kb"]
    print(f"\nMittelwert und Streuung über {len(args.seeds)} Seeds")
    print(results.groupby("head", sort=False)[shown].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
