# CNN gegen Faltungs-Kernel + SVM und Faltungs-Kernel + kNN

Alle Verfahren benutzen dieselben gelernten Faltungs-Kernel, nur der Kopf in `src/heads.py`
wechselt. Verglichen wird auf zwei Aufgaben, um binär gegen mehrklassig zu testen:

| Aufgabe | Datensatz | Klassen | Bilder |
|---|---|---|---|
| `binary_classification` | [microsoft/cats_vs_dogs](https://huggingface.co/datasets/microsoft/cats_vs_dogs) | 2: Katze, Hund | 23.410 |
| `multi_classification` | [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) | 10 Tierarten | 23.554 |

## Inhalt

| Datei | Zweck |
|---|---|
| `src/tasks.py` | die beiden Aufgaben: je Datensatz und Klassen, sonst nichts |
| `src/heads.py` | nur die austauschbare Ebene: MLP, SVM, kNN |
| `src/benchmark.py` | alles Gemeinsame: Daten, Faltungs-Kernel, Training, Messung, Export |
| `requirements.txt` | Pakete für `pip` |
| `pyproject.toml`, `uv.lock` | dasselbe für `uv` (optional, dann `uv run src/benchmark.py …`) |
| `plots/` | Diagramm-Skripte, lesen aus `runs/` und schreiben PNGs nach `plots/<Lauf>/` |
| `docs/` | Stand, nächster Schritt und Entscheidungen |

Eine weitere Aufgabe kommt als neue Klasse in `src/tasks.py` dazu und wird dort in `TASKS`
eingetragen. Der Rest des Codes bleibt gleich.

## Einrichten

Nötig ist Python 3.12 oder neuer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**NVIDIA:** Unter Linux bringt PyTorch CUDA schon mit. Unter Windows oder mit älterem Treiber
zuerst PyTorch mit dem Befehl von <https://pytorch.org/get-started/locally/> installieren,
danach `requirements.txt`. Prüfen:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Datensätze

Die Datensätze liegen nicht bei. `src/benchmark.py` lädt sie beim ersten Start einer Aufgabe
selbst, ein Konto bei Hugging Face ist nicht nötig. Nur herunterladen und aufbereiten, ohne zu
trainieren (im Projektordner ausführen):

```bash
python -c "import sys; sys.path.insert(0, 'src'); import benchmark, tasks; benchmark.load_splits(tasks.BinaryClassification)"
python -c "import sys; sys.path.insert(0, 'src'); import benchmark, tasks; benchmark.load_splits(tasks.MultiClassification)"
```

- **Aufbereitung:** Alle Bilder werden auf 128×128 Pixel gebracht und in `data/` gespeichert
  (`microsoft__cats_vs_dogs_128.pt`, 1,2 GB, und `Rapidata__Animals-10_128.pt`, 1,2 GB).
  Danach wird nur noch diese Datei gebraucht. Den Cache von Hugging Face
  (`~/.cache/huggingface`) darf man dann löschen.
- **Rechner ohne Internet:** die Befehle auf einem anderen Rechner ausführen und die Dateien aus
  `data/` in den Ordner `data/` des Projekts kopieren.
- **Anderer Speicherort für den Cache:** vorher die Umgebungsvariable `HF_HOME` setzen.
- **Bereinigung:** Bilder, die mehrfach vorkommen, werden ganz entfernt, ebenso Bilder unter
  32 Pixeln. Bei Cats vs. Dogs bleiben 23.361 Bilder, bei Animals-10 alle 23.554.
- **Aufteilung:** fest 70 % Training, 15 % Validierung, 15 % Test, mit gleichen Klassenanteilen.
- **Lizenz:** Cats vs. Dogs ist auf Hugging Face als "unknown" angegeben, Animals-10 als GPL-2.0.
  Die Bilder also nicht einfach weitergeben.

## Starten

```bash
python src/benchmark.py binary_classification --name test --epochs 1 --seeds 0   # Schnelltest
python src/benchmark.py binary_classification --name final                       # 5 Seeds, 20 Epochen
python src/benchmark.py multi_classification --name final
```

Das Gerät (CUDA, MPS oder CPU) wird automatisch gewählt, `--device` erzwingt eines. Bricht ein
Lauf ab, denselben Befehl noch einmal starten: Fertige Seeds werden übersprungen. Für weitere
Seeds denselben Namen benutzen, z. B. `--name final --seeds 5 6`.

## Ergebnisse

Jeder Seed bekommt einen Ordner `runs/<Aufgabe>/<Name>/seed_<Nr>/` mit immer denselben Dateien,
für beide Aufgaben im gleichen Format:

| Datei | Inhalt | Eine Zeile pro |
|---|---|---|
| `iterations.csv` | Trainings-Loss | Iteration (Batch) |
| `epochs.csv` | Trainings- und Validierungs-Loss, Validierungs-Accuracy, Lernrate, Dauer | Epoche |
| `tuning.csv` | alle ausprobierten Parameter von SVM und kNN | Parameterkombination |
| `metrics.csv` | Accuracy, Balanced Accuracy, F1, Precision, Recall, ROC-AUC, Zeiten, Größe | Kopf |
| `predictions.csv` | Label, Vorhersage und ein Score je Klasse (Validierung und Test) | Bild und Kopf |
| `features.npz` | die 128 Features aller Bilder samt Labels | |
| `models/` | `cnn.pt`, `mlp_neu.pt`, `svm.joblib`, `knn.joblib` | |
| `config.json` | Aufgabe, Klassen, Einstellungen, Gerät, Paketversionen, Prüfsumme der Daten | |

- Labels und Vorhersagen sind Nummern. Die Reihenfolge der Klassen steht in `config.json` und
  `src/tasks.py` (Cats vs. Dogs: 0 = Katze, 1 = Hund).
- F1, Precision und Recall sind der Mittelwert über alle Klassen. Balanced Accuracy ist der
  Mittelwert der Trefferquote je Klasse und wichtig bei Animals-10, weil die Klassen
  unterschiedlich groß sind. ROC-AUC ist bei mehr als zwei Klassen der Mittelwert
  „eine Klasse gegen den Rest“.
- Die Spalten `score_<Klasse>` enthalten beim MLP die Wahrscheinlichkeit, beim kNN den Anteil
  der Nachbarn und bei der SVM den Abstand zur Trennfläche.
- Einen Loss-Verlauf gibt es nur für CNN und MLP. SVM und kNN lernen nicht in Iterationen.
- Zeiten gelten nur für den Kopf, gemessen auf einem CPU-Kern.

## Diagramme

Jedes Skript in `plots/` liest einen Lauf beider Aufgaben (`runs/<Aufgabe>/<Lauf>/seed_*/`) und
speichert ein PNG unter `plots/<Lauf>/`. Fehlt eine Aufgabe, zeigt es nur die vorhandene.

```bash
for name in loss validation_curve accuracy difference cost tuning; do python plots/$name.py --run final; done
```

| Skript | Zeigt |
|---|---|
| `loss.py` | Loss-Verlauf von CNN und frisch trainiertem MLP, Training je Iteration, Validierung je Epoche |
| `validation_curve.py` | Validierungs-Accuracy des CNN je Epoche und die beste Epoche je Seed |
| `accuracy.py` | Accuracy und Balanced Accuracy auf den Testdaten je Kopf und Seed |
| `difference.py` | Abstand jedes Kopfs zur Baseline in Prozentpunkten, beide Aufgaben auf derselben Skala |
| `cost.py` | Vorhersagezeit und Speicherbedarf der Köpfe |
| `tuning.py` | Parametersuche von kNN (je k) und SVM (je C und gamma), Bestwert am Rand markiert |

Die dünnen grauen Linien „Raten“ zeigen, was ein Modell ohne Wissen erreicht: Loss ln(Anzahl
Klassen) und Accuracy 1 / Anzahl Klassen.

## Reproduzierbarkeit

Fest sind die Version der Datensätze, die Aufteilung, die Paketversionen und alle Zufallszahlen.
Letztere entstehen immer auf der CPU, dadurch sehen alle Geräte dieselben Bilder in derselben
Reihenfolge. Auf demselben System liefert ein Lauf identische Ergebnisse. Zwischen verschiedenen
GPUs bleiben kleine Abweichungen durch Rundung, deshalb alle Seeds eines Vergleichs auf demselben
Gerät rechnen.
