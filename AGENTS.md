# Hinweise für Coding-Agenten

Benchmark: CNN mit MLP-Kopf (Baseline) gegen dieselben Faltungs-Kernel mit SVM bzw. kNN als Kopf,
einmal binär (`microsoft/cats_vs_dogs`) und einmal mit 10 Klassen (`Rapidata/Animals-10`).
Bedienung und Dateiformate: `README.md`. Stand und nächster Schritt: `docs/roadmap.md`.

Persönliche Zusatzregeln einzelner Mitglieder stehen in `AGENTS.local.md` (in `.gitignore`,
nicht im Repo). Gibt es die Datei, gilt sie zusätzlich: @AGENTS.local.md

## Konventionen
- `src/tasks.py` legt je Aufgabe nur Datensatz, Revision, Label-Spalte und Klassen fest.
  `src/heads.py` enthält nur die austauschbare Ebene (MLP, SVM, kNN). Alles andere steht in
  `src/benchmark.py` und gilt für alle Aufgaben gleich.
- `src/benchmark.py` muss portabel bleiben (CUDA, MPS, CPU; Installation per `venv` + `requirements.txt`).
- Reproduzierbarkeit: Zufallszahlen nur auf der CPU erzeugen, Datensatz-Revision gepinnt.
- Fertige Läufe in `runs/<Aufgabe>/<Name>/` nicht verändern, nur auswerten.
- Code-Bezeichner englisch, Kommentare und Ausgaben deutsch, `ruff` mit Zeilenlänge 100.

## Ablage
- Root: nur `README.md`, `AGENTS.md`, `CLAUDE.md` und Konfiguration (`pyproject.toml`,
  `requirements.txt`, `uv.lock`, `.gitignore`). `CLAUDE.md` enthält nur `@AGENTS.md`, damit
  alle Agenten dieselben Regeln lesen.
- Code in `src/`, Diagramm-Skripte in `plots/`, Präsentationsvorlage in `util/`.
- E-Mails zur Gruppenarbeit (Abstimmung mit der Dozentin) in `email/`.
- Doku in `docs/`: Stand, nächster Schritt und offene Punkte in `docs/roadmap.md`, Entscheidungen
  mit Grund in `docs/entscheidungen.md` (neueste oben, nur ergänzen).
- Keine Berichte, Notizen oder Kopien als eigene Datei (`SUMMARY.md`, `_v2`, `_old`).
  Git ist die Historie.
- Daten (`data/`) und Läufe (`runs/`) kommen nicht ins Repo. `src/benchmark.py` erzeugt sie neu.

## Doku-Karte

| Datei | Inhalt | Nachziehen, wenn |
|---|---|---|
| [docs/roadmap.md](docs/roadmap.md) | Stand, nächster Schritt, offene Punkte | nach jedem Arbeitsschritt |
| [docs/entscheidungen.md](docs/entscheidungen.md) | Entscheidungen mit Grund | eine Entscheidung fällt (Datensatz, Metrik, Struktur) |
| [README.md](README.md) | Einrichten, Datensätze, Starten, Exportformat | Befehle, Aufgaben oder Exportdateien ändern sich |
