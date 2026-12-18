# Hinweise für Coding-Agenten

Benchmark: CNN mit MLP-Kopf (Baseline) gegen dieselben Faltungs-Kernel mit SVM bzw. kNN als Kopf,
einmal binär (`microsoft/cats_vs_dogs`) und einmal mit 10 Klassen (`Rapidata/Animals-10`).
Bedienung und Dateiformate: `README.md`. Stand und nächster Schritt: `docs/roadmap.md`.

Persönliche Zusatzregeln einzelner Mitglieder stehen in `AGENTS.local.md` (in `.gitignore`,
nicht im Repo). Gibt es die Datei, gilt sie zusätzlich: @AGENTS.local.md

Öffentliche Skills, die Agenten für dieses Projekt laden, mit Quelle: `docs/skills.md`.

## Konventionen
- `src/tasks.py` legt je Aufgabe nur Datensatz, Revision, Label-Spalte und Klassen fest.
  `src/heads.py` enthält nur die austauschbare Ebene (MLP, SVM, kNN). Alles andere steht in
  `src/benchmark.py` und gilt für alle Aufgaben gleich.
- `src/benchmark.py` muss portabel bleiben (CUDA, MPS, CPU; Installation per `venv` + `requirements.txt`).
- Reproduzierbarkeit: Zufallszahlen nur auf der CPU erzeugen, Datensatz-Revision gepinnt.
- Fertige Läufe in `runs/<Aufgabe>/<Name>/` nicht verändern, nur auswerten.
- Code-Bezeichner englisch, Kommentare und Ausgaben deutsch, `ruff` mit Zeilenlänge 100.
- Präsentation: Das Design kommt nur aus der Vorlage `util/PPT-Master.key` (Layouts, Farben,
  Schriften). Inhalt und Aufbau nach dem Skill `academic-pptx`. Dessen Farb-, Schrift- und
  Layoutvorgaben gelten hier nicht.

## Ablage
Jede Datei hat genau einen Ort. Was nirgends hinpasst, erst fragen.

- Root: nur `README.md`, `AGENTS.md`, `CLAUDE.md` und Konfiguration (`pyproject.toml`,
  `requirements.txt`, `uv.lock`, `.gitignore`). `CLAUDE.md` enthält nur `@AGENTS.md`, damit
  alle Agenten dieselben Regeln lesen.
- Code in `src/`, Diagramm-Skripte in `plots/`, Präsentationsvorlage in `util/`.
- E-Mails zur Gruppenarbeit (Abstimmung mit der Dozentin) in `email/`.
- Doku in `docs/`: Stand, nächster Schritt und offene Punkte in `docs/roadmap.md`, Entscheidungen
  mit Grund in `docs/entscheidungen.md` (neueste oben, nur ergänzen). Pläne in
  `docs/plaene/<thema>.md` (nach Umsetzung auflösen), Anleitungen in `docs/anleitungen/<thema>.md`.
- Vor jeder neuen Markdown-Datei prüfen, ob es schon eine zum Thema gibt, und dort ergänzen.
  Neue Dateien in `docs/` in die Doku-Karte unten eintragen.
- Keine Berichte, Notizen oder Kopien als eigene Datei (`SUMMARY.md`, `_v2`, `_old`).
  Git ist die Historie.
- Wegwerf-Skripte und Zwischenstände nie ins Projekt. Wiederverwendbare Skripte nach `scripts/`,
  die erste Zeile sagt, was sie tun.
- Doku-Dateien: klein, mit Bindestrichen, deutsch, ohne Umlaute.
- Verschieben, Zusammenlegen oder Löschen nur als eigener Schritt mit Zustimmung, mit `git mv` und
  Eintrag im Entscheidungslog. Offene Änderungen anderer nie überschreiben.
- Daten (`data/`) und Läufe (`runs/`) kommen nicht ins Repo. `src/benchmark.py` erzeugt sie neu.

## Doku-Karte

| Datei | Inhalt | Nachziehen, wenn |
|---|---|---|
| [docs/roadmap.md](docs/roadmap.md) | Stand, nächster Schritt, offene Punkte | nach jedem Arbeitsschritt |
| [docs/entscheidungen.md](docs/entscheidungen.md) | Entscheidungen mit Grund | eine Entscheidung fällt (Datensatz, Metrik, Struktur) |
| [docs/skills.md](docs/skills.md) | Öffentliche Skills für Agenten: wann laden, Quelle, Installation | ein Skill kommt dazu, fällt weg oder ändert die Quelle |
| [README.md](README.md) | Einrichten, Datensätze, Starten, Exportformat | Befehle, Aufgaben oder Exportdateien ändern sich |
