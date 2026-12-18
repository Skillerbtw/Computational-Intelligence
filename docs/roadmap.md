# Roadmap

## Nächster Schritt

Finale Läufe für beide Aufgaben starten, am besten auf demselben Rechner:
`python src/benchmark.py binary_classification --name final` und
`python src/benchmark.py multi_classification --name final`. Danach die Diagramme zeichnen
(Befehl in der README unter „Diagramme“) und auswerten. Die Antwort der Dozentin zur
Bildauflösung steht noch aus.

## Ziel

Benchmark: CNN mit MLP-Kopf (Baseline) gegen dieselben Faltungs-Kernel mit SVM bzw. kNN als
Kopf, ausgerichtet nach der Rückmeldung der Dozentin.
Verglichen wird, wie sich der Abstand zwischen den Köpfen von zwei Klassen (Katze, Hund) auf
zehn Klassen (Animals-10) verändert. Erfolg: Für jede Aufgabe liegen 5 Seeds im gleichen
Exportformat vor, und die Diagramme zeigen den Vergleich samt Loss-Verlauf.

## Aufgaben

Stand: offen · in Arbeit · fertig. Wer: Name eintragen, sobald jemand die Aufgabe übernimmt.

| Aufgabe | Ergebnis | Wer | Stand |
|---|---|---|---|
| Finaler Lauf `binary_classification` | `runs/binary_classification/final/seed_0..4/` | | offen |
| Finaler Lauf `multi_classification` | `runs/multi_classification/final/seed_0..4/` | | offen |
| Diagramme auf `runs/<Aufgabe>/<Name>/seed_*/` umstellen, Loss-Verläufe als Vergleich, binär gegen mehrklassig | 6 Skripte in `plots/` | | fertig |
| Diagramme des finalen Laufs zeichnen und auswerten | PNGs in `plots/final/` | | offen |
| Antwort an die Dozentin senden (Ausrichtung, Rückfrage zur Bildauflösung) | Verlauf in `email/` | | fertig |
| Bildauflösung als Einstellung, z. B. 128 und 224 Pixel, falls die Dozentin zustimmt | `src/benchmark.py` | | offen |

## Offene Punkte

- Im alten Lauf lag der beste Wert teils am Rand des Suchbereichs (SVM C=1000, kNN k=101).
  Bei den neuen Läufen mit `plots/tuning.py` prüfen und das Raster eventuell erweitern.
- Noch nicht auf einem echten NVIDIA-System getestet.

## Fertig

- 2026-12-18 Antwort an die Dozentin gesendet: SVM und k-NN auf den CNN-Merkmalen, binär gegen 10 Klassen, Rückfrage zur Bildauflösung
- 2026-12-18 Diagramme auf das neue Format umgestellt, dazu Loss-Verlauf (`loss.py`) und Parametersuche (`tuning.py`)
- 2026-12-18 Ordner aufgeräumt, Code nach `src/`, Aufgaben `binary_classification` und `multi_classification` (Animals-10)
- 2026-12-17 Erster finaler Lauf Cats vs. Dogs mit 5 Seeds (Test-Accuracy: Baseline 92,2 %, SVM 92,1 %, frischer MLP 92,2 %, kNN 91,2 %). Entfernt, wird mit dem neuen Code wiederholt.
