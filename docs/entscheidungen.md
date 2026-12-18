# Entscheidungslog

Neueste oben. Alte Zeilen bleiben stehen; wird eine Entscheidung gekippt, kommt eine neue Zeile dazu.

| Datum | Entscheidung | Grund | Verworfen |
|---|---|---|---|
| 2026-12-18 | Precision und Recall als Mittel über alle Klassen, dazu `balanced_accuracy`. ROC-AUC bei mehr als zwei Klassen als Mittel „eine Klasse gegen den Rest“. `tn`/`fp`/`fn`/`tp` entfallen. | Gleiche Metriken für beide Aufgaben. Animals-10 ist ungleich verteilt (Hund 4.811, Elefant 1.037 Bilder). Die Konfusionsmatrix lässt sich jederzeit aus `predictions.csv` berechnen. | Precision und Recall nur für „Hund“ als positive Klasse (passt nicht zu 10 Klassen) |
| 2026-12-18 | Zweite Aufgabe `multi_classification` mit `Rapidata/Animals-10` (10 Tierarten, 23.554 Bilder, Revision `6f5ed53`) | Fast genau so groß wie Cats vs. Dogs (23.410), Fotos bis 300 px, also gut auf 128×128 zu bringen. Labels von Menschen nachgeprüft. Katze und Hund sind auch dabei. | `dgrnd4/animals-10` (dieselben Fotos, aber ungeprüft, Lizenz unklar), `frgfm/imagenette` (nur etwa 13.000 Bilder), Intel Image Classification (nur 6 Klassen, Landschaften) |
| 2026-12-18 | Aufgaben als Klassen in `src/tasks.py`, die nur Datensatz, Revision, Label-Spalte und Klassen festlegen. Start mit `python src/benchmark.py binary_classification` bzw. `multi_classification`. | Vorgabe: In den Klassen nur Datensatz und Ausgabe, alles andere bleibt gemeinsam in `benchmark.py` und `heads.py`. | eigene Skripte je Aufgabe (doppelter Code) |
| 2026-12-18 | Code nach `src/`, alte Läufe (`runs/`, `results/`), Diagramme und das Zip entfernt | Neue Läufe kommen mit dem umgebauten Code. Im Root nur noch Doku und Konfiguration. | – |
