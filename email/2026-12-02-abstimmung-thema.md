# Abstimmung des Themas der Gruppenarbeit in Computational Intelligence

Verlauf, älteste Nachricht zuerst.

---

**Von:** Lars Görres <lars.goerres@rh-campus.de>
**An:** Rosenthal, Susanne <susanne.rosenthal@rh-koeln.de>
**Gesendet:** Mittwoch, 2. Dezember 2026 11:10
**Betreff:** Abstimmung des Themas der Gruppenarbeit in Computational Intelligence

Sehr geehrte Frau Rosenthal,

im Rahmen der Gruppenarbeit im Modul Computational Intelligence haben wir uns zu dritt für folgendes Thema entschieden: Vergleich von Convolutional Neural Networks (CNN) und Multilayer Perceptrons (MLP) anhand der Klassifikation von Hunde- und Katzenbildern.

Dabei möchten wir die beiden neuronalen Netzarchitekturen implementieren, trainieren und hinsichtlich folgender Aspekte vergleichen:

- Trainingszeit
- Entwicklung der Loss-Funktion über die Trainingsiterationen
- Abschließende Evaluation der Klassifikationsleistung

Vor Beginn der Umsetzung würden wir gerne mit Ihnen abstimmen, ob das Thema an sich und der Umfang für die Gruppenarbeit ausreichend ist oder ob wir weitere Aspekte in unsere Untersuchung aufnehmen sollten.

Vielen Dank im Voraus für Ihre Rückmeldung.

Mit freundlichen Grüßen

Lars Görres

---

**Von:** Susanne Rosenthal
**An:** Lars Görres
**Betreff:** AW: Abstimmung des Themas der Gruppenarbeit in Computational Intelligence

Hallo Herr Görres,

wie heute besprochen hier meine Anmerkungen:
Ihr Grundproblem der Klassifikation mit Bilddaten mittels CNN ist generell Standard und realisierbar. Jedoch macht der Vergleich mit einem MLP keinen Sinn, da traditionell der letzte Schritt ein MLP ist.
Was jedoch sehr gut machbar ist, ist nach dem Convolution Layer und dem Pool weitere bekannte Klassifikationsverfahren zu testen, d.h. Random Forest, K-NN, SVM, etc. Die Verfahren kann man gut gegeneinander testen.
Interessant wäre auch ein Vergleich zwischen Datensätzen mit hohen Bilddimensionen und auch Klassen (Hund-Katze wäre binär)

Viele Grüße
Susanne Rosenthal
