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

---

**Von:** Gruppe (Lars Görres, Leon Loos, Jannik Jantzon)
**An:** Rosenthal, Susanne <susanne.rosenthal@rh-koeln.de>
**Gesendet:** Dezember 2026, nach der Rückmeldung oben
**Betreff:** AW: Abstimmung des Themas der Gruppenarbeit in Computational Intelligence

Sehr geehrte Frau Rosenthal,
vielen Dank für Ihre Rückmeldung. Es tut uns leid, dass wir jetzt erst antworten, hatten Gruppen intern ein paar Probleme die aber jetzt behoben sind. Wir haben das Thema entsprechend angepasst und würden es so umsetzen:

Thema: Vergleich klassischer Klassifikationsverfahren auf den Merkmalen eines CNN

Aufbau:

Ein CNN mit vier Faltungsblöcken (Convolution und Pooling) wird mit dem üblichen MLP als letzter Schicht trainiert. Dieses Netz dient als Referenz.
Danach frieren wir die Faltungs- und Pooling-Schichten ein. Auf genau denselben Merkmalen trainieren wir anschließend SVM, k-NN und vergleichen sie mit dem MLP.
Die Hyperparameter der Verfahren (z. B. C und gamma bei der SVM, k beim k-NN) wählen wir auf einem eigenen Validierungsdatensatz.

Als Datensätze nutzen wir Hund/Katze(binär) und Animals-10 (nicht binär)

Beide Datensätze sind etwa gleich groß. So lässt sich der binäre Fall direkt mit dem Fall mehrerer Klassen vergleichen.
Zu den hohen Bilddimensionen würden wir zusätzlich die Bildauflösung variieren, z. B. 128 × 128 gegenüber 224 × 224 Pixeln. Wäre das in Ihrem Sinne, oder dachten Sie an einen Datensatz, dessen Bilder grundsätzlich deutlich höher aufgelöst sind?

Als Vergleichskriterien nutzen wir:

Klassifikationsleistung auf den Testdaten (Accuracy, Balanced Accuracy, F1-Score, ROC-AUC)
Trainingszeit, Vorhersagezeit und Speicherbedarf der Verfahren
Entwicklung der Loss-Funktion über die Trainingsiterationen beim CNN

Sofern Sie keine Einwände haben, würden wir mit dieser Ausrichtung beginnen.

Mit freundlichen Grüßen

Lars Görres, Leon Loos, Jannik Jantzon
(Matrikelnummern hier ausgelassen, stehen in der gesendeten Mail)
