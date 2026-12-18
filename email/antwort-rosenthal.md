# Antwort an Frau Rosenthal (Entwurf, nicht gesendet)

**An:** Rosenthal, Susanne <susanne.rosenthal@rh-koeln.de>
**Betreff:** AW: Abstimmung des Themas der Gruppenarbeit in Computational Intelligence

---

Sehr geehrte Frau Rosenthal,

vielen Dank für Ihre Rückmeldung und die Anregungen. Wir haben das Thema entsprechend angepasst und würden es so umsetzen:

**Thema:** Vergleich klassischer Klassifikationsverfahren auf den Merkmalen eines CNN

**Aufbau**

1. Ein CNN mit vier Faltungsblöcken (Convolution und Pooling) wird mit dem üblichen MLP als letzter Schicht trainiert. Dieses Netz dient als Referenz.
2. Danach frieren wir die Faltungs- und Pooling-Schichten ein. Auf genau denselben Merkmalen trainieren wir anschließend SVM, k-NN und Random Forest und vergleichen sie mit dem MLP.
3. Die Hyperparameter der Verfahren (z. B. C und gamma bei der SVM, k beim k-NN) wählen wir auf einem eigenen Validierungsdatensatz. Die Testdaten bleiben für die abschließende Bewertung.

**Datensätze**

- Hund/Katze (binär, rund 23.000 Bilder)
- Animals-10 (10 Tierklassen, rund 23.500 Bilder)

Beide Datensätze sind etwa gleich groß. So lässt sich der binäre Fall direkt mit dem Fall mehrerer Klassen vergleichen.

Zu den hohen Bilddimensionen würden wir zusätzlich die Bildauflösung variieren, z. B. 128 × 128 gegenüber 224 × 224 Pixeln. Wäre das in Ihrem Sinne, oder dachten Sie an einen Datensatz, dessen Bilder grundsätzlich deutlich höher aufgelöst sind?

**Vergleichskriterien**

- Klassifikationsleistung auf den Testdaten (Accuracy, Balanced Accuracy, F1-Score, ROC-AUC)
- Trainingszeit, Vorhersagezeit und Speicherbedarf der Verfahren
- Entwicklung der Loss-Funktion über die Trainingsiterationen beim CNN

Jeder Versuch wird mit fünf verschiedenen Zufallsstartwerten wiederholt, damit wir neben dem Mittelwert auch die Streuung angeben können.

Sofern Sie keine Einwände haben, würden wir mit dieser Ausrichtung beginnen.

Mit freundlichen Grüßen

[Name]
