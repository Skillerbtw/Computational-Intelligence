"""Die Aufgaben: Jede legt nur ihren Datensatz und ihre Ausgabe-Klassen fest.

Alles andere (Aufbereitung, Training, Köpfe, Auswertung) ist für alle Aufgaben gleich und
steht in benchmark.py bzw. heads.py.
"""


class Task:
    """Was eine Aufgabe festlegen muss."""

    dataset: str  # Name auf Hugging Face
    revision: str  # feste Version der Daten, damit Läufe reproduzierbar bleiben
    label_column: str  # Spalte mit der Klasse
    classes: tuple[str, ...]  # Ausgabe: ein Ausgabe-Neuron pro Klasse, in dieser Reihenfolge


class BinaryClassification(Task):
    """Zwei Klassen: Katze oder Hund (23.410 Fotos)."""

    dataset = "microsoft/cats_vs_dogs"
    revision = "b5ae3589204019bc2cc97e99e4914a54589333ef"
    label_column = "labels"
    classes = ("cat", "dog")


class MultiClassification(Task):
    """Zehn Tierarten (23.554 Fotos, Labels von Menschen nachgeprüft)."""

    dataset = "Rapidata/Animals-10"
    revision = "6f5ed536105b1cc2492e113f34983ee4ef6fb9a5"
    label_column = "label"
    classes = (
        "Butterfly",
        "Cat",
        "Chicken",
        "Cow",
        "Dog",
        "Elephant",
        "Horse",
        "Sheep",
        "Spider",
        "Squirrel",
    )


TASKS: dict[str, type[Task]] = {
    "binary_classification": BinaryClassification,
    "multi_classification": MultiClassification,
}
