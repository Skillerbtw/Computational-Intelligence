# Skills für Coding-Agenten

Ein Skill ist eine Anleitung (`SKILL.md` mit Zusatzdateien), die ein Coding-Agent liest, bevor er
eine passende Aufgabe erledigt. Das Projekt nutzt die öffentlichen Skills unten. Sie liegen nicht
im Repo: Wer mit einem Agenten arbeitet, installiert sie selbst aus der Quelle.

| Skill | Wann laden | Quelle | Lizenz |
|---|---|---|---|
| `python-patterns` | Python schreiben oder prüfen: Idiome, PEP 8, Typen | [affaan-m/ECC](https://github.com/affaan-m/ECC/tree/main/skills/python-patterns) | MIT |
| `pytorch-patterns` | PyTorch: Trainingsschleifen, Modelle, Datenladen, Reproduzierbarkeit | [affaan-m/ECC](https://github.com/affaan-m/ECC/tree/main/skills/pytorch-patterns) | MIT |
| `scikit-learn` | scikit-learn: Klassifikation, Pipelines, Tuning (SVM, kNN) | [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scikit-learn) | BSD-3-Clause |
| `academic-pptx` | PowerPoint- bzw. Keynote-Präsentation planen oder überarbeiten: roter Faden, Folientitel als Aussagesätze, ein Befund pro Folie, kein Füllstoff | [Gabberflast/academic-pptx-skill](https://github.com/Gabberflast/academic-pptx-skill/tree/9f2b703ffe8d1449851617665ab1ffb3516d54ac), Stand `9f2b703` | MIT (Lizenzdatei im Repo) |

Für die Präsentation gilt nur der Teil von `academic-pptx` zu Inhalt und Aufbau. Das Design
kommt aus der Vorlage `util/PPT-Master.key` (siehe `AGENTS.md`, Konventionen). Für das Erzeugen
einer `.pptx`-Datei verweist der Skill auf den pptx-Skill von Anthropic. Die Vorlage ist aber
eine Keynote-Datei, gebaut wird also in der Vorlage.

## Installieren

Den Ordner des Skills (mit der `SKILL.md` darin) ins Projekt kopieren oder verlinken:

- Claude Code: `.claude/skills/<skill>/`
- Codex: `.agents/skills/<skill>/`

Beide Ordner stehen in `.gitignore` und kommen nicht ins Repo.

## Vorrang

Regeln in `AGENTS.md` und `docs/` gehen den Skills vor. Widerspricht ein Skill dem Projekt, gilt
das Projekt.
