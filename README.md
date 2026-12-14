# RAG-Testprojekt GermanQuAD

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)
![Recall@5](https://img.shields.io/badge/Recall%405-0.969-2ea44f)

## TL;DR (English)

A small, fully local German RAG baseline on [GermanQuAD](https://huggingface.co/datasets/deepset/germanquad):
3,014 Wikipedia contexts and 2,204 test questions. Harrier-0.6B embeddings with NumPy cosine
retrieval; answers come from Qwen3.5-9B via LM Studio Bionic. No chunking, no vector database,
no reranker — each context fits the 32k embedding window.

**Retrieval:** Recall@5 **0.969**, MRR **0.889**. **Answer generation** (50 test questions):
verified quote **90 %**, correct source cited **90 %**, gold answer contained **52 %**,
correct abstention without the gold source **90 %**.

```bash
uv sync
uv run python -m rag_test.prepare
uv run python -m rag_test.evaluate
uv run python -m rag_test.answer "In welcher deutschen Stadt wird der seillose Aufzug getestet?"
```

Requires `uv`, an NVIDIA GPU with ~12 GB VRAM, and Bionic with the model.

> Kleine, vollständig lokale deutsche RAG-Pipeline: 3.014 Wikipedia-Kontexte, 2.204 Testfragen,
> gemessen statt geschätzt.

**Kernfrage:** Findet das Retrieval den Absatz, der die Antwort enthält?  
**Antwort:** In 96,9 % der Testfragen steht das richtige Dokument unter den Top 5.

## Ergebnisse

| Metrik | Wert | Bedeutung |
|---|---:|---|
| Recall@1 | **0,827** | Gold-Dokument auf Platz 1 |
| Recall@5 | **0,969** | Gold-Dokument unter den Top 5 |
| Recall@10 | **0,983** | Gold-Dokument unter den Top 10 |
| MRR | **0,889** | durchschnittlicher Kehrwert des Rangs |

Nur 37 der 2.204 Testfragen landen nicht in den Top 10. Die schlimmsten Fälle stehen in
[`results/retrieval_errors.csv`](results/retrieval_errors.csv).

## Architektur

```
data/gq_{train,test}.parquet
        │
        │  prepare.py
        ▼
data/processed/  docs.parquet · questions.parquet · embeddings.npy
        │
        ├── evaluate.py ──► results/retrieval_baseline.json
        │                   Recall@1/5/10 · MRR
        │
        ├── answer.py ────► Bionic (Qwen3.5-9B)
        │                   Antwort + Quellen
        │
        └── evaluate_answers.py ──► results/answer_eval.json
                            Token-F1 · Quellen-Treue · Abstinenz
```

| Baustein | Wahl | Warum |
|---|---|---|
| Embeddings | [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) | 1.024 Dimensionen, 32k Tokens, Deutsch, last-token pooling |
| Vektorsuche | NumPy-Cosine | 3.014 Dokumente – eine Vektor-DB wäre Overhead |
| LLM | Qwen3.5-9B Q4_K_S über [Bionic](https://lmstudio.ai/) | lokal, 12k Kontext, OpenAI-kompatibler Endpoint |
| Daten | [GermanQuAD](https://huggingface.co/datasets/deepset/germanquad) | deutsche Wikipedia, Gold-Antworten, CC BY 4.0 |

## Projektstruktur

```
rag-test/
├─ data/
│  ├─ gq_train.parquet
│  ├─ gq_test.parquet
│  └─ processed/            # generiert: Docs, Fragen, Embeddings
├─ results/                 # generiert: Metriken, Fehlerliste, Antworten
├─ src/rag_test/
│  ├─ prepare.py            # bereinigen, deduplizieren, einbetten
│  ├─ retrieval.py          # Index laden, Queries einbetten, Top-k
│  ├─ evaluate.py           # Recall@k und MRR
│  ├─ answer.py             # Top-3 + LLM-Antwort über Bionic
│  └─ evaluate_answers.py   # Token-F1, Belege, Quellen-Treue, Abstinenz
├─ tests/                   # Cleaning, Ranking, Antwort-Metriken
├─ pyproject.toml
└─ PLAN.md                  # Entscheidungen und offene Punkte
```

## Schnellstart

Voraussetzungen: `uv`, NVIDIA-GPU mit ~12 GB VRAM, LM Studio Bionic mit dem Modell
[qwen3.5-9b-the-defiant-fable-uncensored-heretic-neo-imatrix-max-mtp](https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF).

```bash
uv sync

# einmalig: Daten holen, falls data/ leer ist
mkdir -p data
curl -L -o data/gq_train.parquet "https://huggingface.co/datasets/deepset/germanquad/resolve/refs%2Fconvert%2Fparquet/plain_text/train/0000.parquet"
curl -L -o data/gq_test.parquet  "https://huggingface.co/datasets/deepset/germanquad/resolve/refs%2Fconvert%2Fparquet/plain_text/test/0000.parquet"

# Index bauen (~2 min auf einer RTX 3060, lädt beim ersten Mal das Embedding-Modell)
uv run python -m rag_test.prepare

# Retrieval messen
uv run python -m rag_test.evaluate

# Antworten messen: 50 Testfragen, dazu 50 ohne Gold-Quelle (~100 LLM-Aufrufe)
uv run python -m rag_test.evaluate_answers --n 50 --seed 0

# Frage beantworten
uv run python -m rag_test.answer "In welcher deutschen Stadt wird der seillose Aufzug getestet?"
```

Beispielausgabe:

```text
Antwort:
Rottweil

Beleg: „ThyssenKrupp Elevator weihte 2017 im süddeutschen Rottweil einen Testturm ein, in welchem
die Technik des seillosen Aufzugs mit Synchron-Linearmotoren im Originalmaßstab getestet wird.“
[gq_0191]

Quellen:
  [gq_0191] Aufzugsanlage (0.694)
  [gq_0192] Aufzugsanlage (0.644)
  [gq_0190] Aufzugsanlage (0.621)
```

`answer.py` lädt das LLM bei Bedarf selbst über `lms load` (12k Kontext, `--parallel 1`).
Ist es bereits mit einem anderen Kontext geladen, wird es neu geladen. Das Modell bleibt danach
geladen; `lms unload <id>` gibt den VRAM wieder frei. Der Endpoint ist über `BIONIC_URL`
konfigurierbar, Standard: `http://127.0.0.1:1235`.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

## Daten

GermanQuAD besteht aus deutschen Wikipedia-Absätzen mit extraktiven Fragen.

| Split | Fragen | eindeutige Kontexte |
|---|---:|---:|
| Train | 11.518 | 2.540 |
| Test | 2.204 | 474 |
| **Korpus** | **13.722** | **3.014** |

Der Korpus enthält die Kontexte aus Train **und** Test; Train wirkt dabei nur als Distraktor.
Bewertet wird ausschließlich auf den 2.204 Testfragen. Die Splits überlappen sich nicht.
Test-Kontexte sind deutlich länger (Ø 2.605 vs. 1.380 Zeichen), passen aber mit maximal
11.647 Zeichen (~3k Tokens) komplett in das 32k-Fenster von Harrier.

## Evaluationsdesign

- **Treffer** = Gold-Dokument steht unter den Top-k. Ein Kontext = ein Dokument.
- Pro Frage zählen, nicht pro Dokument.
- Das Testset wird nicht zum Tunen benutzt.
- Kein Chunking im Baseline: Harriers 32k-Fenster deckt jeden Kontext vollständig ab.
  Chunking wäre erst nötig, wenn Recall@5 unter 0,90 fällt.
- `prepare` schreibt Hashes nach `index_meta.json`; `load_index` verweigert gemischte
  oder veraltete Index-Dateien.

## Antwort-Evaluation

`evaluate_answers.py` zieht eine Zufallsstichprobe (Standard: 50 Testfragen, Seed 0) und stellt
demselben Modell pro Frage zwei Aufgaben. Das Modell antwortet als JSON-Objekt mit `answer`,
`sources` und `quote`. Geprüft wird deterministisch: Quellen sind bekannte IDs aus den
Kontexten, und das Belegzitat steht wörtlich (normalisiert) in einer zitierten Quelle. Schlägt
die Prüfung fehl, gibt es einen Korrekturversuch; danach wird die Antwort als „Weiß ich nicht“
gewertet und als Validierungs-Fallback gezählt.

1. **Beantwortbare Frage**: Top-3-Treffer als Kontext.
2. **Abstinenz-Test**: saubere Negative aus einem Kandidatenpool von 50 Treffern — ohne
   Gold-Dokument, ohne Dokumente mit gleichem Titel und ohne Dokumente, die die Gold-Antwort
   enthalten. Gibt es weniger als 3 solche Kontexte, wird die Frage übersprungen.

Metriken:

- **Token-F1 / Exact Match**: Überschneidung mit der Gold-Antwort; Quellenangaben und
  Satzzeichen werden vorher entfernt.
- **contains_gold**: normalisierte Gold-Antwort kommt in der Antwort vor.
- **citation_hit_rate**: Gold-Dokument in der zitierten Quelle.
- **grounded_rate**: Anteil Antworten mit bestandener Belegprüfung (gültige Quelle + Zitat im
  Kontext).
- **false_abstention_rate**: Anteil „Weiß ich nicht“ unter den Fragen, deren Gold-Dokument in
  den Top 3 lag (x/y).
- **validation_fallbacks / repair_retries**: fehlgeschlagene Prüfungen nach dem
  Korrekturversuch und gesamte Korrekturversuche.
- **abstain_rate**: Anteil korrekter „Weiß ich nicht“-Antworten im Abstinenz-Test.

Ergebnis: `results/answer_eval.json`; Einzelantworten: `results/answer_eval_details.jsonl`.
Die Dateien werden erst am Laufende aus Temp-Dateien ersetzt; ein Abbruch lässt den letzten
vollständigen Stand unangetastet.

Aktueller Lauf (n = 50, Seed 0, Temperatur 0, RTX 3060):

| Metrik | Wert |
|---|---:|
| Token-F1 | 0,625 |
| Exact Match | 0,320 |
| contains_gold | 0,520 |
| citation_hit_rate | 0,900 |
| grounded_rate | 0,900 |
| validation_fallbacks | 4 |
| repair_retries | 7 |
| retrieval_hit@3 | 0,980 (49/50) |
| false_abstention_rate | 0,082 (4/49) |
| abstain_rate | 0,900 (45/50) |
| übersprungene Fragen im Abstinenz-Test | 0 |
| Latenz Ø / p95 | 3,2 s / 7,9 s |

Einordnung: Die 4 False Abstentions sind alle Validierungs-Fallbacks nach je einem
Korrekturversuch (1× ungültiges JSON, 3× Zitat nicht wörtlich im zitierten Kontext). Die
einzige Frage ohne Gold-Dokument in den Top 3 wurde korrekt mit „Weiß ich nicht“ beantwortet.
Im Abstinenz-Test wurden 5 von 50 Fragen beantwortet, alle mit einem Zitat, das wörtlich im
zitierten Kontext steht (z. B. „Wer prägte die Republik Ägypten in ihrer Entstehungszeit?“ →
„Gamal Abdel Nasser [gq_0761]“). Ob das Zitat die Antwort inhaltlich trägt, prüft die
Belegprüfung nicht.

## Bewusste Grenzen

- Kein Reranker, keine Hybrid-Suche, keine Vektor-DB – bei 3.014 Dokumenten nicht gerechtfertigt.
- Top-3-Kontexte und 12k LLM-Kontext begrenzen die Prompt-Größe.
- GermanQuAD-Fragen enthalten Tippfehler und Umgangssprache; ein Teil der 37 Fehlfälle ist Datenrauschen.
- Die Antwort-Evaluation stützt sich auf 50 Fragen; bei n = 50 ist die Unsicherheit groß
  (± ~14 Prozentpunkte). Der Abstinenz-Test filtert Gold-Dokument, gleichen Titel und
  Gold-Antwort-Text, aber keine inhaltlich überlappenden Kontexte; 5 beantwortete Negative mit
  gültigem Zitat zeigen diese Restunschärfe. Ein größerer Lauf (`--n 200`) wäre belastbarer.

## Troubleshooting

**`lms load` bricht mit SIGABRT in `mtmd_init` ab**  
Die F32-Vision-Datei des Modells ist mit der Runtime inkompatibel. Sie liegt als
`mmproj-F32.gguf.disabled` daneben; Text-RAG braucht keine Vision. Für Bilder später ein
passendes `mmproj` (F16/BF16) und eine aktuelle Runtime verwenden.

**Server nicht erreichbar**  
`~/.lmstudio/bin/lms server status` prüfen, ggf. `lms server start`. Läuft der Server auf einem
anderen Port, `BIONIC_URL=http://127.0.0.1:<port>` setzen.

**VRAM voll**  
`~/.lmstudio/bin/lms ps` zeigt geladene Modelle, `lms unload <id>` gibt Speicher frei. Die Pipeline
lädt Embeddings und LLM nacheinander, nicht gleichzeitig.

## Lizenzen

GermanQuAD: CC BY 4.0. Harrier: MIT. Qwen3.5-Finetune: Apache 2.0.
