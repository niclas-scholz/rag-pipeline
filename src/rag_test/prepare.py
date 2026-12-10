"""GermanQuAD aufbereiten: Kontexte bereinigen, deduplizieren, einbetten, Index speichern."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from rag_test.retrieval import (
    MODEL_NAME,
    QUERY_PROMPT,
    docs_fingerprint,
    embeddings_fingerprint,
    load_model,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "processed"

EMBEDDING_DIM = 1024
BATCH_SIZE = 16

_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
_WHITESPACE = re.compile(r"\s+")


def clean_context(raw: str) -> tuple[str, str]:
    """Erste Zeile als Titel abtrennen, Wiki-Überschriften und Whitespace glätten."""
    lines = raw.replace("\r\n", "\n").split("\n")
    title = ""
    if lines and not lines[0].startswith("=") and " " not in lines[0].strip():
        title = _WHITESPACE.sub(" ", lines.pop(0).replace("_", " ").strip())
    body = _HEADING.sub(r"\1.", "\n".join(lines))
    body = _WHITESPACE.sub(" ", body).strip()
    return title, body


def load_documents() -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        df = pd.read_parquet(DATA_DIR / f"gq_{split}.parquet", columns=["context"])
        df["split"] = split
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    split_by_context = combined.groupby("context")["split"].apply(
        lambda s: "+".join(sorted(set(s)))
    )
    docs = (
        combined.drop_duplicates("context")
        .sort_values("context")
        .reset_index(drop=True)
    )
    docs["doc_id"] = [f"gq_{i:04d}" for i in range(len(docs))]
    docs["split"] = docs["context"].map(split_by_context)

    cleaned = docs["context"].map(clean_context)
    docs["title"] = [title for title, _ in cleaned]
    docs["text"] = [f"{title}. {body}" if title else body for title, body in cleaned]
    docs = docs.rename(columns={"context": "raw_context"})
    return docs[["doc_id", "split", "title", "text", "raw_context"]]


def load_questions(docs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        df = pd.read_parquet(DATA_DIR / f"gq_{split}.parquet")
        df["split"] = split
        frames.append(df)
    questions = pd.concat(frames, ignore_index=True)
    questions["qid"] = [
        f"{split}_{i:05d}"
        for split, i in zip(questions["split"], questions.groupby("split").cumcount())
    ]

    answers = questions["answers"]
    assert answers.map(lambda a: len(a["text"])).ge(1).all(), "Frage ohne Antwort"
    questions["answer_text"] = answers.map(lambda a: a["text"][0])
    questions["answer_start"] = answers.map(lambda a: int(a["answer_start"][0]))

    doc_ids = dict(zip(docs["raw_context"], docs["doc_id"]))
    questions["doc_id"] = questions["context"].map(doc_ids)
    assert questions["doc_id"].notna().all(), "Frage ohne passendes Dokument"

    return questions[
        ["qid", "split", "doc_id", "question", "answer_text", "answer_start"]
    ]


def embed_documents(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    # bf16 normalisiert nur auf ~1e-3 genau; für Cosine exakt nachziehen.
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def sanity_check(
    model: SentenceTransformer,
    docs: pd.DataFrame,
    questions: pd.DataFrame,
    embeddings: np.ndarray,
) -> None:
    """Drei Train-Fragen prüfen und bei zu wenigen Treffern abbrechen."""
    sample = questions[questions["split"] == "train"].sample(3, random_state=0)
    query_embeddings = model.encode(
        sample["question"].tolist(),
        prompt_name=QUERY_PROMPT,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    top5 = np.argsort(-(query_embeddings @ embeddings.T), axis=1)[:, :5]
    doc_ids = docs["doc_id"].to_numpy()
    hits = 0
    for (_, row), indices in zip(sample.iterrows(), top5):
        hit = row["doc_id"] in doc_ids[indices]
        hits += int(hit)
        print(
            f"{'HIT ' if hit else 'MISS'} {row['question'][:60]!r} "
            f"-> {doc_ids[indices[0]]} (gold {row['doc_id']})"
        )
    if hits < 2:
        raise SystemExit(
            f"Sanity-Check fehlgeschlagen: nur {hits}/3 Treffer. Index nicht geschrieben."
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_documents()
    questions = load_questions(docs)
    print(f"{len(docs)} Dokumente, {len(questions)} Fragen")
    print(docs["split"].value_counts().to_string())

    model = load_model()
    embeddings = embed_documents(model, docs["text"].tolist())

    assert len(docs) == docs["doc_id"].nunique()
    assert (docs["text"].str.len() > 0).all()
    assert embeddings.shape == (len(docs), EMBEDDING_DIM), embeddings.shape
    assert np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)

    sanity_check(model, docs, questions, embeddings)

    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        "embedding_model": MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "documents": len(docs),
        "questions": len(questions),
        "query_prompt": QUERY_PROMPT,
        "document_prompt": None,
        "normalized": True,
        "dtype": str(embeddings.dtype),
        "docs_sha256": docs_fingerprint(docs),
        "embeddings_sha256": embeddings_fingerprint(embeddings),
    }

    tmp_docs = OUT_DIR / "docs.parquet.tmp"
    tmp_questions = OUT_DIR / "questions.parquet.tmp"
    tmp_embeddings = OUT_DIR / "embeddings.tmp.npy"
    tmp_meta = OUT_DIR / "index_meta.json.tmp"

    docs.to_parquet(tmp_docs, index=False)
    questions.to_parquet(tmp_questions, index=False)
    np.save(tmp_embeddings, embeddings)
    tmp_meta.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    os.replace(tmp_docs, OUT_DIR / "docs.parquet")
    os.replace(tmp_questions, OUT_DIR / "questions.parquet")
    os.replace(tmp_embeddings, OUT_DIR / "embeddings.npy")
    os.replace(tmp_meta, OUT_DIR / "index_meta.json")

    print("\nBeispiele:")
    for row in docs.head(3).itertuples():
        print(f"[{row.doc_id}] {row.text[:180]}")
    print(f"\nIndex geschrieben nach {OUT_DIR}")


if __name__ == "__main__":
    main()
