"""Gemeinsame Retrieval-Bausteine: Index laden, Query einbetten, Top-k suchen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MODEL_NAME = "microsoft/harrier-oss-v1-0.6b"
QUERY_PROMPT = "web_search_query"


def docs_fingerprint(docs: pd.DataFrame) -> str:
    payload = "\n".join(
        f"{doc_id}|{text}" for doc_id, text in zip(docs["doc_id"], docs["text"])
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embeddings_fingerprint(embeddings: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(embeddings).tobytes()).hexdigest()


def load_index() -> tuple[pd.DataFrame, np.ndarray]:
    docs = pd.read_parquet(
        PROCESSED / "docs.parquet", columns=["doc_id", "title", "text"]
    )
    embeddings = np.load(PROCESSED / "embeddings.npy")
    meta = json.loads((PROCESSED / "index_meta.json").read_text(encoding="utf-8"))

    if embeddings.ndim != 2 or embeddings.shape[0] != len(docs):
        raise ValueError("Index inkonsistent: Dokumente und Embeddings passen nicht.")
    expected = {
        "embedding_model": MODEL_NAME,
        "embedding_dim": embeddings.shape[1],
        "documents": len(docs),
        "query_prompt": QUERY_PROMPT,
        "docs_sha256": docs_fingerprint(docs),
        "embeddings_sha256": embeddings_fingerprint(embeddings),
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"Index inkonsistent: {key} passt nicht. Bitte prepare neu ausführen."
            )

    return docs, embeddings


def load_model() -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Lade {MODEL_NAME} auf {device} ...")
    return SentenceTransformer(
        MODEL_NAME, device=device, model_kwargs={"dtype": "auto"}
    )


def encode_queries(model: SentenceTransformer, questions: list[str]) -> np.ndarray:
    embeddings = model.encode(
        questions,
        prompt_name=QUERY_PROMPT,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    # bf16 normalisiert nur auf ~1e-3 genau; für Cosine exakt nachziehen.
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def search(
    query_embeddings: np.ndarray, doc_embeddings: np.ndarray, k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    scores = query_embeddings @ doc_embeddings.T
    indices = np.argsort(-scores, axis=1)[:, :k]
    return indices, np.take_along_axis(scores, indices, axis=1)
