"""Retrieval-Baseline auf dem GermanQuAD-Testset: Recall@k und MRR."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from rag_test.retrieval import (
    MODEL_NAME,
    PROCESSED,
    QUERY_PROMPT,
    RESULTS,
    encode_queries,
    load_index,
    load_model,
)

K = (1, 5, 10)


def ranks_of_gold(ranked: np.ndarray, gold: np.ndarray) -> np.ndarray:
    return np.array(
        [int(np.flatnonzero(row == target)[0]) + 1 for row, target in zip(ranked, gold)]
    )


def metrics_from_ranks(ranks: np.ndarray, k_values: tuple[int, ...]) -> dict[str, float]:
    metrics = {f"recall@{k}": float((ranks <= k).mean()) for k in k_values}
    metrics["mrr"] = float((1.0 / ranks).mean())
    return metrics


def main() -> None:
    docs, doc_embeddings = load_index()
    questions = pd.read_parquet(PROCESSED / "questions.parquet")
    test = questions[questions["split"] == "test"].reset_index(drop=True)
    print(f"{len(test)} Testfragen gegen {len(docs)} Dokumente")

    model = load_model()
    query_embeddings = encode_queries(model, test["question"].tolist())

    scores = query_embeddings @ doc_embeddings.T
    ranked = np.argsort(-scores, axis=1)

    doc_position = pd.Series(range(len(docs)), index=docs["doc_id"])
    gold = doc_position.loc[test["doc_id"]].to_numpy()
    ranks = ranks_of_gold(ranked, gold)
    metrics = metrics_from_ranks(ranks, K)
    print(" | ".join(f"{name} {value:.3f}" for name, value in metrics.items()))

    RESULTS.mkdir(exist_ok=True)
    result = {
        "created_at": datetime.now(UTC).isoformat(),
        "split": "test",
        "queries": len(test),
        "documents": len(docs),
        "embedding_model": MODEL_NAME,
        "query_prompt": QUERY_PROMPT,
        **metrics,
    }
    (RESULTS / "retrieval_baseline.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    top1 = ranked[:, 0]
    misses = test.assign(
        rank=ranks,
        top1_doc=docs["doc_id"].to_numpy()[top1],
        top1_score=scores[np.arange(len(test)), top1],
    )
    titles = docs.set_index("doc_id")["title"]
    misses["gold_title"] = misses["doc_id"].map(titles)
    misses["top1_title"] = misses["top1_doc"].map(titles)
    misses = misses[misses["rank"] > K[-1]].sort_values("rank")
    misses.head(100).to_csv(RESULTS / "retrieval_errors.csv", index=False)
    print(f"{len(misses)} Fehler jenseits Top-{K[-1]} -> results/retrieval_errors.csv")

    for row in misses.head(3).itertuples():
        print(f"\nRang {row.rank}: {row.question}")
        print(f"  gold: {row.gold_title}")
        print(f"  top1: {row.top1_title}")


if __name__ == "__main__":
    main()
