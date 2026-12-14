"""Antwort-Evaluation über Bionic: Token-F1, Quellen-Treue, Belege und Abstinenz."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import torch

from rag_test.answer import (
    MODEL_ID,
    TEMPERATURE,
    TOP_K,
    ensure_model,
    generate,
    is_abstention,
    normalize,
    source_texts,
)
from rag_test.retrieval import (
    PROCESSED,
    RESULTS,
    encode_queries,
    load_index,
    load_model,
    search,
)

CANDIDATE_POOL = 50  # Suchtiefe, damit der Abstinenz-Test saubere Negative findet
_STOPWORDS = {
    "der",
    "die",
    "das",
    "den",
    "dem",
    "des",
    "ein",
    "eine",
    "einen",
    "einem",
    "einer",
    "eines",
    "und",
    "oder",
    "in",
    "im",
    "am",
    "an",
    "auf",
    "aus",
    "bei",
    "mit",
    "von",
    "vom",
    "zu",
    "zum",
    "zur",
    "ist",
    "sind",
    "war",
    "waren",
    "wird",
    "werden",
    "es",
    "er",
    "sie",
    "als",
    "auch",
    "nicht",
    "nach",
    "über",
    "vor",
    "für",
}


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize(prediction).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, gold: str) -> bool:
    return normalize(prediction) == normalize(gold)


def contains_gold(prediction: str, gold: str) -> bool:
    gold_normalized = normalize(gold)
    return bool(gold_normalized) and gold_normalized in normalize(prediction)


def clean_negative_hits(
    docs: pd.DataFrame,
    indices: list[int] | np.ndarray,
    gold_id: str,
    gold_answer: str,
    k: int,
) -> list[int]:
    """Top-k-Kontexte ohne Gold-Dokument, ohne gleichen Artikel und ohne Gold-Antwort."""
    doc_ids = docs["doc_id"].to_numpy()
    titles = docs["title"].fillna("").to_numpy()
    texts = docs["text"].to_numpy()
    gold_rows = np.flatnonzero(doc_ids == gold_id)
    gold_title = titles[gold_rows[0]] if len(gold_rows) else ""
    answer = normalize(gold_answer)
    # Einzelne Allerweltswörter wie "der" nicht als Kontamination zählen.
    check_answer = "" if answer in _STOPWORDS else answer
    hits = []
    for index in indices:
        if doc_ids[index] == gold_id:
            continue
        if gold_title and titles[index] == gold_title:
            continue
        if check_answer and check_answer in normalize(
            f"{titles[index]} {texts[index]}"
        ):
            continue
        hits.append(int(index))
        if len(hits) == k:
            break
    return hits


def mean(values: list[float | bool]) -> float:
    return float(np.mean(values)) if values else 0.0


def summarize(
    answer_rows: list[dict], abstain_rows: list[dict], skipped_negatives: int
) -> dict:
    latencies = [r["latency_s"] for r in answer_rows]
    retrieved = [r for r in answer_rows if r["retrieval_hit"]]
    return {
        "generation": {
            "token_f1": mean([r["token_f1"] for r in answer_rows]),
            "exact_match": mean([r["exact_match"] for r in answer_rows]),
            "contains_gold": mean([r["contains_gold"] for r in answer_rows]),
            "citation_hit_rate": mean(
                [r["gold_id"] in r["cited"] for r in answer_rows]
            ),
            "no_citation_rate": mean([not r["cited"] for r in answer_rows]),
            "grounded_rate": mean([r["grounded"] for r in answer_rows]),
            "validation_fallbacks": sum(bool(r["problems"]) for r in answer_rows),
            "repair_retries": sum(r["retries"] for r in answer_rows),
            "retrieval_hit_rate": mean([r["retrieval_hit"] for r in answer_rows]),
            "retrieved_questions": len(retrieved),
            "false_abstentions": sum(r["abstained"] for r in retrieved),
            "false_abstention_rate": (
                mean([r["abstained"] for r in retrieved]) if retrieved else None
            ),
            "latency_s_mean": mean(latencies),
            "latency_s_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
        },
        "abstention": {
            "questions": len(abstain_rows),
            "questions_skipped": skipped_negatives,
            "abstain_rate": mean([r["abstained"] for r in abstain_rows]),
            "grounded_rate": mean([r["grounded"] for r in abstain_rows]),
            "latency_s_mean": mean([r["latency_s"] for r in abstain_rows]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50, help="Anzahl Testfragen")
    parser.add_argument("--seed", type=int, default=0, help="Seed der Stichprobe")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n muss mindestens 1 sein")

    docs, doc_embeddings = load_index()
    questions = pd.read_parquet(PROCESSED / "questions.parquet")
    test = questions[questions["split"] == "test"].reset_index(drop=True)
    # Positionsindex, damit indices[i] zur Zeile i passt.
    sample = test.sample(n=min(args.n, len(test)), random_state=args.seed).reset_index(
        drop=True
    )
    print(f"{len(sample)} Testfragen gegen {len(docs)} Dokumente")

    model = load_model()
    query_embeddings = encode_queries(model, sample["question"].tolist())
    del model
    torch.cuda.empty_cache()

    indices, _ = search(query_embeddings, doc_embeddings, k=CANDIDATE_POOL)

    ensure_model()
    RESULTS.mkdir(exist_ok=True)
    detail_path = RESULTS / "answer_eval_details.jsonl"
    summary_path = RESULTS / "answer_eval.json"
    tmp_detail_path = RESULTS / "answer_eval_details.jsonl.tmp"
    tmp_summary_path = RESULTS / "answer_eval.json.tmp"
    answer_rows: list[dict] = []
    abstain_rows: list[dict] = []
    skipped_negatives = 0

    # Erst in Temp-Dateien schreiben; bei Abbruch bleiben die alten Ergebnisse heil.
    with tmp_detail_path.open("w", encoding="utf-8") as detail:
        for i, row in sample.iterrows():
            hits = indices[i][:TOP_K]
            sources = source_texts(docs, hits)
            hit_ids = list(sources)
            start = time.perf_counter()
            result = generate(row["question"], sources)
            latency = time.perf_counter() - start
            answer = result["answer"]
            retrieval_hit = row["doc_id"] in hit_ids
            record = {
                "kind": "answer",
                "qid": row["qid"],
                "question": row["question"],
                "gold_answer": row["answer_text"],
                "gold_id": row["doc_id"],
                "hit_ids": hit_ids,
                "answer": answer,
                "cited": sorted(set(result["sources"])),
                "quote": result["quote"],
                "grounded": result["grounded"],
                "problems": result["problems"],
                "retries": result["retries"],
                "latency_s": round(latency, 3),
                "token_f1": round(token_f1(answer, row["answer_text"]), 3),
                "exact_match": exact_match(answer, row["answer_text"]),
                "contains_gold": contains_gold(answer, row["answer_text"]),
                "retrieval_hit": retrieval_hit,
                "abstained": is_abstention(answer),
            }
            answer_rows.append(record)
            detail.write(json.dumps(record, ensure_ascii=False) + "\n")

            negative_hits = clean_negative_hits(
                docs, indices[i], row["doc_id"], row["answer_text"], TOP_K
            )
            if len(negative_hits) < TOP_K:
                skipped_negatives += 1
                detail.write(
                    json.dumps(
                        {
                            "kind": "abstain_skipped",
                            "qid": row["qid"],
                            "question": row["question"],
                            "reason": "wenige saubere Negativ-Kontexte",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                detail.flush()
                print(
                    f"[{len(answer_rows)}/{len(sample)}] "
                    f"F1 {record['token_f1']:.2f} | "
                    "Abstinenz übersprungen (zu wenige saubere Negative)",
                    flush=True,
                )
                continue

            sources_u = source_texts(docs, negative_hits)
            hit_ids_u = list(sources_u)
            start = time.perf_counter()
            result_u = generate(row["question"], sources_u)
            latency_u = time.perf_counter() - start
            record_u = {
                "kind": "abstain",
                "qid": row["qid"],
                "question": row["question"],
                "gold_id": row["doc_id"],
                "hit_ids": hit_ids_u,
                "answer": result_u["answer"],
                "cited": sorted(set(result_u["sources"])),
                "quote": result_u["quote"],
                "grounded": result_u["grounded"],
                "problems": result_u["problems"],
                "retries": result_u["retries"],
                "abstained": is_abstention(result_u["answer"]),
                "latency_s": round(latency_u, 3),
            }
            abstain_rows.append(record_u)
            detail.write(json.dumps(record_u, ensure_ascii=False) + "\n")
            detail.flush()
            print(
                f"[{len(answer_rows)}/{len(sample)}] "
                f"F1 {record['token_f1']:.2f} | "
                f"Beleg {'ok' if record['grounded'] else '-'} | "
                f"Abstinenz {'ok' if record_u['abstained'] else 'nein'}",
                flush=True,
            )

    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "split": "test",
        "seed": args.seed,
        "questions": len(sample),
        "top_k": TOP_K,
        "candidate_pool": CANDIDATE_POOL,
        "model": MODEL_ID,
        "temperature": TEMPERATURE,
        **summarize(answer_rows, abstain_rows, skipped_negatives),
    }
    tmp_summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp_detail_path, detail_path)
    os.replace(tmp_summary_path, summary_path)

    generation = summary["generation"]
    abstention = summary["abstention"]
    false_abstention = generation["false_abstention_rate"]
    false_abstention_text = (
        "n/a" if false_abstention is None else f"{false_abstention:.3f}"
    )
    print(
        f"\nAntworten ({len(answer_rows)}): "
        f"Token-F1 {generation['token_f1']:.3f} | "
        f"EM {generation['exact_match']:.3f} | "
        f"Gold enthalten {generation['contains_gold']:.3f} | "
        f"Quelle Gold {generation['citation_hit_rate']:.3f} | "
        f"Beleg {generation['grounded_rate']:.3f} | "
        f"False Abstention {false_abstention_text} "
        f"({generation['false_abstentions']}/{generation['retrieved_questions']}) | "
        f"Latenz Ø {generation['latency_s_mean']:.1f}s"
    )
    print(
        f"Abstinenz ({len(abstain_rows)}, {skipped_negatives} übersprungen): "
        f"{abstention['abstain_rate']:.3f} korrekt 'Weiß ich nicht'"
    )
    print("-> results/answer_eval.json, results/answer_eval_details.jsonl")


if __name__ == "__main__":
    main()
