import argparse
import hashlib
import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentence_transformers

from src import settings
from src.evaluator import retrieval_metrics
from src.knowledge_base import KnowledgeBase
from src.settings import RETRIEVAL_TOP_K


STRATEGIES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def run_evaluation(
    dataset: list[dict[str, Any]], knowledge_base: KnowledgeBase, top_k: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    summary: dict[str, Any] = {}
    for strategy in STRATEGIES:
        warmup_started = time.perf_counter()
        knowledge_base.search(
            dataset[0]["question"], strategy=strategy, top_k=top_k
        )
        warmup_seconds = time.perf_counter() - warmup_started
        strategy_rows = []
        for sample in dataset:
            started = time.perf_counter()
            results = knowledge_base.search(
                sample["question"], strategy=strategy, top_k=top_k
            )
            latency = time.perf_counter() - started
            metrics = retrieval_metrics(
                [result.chunk_id for result in results],
                set(sample["relevant_chunk_ids"]),
                top_k,
            )
            row = {
                "strategy": strategy,
                "question": sample["question"],
                "retrieval_latency_seconds": latency,
                **metrics,
            }
            rows.append(row)
            strategy_rows.append(row)
        summary[strategy] = {
            metric: statistics.mean(row[metric] for row in strategy_rows)
            for metric in strategy_rows[0]
            if metric not in {"strategy", "question", "retrieval_latency_seconds"}
        }
        summary[strategy]["mean_retrieval_latency_seconds"] = statistics.mean(
            row["retrieval_latency_seconds"] for row in strategy_rows
        )
        summary[strategy]["warmup_seconds_excluded"] = warmup_seconds
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate labeled retrieval strategies")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/datasets/questions.json"),
    )
    parser.add_argument("--top-k", type=int, default=RETRIEVAL_TOP_K)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not dataset:
        parser.error("Evaluation dataset is empty")
    knowledge_base = KnowledgeBase()
    if not knowledge_base.chunks:
        parser.error("No indexed chunks found; run `python build_index.py` first")
    rows, summary = run_evaluation(dataset, knowledge_base, args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embedding_model = knowledge_base._embedder()
    (args.output_dir / "retrieval-summary.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_size": len(dataset),
                "top_k": args.top_k,
                "candidate_count": settings.RETRIEVAL_CANDIDATES,
                "embedding_model": settings.EMBEDDING_MODEL,
                "sentence_transformers_version": sentence_transformers.__version__,
                "embedding_device": str(embedding_model.device),
                "cross_encoder_model": settings.CROSS_ENCODER_MODEL_ID,
                "cross_encoder_weights_source": (
                    "local cache/path"
                    if Path(settings.CROSS_ENCODER_MODEL).exists()
                    else "configured model identifier"
                ),
                "documents": list(knowledge_base.documents.values()),
                "chunk_count": len(knowledge_base.chunks),
                "dataset_sha256": hashlib.sha256(
                    args.dataset.read_bytes()
                ).hexdigest(),
                "limitations": [
                    "Only four manually labeled questions from two local papers.",
                    "Relevance is exact chunk-ID matching; no graded relevance.",
                    "Warm-up/model-load time is reported separately from per-query retrieval latency.",
                    "Answer correctness, faithfulness, citation accuracy, and generation latency were not measured.",
                ],
                "summary": summary,
                "per_question": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (args.output_dir / "retrieval-results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as report:
        writer = csv.DictWriter(report, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
