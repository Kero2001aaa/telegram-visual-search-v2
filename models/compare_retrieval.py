"""Paired retrieval comparison using held-out human judgments only.

JSONL row schema:
{
  "query_id": "reference-id",
  "split": "test",
  "synthetic": false,
  "relevant_candidate_ids": ["asset-1", "asset-3"],
  "fashionclip_ranked_candidate_ids": ["asset-2", "asset-1"],
  "moda_ranked_candidate_ids": ["asset-1", "asset-3"]
}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


MODEL_FIELDS = {
    "fashionclip": "fashionclip_ranked_candidate_ids",
    "moda": "moda_ranked_candidate_ids",
}
METRICS = ("precision", "recall", "map", "ndcg")


def _validate_rows(rows: list[dict[str, Any]], minimum_queries: int) -> None:
    if len(rows) < minimum_queries:
        raise ValueError(
            f"Need at least {minimum_queries} independent held-out queries; got {len(rows)}."
        )
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        if row.get("split") != "test" or row.get("synthetic") is not False:
            raise ValueError(
                f"Row {index} must have split='test' and synthetic=false."
            )
        query_id = str(row.get("query_id", "")).strip()
        if not query_id or query_id in seen:
            raise ValueError(f"Row {index} has a missing or duplicate query_id.")
        seen.add(query_id)
        relevant = row.get("relevant_candidate_ids")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Row {index} must include at least one human-judged relevant candidate.")
        relevant_ids = [str(value) for value in relevant]
        if len(set(relevant_ids)) != len(relevant_ids):
            raise ValueError(f"Row {index} contains duplicate relevance labels.")
        for model, field in MODEL_FIELDS.items():
            ranked = row.get(field)
            if not isinstance(ranked, list) or not ranked:
                raise ValueError(f"Row {index} is missing {model} ranked candidates.")
            values = [str(value) for value in ranked]
            if len(set(values)) != len(values):
                raise ValueError(f"Row {index} has duplicate {model} ranked candidates.")


def _query_metrics(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = 0
    precision_sum = 0.0
    dcg = 0.0
    for rank, candidate in enumerate(top, start=1):
        if candidate in relevant:
            hits += 1
            precision_sum += hits / rank
            dcg += 1.0 / __import__("math").log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return {
        "precision": hits / k,
        "recall": hits / len(relevant),
        "map": precision_sum / ideal_hits if ideal_hits else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _bootstrap_ci(
    deltas: list[float],
    samples: int = 2000,
    seed: int = 20261128,
) -> list[float]:
    rng = random.Random(seed)
    count = len(deltas)
    estimates = []
    for _ in range(samples):
        estimates.append(_mean([deltas[rng.randrange(count)] for _ in range(count)]))
    estimates.sort()
    low = estimates[int(0.025 * (samples - 1))]
    high = estimates[int(0.975 * (samples - 1))]
    return [low, high]


def compare_rows(
    rows: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5, 10, 20),
    minimum_queries: int = 30,
    bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    _validate_rows(rows, minimum_queries)
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k values must be positive integers.")
    output: dict[str, Any] = {
        "queries": len(rows),
        "split": "test",
        "synthetic": False,
        "relevance_source": "human_judged_shared_candidate_labels",
        "delta_direction": "MODA minus FashionCLIP; positive favors MODA",
        "metrics": {},
    }
    for k in ks:
        model_values: dict[str, dict[str, list[float]]] = {
            name: {metric: [] for metric in METRICS} for name in MODEL_FIELDS
        }
        for row in rows:
            relevant = {str(value) for value in row["relevant_candidate_ids"]}
            for model, field in MODEL_FIELDS.items():
                metrics = _query_metrics(
                    [str(value) for value in row[field]], relevant, k
                )
                for metric in METRICS:
                    model_values[model][metric].append(metrics[metric])
        k_result: dict[str, Any] = {}
        for metric in METRICS:
            fashion = model_values["fashionclip"][metric]
            moda = model_values["moda"][metric]
            deltas = [right - left for left, right in zip(fashion, moda)]
            k_result[metric] = {
                "fashionclip": round(_mean(fashion), 6),
                "moda": round(_mean(moda), 6),
                "delta_moda_minus_fashionclip": round(_mean(deltas), 6),
                "paired_bootstrap_95_ci": [
                    round(value, 6)
                    for value in _bootstrap_ci(deltas, bootstrap_samples)
                ],
            }
        output["metrics"][str(k)] = k_result
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--ks", default="1,5,10,20")
    parser.add_argument("--minimum-queries", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    with args.input.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_no}: {error}") from error
    ks = tuple(int(value) for value in args.ks.split(",") if value.strip())
    result = compare_rows(
        rows,
        ks=ks,
        minimum_queries=args.minimum_queries,
        bootstrap_samples=args.bootstrap_samples,
    )
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
