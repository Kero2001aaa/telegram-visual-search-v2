"""Evaluate ranked retrieval results from held-out HUMAN relevance judgments.

Input JSONL rows: {query_id, ranked_candidate_ids:[...], relevant_candidate_ids:[...]}
Rows must be from split=test and synthetic=false.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path


def average_precision(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for idx, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / idx
    return total / min(len(relevant), k)


def ndcg(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum((1.0 / math.log2(i + 2)) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--ks", default="1,5,10,20")
    args = parser.parse_args()
    ks = [int(v) for v in args.ks.split(",") if v.strip()]
    rows = []
    for line_no, line in enumerate(open(args.input, encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("synthetic", False) or row.get("split") != "test":
            raise ValueError(f"Line {line_no}: evaluator accepts only synthetic=false, split=test rows")
        rows.append(row)
    if not rows:
        raise ValueError("No held-out test queries")
    for k in ks:
        precisions, recalls, aps, ndcgs = [], [], [], []
        for row in rows:
            ranked = [str(x) for x in row["ranked_candidate_ids"]]
            relevant = {str(x) for x in row["relevant_candidate_ids"]}
            hits = sum(x in relevant for x in ranked[:k])
            precisions.append(hits / k)
            recalls.append(hits / len(relevant) if relevant else 0.0)
            aps.append(average_precision(ranked, relevant, k))
            ndcgs.append(ndcg(ranked, relevant, k))
        mean = lambda xs: sum(xs) / len(xs)
        print(f"K={k:>2} Precision@K={mean(precisions):.4f} Recall@K={mean(recalls):.4f} mAP@K={mean(aps):.4f} nDCG@K={mean(ndcgs):.4f}")
    print(f"queries={len(rows)}")

if __name__ == "__main__":
    main()
