"""Paired retrieval comparison using held-out human judgments only.

Each JSONL row represents one independent query family evaluated in one search
mode. The same family may appear once in each mode; it must not appear twice
inside the same mode. FashionCLIP and MODA must rank the same candidate pool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any


MODEL_FIELDS = {
    "fashionclip": "fashionclip_ranked_candidate_ids",
    "moda": "moda_ranked_candidate_ids",
}
METRICS = ("precision", "recall", "map", "ndcg")
SEARCH_MODES = (
    "exact_visual_match",
    "same_outfit",
    "same_category",
    "similar_style",
    "same_color_palette",
    "same_cut_different_color",
    "garment_specific",
)


def candidate_pool_sha256(candidate_ids: list[str]) -> str:
    """Stable digest: UTF-8 SHA-256 of newline-joined, lexically sorted unique IDs."""
    normalized = [str(value) for value in candidate_ids]
    if not normalized or len(normalized) != len(set(normalized)):
        raise ValueError("Candidate pool IDs must be non-empty and unique.")
    return hashlib.sha256("\n".join(sorted(normalized)).encode("utf-8")).hexdigest()


def _is_revision(value: Any, *, allow_legacy: bool) -> bool:
    if not isinstance(value, str):
        return False
    return (allow_legacy and value == "main") or bool(re.fullmatch(r"[0-9a-fA-F]{40}", value))


def _validate_rows(
    rows: list[dict[str, Any]],
    minimum_queries: int,
    minimum_queries_per_mode: int,
) -> None:
    if not isinstance(minimum_queries, int) or minimum_queries < 1:
        raise ValueError("minimum_queries must be a positive integer.")
    if not isinstance(minimum_queries_per_mode, int) or minimum_queries_per_mode < 1:
        raise ValueError("minimum_queries_per_mode must be a positive integer.")
    if len(rows) < minimum_queries:
        raise ValueError(
            f"Need at least {minimum_queries} independent held-out queries; got {len(rows)}."
        )

    seen_query_ids: set[str] = set()
    seen_family_modes: set[tuple[str, str]] = set()
    expected_model_identity: tuple[str, ...] | None = None
    expected_guideline: str | None = None
    mode_counts = {mode: 0 for mode in SEARCH_MODES}

    for index, row in enumerate(rows, start=1):
        if row.get("split") != "test" or row.get("synthetic", False) is not False:
            raise ValueError(f"Row {index} must have split='test' and synthetic=false.")

        mode = str(row.get("search_mode", "")).strip()
        if mode not in SEARCH_MODES:
            raise ValueError(f"Row {index} has unsupported or missing search_mode.")
        query_id = str(row.get("query_id", "")).strip()
        query_family_id = str(row.get("query_family_id", "")).strip()
        if not query_id or query_id in seen_query_ids:
            raise ValueError(f"Row {index} has a missing or duplicate query_id.")
        family_mode = (mode, query_family_id)
        if not query_family_id or family_mode in seen_family_modes:
            raise ValueError(
                f"Row {index} has a missing or repeated query_family_id in mode {mode}; "
                "near-duplicate queries cannot inflate the independent-family count."
            )
        seen_query_ids.add(query_id)
        seen_family_modes.add(family_mode)
        mode_counts[mode] += 1

        if row.get("judgment_source") != "human":
            raise ValueError(f"Row {index} must declare judgment_source='human'.")
        reviewers = row.get("reviewer_ids")
        if (not isinstance(reviewers, list) or not reviewers
                or any(not isinstance(value, str) or not value.strip() for value in reviewers)
                or len(set(reviewers)) != len(reviewers)):
            raise ValueError(f"Row {index} must include unique, non-empty reviewer_ids.")
        guideline = row.get("judgment_guideline_version")
        if not isinstance(guideline, str) or not guideline.strip():
            raise ValueError(f"Row {index} must include judgment_guideline_version.")
        if expected_guideline is None:
            expected_guideline = guideline
        elif guideline != expected_guideline:
            raise ValueError("All rows in a paired evaluation must use one judgment guideline version.")

        judged_at = row.get("judged_at")
        if not isinstance(judged_at, str) or not judged_at.strip():
            raise ValueError(f"Row {index} must include an offset-aware judged_at timestamp.")
        try:
            parsed_judged_at = datetime.fromisoformat(judged_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"Row {index} has an invalid judged_at timestamp.") from error
        if parsed_judged_at.tzinfo is None:
            raise ValueError(f"Row {index} judged_at must include a timezone offset.")

        candidate_pool = row.get("candidate_pool_candidate_ids")
        if not isinstance(candidate_pool, list) or not candidate_pool:
            raise ValueError(f"Row {index} must include candidate_pool_candidate_ids.")
        pool_ids = [str(value) for value in candidate_pool]
        if any(not value for value in pool_ids) or len(set(pool_ids)) != len(pool_ids):
            raise ValueError(f"Row {index} has empty or duplicate candidate-pool IDs.")
        supplied_digest = row.get("candidate_pool_sha256")
        expected_digest = candidate_pool_sha256(pool_ids)
        if not isinstance(supplied_digest, str) or supplied_digest.lower() != expected_digest:
            raise ValueError(
                f"Row {index} candidate_pool_sha256 does not match the canonical candidate pool."
            )

        relevant = row.get("relevant_candidate_ids")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Row {index} must include at least one human-judged relevant candidate.")
        relevant_ids = [str(value) for value in relevant]
        if len(set(relevant_ids)) != len(relevant_ids):
            raise ValueError(f"Row {index} contains duplicate relevance labels.")
        if not set(relevant_ids).issubset(pool_ids):
            raise ValueError(f"Row {index} has relevance labels outside its candidate pool.")

        for model, field in MODEL_FIELDS.items():
            ranked = row.get(field)
            if not isinstance(ranked, list) or not ranked:
                raise ValueError(f"Row {index} is missing {model} ranked candidates.")
            values = [str(value) for value in ranked]
            if len(set(values)) != len(values):
                raise ValueError(f"Row {index} has duplicate {model} ranked candidates.")
            if not set(values).issubset(pool_ids):
                raise ValueError(f"Row {index} {model} ranking contains IDs outside its candidate pool.")

        identity = (
            str(row.get("fashionclip_model_revision", "")),
            str(row.get("moda_model_revision", "")),
            str(row.get("fashionclip_preprocessing_key", "")),
            str(row.get("moda_preprocessing_key", "")),
        )
        if (not _is_revision(identity[0], allow_legacy=True)
                or not _is_revision(identity[1], allow_legacy=False)
                or not identity[2] or not identity[3]):
            raise ValueError(f"Row {index} is missing valid model revisions or preprocessing identities.")
        if expected_model_identity is None:
            expected_model_identity = identity
        elif identity != expected_model_identity:
            raise ValueError(
                "All paired rows must use the same two model revisions and preprocessing identities."
            )

    for mode, count in mode_counts.items():
        if count < minimum_queries_per_mode:
            raise ValueError(
                f"Need at least {minimum_queries_per_mode} independent held-out query families "
                f"for search mode '{mode}'; got {count}."
            )


def _query_metrics(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = 0
    precision_sum = 0.0
    dcg = 0.0
    for rank, candidate in enumerate(top, start=1):
        if candidate in relevant:
            hits += 1
            precision_sum += hits / rank
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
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


def _metric_report(
    rows: list[dict[str, Any]],
    ks: tuple[int, ...],
    bootstrap_samples: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k in ks:
        model_values: dict[str, dict[str, list[float]]] = {
            name: {metric: [] for metric in METRICS} for name in MODEL_FIELDS
        }
        for row in rows:
            relevant = {str(value) for value in row["relevant_candidate_ids"]}
            for model, field in MODEL_FIELDS.items():
                metrics = _query_metrics([str(value) for value in row[field]], relevant, k)
                for metric in METRICS:
                    model_values[model][metric].append(metrics[metric])
        k_result: dict[str, Any] = {}
        for metric in METRICS:
            fashion = model_values["fashionclip"][metric]
            moda = model_values["moda"][metric]
            deltas = [right - left for left, right in zip(fashion, moda)]
            k_result[metric] = {
                "fashionclip": round(_mean(fashion), 6),
                "fashionclip_bootstrap_95_ci": [
                    round(value, 6) for value in _bootstrap_ci(fashion, bootstrap_samples)
                ],
                "moda": round(_mean(moda), 6),
                "moda_bootstrap_95_ci": [
                    round(value, 6) for value in _bootstrap_ci(moda, bootstrap_samples)
                ],
                "delta_moda_minus_fashionclip": round(_mean(deltas), 6),
                "paired_bootstrap_95_ci": [
                    round(value, 6) for value in _bootstrap_ci(deltas, bootstrap_samples)
                ],
            }
        result[str(k)] = k_result
    return result


def _precision_at_five_quality_gate(
    by_mode: dict[str, list[dict[str, Any]]],
    *,
    target_precision: float,
    minimum_queries_per_mode: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Require both models to meet target Precision@5 in every mode.

    The lower endpoint of the query-family bootstrap 95% CI must also meet the
    target; a high mean on a small or noisy sample is not sufficient.
    """
    mode_results: dict[str, Any] = {}
    insufficient = False
    failed = False
    for mode in SEARCH_MODES:
        mode_rows = by_mode.get(mode, [])
        query_count = len({str(row["query_family_id"]) for row in mode_rows})
        if query_count < minimum_queries_per_mode:
            insufficient = True
            mode_results[mode] = {
                "status": "not_evaluated",
                "independent_query_families": query_count,
                "required_query_families": minimum_queries_per_mode,
                "models": {},
            }
            continue
        precision = _metric_report(mode_rows, (5,), bootstrap_samples)["5"]["precision"]
        model_results = {}
        mode_passed = True
        for model in ("fashionclip", "moda"):
            mean_value = precision[model]
            ci = precision[f"{model}_bootstrap_95_ci"]
            model_passed = mean_value >= target_precision and ci[0] >= target_precision
            if not model_passed:
                mode_passed = False
            model_results[model] = {
                "precision_at_5": mean_value,
                "bootstrap_95_ci": ci,
                "passed": model_passed,
            }
        if not mode_passed:
            failed = True
        mode_results[mode] = {
            "status": "passed" if mode_passed else "failed",
            "independent_query_families": query_count,
            "required_query_families": minimum_queries_per_mode,
            "models": model_results,
        }
    overall = "not_evaluated" if insufficient else ("failed" if failed else "passed")
    return {
        "status": overall,
        "metric": "Precision@5",
        "scope": "each_model_in_each_search_mode",
        "target": target_precision,
        "minimum_independent_query_families_per_mode": minimum_queries_per_mode,
        "confidence_rule": "mean Precision@5 and the lower bound of the paired-query bootstrap 95% CI must both be at least the target",
        "by_search_mode": mode_results,
    }


def compare_rows(
    rows: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5, 10, 20),
    minimum_queries: int = 30,
    bootstrap_samples: int = 2000,
    minimum_queries_per_mode: int = 30,
    target_precision_at_5: float = 0.85,
    minimum_quality_queries_per_mode: int = 100,
) -> dict[str, Any]:
    _validate_rows(rows, minimum_queries, minimum_queries_per_mode)
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be at least 2.")
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k values must be positive integers.")
    if not isinstance(target_precision_at_5, (int, float)) or not 0.0 < target_precision_at_5 <= 1.0:
        raise ValueError("target_precision_at_5 must be greater than 0 and at most 1.")
    if not isinstance(minimum_quality_queries_per_mode, int) or minimum_quality_queries_per_mode < 2:
        raise ValueError("minimum_quality_queries_per_mode must be at least 2.")

    by_mode = {
        mode: [row for row in rows if row["search_mode"] == mode]
        for mode in SEARCH_MODES
    }
    output: dict[str, Any] = {
        "queries": len(rows),
        "independent_query_families": len({str(row["query_family_id"]) for row in rows}),
        "queries_per_mode": {mode: len(mode_rows) for mode, mode_rows in by_mode.items()},
        "minimum_queries_per_mode": minimum_queries_per_mode,
        "split": "test",
        "synthetic": False,
        "relevance_source": "human_judged_shared_candidate_labels",
        "judgment_guideline_version": rows[0]["judgment_guideline_version"],
        "model_identity": {
            "fashionclip_revision": rows[0]["fashionclip_model_revision"],
            "fashionclip_preprocessing_key": rows[0]["fashionclip_preprocessing_key"],
            "moda_revision": rows[0]["moda_model_revision"],
            "moda_preprocessing_key": rows[0]["moda_preprocessing_key"],
        },
        "metrics_scope": "pooled_diagnostic_only",
        "delta_direction": "MODA minus FashionCLIP; positive favors MODA",
        "metrics": _metric_report(rows, ks, bootstrap_samples),
        "quality_gate": _precision_at_five_quality_gate(
            by_mode,
            target_precision=float(target_precision_at_5),
            minimum_queries_per_mode=minimum_quality_queries_per_mode,
            bootstrap_samples=bootstrap_samples,
        ),
        "by_search_mode": {
            mode: {
                "queries": len(mode_rows),
                "independent_query_families": len({str(row["query_family_id"]) for row in mode_rows}),
                "metrics": _metric_report(mode_rows, ks, bootstrap_samples),
            }
            for mode, mode_rows in by_mode.items()
        },
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--ks", default="1,5,10,20")
    parser.add_argument("--minimum-queries", type=int, default=30)
    parser.add_argument("--minimum-queries-per-mode", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--target-precision-at-5", type=float, default=0.85)
    parser.add_argument("--minimum-quality-queries-per-mode", type=int, default=100)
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
        minimum_queries_per_mode=args.minimum_queries_per_mode,
        target_precision_at_5=args.target_precision_at_5,
        minimum_quality_queries_per_mode=args.minimum_quality_queries_per_mode,
    )
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
