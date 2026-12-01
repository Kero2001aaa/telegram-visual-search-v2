#!/usr/bin/env python3
"""Offline one-signal-at-a-time ablation for the production Visual Search ranker.

Input is JSONL of held-out, human-judged query families. The tool reuses the
production scoring implementation and holds the candidate pool and baseline
mode-eligibility decision fixed, so it isolates ranking-signal contribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.core.ranking import (
    MODE_PROFILES,
    REGION_MODE_WEIGHTS,
    merge_attribute_payloads,
    rerank_candidate,
)

BOOTSTRAP_SEED = 20261201
DEFAULT_BOOTSTRAP_SAMPLES = 2_000


def candidate_pool_sha256(candidate_ids: list[str]) -> str:
    canonical = "\n".join(sorted(str(value) for value in candidate_ids))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number} must contain an object.")
            rows.append(value)
    return rows


def _validate_rows(
    rows: list[dict[str, Any]], *, minimum_queries_per_mode: int
) -> dict[str, list[dict[str, Any]]]:
    if not rows:
        raise ValueError("The ablation dataset is empty.")
    if minimum_queries_per_mode < 1:
        raise ValueError("minimum_queries_per_mode must be positive.")

    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    query_ids: set[str] = set()
    family_ids_by_mode: dict[str, set[str]] = defaultdict(set)

    for index, row in enumerate(rows):
        query_id = str(row.get("query_id", "")).strip()
        family_id = str(row.get("query_family_id", "")).strip()
        mode = str(row.get("search_mode", "")).strip()
        if not query_id or query_id in query_ids:
            raise ValueError(f"Row {index} has a missing or duplicate query_id.")
        if not family_id:
            raise ValueError(f"Row {index} is missing query_family_id.")
        if mode not in MODE_PROFILES:
            raise ValueError(f"Row {index} has unsupported search_mode '{mode}'.")
        if family_id in family_ids_by_mode[mode]:
            raise ValueError(f"Row {index} duplicates query_family_id within search mode '{mode}'.")
        query_ids.add(query_id)
        family_ids_by_mode[mode].add(family_id)

        if row.get("split") != "test" or row.get("synthetic") is not False:
            raise ValueError(f"Row {index} must be a non-synthetic held-out test query.")
        if row.get("judgment_source") != "human":
            raise ValueError(f"Row {index} must use human relevance judgments.")
        if not isinstance(row.get("reviewer_ids"), list) or not row["reviewer_ids"]:
            raise ValueError(f"Row {index} must identify at least one human reviewer.")
        if not isinstance(row.get("query_attributes"), dict):
            raise ValueError(f"Row {index} query_attributes must be an object.")

        candidate_ids = row.get("candidate_pool_candidate_ids")
        candidates = row.get("candidates")
        digest = row.get("candidate_pool_sha256")
        if not isinstance(candidate_ids, list) or not candidate_ids:
            raise ValueError(f"Row {index} must include a non-empty candidate_pool_candidate_ids list.")
        pool_ids = [str(value).strip() for value in candidate_ids]
        if any(not value for value in pool_ids) or len(set(pool_ids)) != len(pool_ids):
            raise ValueError(f"Row {index} candidate pool IDs must be unique and non-empty.")
        if not isinstance(digest, str) or digest.lower() != candidate_pool_sha256(pool_ids):
            raise ValueError(f"Row {index} candidate_pool_sha256 does not match its candidate inventory.")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"Row {index} must include a non-empty candidates list.")

        candidate_record_ids: list[str] = []
        for candidate_index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ValueError(f"Row {index} candidate {candidate_index} must be an object.")
            candidate_id = str(candidate.get("asset_id", "")).strip()
            if not candidate_id:
                raise ValueError(f"Row {index} candidate {candidate_index} has no asset_id.")
            candidate_record_ids.append(candidate_id)
            grade = candidate.get("relevance_grade")
            if type(grade) is not int or grade not in (0, 1, 2):
                raise ValueError(f"Row {index} candidate {candidate_id} relevance_grade must be 0, 1, or 2.")
            for score_key in ("cosine_similarity", "crop_similarity"):
                score_value = candidate.get(score_key)
                if score_value is not None:
                    try:
                        numeric_score = float(score_value)
                    except (TypeError, ValueError) as error:
                        raise ValueError(f"Row {index} candidate {candidate_id} has invalid {score_key}.") from error
                    if not math.isfinite(numeric_score):
                        raise ValueError(f"Row {index} candidate {candidate_id} has non-finite {score_key}.")
            if not isinstance(candidate.get("attributes_json", {}), dict):
                raise ValueError(f"Row {index} candidate {candidate_id} attributes_json must be an object.")
            if not isinstance(candidate.get("annotation_json", {}), dict):
                raise ValueError(f"Row {index} candidate {candidate_id} annotation_json must be an object.")

        if len(set(candidate_record_ids)) != len(candidate_record_ids):
            raise ValueError(f"Row {index} contains duplicate candidate asset IDs.")
        if set(candidate_record_ids) != set(pool_ids):
            raise ValueError(f"Row {index} candidate records must exactly cover the declared candidate pool.")

        by_mode[mode].append(row)

    for mode, mode_rows in by_mode.items():
        if len(mode_rows) < minimum_queries_per_mode:
            raise ValueError(
                f"Need at least {minimum_queries_per_mode} independent held-out query families "
                f"for search mode '{mode}'; got {len(mode_rows)}."
            )
    return dict(by_mode)


def _ranking_signal_score(
    components: dict[str, float], mode: str, disabled_signals: frozenset[str]
) -> float:
    profile = MODE_PROFILES[mode]
    base_score = 0.0

    if "global" not in disabled_signals:
        base_score += profile.get("global", 0.0) * components["global_image_cosine"]
    if "crop" not in disabled_signals:
        base_score += profile.get("crop", 0.0) * components["region_crop_cosine"]

    for field, weight in profile.items():
        if field in {"global", "crop"} or field in disabled_signals:
            continue
        base_score += weight * components.get(f"attribute_{field}", 0.0)

    region_weight = components.get("region_attribute_weight", 0.0)
    if "region" in disabled_signals:
        region_weight = 0.0
    region_score = components.get("region_attribute_match", 0.0)
    score = (1.0 - region_weight) * base_score + region_weight * region_score
    return max(0.0, min(1.0, score))


def _rank_query(
    row: dict[str, Any], *, disabled_signals: frozenset[str], k: int
) -> tuple[list[dict[str, Any]], int]:
    mode = row["search_mode"]
    family_by_key: dict[str, dict[str, Any]] = {}

    for candidate in row["candidates"]:
        attributes = merge_attribute_payloads(
            candidate.get("attributes_json"), candidate.get("annotation_json")
        )
        _production_score, components = rerank_candidate(
            candidate.get("cosine_similarity", 0.0),
            row["query_attributes"],
            attributes,
            mode,
            crop_similarity=candidate.get("crop_similarity"),
        )

        # Keep eligibility fixed at the production baseline decision. This is a
        # ranking-weight ablation, not a combined filter/retrieval experiment.
        if components["mode_match"] != 1.0:
            continue

        score = _ranking_signal_score(components, mode, disabled_signals)
        asset_id = str(candidate["asset_id"])
        digest = str(candidate.get("sha256") or "").strip().lower()
        identity = (
            f"sha256:{digest}"
            if re.fullmatch(r"[a-f0-9]{64}", digest)
            else f"asset:{asset_id}"
        )
        previous = family_by_key.get(identity)
        item = {
            "asset_id": asset_id,
            "score": score,
            "grade": candidate["relevance_grade"],
        }
        if previous is None:
            family_by_key[identity] = item
        else:
            # Match production's highest-ranked representative while carrying
            # the strongest human label for an exact-byte duplicate family.
            if score > previous["score"] or (
                score == previous["score"] and asset_id < previous["asset_id"]
            ):
                item["grade"] = max(item["grade"], previous["grade"])
                family_by_key[identity] = item
            else:
                previous["grade"] = max(previous["grade"], item["grade"])

    ranked = sorted(
        family_by_key.values(), key=lambda item: (-item["score"], item["asset_id"])
    )
    return ranked[:k], len(family_by_key)


def _query_metrics(ranked: list[dict[str, Any]], all_candidates: list[dict[str, Any]], k: int) -> dict[str, float]:
    grades = [int(item["grade"]) for item in ranked]
    precision = sum(grade > 0 for grade in grades) / k
    total_relevant = sum(int(item["relevance_grade"]) > 0 for item in all_candidates)
    # Exact-byte duplicate reposts are one visual result, as in production.
    total_relevant_families = len({
        str(item.get("sha256") or "").strip().lower()
        if re.fullmatch(r"[a-f0-9]{64}", str(item.get("sha256") or "").strip().lower())
        else f"asset:{item['asset_id']}"
        for item in all_candidates if int(item["relevance_grade"]) > 0
    })
    retrieved_relevant = sum(grade > 0 for grade in grades)
    recall = retrieved_relevant / total_relevant_families if total_relevant_families else 0.0

    def dcg(values: list[int]) -> float:
        return sum((2**grade - 1) / math.log2(position + 2) for position, grade in enumerate(values[:k]))

    ideal_grades = sorted((int(item["relevance_grade"]) for item in all_candidates), reverse=True)
    ideal = dcg(ideal_grades)
    ndcg = dcg(grades) / ideal if ideal else 0.0
    return {"precision_at_k": precision, "recall_at_k": recall, "ndcg_at_k": ndcg}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _bootstrap_mean_ci(
    values: list[float], *, samples: int, seed: int = BOOTSTRAP_SEED
) -> list[float] | None:
    if not values:
        return None
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive.")
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(samples)
    )
    lower_index = max(0, math.floor(0.025 * (samples - 1)))
    upper_index = min(samples - 1, math.ceil(0.975 * (samples - 1)))
    return [means[lower_index], means[upper_index]]


def _metric_summary(values: list[float], baseline_values: list[float], *, samples: int) -> dict[str, Any]:
    deltas = [value - baseline for value, baseline in zip(values, baseline_values, strict=True)]
    return {
        "mean": round(_mean(values) or 0.0, 6),
        "bootstrap_95_ci": [
            round(value, 6) for value in (_bootstrap_mean_ci(values, samples=samples) or [])
        ],
        "delta_vs_baseline": round(_mean(deltas) or 0.0, 6),
        "delta_bootstrap_95_ci": [
            round(value, 6) for value in (_bootstrap_mean_ci(deltas, samples=samples) or [])
        ],
    }


def compare_rows(
    rows: list[dict[str, Any]],
    *,
    k: int = 5,
    minimum_queries_per_mode: int = 30,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive.")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive.")

    by_mode = _validate_rows(rows, minimum_queries_per_mode=minimum_queries_per_mode)
    report: dict[str, Any] = {
        "schema_version": "visual-search-ranking-ablation-v1",
        "queries": len(rows),
        "k": k,
        "metrics_scope": (
            "human-judged held-out test data; fixed candidate pools and fixed baseline "
            "mode eligibility; ranking score signals ablated one at a time"
        ),
        "score_semantics": "ranking_signal_not_probability",
        "bootstrap_samples": bootstrap_samples,
        "by_search_mode": {},
    }

    for mode, mode_rows in sorted(by_mode.items()):
        profile = MODE_PROFILES[mode]
        signals = [
            signal for signal, weight in profile.items()
            if weight > 0 and signal in {"global", "crop"}
        ]
        signals.extend([
            signal for signal, weight in profile.items()
            if signal not in {"global", "crop"} and weight > 0
        ])
        if REGION_MODE_WEIGHTS.get(mode, 0.0) > 0:
            signals.append("region")

        configurations = [("baseline", frozenset())] + [
            (f"without_{signal}", frozenset({signal})) for signal in signals
        ]
        metric_values: dict[str, dict[str, list[float]]] = {}
        unique_counts: list[int] = []
        for label, disabled in configurations:
            precision_values: list[float] = []
            recall_values: list[float] = []
            ndcg_values: list[float] = []
            for row in mode_rows:
                ranked, unique_count = _rank_query(row, disabled_signals=disabled, k=k)
                if label == "baseline":
                    unique_counts.append(unique_count)
                metrics = _query_metrics(ranked, row["candidates"], k)
                precision_values.append(metrics["precision_at_k"])
                recall_values.append(metrics["recall_at_k"])
                ndcg_values.append(metrics["ndcg_at_k"])
            metric_values[label] = {
                "precision_at_k": precision_values,
                "recall_at_k": recall_values,
                "ndcg_at_k": ndcg_values,
            }

        baseline = metric_values["baseline"]
        ablations: dict[str, Any] = {}
        for label, _disabled in configurations[1:]:
            ablations[label] = {
                metric: _metric_summary(
                    metric_values[label][metric],
                    baseline[metric],
                    samples=bootstrap_samples,
                )
                for metric in ("precision_at_k", "recall_at_k", "ndcg_at_k")
            }

        report["by_search_mode"][mode] = {
            "query_families": len(mode_rows),
            "candidate_pool_size_mean": round(
                sum(len(row["candidates"]) for row in mode_rows) / len(mode_rows), 3
            ),
            "baseline_unique_eligible_families_mean": round(
                sum(unique_counts) / len(unique_counts), 3
            ) if unique_counts else 0.0,
            "baseline": {
                metric: _metric_summary(
                    baseline[metric], baseline[metric], samples=bootstrap_samples
                )
                for metric in ("precision_at_k", "recall_at_k", "ndcg_at_k")
            },
            "ablations": ablations,
            "active_signals": signals,
            "eligibility_policy": "fixed_to_production_baseline_for_all_ablation_runs",
        }

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Human-judged held-out JSONL dataset.")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON report.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--minimum-queries-per-mode", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    args = parser.parse_args(argv)

    try:
        report = compare_rows(
            _read_jsonl(args.input),
            k=args.k,
            minimum_queries_per_mode=args.minimum_queries_per_mode,
            bootstrap_samples=args.bootstrap_samples,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as error:
        print(f"ranking ablation failed: {error}", file=sys.stderr)
        return 2

    print(
        f"wrote {args.output}; queries={report['queries']}; "
        f"modes={len(report['by_search_mode'])}; k={report['k']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
