"""Fit ranking-profile recommendations from independent human judgments.

Only train rows fit weights and validation rows select the recommendation.
Held-out test labels are never read by this module.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from app.core.ranking import MODE_PROFILES

MODELS = ("fashionclip", "moda")
MIN_TRAINING_QUERY_FAMILIES = 30
MIN_VALIDATION_QUERY_FAMILIES = 20
DEFAULT_K = 5


def _project_simplex(values: list[float]) -> list[float]:
    """Euclidean projection onto non-negative weights that sum to one."""
    if not values:
        raise ValueError("A ranking profile must contain at least one feature.")
    ordered = sorted(values, reverse=True)
    cumulative = 0.0
    rho = 0
    for index, value in enumerate(ordered, start=1):
        cumulative += value
        if value + (1.0 - cumulative) / index > 0:
            rho = index
    if rho == 0:
        return [1.0 / len(values)] * len(values)
    theta = (sum(ordered[:rho]) - 1.0) / rho
    projected = [max(0.0, value - theta) for value in values]
    total = sum(projected)
    return [value / total for value in projected]


def _feature_vector(components: dict[str, Any], fields: tuple[str, ...]) -> tuple[list[float], float]:
    """Build profile features while keeping the current region blend fixed."""
    region_weight = float(components.get("region_attribute_weight", 0.0) or 0.0)
    if not math.isfinite(region_weight) or not 0.0 <= region_weight <= 1.0:
        raise ValueError("ranking evidence has an invalid region_attribute_weight.")
    base_scale = 1.0 - region_weight
    values: list[float] = []
    for field in fields:
        component_key = (
            "global_image_cosine" if field == "global"
            else "region_crop_cosine" if field == "crop"
            else f"attribute_{field}"
        )
        value = float(components.get(component_key, 0.0) or 0.0)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"ranking evidence has invalid {component_key}.")
        values.append(value * base_scale)
    region_match = float(components.get("region_attribute_match", 0.0) or 0.0)
    if not math.isfinite(region_match) or not 0.0 <= region_match <= 1.0:
        raise ValueError("ranking evidence has an invalid region_attribute_match.")
    return values, region_match * region_weight


def _query_pairs(
    row: dict[str, Any],
    model: str,
    fields: tuple[str, ...],
) -> list[tuple[list[float], float, float]]:
    evidence = row.get("ranking_evidence", {}).get(model, {})
    grades = {str(key): int(value) for key, value in row["relevance_grades"].items()}
    features: dict[str, tuple[list[float], float, int]] = {}
    for candidate_id in row["candidate_pool_candidate_ids"]:
        key = str(candidate_id)
        item = evidence.get(key)
        if not isinstance(item, dict):
            continue
        components = item.get("score_components")
        if not isinstance(components, dict) or float(components.get("mode_match", 0.0)) != 1.0:
            continue
        if key not in grades:
            continue
        vector, region_offset = _feature_vector(components, fields)
        features[key] = (vector, region_offset, grades[key])

    pairs: list[tuple[list[float], float, float]] = []
    items = list(features.values())
    for index, left in enumerate(items):
        for right in items[index + 1:]:
            left_vector, left_offset, left_grade = left
            right_vector, right_offset, right_grade = right
            if left_grade == right_grade:
                continue
            if left_grade > right_grade:
                high_vector, high_offset = left_vector, left_offset
                low_vector, low_offset = right_vector, right_offset
                grade_weight = float(left_grade - right_grade)
            else:
                high_vector, high_offset = right_vector, right_offset
                low_vector, low_offset = left_vector, left_offset
                grade_weight = float(right_grade - left_grade)
            pairs.append((
                [high - low for high, low in zip(high_vector, low_vector)],
                high_offset - low_offset,
                grade_weight,
            ))
    return pairs


def _fit_pairwise_weights(
    pairs: list[tuple[list[float], float, float]],
    baseline: list[float],
    *,
    iterations: int = 800,
    learning_rate: float = 0.08,
    regularization: float = 0.05,
) -> list[float]:
    """Deterministic pairwise-logistic fit, projected to the baseline simplex."""
    if not pairs:
        raise ValueError("Cannot calibrate a ranking profile without graded candidate pairs.")
    weights = list(baseline)
    pair_total = sum(pair[2] for pair in pairs)
    if pair_total <= 0:
        raise ValueError("Ranking calibration has no positive pair weight.")
    for _ in range(iterations):
        gradient = [
            regularization * (weight - base)
            for weight, base in zip(weights, baseline)
        ]
        for difference, region_offset, pair_weight in pairs:
            margin = sum(weight * value for weight, value in zip(weights, difference)) + region_offset
            if margin >= 40:
                probability = 0.0
            elif margin <= -40:
                probability = 1.0
            else:
                probability = 1.0 / (1.0 + math.exp(margin))
            scale = -probability * pair_weight / pair_total
            for index, value in enumerate(difference):
                gradient[index] += scale * value
        weights = _project_simplex([
            weight - learning_rate * grad
            for weight, grad in zip(weights, gradient)
        ])
    return weights


def _ndcg_at_k(
    row: dict[str, Any],
    model: str,
    fields: tuple[str, ...],
    weights: list[float],
    k: int = DEFAULT_K,
) -> float:
    evidence = row.get("ranking_evidence", {}).get(model, {})
    grades = {str(key): int(value) for key, value in row["relevance_grades"].items()}
    scores: list[tuple[float, int]] = []
    for candidate_id in row["candidate_pool_candidate_ids"]:
        key = str(candidate_id)
        item = evidence.get(key)
        if not isinstance(item, dict):
            continue
        components = item.get("score_components")
        if not isinstance(components, dict) or float(components.get("mode_match", 0.0)) != 1.0:
            continue
        vector, region_offset = _feature_vector(components, fields)
        score = sum(weight * value for weight, value in zip(weights, vector)) + region_offset
        scores.append((score, grades.get(key, 0)))
    scores.sort(key=lambda item: item[0], reverse=True)
    gains = [grade for _score, grade in scores]
    dcg = sum((2 ** grade - 1) / math.log2(index + 2) for index, grade in enumerate(gains[:k]))
    ideal = sorted((grade for grade in grades.values()), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(index + 2) for index, grade in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def _validate_dataset(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seen_query_ids: set[str] = set()
    family_splits: dict[str, str] = {}
    training: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        split = row.get("split")
        family = str(row.get("query_family_id", "")).strip()
        query_id = str(row.get("query_id", "")).strip()
        if split not in {"train", "validation", "test"} or not family or not query_id:
            raise ValueError(f"Row {index} has an invalid split or missing query identity.")
        previous = family_splits.setdefault(family, split)
        if previous != split:
            raise ValueError(
                f"Query family {family} appears in both {previous} and {split}; data leakage is not allowed."
            )
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id: {query_id}.")
        seen_query_ids.add(query_id)
        if split == "test":
            # Do not read test labels, ranking evidence, or model scores.
            continue
        if row.get("synthetic") is not False or row.get("judgment_source") != "human":
            raise ValueError(f"Row {query_id} must be a real human judgment.")
        if not isinstance(row.get("relevance_grades"), dict):
            raise ValueError(f"Row {query_id} is missing complete human relevance grades.")
        if not isinstance(row.get("ranking_evidence"), dict):
            raise ValueError(f"Row {query_id} is missing server-generated ranking evidence.")
        reviewer_ids = row.get("reviewer_ids")
        if not isinstance(reviewer_ids, list) or not reviewer_ids:
            raise ValueError(f"Row {query_id} has no reviewer identity.")
        for value in row["relevance_grades"].values():
            if value not in (0, 1, 2):
                raise ValueError(f"Row {query_id} contains an invalid relevance grade.")
        (training if split == "train" else validation).append(row)
    return training, validation


def calibrate_rows(
    rows: list[dict[str, Any]],
    *,
    minimum_training_queries: int = MIN_TRAINING_QUERY_FAMILIES,
    minimum_validation_queries: int = MIN_VALIDATION_QUERY_FAMILIES,
) -> dict[str, Any]:
    training, validation = _validate_dataset(rows)
    profiles: dict[str, Any] = {}
    insufficient = False
    identity: dict[str, set[tuple[str, str]]] = {model: set() for model in MODELS}
    for row in training + validation:
        for model, revision_field, preprocessing_field in (
            ("fashionclip", "fashionclip_model_revision", "fashionclip_preprocessing_key"),
            ("moda", "moda_model_revision", "moda_preprocessing_key"),
        ):
            identity[model].add((
                str(row.get(revision_field, "")),
                str(row.get(preprocessing_field, "")),
            ))
    for model in MODELS:
        if len(identity[model]) > 1:
            raise ValueError(f"{model} data mixes model revisions or preprocessing identities.")

    for model in MODELS:
        model_profiles: dict[str, Any] = {}
        for mode, profile in MODE_PROFILES.items():
            fields = tuple(profile.keys())
            train_rows = [row for row in training if row.get("search_mode") == mode]
            validation_rows = [row for row in validation if row.get("search_mode") == mode]
            train_pairs = [
                pair
                for row in train_rows
                for pair in _query_pairs(row, model, fields)
            ]
            valid_families = {
                str(row["query_family_id"])
                for row in validation_rows
                if _query_pairs(row, model, fields)
            }
            train_families = {
                str(row["query_family_id"])
                for row in train_rows
                if _query_pairs(row, model, fields)
            }
            if len(train_families) < minimum_training_queries or len(valid_families) < minimum_validation_queries:
                insufficient = True
                model_profiles[mode] = {
                    "status": "insufficient_data",
                    "training_query_families": len(train_families),
                    "required_training_query_families": minimum_training_queries,
                    "validation_query_families": len(valid_families),
                    "required_validation_query_families": minimum_validation_queries,
                    "pair_count": len(train_pairs),
                }
                continue

            baseline = [float(profile[field]) for field in fields]
            fitted = _fit_pairwise_weights(train_pairs, baseline)
            baseline_ndcg = sum(
                _ndcg_at_k(row, model, fields, baseline)
                for row in validation_rows
                if _query_pairs(row, model, fields)
            ) / len(valid_families)
            fitted_ndcg = sum(
                _ndcg_at_k(row, model, fields, fitted)
                for row in validation_rows
                if _query_pairs(row, model, fields)
            ) / len(valid_families)
            delta = fitted_ndcg - baseline_ndcg
            model_profiles[mode] = {
                "status": "validated_recommendation" if delta >= 0.005 else "no_improvement",
                "training_query_families": len(train_families),
                "validation_query_families": len(valid_families),
                "pair_count": len(train_pairs),
                "baseline_validation_ndcg_at_5": round(baseline_ndcg, 6),
                "calibrated_validation_ndcg_at_5": round(fitted_ndcg, 6),
                "delta_ndcg_at_5": round(delta, 6),
                "baseline_weights": dict(zip(fields, baseline)),
                "recommended_weights": dict(zip(fields, [round(value, 8) for value in fitted])),
                "applied_to_runtime": False,
            }
        profiles[model] = model_profiles

    return {
        "status": "insufficient_data" if insufficient else "calibration_evaluated",
        "training_split": "train",
        "selection_split": "validation",
        "held_out_test_rows_ignored": sum(1 for row in rows if row.get("split") == "test"),
        "minimum_training_query_families": minimum_training_queries,
        "minimum_validation_query_families": minimum_validation_queries,
        "reviewer_scope": "human labels only; single-rater datasets cannot estimate inter-rater agreement",
        "profiles": profiles,
        "runtime_weights_changed": False,
    }


def _load_rows(path: Path) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8")
    if not content.strip():
        return []
    if content.lstrip().startswith(("{", "[")):
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            rows = parsed.get("rows")
            if isinstance(rows, list):
                return rows
        if isinstance(parsed, list):
            return parsed
        raise ValueError("JSON input must be a row array or an API export object containing rows.")
    rows = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Human evaluation export JSON or JSONL.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--minimum-training-queries", type=int, default=MIN_TRAINING_QUERY_FAMILIES)
    parser.add_argument("--minimum-validation-queries", type=int, default=MIN_VALIDATION_QUERY_FAMILIES)
    args = parser.parse_args()
    result = calibrate_rows(
        _load_rows(args.input),
        minimum_training_queries=args.minimum_training_queries,
        minimum_validation_queries=args.minimum_validation_queries,
    )
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
