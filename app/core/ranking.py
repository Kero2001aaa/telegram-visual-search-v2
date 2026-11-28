from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Weights are normalized over signals available for a candidate at runtime.
# These are ranking coefficients, not calibrated probabilities.
MODE_WEIGHTS: dict[str, dict[str, float]] = {
    "exact_visual_match": {"global": 0.45, "crop": 0.20, "region": 0.12, "category": 0.05, "cut": 0.035, "color": 0.035, "pattern": 0.025, "style": 0.02, "length": 0.015, "sleeves": 0.015, "neckline": 0.01, "fabric": 0.01, "accessory": 0.005, "footwear": 0.005},
    "same_outfit": {"global": 0.34, "crop": 0.18, "region": 0.12, "category": 0.07, "cut": 0.07, "color": 0.065, "pattern": 0.045, "style": 0.035, "length": 0.02, "sleeves": 0.015, "neckline": 0.01, "fabric": 0.01, "accessory": 0.005, "footwear": 0.005},
    "same_category": {"global": 0.22, "crop": 0.13, "region": 0.12, "category": 0.23, "cut": 0.09, "color": 0.04, "pattern": 0.045, "style": 0.045, "length": 0.025, "sleeves": 0.02, "neckline": 0.01, "fabric": 0.01, "accessory": 0.005, "footwear": 0.005},
    "similar_style": {"global": 0.27, "crop": 0.15, "region": 0.12, "category": 0.07, "cut": 0.10, "color": 0.035, "pattern": 0.06, "style": 0.13, "length": 0.02, "sleeves": 0.01, "neckline": 0.01, "fabric": 0.01, "accessory": 0.005, "footwear": 0.005},
    "same_color_palette": {"global": 0.22, "crop": 0.10, "region": 0.12, "category": 0.045, "cut": 0.02, "color": 0.40, "pattern": 0.04, "style": 0.035, "length": 0.01, "sleeves": 0.005, "neckline": 0.005, "fabric": 0.01, "accessory": 0.005, "footwear": 0.005},
    "same_cut_different_color": {"global": 0.29, "crop": 0.17, "region": 0.15, "category": 0.15, "cut": 0.19, "color": 0.0, "pattern": 0.025, "style": 0.02, "length": 0.02, "sleeves": 0.015, "neckline": 0.015, "fabric": 0.005, "accessory": 0.005, "footwear": 0.005},
    "garment_specific": {"global": 0.24, "crop": 0.25, "region": 0.16, "category": 0.17, "cut": 0.10, "color": 0.025, "pattern": 0.015, "style": 0.015, "length": 0.01, "sleeves": 0.005, "neckline": 0.005, "fabric": 0.005, "accessory": 0.005, "footwear": 0.005},
}

ATTRIBUTE_FIELDS = {
    "category": "garment_categories",
    "cut": "cuts",
    "color": "colors",
    "pattern": "patterns",
    "style": "style_tags",
    "length": "lengths",
    "sleeves": "sleeve_types",
    "neckline": "neckline_and_construction",
    "fabric": "fabric_appearance",
    "accessory": "accessories",
    "footwear": "footwear",
}
REGION_FIELDS = ("garment_categories", "colors", "cuts", "patterns", "lengths", "sleeve_types", "neckline_and_construction", "fabric_appearance")
REGION_FIELD_WEIGHTS = {
    "garment_categories": 0.22,
    "colors": 0.12,
    "cuts": 0.20,
    "patterns": 0.13,
    "lengths": 0.08,
    "sleeve_types": 0.08,
    "neckline_and_construction": 0.09,
    "fabric_appearance": 0.08,
}


def _tokens(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {part.strip().casefold() for part in value.split(",") if part.strip()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return {str(part).strip().casefold() for part in value if str(part).strip()}
    return {str(value).strip().casefold()} if str(value).strip() else set()


def jaccard(left: Any, right: Any) -> float | None:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def region_attribute_similarity(
    query_regions: Any,
    candidate_regions: Any,
    *,
    mode: str,
) -> float | None:
    """Best-match each query garment crop against candidate crops, then average.

    Missing attributes are ignored. For `same_cut_different_color`, color is
    deliberately excluded so a different palette does not reduce the score.
    """
    if not isinstance(query_regions, list) or not isinstance(candidate_regions, list):
        return None
    if not query_regions or not candidate_regions:
        return None

    weights = dict(REGION_FIELD_WEIGHTS)
    if mode == "same_cut_different_color":
        weights.pop("colors", None)
    elif mode == "same_color_palette":
        weights["colors"] = 0.30

    best_per_query: list[float] = []
    for query_region in query_regions:
        if not isinstance(query_region, Mapping):
            continue
        best = None
        for candidate_region in candidate_regions:
            if not isinstance(candidate_region, Mapping):
                continue
            components: list[tuple[float, float]] = []
            for field, weight in weights.items():
                similarity = jaccard(query_region.get(field), candidate_region.get(field))
                if similarity is not None:
                    components.append((weight, similarity))
            if components:
                score = sum(weight * value for weight, value in components) / sum(weight for weight, _ in components)
                best = score if best is None else max(best, score)
        if best is not None:
            best_per_query.append(best)
    return sum(best_per_query) / len(best_per_query) if best_per_query else None


def rerank_candidate(
    global_similarity: float,
    query_attributes: Mapping[str, Any],
    candidate_attributes: Mapping[str, Any],
    mode: str,
    crop_similarity: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Fuse global, garment-crop, region-attribute and observable attribute signals."""
    weights = MODE_WEIGHTS.get(mode, MODE_WEIGHTS["same_outfit"])
    signals: dict[str, float] = {"global": max(0.0, min(1.0, float(global_similarity)))}
    if crop_similarity is not None:
        signals["crop"] = max(0.0, min(1.0, float(crop_similarity)))

    region_score = region_attribute_similarity(
        query_attributes.get("region_attributes"),
        candidate_attributes.get("region_attributes"),
        mode=mode,
    )
    if region_score is not None:
        signals["region"] = region_score

    # Backward-compatible fallback for early v2 records which stored one combined field.
    for component, field in ATTRIBUTE_FIELDS.items():
        query_value = query_attributes.get(field)
        candidate_value = candidate_attributes.get(field)
        legacy_combined = query_attributes.get("lengths_and_sleeves")
        legacy_candidate = candidate_attributes.get("lengths_and_sleeves")
        if component in {"length", "sleeves"} and query_value is None:
            query_value, candidate_value = legacy_combined, legacy_candidate
        if component in {"accessory", "footwear"} and query_value is None:
            query_value = query_attributes.get("accessories_and_footwear")
            candidate_value = candidate_attributes.get("accessories_and_footwear")
        score = jaccard(query_value, candidate_value)
        if score is not None:
            signals[component] = score

    weight_sum = sum(weights.get(key, 0.0) for key in signals)
    score = sum(weights.get(key, 0.0) * value for key, value in signals.items()) / weight_sum
    detail = {"global_image_cosine": round(signals["global"], 6)}
    if "crop" in signals:
        detail["region_crop_cosine"] = round(signals["crop"], 6)
    if "region" in signals:
        detail["region_attribute_match"] = round(signals["region"], 6)
    for key in ATTRIBUTE_FIELDS:
        if key in signals:
            detail[f"attribute_{key}"] = round(signals[key], 6)
    detail["available_signals"] = float(len(signals))
    return round(max(0.0, min(1.0, score)), 6), detail
