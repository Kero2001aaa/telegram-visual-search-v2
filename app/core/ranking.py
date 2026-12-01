from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from math import isfinite, sqrt
from typing import Any

# Each mode has its own complete score budget. Missing evidence contributes
# zero and is never removed from the denominator.
MODE_PROFILES: dict[str, dict[str, float]] = {
    "exact_visual_match": {"global": 0.82, "crop": 0.18},
    "same_outfit": {
        "global": 0.22, "crop": 0.18, "category": 0.12, "cut": 0.13,
        "color": 0.10, "pattern": 0.08, "style": 0.08, "length": 0.03,
        "sleeves": 0.02, "neckline": 0.02, "fabric": 0.01,
        "accessory": 0.005, "footwear": 0.005,
    },
    "same_category": {
        "global": 0.12, "crop": 0.08, "category": 0.60, "cut": 0.06,
        "length": 0.04, "sleeves": 0.03, "neckline": 0.03, "color": 0.01,
        "pattern": 0.01, "style": 0.01, "fabric": 0.01,
    },
    "similar_style": {
        "global": 0.15, "crop": 0.12, "style": 0.32, "pattern": 0.18,
        "cut": 0.10, "color": 0.04, "category": 0.04, "fabric": 0.02,
        "length": 0.01, "sleeves": 0.01, "neckline": 0.01,
    },
    "same_color_palette": {
        "global": 0.12, "crop": 0.08, "color": 0.66, "pattern": 0.04,
        "category": 0.04, "style": 0.02, "cut": 0.01, "length": 0.01,
        "neckline": 0.005, "fabric": 0.005, "sleeves": 0.01,
    },
    "same_cut_different_color": {
        "global": 0.10, "crop": 0.10, "cut": 0.48, "category": 0.14,
        "neckline": 0.06, "length": 0.04, "sleeves": 0.03, "pattern": 0.02,
        "style": 0.01, "fabric": 0.02,
    },
    "garment_specific": {
        "global": 0.10, "crop": 0.18, "category": 0.20, "cut": 0.22,
        "color": 0.08, "pattern": 0.06, "style": 0.03, "length": 0.04,
        "sleeves": 0.03, "neckline": 0.03, "fabric": 0.02,
        "accessory": 0.005, "footwear": 0.005,
    },
}

MODE_LABELS = {
    "exact_visual_match": "تطابق بصري دقيق",
    "same_outfit": "نفس الطقم",
    "same_category": "نفس فئة الملابس",
    "similar_style": "ستايل مشابه",
    "same_color_palette": "نفس لوحة الألوان",
    "same_cut_different_color": "نفس القَصّة مع لون مختلف",
    "garment_specific": "قطعة ملابس محددة",
}

# Region evidence is blended into the final score only when deep region annotations exist.
# The mode weights are deliberately different: cut/color/category requests must not
# collapse back to the same whole-image cosine ranking.
REGION_MODE_WEIGHTS = {
    "exact_visual_match": 0.0,
    "same_outfit": 0.18,
    "same_category": 0.22,
    "similar_style": 0.24,
    "same_color_palette": 0.30,
    "same_cut_different_color": 0.30,
    "garment_specific": 0.35,
}

FIELD_DIRECT_KEYS = {
    "category": ("garment_categories",),
    "cut": ("cuts",),
    "color": ("colors",),
    "pattern": ("patterns",),
    "style": ("style_tags", "style"),
    "length": ("lengths", "lengths_and_sleeves"),
    "sleeves": ("sleeve_types", "lengths_and_sleeves"),
    "neckline": ("neckline_and_construction",),
    "fabric": ("fabric_appearance",),
    "accessory": ("accessories", "accessories_and_footwear"),
    "footwear": ("footwear", "accessories_and_footwear"),
}
FIELD_SCORE_KEYS = {
    "category": ("garment_categories",),
    "cut": ("fit_and_cut", "cuts"),
    "color": ("colors",),
    "pattern": ("patterns_and_surface", "patterns"),
    "style": ("style", "style_tags"),
    "length": ("lengths_and_sleeves", "lengths"),
    "sleeves": ("lengths_and_sleeves", "sleeve_types"),
    "neckline": ("neckline_and_construction",),
    "fabric": ("fabric_appearance",),
    "accessory": ("accessories_and_footwear", "accessories"),
    "footwear": ("accessories_and_footwear", "footwear"),
}
REGION_FIELD_WEIGHTS = {
    "category": 0.22, "color": 0.12, "cut": 0.20, "pattern": 0.13,
    "length": 0.08, "sleeves": 0.08, "neckline": 0.09, "fabric": 0.08,
}
_COLOR_PATTERNS = {
    # Preserve meaningful shades for palette ranking; similar shades remain related.
    "olive_green": r"\bolive(?: green)?\b",
    "sage_green": r"\bsage(?: green)?\b",
    "emerald_green": r"\bemerald(?: green)?\b",
    "mint_green": r"\bmint(?: green)?\b",
    "teal": r"\bteal\b",
    "navy_blue": r"\bnavy(?: blue)?\b",
    "cobalt_blue": r"\bcobalt(?: blue)?\b",
    "light_blue": r"\blight blue\b",
    "burgundy": r"\b(burgundy|maroon|wine)\b",
    "blush_pink": r"\b(blush|rose pink)\b",
    "lavender": r"\b(lavender|lilac)\b",
    "mustard_yellow": r"\bmustard\b",
    "charcoal_gray": r"\bcharcoal\b",
    "camel": r"\bcamel\b",
    "khaki": r"\bkhaki\b",
    "black": r"\bblack\b",
    "white": r"\b(white|off[- ]white|ivory|cream)\b",
    "gray": r"\b(gray|grey|silver)\b",
    "brown": r"\b(brown|chocolate|coffee|mocha)\b",
    "beige": r"\b(beige|taupe|sand)\b",
    "red": r"\bred\b",
    "pink": r"\bpink\b",
    "orange": r"\b(orange|rust|terracotta)\b",
    "yellow": r"\byellow\b",
    "green": r"\bgreen\b",
    "blue": r"\b(blue|azure)\b",
    "purple": r"\b(purple|violet)\b",
    "multicolor": r"\b(multicolor|multi[- ]colou?r|color[- ]blocking)\b",
}

_COLOR_FAMILIES = (
    frozenset({"olive_green", "sage_green", "emerald_green", "mint_green", "green"}),
    frozenset({"navy_blue", "cobalt_blue", "light_blue", "blue"}),
    frozenset({"red", "burgundy"}),
    frozenset({"pink", "blush_pink"}),
    frozenset({"yellow", "mustard_yellow"}),
    frozenset({"gray", "charcoal_gray"}),
    frozenset({"brown", "camel", "khaki", "beige"}),
    frozenset({"purple", "lavender"}),
    frozenset({"orange"}),
)

def color_label_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    for family in _COLOR_FAMILIES:
        if left in family and right in family:
            return 0.72
    close_neutrals = {
        frozenset({"black", "charcoal_gray"}): 0.65,
        frozenset({"white", "gray"}): 0.65,
        frozenset({"white", "beige"}): 0.45,
        frozenset({"black", "brown"}): 0.35,
    }
    for pair, score in close_neutrals.items():
        if {left, right} == pair:
            return score
    if "teal" in {left, right} and {left, right} <= {
        "teal", "olive_green", "sage_green", "emerald_green", "mint_green",
        "green", "navy_blue", "cobalt_blue", "light_blue", "blue",
    }:
        return 0.55
    if {left, right} <= {"red", "pink", "blush_pink", "burgundy"}:
        return 0.35
    return 0.0


def _as_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [str(part).strip() for part in value if str(part).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _clean_label(value: Any) -> str:
    label = str(value or "").casefold().replace("_", " ").replace("-", " ")
    label = re.sub(r"\s+", " ", label).strip()
    for prefix in ("a ", "an ", "the "):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    return label


def _canonical_label(field: str, value: Any) -> str | None:
    label = _clean_label(value)
    if not label:
        return None
    if field == "category":
        patterns = (
            ("dress", r"\bdress\b"), ("skirt", r"\bskirt\b"),
            ("trousers", r"\b(trousers|pants)\b"), ("jeans", r"\bjeans\b"),
            ("shorts", r"\bshorts\b"), ("blouse", r"\bblouse\b"),
            ("shirt", r"\b(button[- ]down|long[- ]sleeve shirt|shirt)\b"),
            ("t_shirt", r"\b(t[- ]?shirt|tee)\b"), ("polo", r"\bpolo\b"),
            ("top", r"\b(crop top|top|tunic)\b"), ("sweater", r"\b(sweater|jumper)\b"),
            ("cardigan", r"\bcardigan\b"), ("hoodie", r"\bhoodie\b"),
            ("sweatshirt", r"\bsweatshirt\b"), ("blazer", r"\bblazer\b"),
            ("jacket", r"\bjacket\b"), ("coat", r"\b(coat|trench coat)\b"),
            ("vest", r"\bvest\b"), ("jumpsuit", r"\bjumpsuit\b"),
            ("tracksuit", r"\btracksuit\b"), ("swimwear", r"\b(swimwear|swimsuit|bikini)\b"),
            ("sari", r"\bsari\b"), ("headwear", r"\b(hijab|head wrap|head covering|turban|hat|cap)\b"),
            ("bag", r"\b(handbag|backpack|bag)\b"),
            ("footwear", r"\b(boots?|sneakers?|shoes?|sandals?|heels?)\b"),
        )
        for canonical, pattern in patterns:
            if re.search(pattern, label):
                return canonical
    if field == "color":
        for canonical, pattern in _COLOR_PATTERNS.items():
            if re.search(pattern, label):
                return canonical
    if field == "cut":
        patterns = (
            ("bodycon", r"\b(bodycon|close fitting|tight fitting)\b"),
            ("ruching", r"\b(ruched|ruching)\b"),
            ("one_shoulder", r"\bone shoulder\b"), ("off_shoulder", r"\boff shoulder\b"),
            ("wide_leg", r"\bwide leg\b"), ("straight_leg", r"\bstraight leg\b"),
            ("a_line", r"\ba line\b"), ("oversized", r"\boversized\b"),
            ("loose", r"\bloose fit\b"), ("slim", r"\bslim fit\b"),
            ("flared", r"\bflared\b"), ("wrap", r"\bwrap\b"),
            ("pleated", r"\bpleat(ed|s)?\b"), ("high_waisted", r"\bhigh waisted\b"),
            ("low_waisted", r"\blow waisted\b"), ("asymmetric", r"\basymmetric\b"),
        )
        for canonical, pattern in patterns:
            if re.search(pattern, label):
                return canonical
    if field == "pattern":
        patterns = (
            ("striped", r"\b(stripe|striped|stripes)\b"),
            ("floral", r"\b(floral|flower print)\b"), ("plaid", r"\b(plaid|tartan|checkered)\b"),
            ("polka_dot", r"\bpolka dots?\b"), ("animal_print", r"\b(animal print|leopard print|zebra print)\b"),
            ("solid", r"\bsolid colou?r\b"), ("color_blocking", r"\bcolor blocking\b"),
        )
        for canonical, pattern in patterns:
            if re.search(pattern, label):
                return canonical
    if field in {"length", "sleeves"}:
        is_sleeve = bool(re.search(r"\b(sleeve|sleeveless|dropped shoulder)\b", label))
        if field == "length" and is_sleeve:
            return None
        if field == "sleeves" and not is_sleeve:
            return None
        if field == "sleeves":
            if "sleeveless" in label:
                return "sleeveless"
            if "long sleeve" in label:
                return "long_sleeve"
            if "short sleeve" in label:
                return "short_sleeve"
    if field == "footwear":
        return label if re.search(r"\b(boots?|sneakers?|shoes?|sandals?|heels?)\b", label) else None
    if field == "accessory" and re.search(r"\b(boots?|sneakers?|shoes?|sandals?|heels?)\b", label):
        return None
    return label


def merge_attribute_payloads(attributes: Any, annotation: Any = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if isinstance(annotation, Mapping):
        nested = annotation.get("attributes")
        if isinstance(nested, Mapping):
            result.update(nested)
        for key in ("garment_categories", "colors", "cuts", "patterns", "style_tags",
                    "lengths", "sleeve_types", "neckline_and_construction",
                    "fabric_appearance", "accessories", "footwear", "region_attributes",
                    "attribute_scores", "lengths_and_sleeves", "accessories_and_footwear"):
            if key not in result and key in annotation:
                result[key] = annotation[key]
    if isinstance(attributes, Mapping):
        result.update(attributes)
    return result


def _attribute_sources(attributes: Mapping[str, Any], include_regions: bool = True) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = [attributes]
    regions = attributes.get("region_attributes")
    if include_regions and isinstance(regions, list):
        for region in regions:
            if not isinstance(region, Mapping):
                continue
            label = _clean_label(region.get("label"))
            if re.search(r"\b(human face|face|woman|man|person|background|wall|floor|bed)\b", label):
                score_map = region.get("attribute_scores")
                category_scores = score_map.get("garment_categories", []) if isinstance(score_map, Mapping) else []
                has_garment = bool(_as_values(region.get("garment_categories"))) or any(
                    isinstance(entry, Mapping) and _canonical_label("category", entry.get("label"))
                    for entry in category_scores
                )
                if not has_garment:
                    continue
            sources.append(region)
    return sources


def _attribute_distribution(attributes: Mapping[str, Any], field: str, include_regions: bool = True) -> dict[str, float] | None:
    evidence: dict[str, float] = {}
    for source_index, source in enumerate(_attribute_sources(attributes, include_regions)):
        local: dict[str, float] = {}
        for key in FIELD_DIRECT_KEYS[field]:
            for label in _as_values(source.get(key)):
                canonical = _canonical_label(field, label)
                if canonical:
                    local[canonical] = max(local.get(canonical, 0.0), 1.0)

        score_map = source.get("attribute_scores")
        if isinstance(score_map, Mapping):
            scored: dict[str, float] = {}
            for key in FIELD_SCORE_KEYS[field]:
                entries = score_map.get(key)
                if not isinstance(entries, list):
                    continue
                for entry in entries[:8]:
                    if not isinstance(entry, Mapping):
                        continue
                    canonical = _canonical_label(field, entry.get("label"))
                    try:
                        score = float(entry.get("score"))
                    except (TypeError, ValueError):
                        continue
                    if canonical and isfinite(score) and score > 0:
                        scored[canonical] = max(scored.get(canonical, 0.0), score)
            if scored:
                maximum = max(scored.values())
                for label, score in scored.items():
                    relative = sqrt(score / maximum) if maximum > 0 else 0.0
                    local[label] = max(local.get(label, 0.0), relative * 0.90)
        source_weight = 1.0 if source_index == 0 else 0.85
        for label, value in local.items():
            evidence[label] = max(evidence.get(label, 0.0), value * source_weight)

    if not evidence:
        return None
    total = sum(evidence.values())
    return {label: value / total for label, value in evidence.items()} if total > 0 else None


def attribute_similarity(query_attributes: Mapping[str, Any], candidate_attributes: Mapping[str, Any], field: str) -> float | None:
    query = _attribute_distribution(query_attributes, field)
    candidate = _attribute_distribution(candidate_attributes, field)
    if not query or not candidate:
        return None
    if field == "color":
        # Soft palette similarity: exact shade=1.0, nearby shade family=0.72,
        # clearly different hue families=0.0.
        return round(sum(
            sqrt(query_weight * candidate_weight) * color_label_similarity(query_label, candidate_label)
            for query_label, query_weight in query.items()
            for candidate_label, candidate_weight in candidate.items()
        ), 6)

    overlap = sum(min(value, candidate.get(label, 0.0)) for label, value in query.items())
    bhattacharyya = sum(sqrt(value * candidate.get(label, 0.0)) for label, value in query.items())
    return round(max(0.0, min(1.0, 0.70 * bhattacharyya + 0.30 * overlap)), 6)


def _region_pair_score(query_region: Mapping[str, Any], candidate_region: Mapping[str, Any],
                       weights: Mapping[str, float]) -> float | None:
    query_single = {"region_attributes": [query_region]}
    candidate_single = {"region_attributes": [candidate_region]}
    parts = [
        (weight, value)
        for field, weight in weights.items()
        if (value := attribute_similarity(query_single, candidate_single, field)) is not None
    ]
    if not parts:
        return None
    return sum(weight * value for weight, value in parts) / sum(weight for weight, _ in parts)


def _region_mode_weights(mode: str) -> dict[str, float]:
    if mode == "same_cut_different_color":
        # Color is deliberately excluded; garment construction dominates.
        return {
            "cut": 0.46, "category": 0.18, "length": 0.12,
            "sleeves": 0.10, "neckline": 0.09, "fabric": 0.05,
        }
    if mode == "same_color_palette":
        return {"color": 0.70, "category": 0.15, "pattern": 0.10, "cut": 0.05}
    if mode == "similar_style":
        return {
            "style": 0.32, "pattern": 0.24, "cut": 0.18,
            "fabric": 0.16, "color": 0.05, "category": 0.05,
        }
    if mode == "same_category":
        return {
            "category": 0.72, "cut": 0.10, "length": 0.08,
            "sleeves": 0.05, "neckline": 0.05,
        }
    if mode == "garment_specific":
        return {
            "category": 0.25, "cut": 0.25, "neckline": 0.15,
            "length": 0.10, "sleeves": 0.10, "fabric": 0.10, "pattern": 0.05,
        }
    return dict(REGION_FIELD_WEIGHTS)


def region_attribute_match(
    query_regions: Any, candidate_regions: Any, *, mode: str
) -> tuple[float | None, float]:
    """Return a one-to-one region score and query-region coverage.

    Each candidate region can satisfy at most one query region. Unmatched query
    regions contribute zero to the score denominator, so a single generic crop
    cannot be reused to claim that a multi-item outfit was matched.
    """
    if not isinstance(query_regions, list) or not isinstance(candidate_regions, list):
        return None, 0.0
    query_regions = [region for region in query_regions if isinstance(region, Mapping)]
    candidate_regions = [region for region in candidate_regions if isinstance(region, Mapping)]
    if not query_regions or not candidate_regions:
        return None, 0.0

    # The extractor currently emits at most three garment regions. Bound legacy
    # or hand-edited payloads to keep exact assignment predictable and safe.
    query_regions = query_regions[:8]
    candidate_regions = candidate_regions[:12]
    weights = _region_mode_weights(mode)
    matrix = [
        [_region_pair_score(query, candidate, weights) for candidate in candidate_regions]
        for query in query_regions
    ]

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def assign(query_index: int, used_candidates: int) -> tuple[float, int]:
        if query_index >= len(query_regions):
            return 0.0, 0
        # Leaving a query region unmatched is always allowed and scores zero.
        best_total, best_count = assign(query_index + 1, used_candidates)
        for candidate_index, pair_score in enumerate(matrix[query_index]):
            if pair_score is None or used_candidates & (1 << candidate_index):
                continue
            tail_total, tail_count = assign(
                query_index + 1, used_candidates | (1 << candidate_index)
            )
            total = pair_score + tail_total
            count = 1 + tail_count
            if total > best_total + 1e-12 or (
                abs(total - best_total) <= 1e-12 and count > best_count
            ):
                best_total, best_count = total, count
        return best_total, best_count

    total_score, matched_count = assign(0, 0)
    coverage = matched_count / len(query_regions)
    if matched_count == 0:
        return None, 0.0
    # Missing query regions remain in the denominator as zero-valued evidence.
    return round(total_score / len(query_regions), 6), round(coverage, 6)


def region_attribute_similarity(query_regions: Any, candidate_regions: Any, *, mode: str) -> float | None:
    """Compatibility wrapper returning the assignment score only."""
    score, _coverage = region_attribute_match(query_regions, candidate_regions, mode=mode)
    return score


def _mode_match(mode: str, similarities: Mapping[str, float | None], coverage: float,
                region_score: float | None = None, region_coverage: float = 0.0) -> bool:
    region_match = region_score is not None and region_score >= 0.55 and region_coverage >= 0.67
    if mode == "exact_visual_match":
        return True
    if mode == "same_outfit" and region_score is not None and region_coverage < 0.67:
        # If the candidate supplies region evidence, a partial outfit cannot
        # pass by reusing one garment's aggregate attributes for the whole outfit.
        return False
    if mode == "same_category":
        return (similarities.get("category") or 0.0) >= 0.12
    if mode == "same_color_palette":
        return (similarities.get("color") or 0.0) >= 0.12 or region_match
    if mode == "same_cut_different_color":
        # Color is intentionally excluded: a different shade must not reduce cut relevance.
        return (similarities.get("cut") or 0.0) >= 0.12 or region_match
    if mode == "similar_style":
        direct_match = max(similarities.get("style") or 0.0, similarities.get("pattern") or 0.0,
                           similarities.get("cut") or 0.0) >= 0.12
        return direct_match or region_match
    if mode == "garment_specific":
        best = max(similarities.get("category") or 0.0, similarities.get("cut") or 0.0,
                   similarities.get("neckline") or 0.0, similarities.get("length") or 0.0,
                   similarities.get("sleeves") or 0.0)
        return (coverage >= 0.12 and best >= 0.12) or region_match
    core = ("category", "cut", "color", "pattern", "style")
    strong = [similarities.get(field) for field in core
              if similarities.get(field) is not None and similarities.get(field) >= 0.10]
    return (coverage >= 0.12 and len(strong) >= 2) or region_match


def rerank_candidate(global_similarity: float, query_attributes: Mapping[str, Any],
                     candidate_attributes: Mapping[str, Any], mode: str,
                     crop_similarity: float | None = None) -> tuple[float, dict[str, float]]:
    profile = MODE_PROFILES.get(mode, MODE_PROFILES["same_outfit"])
    global_score = max(0.0, min(1.0, float(global_similarity)))
    crop_score = max(0.0, min(1.0, float(crop_similarity))) if crop_similarity is not None else 0.0
    similarities: dict[str, float | None] = {
        field: attribute_similarity(query_attributes, candidate_attributes, field)
        for field in FIELD_DIRECT_KEYS
    }
    fields = [field for field in profile if field not in {"global", "crop"}]
    total_attribute_weight = sum(profile[field] for field in fields)
    available_weight = sum(profile[field] for field in fields if similarities.get(field) is not None)
    coverage = available_weight / total_attribute_weight if total_attribute_weight else 0.0
    attribute_score = sum(profile[field] * (similarities.get(field) or 0.0) for field in fields)
    base_score = profile.get("global", 0.0) * global_score + profile.get("crop", 0.0) * crop_score + attribute_score
    region_score, region_coverage = region_attribute_match(
        query_attributes.get("region_attributes"),
        candidate_attributes.get("region_attributes"),
        mode=mode,
    )
    region_weight = REGION_MODE_WEIGHTS.get(mode, REGION_MODE_WEIGHTS["same_outfit"]) if region_score is not None else 0.0
    score = ((1.0 - region_weight) * base_score + region_weight * region_score
             if region_score is not None else base_score)
    matched = _mode_match(mode, similarities, coverage, region_score=region_score, region_coverage=region_coverage)
    details: dict[str, float] = {
        "global_image_cosine": round(global_score, 6),
        "region_crop_cosine": round(crop_score, 6),
        "mode_attribute_score": round(attribute_score / total_attribute_weight, 6) if total_attribute_weight else 0.0,
        "mode_attribute_coverage": round(coverage, 6),
        "mode_match": 1.0 if matched else 0.0,
        "available_signals": float(2 + sum(value is not None for value in similarities.values())),
        "region_attribute_weight": round(region_weight, 6),
        "region_attribute_coverage": round(region_coverage, 6),
    }
    if region_score is not None:
        details["region_attribute_match"] = region_score
        details["region_attribute_contribution"] = round(region_weight * region_score, 6)
    for field, value in similarities.items():
        if value is not None:
            details[f"attribute_{field}"] = value
    return round(max(0.0, min(1.0, score)), 6), details


def build_candidate_ranking_evidence(
    items: list[dict[str, Any]],
    query_attributes: Mapping[str, Any],
    mode: str,
) -> dict[str, dict[str, Any]]:
    """Return server-only ranking features for every retrieved asset, including filtered ones."""
    evidence: dict[str, dict[str, Any]] = {}
    for original in items:
        asset_id = str(original.get("asset_id", "")).strip()
        if not asset_id:
            continue
        attributes = merge_attribute_payloads(
            original.get("attributes_json"), original.get("annotation_json")
        )
        score, components = rerank_candidate(
            original.get("cosine_similarity", 0.0),
            query_attributes,
            attributes,
            mode,
            crop_similarity=original.get("crop_similarity"),
        )
        evidence[asset_id] = {
            "ranking_score": score,
            "score_components": components,
        }
    return evidence


def rank_candidates(items: list[dict[str, Any]], query_attributes: Mapping[str, Any],
                    mode: str, top_k: int, min_score: float = 0.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isfinite(float(min_score)) or not 0.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be a finite ranking-signal threshold between 0 and 1.")
    min_score = float(min_score)
    eligible: list[dict[str, Any]] = []
    coverages: list[float] = []
    filtered = 0
    threshold_filtered = 0
    for original in items:
        item = dict(original)
        attributes = merge_attribute_payloads(item.get("attributes_json"), item.get("annotation_json"))
        score, components = rerank_candidate(item.get("cosine_similarity", 0.0),
                                              query_attributes, attributes, mode,
                                              crop_similarity=item.get("crop_similarity"))
        item["ranking_score"] = score
        item["score_components"] = components
        item["score_type"] = "mode_weighted_ranking_signal_not_probability"
        coverages.append(components["mode_attribute_coverage"])
        if components["mode_match"] != 1.0:
            filtered += 1
            continue
        if score < min_score:
            threshold_filtered += 1
            continue
        eligible.append(item)
    eligible.sort(key=lambda item: item["ranking_score"], reverse=True)

    # Collapse byte-identical Telegram reposts into one visual result while
    # retaining every message link so the user can still open each occurrence.
    duplicate_groups: dict[str, list[dict[str, Any]]] = {}
    for item in eligible:
        digest = str(item.get("sha256") or "").strip().lower()
        identity = f"sha256:{digest}" if re.fullmatch(r"[a-f0-9]{64}", digest) else f"asset:{item.get('asset_id')}"
        duplicate_groups.setdefault(identity, []).append(item)

    grouped_results: list[dict[str, Any]] = []
    for identity, members in duplicate_groups.items():
        primary = dict(members[0])
        sources = []
        for member in members:
            sources.append({
                "asset_id": member.get("asset_id"),
                "chat_id": member.get("chat_id"),
                "message_id": member.get("message_id"),
                "chat_title": member.get("chat_title"),
                "message_date": member.get("message_date"),
                "message_url": member.get("message_url"),
            })
        primary["duplicate_family_key"] = identity
        primary["duplicate_count"] = len(members)
        primary["duplicate_sources"] = sources
        grouped_results.append(primary)

    grouped_results.sort(key=lambda item: item["ranking_score"], reverse=True)
    result = grouped_results[:max(1, int(top_k))]
    diagnostics = {
        "mode": mode, "mode_label": MODE_LABELS.get(mode, MODE_LABELS["same_outfit"]),
        "filter_applied": mode != "exact_visual_match",
        "candidate_count": len(items), "eligible_count": len(eligible),
        "unique_visual_candidates": len(grouped_results),
        "duplicate_occurrences_collapsed": len(eligible) - len(grouped_results),
        "filtered_count": filtered, "threshold_filtered_count": threshold_filtered,
        "min_score_threshold": min_score, "returned_count": len(result),
        "average_attribute_coverage": round(sum(coverages) / len(coverages), 6) if coverages else 0.0,
        "message_ar": (
            "لا توجد صور اجتازت شرط هذا النمط. يلزم وجود سمات ملابس قابلة للمقارنة في الصور المرشحة."
            if mode != "exact_visual_match" and not eligible
            else "لا توجد صور مرشحة في نطاق البحث الحالي." if not items else ""
        ),
    }
    return result, diagnostics


def candidate_pool_size(top_k: int) -> int:
    return min(3000, max(200, max(1, int(top_k)) * 8))
