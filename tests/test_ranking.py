from app.core.ranking import (
    attribute_similarity, build_candidate_ranking_evidence, candidate_pool_size, merge_attribute_payloads,
    rank_candidates, region_attribute_match, region_attribute_similarity, rerank_candidate,
)


def _query():
    return {
        "garment_categories": ["a maxi dress"], "colors": ["olive green"],
        "cuts": ["ruched construction"], "style_tags": ["elegant"],
        "region_attributes": [{
            "garment_categories": ["a maxi dress"], "colors": ["olive green"],
            "cuts": ["ruched construction"],
        }],
    }


def _candidate(asset_id, *, cosine, category, color, cut, style="elegant", crop=None):
    return {
        "asset_id": asset_id, "cosine_similarity": cosine, "crop_similarity": crop,
        "attributes_json": {
            "garment_categories": [category] if category else [],
            "colors": [color] if color else [], "cuts": [cut] if cut else [],
            "style_tags": [style] if style else [],
        },
    }


def test_mode_profiles_produce_different_rankings_for_same_candidates():
    query = _query()
    visual_best = _candidate("visual-best", cosine=0.98, category="wide-leg trousers",
                             color="red", cut="wide-leg cut", style="sporty", crop=0.2)
    attribute_best = _candidate("attribute-best", cosine=0.72, category="a long dress",
                                color="sage green", cut="ruched construction",
                                style="elegant", crop=0.90)
    visual, _ = rank_candidates([visual_best, attribute_best], query, "exact_visual_match", 10)
    category, _ = rank_candidates([visual_best, attribute_best], query, "same_category", 10)
    color, _ = rank_candidates([visual_best, attribute_best], query, "same_color_palette", 10)
    cut, _ = rank_candidates([visual_best, attribute_best], query, "same_cut_different_color", 10)
    assert visual[0]["asset_id"] == "visual-best"
    assert category[0]["asset_id"] == "attribute-best"
    assert color[0]["asset_id"] == "attribute-best"
    assert cut[0]["asset_id"] == "attribute-best"


def test_palette_similarity_distinguishes_exact_nearby_and_different_hues():
    from app.core.ranking import color_label_similarity

    assert color_label_similarity("olive_green", "olive_green") == 1.0
    assert color_label_similarity("olive_green", "sage_green") == 0.72
    assert color_label_similarity("olive_green", "burgundy") == 0.0
    assert color_label_similarity("black", "white") == 0.0
    assert color_label_similarity("teal", "blue") == 0.55


def test_multicolor_palette_similarity_is_one_for_the_same_palette():
    from app.core.ranking import attribute_similarity

    query = {"colors": ["olive green", "black"]}
    exact = {"colors": ["olive green", "black"]}
    nearby = {"colors": ["sage green", "black"]}
    different = {"colors": ["burgundy", "white"]}

    assert attribute_similarity(query, exact, "color") == 1.0
    assert attribute_similarity(query, nearby, "color") == 0.86
    assert attribute_similarity(query, different, "color") == 0.0


def test_color_mode_excludes_candidates_without_color_evidence():
    query = _query()
    no_color = _candidate("unknown-color", cosine=0.99, category="a dress",
                          color=None, cut="ruched construction")
    matching = _candidate("olive", cosine=0.65, category="a dress",
                           color="olive green", cut="ruched construction")
    results, diagnostics = rank_candidates([no_color, matching], query, "same_color_palette", 10)
    assert [item["asset_id"] for item in results] == ["olive"]
    assert diagnostics["filtered_count"] == 1
    assert diagnostics["filter_applied"] is True


def test_cut_mode_is_color_invariant_and_rewards_the_same_cut():
    query = _query()
    red_dress = _candidate("red-dress", cosine=0.60, category="a dress",
                           color="red", cut="ruched construction")
    blue_dress = _candidate("blue-dress", cosine=0.60, category="a dress",
                            color="blue", cut="ruched construction")
    green_trousers = _candidate("green-trousers", cosine=0.99, category="wide-leg trousers",
                                color="olive green", cut="wide-leg cut")
    red_score, red_parts = rerank_candidate(0.60, query, red_dress["attributes_json"],
                                            "same_cut_different_color")
    blue_score, blue_parts = rerank_candidate(0.60, query, blue_dress["attributes_json"],
                                              "same_cut_different_color")
    other_score, other_parts = rerank_candidate(0.99, query, green_trousers["attributes_json"],
                                                 "same_cut_different_color")
    assert red_score == blue_score
    assert red_score > other_score
    assert red_parts["mode_match"] == 1.0
    assert other_parts["mode_match"] == 0.0


def test_siglip_score_arrays_work_when_thresholded_attribute_arrays_are_empty():
    query = {"region_attributes": [{
        "label": "green dress",
        "attribute_scores": {
            "garment_categories": [{"label": "a midi dress", "score": 0.014},
                                   {"label": "a skirt", "score": 0.002}],
            "colors": [{"label": "olive green", "score": 0.013}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.021}],
        },
    }]}
    candidate = {"region_attributes": [{
        "label": "dress",
        "attribute_scores": {
            "garment_categories": [{"label": "a long dress", "score": 0.003},
                                   {"label": "a skirt", "score": 0.001}],
            "colors": [{"label": "sage green", "score": 0.001}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.002}],
        },
    }]}
    assert attribute_similarity(query, candidate, "category") > 0.5
    assert attribute_similarity(query, candidate, "color") == 0.72
    assert attribute_similarity(query, candidate, "cut") == 1.0


def test_nested_legacy_annotation_attributes_are_merged():
    merged = merge_attribute_payloads(
        {"region_attributes": [{"label": "dress"}]},
        {"attributes": {"colors": ["olive green"], "cuts": ["A-line"]}},
    )
    assert merged["colors"] == ["olive green"]
    assert merged["cuts"] == ["A-line"]
    assert merged["region_attributes"] == [{"label": "dress"}]


def test_unknown_attribute_evidence_does_not_pass_strict_modes():
    candidate = _candidate("missing", cosine=0.99, category=None, color=None, cut=None, style=None)
    for mode in ("same_category", "same_color_palette", "same_cut_different_color"):
        _, components = rerank_candidate(0.99, _query(), candidate["attributes_json"], mode)
        assert components["mode_match"] == 0.0


def test_region_similarity_uses_siglip_score_distributions():
    query = [{"label": "dress", "attribute_scores": {
        "colors": [{"label": "olive green", "score": 0.10}],
        "fit_and_cut": [{"label": "ruched construction", "score": 0.20}],
    }}]
    candidate = [{"label": "dress", "attribute_scores": {
        "colors": [{"label": "sage green", "score": 0.02}],
        "fit_and_cut": [{"label": "ruched construction", "score": 0.04}],
    }}]
    assert region_attribute_similarity(query, candidate, mode="same_outfit") == 0.895


def test_candidate_pool_is_expanded_before_final_top_k():
    assert candidate_pool_size(20) == 200
    assert candidate_pool_size(60) == 480
    assert candidate_pool_size(500) == 3000


def test_region_attribute_similarity_contributes_to_final_score_and_mode_eligibility():
    query = {
        "region_attributes": [{
            "label": "dress",
            "attribute_scores": {
                "garment_categories": [{"label": "midi dress", "score": 0.9}],
                "colors": [{"label": "olive green", "score": 0.8}],
                "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
            },
        }],
    }
    matching = {
        "region_attributes": [{
            "label": "dress",
            "attribute_scores": {
                "garment_categories": [{"label": "midi dress", "score": 0.8}],
                "colors": [{"label": "sage green", "score": 0.7}],
                "fit_and_cut": [{"label": "ruched construction", "score": 0.8}],
            },
        }],
    }
    mismatching = {
        "region_attributes": [{
            "label": "trousers",
            "attribute_scores": {
                "garment_categories": [{"label": "wide-leg trousers", "score": 0.9}],
                "colors": [{"label": "burgundy", "score": 0.9}],
                "fit_and_cut": [{"label": "wide-leg cut", "score": 0.9}],
            },
        }],
    }
    matching_score, matching_parts = rerank_candidate(0.60, query, matching, "garment_specific")
    mismatching_score, mismatching_parts = rerank_candidate(0.60, query, mismatching, "garment_specific")
    assert matching_parts["region_attribute_match"] > mismatching_parts["region_attribute_match"]
    assert matching_parts["region_attribute_weight"] > 0
    assert matching_parts["region_attribute_contribution"] > mismatching_parts["region_attribute_contribution"]
    assert matching_score > mismatching_score
    assert matching_parts["mode_match"] == 1.0
    assert mismatching_parts["mode_match"] == 0.0


def test_region_cut_mode_ignores_color_when_comparing_cut():
    query = [{
        "label": "dress",
        "attribute_scores": {
            "garment_categories": [{"label": "dress", "score": 0.8}],
            "colors": [{"label": "olive green", "score": 0.9}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
        },
    }]
    red = [{
        "label": "dress",
        "attribute_scores": {
            "garment_categories": [{"label": "dress", "score": 0.8}],
            "colors": [{"label": "red", "score": 0.9}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
        },
    }]
    blue = [{
        "label": "dress",
        "attribute_scores": {
            "garment_categories": [{"label": "dress", "score": 0.8}],
            "colors": [{"label": "blue", "score": 0.9}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
        },
    }]
    red_score, red_parts = rerank_candidate(
        0.5, {"region_attributes": query}, {"region_attributes": red},
        "same_cut_different_color",
    )
    blue_score, blue_parts = rerank_candidate(
        0.5, {"region_attributes": query}, {"region_attributes": blue},
        "same_cut_different_color",
    )
    assert red_score == blue_score
    assert red_parts["region_attribute_match"] == blue_parts["region_attribute_match"]


def test_region_mode_profiles_emphasize_the_selected_relevance_dimension():
    from app.core.ranking import region_attribute_similarity

    query = [{
        "label": "olive green ruched midi dress",
        "attribute_scores": {
            "garment_categories": [{"label": "midi dress", "score": 0.9}],
            "colors": [{"label": "olive green", "score": 0.9}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
            "patterns_and_surface": [{"label": "solid", "score": 0.9}],
            "style": [{"label": "elegant", "score": 0.9}],
            "fabric_appearance": [{"label": "satin", "score": 0.9}],
        },
    }]
    same_style_different_cut = [{
        "label": "elegant burgundy wide-leg trousers",
        "attribute_scores": {
            "garment_categories": [{"label": "trousers", "score": 0.9}],
            "colors": [{"label": "burgundy", "score": 0.9}],
            "fit_and_cut": [{"label": "wide-leg cut", "score": 0.9}],
            "patterns_and_surface": [{"label": "solid", "score": 0.9}],
            "style": [{"label": "elegant", "score": 0.9}],
            "fabric_appearance": [{"label": "satin", "score": 0.9}],
        },
    }]
    same_cut_different_color = [{
        "label": "red ruched midi dress",
        "attribute_scores": {
            "garment_categories": [{"label": "midi dress", "score": 0.9}],
            "colors": [{"label": "red", "score": 0.9}],
            "fit_and_cut": [{"label": "ruched construction", "score": 0.9}],
            "patterns_and_surface": [{"label": "solid", "score": 0.9}],
            "style": [{"label": "casual", "score": 0.9}],
            "fabric_appearance": [{"label": "cotton", "score": 0.9}],
        },
    }]
    style_score = region_attribute_similarity(
        query, same_style_different_cut, mode="similar_style"
    )
    cut_score = region_attribute_similarity(
        query, same_cut_different_color, mode="same_cut_different_color"
    )
    assert style_score is not None and cut_score is not None
    assert style_score > 0.70
    assert cut_score > 0.75


def test_one_candidate_region_cannot_be_reused_for_multiple_query_regions():
    query_regions = [
        {"label": "dress", "garment_categories": ["midi dress"],
         "colors": ["olive green"], "cuts": ["ruched construction"]},
        {"label": "second garment", "garment_categories": ["midi dress"],
         "colors": ["olive green"], "cuts": ["ruched construction"]},
    ]
    candidate_regions = [
        {"label": "single dress", "garment_categories": ["midi dress"],
         "colors": ["olive green"], "cuts": ["ruched construction"]},
    ]
    score, coverage = region_attribute_match(
        query_regions, candidate_regions, mode="garment_specific"
    )
    assert score == 0.5
    assert coverage == 0.5
    assert region_attribute_similarity(
        query_regions, candidate_regions, mode="garment_specific"
    ) == 0.5


def test_one_to_one_region_matching_uses_distinct_candidate_regions():
    region_a = {"label": "green dress", "garment_categories": ["midi dress"],
                "colors": ["olive green"], "cuts": ["ruched construction"]}
    region_b = {"label": "red trousers", "garment_categories": ["trousers"],
                "colors": ["red"], "cuts": ["wide-leg cut"]}
    score, coverage = region_attribute_match(
        [region_a, region_b], [region_a, region_b], mode="garment_specific"
    )
    assert score == 1.0
    assert coverage == 1.0


def test_low_region_coverage_does_not_qualify_as_a_garment_specific_match():
    query = {
        "region_attributes": [
            {"label": "dress", "garment_categories": ["midi dress"],
             "colors": ["olive green"], "cuts": ["ruched construction"]},
            {"label": "trousers", "garment_categories": ["trousers"],
             "colors": ["black"], "cuts": ["wide-leg cut"]},
        ],
    }
    candidate = {
        "region_attributes": [
            {"label": "dress", "garment_categories": ["midi dress"],
             "colors": ["olive green"], "cuts": ["ruched construction"]},
        ],
    }
    _score, details = rerank_candidate(0.99, query, candidate, "same_outfit")
    assert details["region_attribute_coverage"] == 0.5
    assert details["mode_match"] == 0.0


def test_minimum_ranking_threshold_filters_only_after_mode_match():
    candidates = [
        {
            "asset_id": 1,
            "cosine_similarity": 0.95,
            "attributes_json": {
                "garment_categories": ["midi dress"],
                "colors": ["olive green"],
                "cuts": ["ruched construction"],
            },
        },
        {
            "asset_id": 2,
            "cosine_similarity": 0.30,
            "attributes_json": {
                "garment_categories": ["midi dress"],
                "colors": ["olive green"],
                "cuts": ["ruched construction"],
            },
        },
    ]
    query = {
        "garment_categories": ["midi dress"],
        "colors": ["olive green"],
        "cuts": ["ruched construction"],
    }
    without_threshold, _baseline = rank_candidates(candidates, query, "exact_visual_match", 10)
    with_threshold, diagnostics = rank_candidates(candidates, query, "exact_visual_match", 10, min_score=0.50)
    assert len(without_threshold) == 2
    assert [item["asset_id"] for item in with_threshold] == [1]
    assert diagnostics["min_score_threshold"] == 0.50
    assert diagnostics["threshold_filtered_count"] == 1
    assert diagnostics["filtered_count"] == 0
    assert all(item["score_type"] == "mode_weighted_ranking_signal_not_probability" for item in without_threshold)


def test_minimum_ranking_threshold_rejects_invalid_values():
    import pytest

    candidates = [{"asset_id": 1, "cosine_similarity": 0.8, "attributes_json": {}}]
    with pytest.raises(ValueError):
        rank_candidates(candidates, {}, "exact_visual_match", 10, min_score=-0.1)
    with pytest.raises(ValueError):
        rank_candidates(candidates, {}, "exact_visual_match", 10, min_score=1.1)



def test_candidate_ranking_evidence_retains_all_retrieved_candidates_and_score_components():
    query = _query()
    candidates = [
        _candidate("match", cosine=0.90, category="a maxi dress", color="olive green",
                   cut="ruched construction", style="elegant", crop=0.8),
        _candidate("filtered", cosine=0.95, category="wide-leg trousers", color="red",
                   cut="wide-leg cut", style="sporty", crop=0.1),
    ]
    evidence = build_candidate_ranking_evidence(candidates, query, "same_outfit")
    assert set(evidence) == {"match", "filtered"}
    assert evidence["match"]["score_components"]["mode_match"] == 1.0
    assert evidence["filtered"]["score_components"]["mode_match"] == 0.0
    assert 0.0 <= evidence["match"]["ranking_score"] <= 1.0
    assert "attribute_category" in evidence["match"]["score_components"]
