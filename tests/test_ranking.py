from app.core.ranking import rerank_candidate


def test_global_and_crop_similarity_are_separate_signals():
    score_without_crop, parts_without_crop = rerank_candidate(
        0.8, {}, {}, "same_outfit", crop_similarity=None
    )
    score_with_crop, parts_with_crop = rerank_candidate(
        0.8, {}, {}, "same_outfit", crop_similarity=0.95
    )
    assert score_with_crop > score_without_crop
    assert "region_crop_cosine" in parts_with_crop
    assert "region_crop_cosine" not in parts_without_crop


def test_same_cut_different_color_does_not_reward_color_overlap():
    query = {"garment_categories": ["dress"], "cuts": ["one_shoulder"], "colors": ["olive"]}
    candidate = {"garment_categories": ["dress"], "cuts": ["one_shoulder"], "colors": ["red"]}
    same_cut, details = rerank_candidate(0.7, query, candidate, "same_cut_different_color")
    exact_color, _ = rerank_candidate(0.7, query, candidate, "same_color_palette")
    assert details["attribute_cut"] == 1.0
    assert details["attribute_color"] == 0.0
    assert same_cut > exact_color


def test_score_is_clamped_to_unit_interval():
    score, _ = rerank_candidate(1.5, {}, {}, "exact_visual_match", crop_similarity=-0.1)
    assert 0 <= score <= 1


def test_detailed_garment_attributes_contribute_to_search_score():
    query = {
        "garment_categories": ["blouse"], "cuts": ["one-shoulder cut"],
        "lengths_and_sleeves": ["short sleeves"],
        "neckline_and_construction": ["one-shoulder neckline"],
        "fabric_appearance": ["satin-like sheen"],
    }
    candidate = {
        "garment_categories": ["blouse"], "cuts": ["one-shoulder cut"],
        "lengths_and_sleeves": ["short sleeves"],
        "neckline_and_construction": ["one-shoulder neckline"],
        "fabric_appearance": ["satin-like sheen"],
    }
    score, components = rerank_candidate(0.55, query, candidate, "garment_specific", 0.7)
    assert components["attribute_length"] == 1.0
    assert components["attribute_sleeves"] == 1.0
    assert components["attribute_neckline"] == 1.0
    assert components["attribute_fabric"] == 1.0
    assert score > 0.55


def test_region_attributes_reward_matching_garment_crops():
    query = {"region_attributes": [{"garment_categories": ["blouse"], "cuts": ["one-shoulder"], "colors": ["olive"]}]}
    candidate = {"region_attributes": [{"garment_categories": ["blouse"], "cuts": ["one-shoulder"], "colors": ["olive"]}]}
    other = {"region_attributes": [{"garment_categories": ["trousers"], "cuts": ["wide-leg"], "colors": ["black"]}]}
    matching_score, matching_parts = rerank_candidate(0.5, query, candidate, "garment_specific")
    other_score, _ = rerank_candidate(0.5, query, other, "garment_specific")
    assert matching_score > other_score
    assert matching_parts["region_attribute_match"] == 1.0


def test_same_cut_different_color_ignores_region_color_mismatch():
    query = {"region_attributes": [{"garment_categories": ["dress"], "cuts": ["A-line"], "colors": ["olive"]}]}
    candidate = {"region_attributes": [{"garment_categories": ["dress"], "cuts": ["A-line"], "colors": ["red"]}]}
    score, parts = rerank_candidate(0.55, query, candidate, "same_cut_different_color")
    assert parts["region_attribute_match"] == 1.0
    assert score > 0.55
