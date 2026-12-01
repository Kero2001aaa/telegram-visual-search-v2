from __future__ import annotations

import pytest

from models.calibrate_ranking import (
    _feature_vector,
    _fit_pairwise_weights,
    _project_simplex,
    calibrate_rows,
)


def test_project_simplex_returns_nonnegative_unit_sum_weights():
    weights = _project_simplex([1.8, -0.5, 0.7, 0.2])
    assert all(value >= 0 for value in weights)
    assert sum(weights) == pytest.approx(1.0)


def test_feature_vector_preserves_region_blend_and_attribute_evidence():
    values, offset = _feature_vector({
        "global_image_cosine": 0.8,
        "region_crop_cosine": 0.4,
        "attribute_category": 0.5,
        "region_attribute_weight": 0.2,
        "region_attribute_match": 0.9,
    }, ("global", "crop", "category"))
    assert values == pytest.approx([0.64, 0.32, 0.4])
    assert offset == pytest.approx(0.18)


def test_pairwise_fit_moves_weight_toward_the_feature_that_explains_human_grades():
    pairs = [
        ([ -0.8, 0.8], 0.0, 2.0),
        ([ -0.7, 0.7], 0.0, 1.0),
        ([ -0.9, 0.9], 0.0, 2.0),
    ]
    fitted = _fit_pairwise_weights(pairs, [0.5, 0.5], iterations=300)
    assert fitted[1] > fitted[0]
    assert sum(fitted) == pytest.approx(1.0)


def test_calibrator_refuses_to_claim_success_without_human_dataset():
    result = calibrate_rows([])
    assert result["status"] == "insufficient_data"
    assert result["runtime_weights_changed"] is False
    assert result["held_out_test_rows_ignored"] == 0


def test_calibrator_rejects_query_family_leakage_between_splits():
    rows = [
        {
            "query_id": "train-1",
            "query_family_id": "same-family",
            "split": "train",
            "synthetic": False,
            "judgment_source": "human",
            "reviewer_ids": ["owner"],
            "relevance_grades": {"1": 1},
            "ranking_evidence": {},
        },
        {
            "query_id": "test-1",
            "query_family_id": "same-family",
            "split": "test",
        },
    ]
    with pytest.raises(ValueError, match="data leakage"):
        calibrate_rows(rows)
