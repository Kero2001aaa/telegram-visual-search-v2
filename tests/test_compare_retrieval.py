import pytest

from models.compare_retrieval import SEARCH_MODES, candidate_pool_sha256, compare_rows


def _row(index: int, mode: str = "same_category") -> dict:
    candidate_pool = ["wrong", "match-a", "match-b"]
    return {
        "query_id": f"{mode}-query-{index}",
        "query_family_id": f"family-{index}",
        "search_mode": mode,
        "split": "test",
        "synthetic": False,
        "judgment_source": "human",
        "reviewer_ids": ["reviewer-01"],
        "judgment_guideline_version": "fashion-relevance-v1",
        "judged_at": "2026-11-29T12:00:00Z",
        "candidate_pool_candidate_ids": candidate_pool,
        "candidate_pool_sha256": candidate_pool_sha256(candidate_pool),
        "relevant_candidate_ids": ["match-a", "match-b"],
        "fashionclip_retrieved_candidate_ids": ["wrong", "match-a"],
        "moda_retrieved_candidate_ids": ["match-a", "match-b"],
        "fashionclip_ranked_candidate_ids": ["wrong", "match-a", "match-b"],
        "moda_ranked_candidate_ids": ["match-a", "match-b", "wrong"],
        "fashionclip_model_revision": "main",
        "fashionclip_preprocessing_key": "fashionclip224_center_v1",
        "moda_model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
        "moda_preprocessing_key": "moda_siglip224_squash_bicubic_v1",
    }


def _paired_rows(count: int = 30) -> list[dict]:
    return [
        _row(index, mode)
        for mode in SEARCH_MODES
        for index in range(count)
    ]


def test_paired_comparison_reports_shared_query_metrics_and_bootstrap_delta():
    rows = _paired_rows()
    result = compare_rows(rows, ks=(1, 3), minimum_queries=30, bootstrap_samples=200)
    assert result["queries"] == 30 * len(SEARCH_MODES)
    assert result["independent_query_families"] == 30
    assert result["relevance_source"] == "human_judged_shared_candidate_labels"
    assert result["metrics"]["1"]["precision"]["moda"] == 1.0
    assert result["metrics"]["1"]["precision"]["fashionclip"] == 0.0
    assert result["metrics"]["1"]["precision"]["delta_moda_minus_fashionclip"] == 1.0
    assert result["metrics"]["1"]["precision"]["paired_bootstrap_95_ci"] == [1.0, 1.0]
    assert result["by_search_mode"]["same_category"]["queries"] == 30


def test_comparison_rejects_synthetic_or_non_test_rows():
    row = _row(1)
    row["synthetic"] = True
    with pytest.raises(ValueError, match="synthetic=false"):
        compare_rows([row], minimum_queries=1, minimum_queries_per_mode=1, bootstrap_samples=20)
    row = _row(2)
    row["split"] = "train"
    with pytest.raises(ValueError, match="split='test'"):
        compare_rows([row], minimum_queries=1, minimum_queries_per_mode=1, bootstrap_samples=20)


def test_comparison_requires_same_queries_and_unique_rankings():
    rows = [_row(i) for i in range(3)]
    rows[1]["query_id"] = rows[0]["query_id"]
    with pytest.raises(ValueError, match="duplicate query_id"):
        compare_rows(rows, minimum_queries=3, minimum_queries_per_mode=1, bootstrap_samples=20)
    rows = [_row(i) for i in range(3)]
    rows[0]["moda_ranked_candidate_ids"] = ["match-a", "match-a"]
    with pytest.raises(ValueError, match="duplicate moda"):
        compare_rows(rows, minimum_queries=3, minimum_queries_per_mode=1, bootstrap_samples=20)


def test_comparison_refuses_small_test_sets_by_default():
    with pytest.raises(ValueError, match="at least 30"):
        compare_rows([_row(1)])
