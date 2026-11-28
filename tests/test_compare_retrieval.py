import pytest

from models.compare_retrieval import compare_rows


def _row(index: int) -> dict:
    return {
        "query_id": f"query-{index}",
        "split": "test",
        "synthetic": False,
        "relevant_candidate_ids": ["match-a", "match-b"],
        "fashionclip_ranked_candidate_ids": ["wrong", "match-a", "match-b"],
        "moda_ranked_candidate_ids": ["match-a", "match-b", "wrong"],
    }


def test_paired_comparison_reports_shared_query_metrics_and_bootstrap_delta():
    rows = [_row(i) for i in range(30)]
    result = compare_rows(rows, ks=(1, 3), minimum_queries=30, bootstrap_samples=200)
    assert result["queries"] == 30
    assert result["relevance_source"] == "human_judged_shared_candidate_labels"
    assert result["metrics"]["1"]["precision"]["moda"] == 1.0
    assert result["metrics"]["1"]["precision"]["fashionclip"] == 0.0
    assert result["metrics"]["1"]["precision"]["delta_moda_minus_fashionclip"] == 1.0
    assert result["metrics"]["1"]["precision"]["paired_bootstrap_95_ci"] == [1.0, 1.0]


def test_comparison_rejects_synthetic_or_non_test_rows():
    row = _row(1)
    row["synthetic"] = True
    with pytest.raises(ValueError, match="synthetic=false"):
        compare_rows([row], minimum_queries=1, bootstrap_samples=20)
    row = _row(2)
    row["split"] = "train"
    with pytest.raises(ValueError, match="split='test'"):
        compare_rows([row], minimum_queries=1, bootstrap_samples=20)


def test_comparison_requires_same_queries_and_unique_rankings():
    rows = [_row(i) for i in range(3)]
    rows[1]["query_id"] = rows[0]["query_id"]
    with pytest.raises(ValueError, match="duplicate query_id"):
        compare_rows(rows, minimum_queries=3, bootstrap_samples=20)
    rows = [_row(i) for i in range(3)]
    rows[0]["moda_ranked_candidate_ids"] = ["match-a", "match-a"]
    with pytest.raises(ValueError, match="duplicate moda"):
        compare_rows(rows, minimum_queries=3, bootstrap_samples=20)


def test_comparison_refuses_small_test_sets_by_default():
    with pytest.raises(ValueError, match="at least 30"):
        compare_rows([_row(1)])
