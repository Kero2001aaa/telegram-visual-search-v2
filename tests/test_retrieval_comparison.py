import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "models" / "compare_retrieval.py"
spec = importlib.util.spec_from_file_location("compare_retrieval", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _rows(count=30):
    pool = ["asset-a", "asset-b", "asset-c", "asset-d"]
    digest = module.candidate_pool_sha256(pool)
    rows = []
    # Outer mode loop keeps same-mode family duplicates adjacent in test fixtures.
    for mode in module.SEARCH_MODES:
        for index in range(count):
            rows.append({
                "query_id": f"{mode}-query-{index}",
                "query_family_id": f"family-{index}",
                "search_mode": mode,
                "split": "test",
                "synthetic": False,
                "judgment_source": "human",
                "reviewer_ids": ["reviewer-01"],
                "judgment_guideline_version": "fashion-relevance-v1",
                "judged_at": "2026-11-29T12:00:00Z",
                "candidate_pool_candidate_ids": pool,
                "candidate_pool_sha256": digest,
                "relevant_candidate_ids": ["asset-a", "asset-c"],
                "fashionclip_retrieved_candidate_ids": ["asset-a", "asset-b"],
                "moda_retrieved_candidate_ids": ["asset-a", "asset-c"],
                "fashionclip_ranked_candidate_ids": ["asset-b", "asset-a", "asset-c"],
                "moda_ranked_candidate_ids": ["asset-a", "asset-c", "asset-b"],
                "fashionclip_model_revision": "main",
                "fashionclip_preprocessing_key": "fashionclip224_center_v1",
                "moda_model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
                "moda_preprocessing_key": "moda_siglip224_squash_bicubic_v1",
            })
    return rows


def test_paired_evaluation_requires_30_independent_families_per_mode():
    result = module.compare_rows(_rows(), ks=(1, 5), bootstrap_samples=50)
    assert result["queries"] == 30 * len(module.SEARCH_MODES)
    assert result["independent_query_families"] == 30
    assert result["relevance_source"] == "human_judged_shared_candidate_labels"
    assert result["metrics_scope"] == "pooled_diagnostic_only"
    assert set(result["by_search_mode"]) == set(module.SEARCH_MODES)
    assert all(item["queries"] == 30 for item in result["by_search_mode"].values())
    assert all(item["independent_query_families"] == 30 for item in result["by_search_mode"].values())
    for mode in module.SEARCH_MODES:
        per_mode = result["by_search_mode"][mode]["metrics"]["1"]["ndcg"]
        assert per_mode["fashionclip"] < per_mode["moda"]


def test_evaluation_rejects_a_search_mode_with_fewer_than_30_families():
    rows = _rows()
    rows.remove(next(row for row in rows if row["search_mode"] == module.SEARCH_MODES[0]))
    with pytest.raises(ValueError, match="for search mode"):
        module.compare_rows(rows)


def test_evaluation_rejects_duplicate_query_family_within_same_mode():
    rows = _rows()
    rows[1]["query_family_id"] = rows[0]["query_family_id"]
    with pytest.raises(ValueError, match="query_family_id"):
        module.compare_rows(rows)


def test_same_query_family_may_be_reviewed_once_in_each_search_mode():
    result = module.compare_rows(_rows(30), ks=(1,), bootstrap_samples=20)
    assert result["independent_query_families"] == 30
    assert result["queries"] == 210


def test_evaluation_rejects_synthetic_or_nonhuman_judgments():
    rows = _rows()
    rows[0]["judgment_source"] = "synthetic"
    with pytest.raises(ValueError, match="judgment_source"):
        module.compare_rows(rows)
    rows = _rows()
    rows[0]["synthetic"] = True
    with pytest.raises(ValueError, match="synthetic=false"):
        module.compare_rows(rows)


def test_evaluation_rejects_candidate_pool_digest_mismatch():
    rows = _rows()
    rows[0]["candidate_pool_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="candidate_pool_sha256"):
        module.compare_rows(rows)


def test_evaluation_rejects_ranked_items_outside_candidate_pool():
    rows = _rows()
    rows[0]["moda_ranked_candidate_ids"].append("unjudged-candidate")
    with pytest.raises(ValueError, match="outside its candidate pool"):
        module.compare_rows(rows)


def test_paired_rows_must_use_identical_model_versions_and_preprocessing():
    rows = _rows()
    rows[1]["fashionclip_model_revision"] = "1" * 40
    with pytest.raises(ValueError, match="same two model revisions"):
        module.compare_rows(rows)


def test_evaluation_requires_timezone_aware_review_timestamp():
    rows = _rows()
    rows[0]["judged_at"] = "2026-11-29T12:00:00"
    with pytest.raises(ValueError, match="timezone offset"):
        module.compare_rows(rows)


def test_evaluation_requires_one_judgment_guideline_version():
    rows = _rows()
    rows[1]["judgment_guideline_version"] = "other-version"
    with pytest.raises(ValueError, match="one judgment guideline version"):
        module.compare_rows(rows)


def test_evaluation_requires_a_valid_bootstrap_sample_count():
    with pytest.raises(ValueError, match="bootstrap_samples"):
        module.compare_rows(_rows(), bootstrap_samples=1)


def _perfect_rows(count=100):
    rows = _rows(count)
    pool = [f"perfect-{index}" for index in range(5)]
    digest = module.candidate_pool_sha256(pool)
    for row in rows:
        row["candidate_pool_candidate_ids"] = pool
        row["candidate_pool_sha256"] = digest
        row["relevant_candidate_ids"] = pool
        row["fashionclip_retrieved_candidate_ids"] = pool
        row["moda_retrieved_candidate_ids"] = pool
        row["fashionclip_ranked_candidate_ids"] = pool
        row["moda_ranked_candidate_ids"] = pool
    return rows


def test_85_percent_quality_gate_requires_both_models_in_every_mode_and_100_families():
    rows = _perfect_rows(100)
    result = module.compare_rows(
        rows, ks=(1, 5), bootstrap_samples=100,
        minimum_quality_queries_per_mode=100,
    )
    gate = result["quality_gate"]
    assert gate["metric"] == "Precision@5"
    assert gate["target"] == 0.85
    assert gate["scope"] == "each_model_in_each_search_mode"
    assert gate["status"] == "passed"
    assert all(item["status"] == "passed" for item in gate["by_search_mode"].values())
    assert all(
        model["precision_at_5"] == 1.0 and model["bootstrap_95_ci"][0] == 1.0
        for item in gate["by_search_mode"].values()
        for model in item["models"].values()
    )


def test_85_percent_quality_gate_fails_when_one_model_is_below_target():
    rows = _perfect_rows(100)
    pool = rows[0]["candidate_pool_candidate_ids"]
    for row in rows:
        row["fashionclip_ranked_candidate_ids"] = [pool[0], pool[1], pool[2], pool[3], "irrelevant"]
        row["candidate_pool_candidate_ids"] = pool + ["irrelevant"]
        row["candidate_pool_sha256"] = module.candidate_pool_sha256(row["candidate_pool_candidate_ids"])
        row["fashionclip_retrieved_candidate_ids"] = row["candidate_pool_candidate_ids"]
        row["moda_retrieved_candidate_ids"] = row["candidate_pool_candidate_ids"]
    result = module.compare_rows(rows, ks=(5,), bootstrap_samples=100)
    gate = result["quality_gate"]
    assert gate["status"] == "failed"
    first_mode = gate["by_search_mode"][module.SEARCH_MODES[0]]
    assert first_mode["models"]["fashionclip"]["precision_at_5"] == 0.8
    assert first_mode["models"]["fashionclip"]["passed"] is False
    assert first_mode["models"]["moda"]["passed"] is True


def test_85_percent_quality_gate_is_not_evaluated_without_enough_human_queries():
    result = module.compare_rows(_rows(30), ks=(1,), bootstrap_samples=50)
    gate = result["quality_gate"]
    assert gate["status"] == "not_evaluated"
    assert all(
        item["status"] == "not_evaluated"
        for item in gate["by_search_mode"].values()
    )


def test_quality_gate_rejects_invalid_precision_thresholds_and_sample_sizes():
    with pytest.raises(ValueError, match="target_precision_at_5"):
        module.compare_rows(_rows(30), target_precision_at_5=0)
    with pytest.raises(ValueError, match="minimum_quality_queries_per_mode"):
        module.compare_rows(_rows(30), minimum_quality_queries_per_mode=1)


def test_candidate_recall_is_reported_before_reranking_for_each_model():
    result = module.compare_rows(_rows(), ks=(5,), bootstrap_samples=50)
    first_mode = result["by_search_mode"][module.SEARCH_MODES[0]]
    assert first_mode["candidate_recall"]["fashionclip"]["before_reranking"]["candidate_recall"] == 0.5
    assert first_mode["candidate_recall"]["moda"]["before_reranking"]["candidate_recall"] == 1.0
    assert first_mode["candidate_recall"]["fashionclip"]["after_reranking"]["candidate_recall"] == 1.0
    assert first_mode["candidate_recall"]["moda"]["after_reranking"]["candidate_recall"] == 1.0
    assert first_mode["candidate_recall_scope"] == "conditional_on_union_of_model_retrieved_candidate_pools"


def test_evaluator_accepts_a_fully_judged_negative_query():
    rows = _rows()
    rows[0]["relevant_candidate_ids"] = []
    rows[0]["fully_judged_negative"] = True
    result = module.compare_rows(rows, ks=(1,), bootstrap_samples=20)
    first_mode = result["by_search_mode"][module.SEARCH_MODES[0]]
    assert first_mode["metrics"]["1"]["precision"]["fashionclip"] == 0.0


def test_graded_relevance_changes_ndcg_but_keeps_binary_precision_semantics():
    rows = _rows()
    rows[0]["relevance_grades"] = {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}
    rows[0]["relevant_candidate_ids"] = ["asset-a", "asset-c"]
    ranked = rows[0]["fashionclip_ranked_candidate_ids"]
    graded = module._query_metrics(ranked, {"asset-a", "asset-c"}, 3, rows[0]["relevance_grades"])
    binary = module._query_metrics(ranked, {"asset-a", "asset-c"}, 3)
    assert graded["precision"] == binary["precision"]
    assert graded["ndcg"] != binary["ndcg"]


def test_reviewer_agreement_is_not_claimed_for_a_single_reviewer():
    result = module.compare_rows(_rows(), ks=(1,), bootstrap_samples=20)
    assert result["reviewer_agreement"]["status"] == "not_estimable_single_or_missing_reviewer"


def test_fleiss_kappa_reports_perfect_agreement_for_two_reviewers():
    row = _rows()[0]
    row["reviewer_ids"] = ["reviewer-01", "reviewer-02"]
    row["reviewer_judgments"] = [
        {"reviewer_id": "reviewer-01", "relevance_grades": {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}},
        {"reviewer_id": "reviewer-02", "relevance_grades": {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}},
    ]
    # Apply the same reviewer set and complete judgments to all query rows.
    rows = _rows()
    for row in rows:
        row["reviewer_ids"] = ["reviewer-01", "reviewer-02"]
        row["reviewer_judgments"] = [
            {"reviewer_id": "reviewer-01", "relevance_grades": {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}},
            {"reviewer_id": "reviewer-02", "relevance_grades": {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}},
        ]
        row["relevance_grades"] = {"asset-a": 2, "asset-b": 0, "asset-c": 1, "asset-d": 0}
    report = module.compare_rows(rows, ks=(1,), bootstrap_samples=20)["reviewer_agreement"]
    assert report["status"] == "estimated"
    assert report["mean_kappa"] == 1.0


def _add_complete_corpus_audit(rows):
    corpus_ids = ["asset-a", "asset-b", "asset-c", "asset-d", "asset-e", "asset-f"]
    corpus_digest = module.candidate_pool_sha256(corpus_ids)
    for row in rows:
        row["retrieval_corpus_candidate_ids"] = corpus_ids[:]
        row["retrieval_corpus_candidate_ids_sha256"] = corpus_digest
        row["retrieval_corpus_relevant_candidate_ids"] = ["asset-a", "asset-c", "asset-e"]
        row["retrieval_corpus_judged_complete"] = True
    return rows


def test_corpus_recall_counts_relevant_items_missed_by_both_models():
    rows = _add_complete_corpus_audit(_rows())
    result = module.compare_rows(rows, ks=(5,), bootstrap_samples=50)
    mode = result["by_search_mode"][module.SEARCH_MODES[0]]
    assert mode["candidate_recall_scope"] == "conditional_on_union_of_model_retrieved_candidate_pools"
    assert mode["candidate_recall"]["fashionclip"]["before_reranking"]["candidate_recall"] == 0.5
    corpus = mode["corpus_candidate_recall"]
    assert corpus["status"] == "estimated"
    assert corpus["audited_query_families"] == 30
    assert corpus["models"]["fashionclip"]["before_reranking"]["corpus_recall"] == round(1 / 3, 6)
    assert corpus["models"]["moda"]["before_reranking"]["corpus_recall"] == round(2 / 3, 6)


def test_corpus_recall_is_explicitly_not_measured_without_exhaustive_labels():
    result = module.compare_rows(_rows(), ks=(1,), bootstrap_samples=20)
    report = result["corpus_candidate_recall"]
    assert report["status"] == "not_measured"
    assert report["audited_query_families"] == 0
    assert report["unaudited_query_families"] == 210
    assert report["models"] == {}


def test_corpus_recall_reports_partial_audit_coverage_without_hiding_missing_rows():
    rows = _add_complete_corpus_audit(_rows())
    rows.pop(0)
    for row in rows:
        if row["query_id"] == _rows()[1]["query_id"]:
            row.pop("retrieval_corpus_judged_complete")
            row.pop("retrieval_corpus_candidate_ids")
            row.pop("retrieval_corpus_candidate_ids_sha256")
            row.pop("retrieval_corpus_relevant_candidate_ids")
            break
    report = module.compare_rows(rows, ks=(1,), bootstrap_samples=20)["corpus_candidate_recall"]
    assert report["status"] == "partial"
    assert report["audited_query_families"] == 208
    assert report["unaudited_query_families"] == 1


def test_corpus_audit_rejects_partial_or_unverifiable_inventories():
    rows = _add_complete_corpus_audit(_rows())
    rows[0]["retrieval_corpus_judged_complete"] = False
    with pytest.raises(ValueError, match="judged_complete=true"):
        module.compare_rows(rows, ks=(1,), bootstrap_samples=20)

    rows = _add_complete_corpus_audit(_rows())
    rows[0]["retrieval_corpus_candidate_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="inventory digest"):
        module.compare_rows(rows, ks=(1,), bootstrap_samples=20)

    rows = _add_complete_corpus_audit(_rows())
    rows[0]["retrieval_corpus_relevant_candidate_ids"].append("not-in-corpus")
    with pytest.raises(ValueError, match="outside its retrieval corpus"):
        module.compare_rows(rows, ks=(1,), bootstrap_samples=20)
