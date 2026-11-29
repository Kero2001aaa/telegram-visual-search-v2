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
    for index in range(count):
        rows.append({
            "query_id": f"query-{index}",
            "query_family_id": f"family-{index}",
            "split": "test",
            "synthetic": False,
            "judgment_source": "human",
            "reviewer_ids": ["reviewer-01"],
            "judgment_guideline_version": "fashion-relevance-v1",
            "judged_at": "2026-11-29T12:00:00Z",
            "candidate_pool_candidate_ids": pool,
            "candidate_pool_sha256": digest,
            "relevant_candidate_ids": ["asset-a", "asset-c"],
            "fashionclip_ranked_candidate_ids": ["asset-b", "asset-a", "asset-c"],
            "moda_ranked_candidate_ids": ["asset-a", "asset-c", "asset-b"],
            "fashionclip_model_revision": "main",
            "fashionclip_preprocessing_key": "fashionclip224_center_v1",
            "moda_model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
            "moda_preprocessing_key": "moda_siglip224_squash_bicubic_v1",
        })
    return rows


def test_paired_evaluation_accepts_30_independent_human_judged_families():
    result = module.compare_rows(_rows(), ks=(1, 5), bootstrap_samples=50)
    assert result["queries"] == 30
    assert result["independent_query_families"] == 30
    assert result["relevance_source"] == "human_judged_shared_candidate_labels"
    assert result["metrics"]["1"]["ndcg"]["fashionclip"] < result["metrics"]["1"]["ndcg"]["moda"]


def test_evaluation_rejects_fewer_than_30_independent_families():
    with pytest.raises(ValueError, match="independent held-out queries"):
        module.compare_rows(_rows(29), minimum_queries=30)


def test_evaluation_rejects_duplicate_query_family_even_if_query_ids_differ():
    rows = _rows()
    rows[1]["query_family_id"] = rows[0]["query_family_id"]
    with pytest.raises(ValueError, match="query_family_id"):
        module.compare_rows(rows)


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


def test_evaluation_requires_a_valid_bootstrap_sample_count():
    with pytest.raises(ValueError, match="bootstrap_samples"):
        module.compare_rows(_rows(), bootstrap_samples=1)
