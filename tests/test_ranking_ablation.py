import importlib.util
import hashlib
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "models" / "ranking_ablation.py"
spec = importlib.util.spec_from_file_location("ranking_ablation", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _row(candidates, *, mode="exact_visual_match"):
    candidate_ids = [str(item["asset_id"]) for item in candidates]
    digest = module.candidate_pool_sha256(candidate_ids)
    return {
        "query_id": f"query-{mode}",
        "query_family_id": f"family-{mode}",
        "search_mode": mode,
        "split": "test",
        "synthetic": False,
        "judgment_source": "human",
        "reviewer_ids": ["reviewer-01"],
        "candidate_pool_candidate_ids": candidate_ids,
        "candidate_pool_sha256": digest,
        "query_attributes": {},
        "candidates": candidates,
    }


def _candidate(asset_id, *, global_score, crop_score, grade, sha256=None, attributes=None):
    return {
        "asset_id": asset_id,
        "sha256": sha256,
        "cosine_similarity": global_score,
        "crop_similarity": crop_score,
        "attributes_json": attributes or {},
        "annotation_json": {},
        "relevance_grade": grade,
    }


def test_ablation_uses_production_ranker_and_isolates_global_signal():
    row = _row([
        _candidate("irrelevant", global_score=0.95, crop_score=0.10, grade=0),
        _candidate("relevant", global_score=0.10, crop_score=0.95, grade=2),
    ])

    result = module.compare_rows(
        [row], k=1, minimum_queries_per_mode=1, bootstrap_samples=100
    )
    report = result["by_search_mode"]["exact_visual_match"]

    assert report["active_signals"] == ["global", "crop"]
    assert report["baseline"]["precision_at_k"]["mean"] == 0.0
    assert report["ablations"]["without_global"]["precision_at_k"]["mean"] == 1.0
    assert report["ablations"]["without_global"]["precision_at_k"]["delta_vs_baseline"] == 1.0
    assert report["ablations"]["without_crop"]["precision_at_k"]["mean"] == 0.0
    assert report["eligibility_policy"] == "fixed_to_production_baseline_for_all_ablation_runs"
    assert result["score_semantics"] == "ranking_signal_not_probability"


def test_ablation_reports_mode_specific_attribute_signals_and_holds_candidates_fixed():
    row = _row([
        _candidate(
            "category-match", global_score=0.50, crop_score=0.20, grade=2,
            attributes={
                "garment_categories": ["dress"],
                "style_tags": ["elegant"],
            },
        ),
        _candidate(
            "other-category", global_score=0.51, crop_score=0.20, grade=0,
            attributes={
                "garment_categories": ["trousers"],
                "style_tags": ["elegant"],
            },
        ),
    ], mode="similar_style")
    row["query_attributes"] = {
        "garment_categories": ["dress"],
        "style_tags": ["elegant"],
    }

    result = module.compare_rows(
        [row], k=1, minimum_queries_per_mode=1, bootstrap_samples=100
    )
    report = result["by_search_mode"]["similar_style"]

    assert "category" in report["active_signals"]
    assert report["baseline"]["precision_at_k"]["mean"] == 1.0
    assert report["ablations"]["without_category"]["precision_at_k"]["mean"] == 0.0
    assert report["baseline_unique_eligible_families_mean"] == 2.0


def test_exact_sha_duplicates_collapse_to_one_visual_family():
    digest = "a" * 64
    row = _row([
        _candidate("copy-1", global_score=0.90, crop_score=0.90, grade=0, sha256=digest),
        _candidate("copy-2", global_score=0.80, crop_score=0.80, grade=2, sha256=digest),
        _candidate("different", global_score=0.10, crop_score=0.10, grade=0),
    ])

    result = module.compare_rows(
        [row], k=1, minimum_queries_per_mode=1, bootstrap_samples=50
    )
    report = result["by_search_mode"]["exact_visual_match"]

    assert report["candidate_pool_size_mean"] == 3.0
    assert report["baseline_unique_eligible_families_mean"] == 2.0
    # The exact-byte family carries its strongest human label, independent of the copy selected.
    assert report["baseline"]["precision_at_k"]["mean"] == 1.0


def test_ablation_rejects_unverified_candidate_pool_inventory():
    row = _row([
        _candidate("one", global_score=0.8, crop_score=0.4, grade=1),
    ])
    row["candidate_pool_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="candidate_pool_sha256"):
        module.compare_rows(
            [row], minimum_queries_per_mode=1, bootstrap_samples=20
        )


def test_ablation_rejects_synthetic_or_nonhuman_data():
    row = _row([
        _candidate("one", global_score=0.8, crop_score=0.4, grade=1),
    ])
    row["synthetic"] = True
    with pytest.raises(ValueError, match="non-synthetic"):
        module.compare_rows(
            [row], minimum_queries_per_mode=1, bootstrap_samples=20
        )

    row = _row([
        _candidate("one", global_score=0.8, crop_score=0.4, grade=1),
    ])
    row["judgment_source"] = "synthetic"
    with pytest.raises(ValueError, match="human"):
        module.compare_rows(
            [row], minimum_queries_per_mode=1, bootstrap_samples=20
        )


def test_ablation_requires_independent_families_per_mode():
    candidates = [
        _candidate("one", global_score=0.8, crop_score=0.4, grade=1),
    ]
    first = _row(candidates)
    second = _row(candidates)
    second["query_id"] = "query-second"
    with pytest.raises(ValueError, match="query_family_id"):
        module.compare_rows(
            [first, second], minimum_queries_per_mode=1, bootstrap_samples=20
        )
