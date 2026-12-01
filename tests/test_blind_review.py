from app.core.blind_review import (
    collapse_exact_duplicate_review_candidates,
    remap_review_candidate_ids,
)


def test_duplicate_review_candidates_use_stable_lowest_id_representative():
    digest = "a" * 64
    items = [
        {"asset_id": 10, "asset_key": "ten", "sha256": digest},
        {"asset_id": 4, "asset_key": "four", "sha256": digest},
        {"asset_id": 15, "asset_key": "fifteen", "sha256": "b" * 64},
    ]

    candidates, mapping = collapse_exact_duplicate_review_candidates(items)

    assert [item["asset_id"] for item in candidates] == [4, 15]
    assert candidates[0]["asset_key"] == "four"
    assert mapping == {10: 4, 4: 4, 15: 15}


def test_invalid_digests_do_not_collapse_distinct_assets():
    candidates, mapping = collapse_exact_duplicate_review_candidates([
        {"asset_id": 1, "sha256": "invalid"},
        {"asset_id": 2, "sha256": "invalid"},
        {"asset_id": 3, "sha256": None},
    ])

    assert [item["asset_id"] for item in candidates] == [1, 2, 3]
    assert mapping == {1: 1, 2: 2, 3: 3}


def test_model_candidate_ids_remap_to_unique_representatives_without_losing_rank():
    mapping = {10: 4, 4: 4, 15: 15, 20: 20}
    assert remap_review_candidate_ids([10, 4, 15, 20, 10], mapping) == [4, 15, 20]
    assert remap_review_candidate_ids([99, 10], mapping) == [4]
