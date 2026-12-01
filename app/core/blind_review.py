from __future__ import annotations

import re
from typing import Any


def collapse_exact_duplicate_review_candidates(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Keep one deterministic representative per exact SHA-256 family.

    Invalid or missing digests are treated as distinct assets. The representative
    is always the lowest positive asset ID, so the result is stable regardless of
    input ordering.
    """
    groups: dict[str, dict[int, dict[str, Any]]] = {}
    for item in items:
        try:
            asset_id = int(item.get("asset_id"))
        except (TypeError, ValueError):
            continue
        if asset_id <= 0:
            continue
        digest = str(item.get("sha256") or "").strip().lower()
        key = f"sha256:{digest}" if re.fullmatch(r"[a-f0-9]{64}", digest) else f"asset:{asset_id}"
        groups.setdefault(key, {}).setdefault(asset_id, dict(item))

    representatives: list[dict[str, Any]] = []
    representative_by_asset_id: dict[int, int] = {}
    for members in groups.values():
        representative_id = min(members)
        representative = dict(members[representative_id])
        representatives.append(representative)
        for asset_id in members:
            representative_by_asset_id[asset_id] = representative_id

    representatives.sort(key=lambda item: int(item["asset_id"]))
    return representatives, representative_by_asset_id


def remap_review_candidate_ids(
    values: list[int], representative_by_asset_id: dict[int, int]
) -> list[int]:
    """Map model-specific result IDs to unique representatives, preserving rank."""
    mapped: list[int] = []
    seen: set[int] = set()
    for value in values:
        representative = representative_by_asset_id.get(int(value))
        if representative is None or representative in seen:
            continue
        seen.add(representative)
        mapped.append(representative)
    return mapped
