from __future__ import annotations

from typing import Any
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal
async def create_evaluation_session(
    pool: asyncpg.Pool,
    *,
    session_id: UUID,
    reference_key: str,
    query_family_id: str,
    search_mode: str,
    split: str,
    judgment_guideline_version: str,
    candidate_pool_candidate_ids: list[int],
    review_candidate_order_ids: list[int],
    candidate_pool_sha256: str,
    fashionclip_retrieved_candidate_ids: list[int],
    moda_retrieved_candidate_ids: list[int],
    fashionclip_ranked_candidate_ids: list[int],
    moda_ranked_candidate_ids: list[int],
    fashionclip_model_revision: str,
    fashionclip_preprocessing_key: str,
    moda_model_revision: str,
    moda_preprocessing_key: str,
    ranking_evidence: dict[str, Any] | None = None,
    min_score_threshold: float = 0.0,
) -> None:
    if not isinstance(min_score_threshold, (int, float)) or not 0.0 <= float(min_score_threshold) <= 1.0:
        raise ValueError("Evaluation min_score_threshold must be between 0 and 1.")
    pool_ids = [int(value) for value in candidate_pool_candidate_ids]
    if not pool_ids or len(pool_ids) != len(set(pool_ids)):
        raise ValueError("Evaluation candidate pool must contain unique asset IDs.")
    expected_digest = hashlib.sha256(
        "\n".join(sorted(str(value) for value in pool_ids)).encode("utf-8")
    ).hexdigest()
    if expected_digest != str(candidate_pool_sha256).lower():
        raise ValueError("Evaluation candidate pool SHA-256 does not match its IDs.")
    pool_set = set(pool_ids)
    review_order = [int(value) for value in review_candidate_order_ids]
    if len(review_order) != len(pool_ids) or set(review_order) != pool_set:
        raise ValueError("Review candidate order must be an exact permutation of the candidate pool.")
    for label, values in (
        ("FashionCLIP retrieved", fashionclip_retrieved_candidate_ids),
        ("MODA retrieved", moda_retrieved_candidate_ids),
        ("FashionCLIP ranked", fashionclip_ranked_candidate_ids),
        ("MODA ranked", moda_ranked_candidate_ids),
    ):
        normalized = [int(value) for value in values]
        if len(normalized) != len(set(normalized)) or not set(normalized).issubset(pool_set):
            raise ValueError(f"{label} asset IDs must be unique members of the common candidate pool.")
    normalized_evidence: dict[str, dict[str, Any]] = {}
    for model_name, model_evidence in (ranking_evidence or {}).items():
        if model_name not in {"fashionclip", "moda"} or not isinstance(model_evidence, dict):
            raise ValueError("Ranking evidence must map known model names to candidate records.")
        normalized_model: dict[str, Any] = {}
        for candidate_id, evidence in model_evidence.items():
            normalized_id = str(int(candidate_id))
            if int(candidate_id) not in pool_set or not isinstance(evidence, dict):
                raise ValueError("Ranking evidence contains a candidate outside the common pool.")
            score = evidence.get("ranking_score")
            components = evidence.get("score_components")
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("Ranking evidence score must be finite.")
            if not isinstance(components, dict) or any(
                not isinstance(value, (int, float)) or not math.isfinite(float(value))
                for value in components.values()
            ):
                raise ValueError("Ranking evidence components must be finite numeric values.")
            normalized_model[normalized_id] = {
                "ranking_score": float(score),
                "score_components": {str(key): float(value) for key, value in components.items()},
            }
        normalized_evidence[model_name] = normalized_model
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('evaluation-family:' || $1, 0))",
                query_family_id,
            )
            assigned_split = await connection.fetchval(
                """SELECT split FROM search_evaluation_sessions
                   WHERE query_family_id=$1 LIMIT 1""",
                query_family_id,
            )
            if assigned_split is not None and str(assigned_split) != split:
                raise ValueError(
                    f"This independent query family is already assigned to {assigned_split}; "
                    "it cannot be moved to another evaluation split."
                )
            existing_family = await connection.fetchval(
                """SELECT 1 FROM search_evaluation_sessions
                   WHERE query_family_id=$1 AND search_mode=$2 AND split=$3""",
                query_family_id, search_mode, split,
            )
            if existing_family:
                raise ValueError(
                    "This independent query family has already been reviewed in this search mode and split."
                )
            await connection.execute(
                """INSERT INTO search_evaluation_sessions(
                     id,reference_key,query_family_id,search_mode,split,
                     judgment_guideline_version,candidate_pool_candidate_ids,candidate_pool_sha256,
                     review_candidate_order_ids,fashionclip_retrieved_candidate_ids,moda_retrieved_candidate_ids,
                     fashionclip_ranked_candidate_ids,moda_ranked_candidate_ids,
                     fashionclip_model_revision,fashionclip_preprocessing_key,
                     moda_model_revision,moda_preprocessing_key,min_score_threshold,ranking_evidence)
                   VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19::jsonb)""",
                session_id, reference_key, query_family_id, search_mode, split,
                judgment_guideline_version, pool_ids, expected_digest,
                review_order, fashionclip_retrieved_candidate_ids, moda_retrieved_candidate_ids,
                fashionclip_ranked_candidate_ids, moda_ranked_candidate_ids,
                fashionclip_model_revision, fashionclip_preprocessing_key,
                moda_model_revision, moda_preprocessing_key, float(min_score_threshold),
                json.dumps(normalized_evidence, ensure_ascii=False, separators=(",", ":")),
            )



async def get_evaluation_split(pool: asyncpg.Pool, query_family_id: str) -> str | None:
    """Return the immutable split already assigned to a query family, if any."""
    async with pool.acquire() as connection:
        value = await connection.fetchval(
            "SELECT split FROM search_evaluation_sessions WHERE query_family_id=$1 LIMIT 1",
            query_family_id,
        )
    return str(value) if value is not None else None


async def get_evaluation_session(
    pool: asyncpg.Pool, session_id: UUID, *, reviewer_id: str = "owner"
) -> dict[str, Any] | None:
    async with pool.acquire() as connection:
        record = await connection.fetchrow(
            """SELECT * FROM search_evaluation_sessions WHERE id=$1""",
            session_id,
        )
        if not record:
            return None
        rows = await connection.fetch(
            """SELECT a.id AS asset_id,a.asset_key,a.sha256,
                      a.mime_type,a.width,a.height,a.byte_size
               FROM visual_assets a
               WHERE a.id=ANY($1::bigint[])""",
            record["candidate_pool_candidate_ids"],
        )
        feedback = await connection.fetch(
            """SELECT candidate_asset_id
               FROM relevance_feedback
               WHERE review_session_id=$1 AND reviewer_id=$2""",
            session_id, reviewer_id,
        )
    by_id = {int(row["asset_id"]): dict(row) for row in rows}
    ordered_ids = [int(value) for value in record["review_candidate_order_ids"]]
    candidates = [by_id[value] for value in ordered_ids if value in by_id]
    return {
        "session_id": str(record["id"]),
        "reference_key": str(record["reference_key"]),
        "query_family_id": str(record["query_family_id"]),
        "search_mode": str(record["search_mode"]),
        "min_score_threshold": float(record["min_score_threshold"]),
        "candidate_pool_sha256": str(record["candidate_pool_sha256"]).strip(),
        "candidate_pool_candidate_ids": [int(value) for value in record["candidate_pool_candidate_ids"]],
        "review_candidate_order_ids": ordered_ids,
        "review_candidate_items": candidates,
        "reviewed_candidate_asset_ids": [int(row["candidate_asset_id"]) for row in feedback],
        "candidate_count": len(ordered_ids),
    }



async def has_incomplete_evaluation_session(
    pool: asyncpg.Pool, reference_key: str
) -> bool:
    """Prevent model-specific APIs from exposing results during an active blind session."""
    async with pool.acquire() as connection:
        return bool(await connection.fetchval(
            """SELECT EXISTS(
                 SELECT 1
                 FROM search_evaluation_sessions s
                 WHERE s.reference_key=$1
                   AND (
                     SELECT COUNT(DISTINCT f.candidate_asset_id)
                     FROM relevance_feedback f
                     WHERE f.review_session_id=s.id AND f.reviewer_id='owner'
                   ) < cardinality(s.review_candidate_order_ids)
               )""",
            reference_key,
        ))


async def save_feedback(
    pool: asyncpg.Pool,
    *,
    reference_key: str,
    candidate_asset_id: int,
    rating: str,
    reason: str | None,
    search_mode: str,
    reviewer_id: str = "owner",
    review_session_id: UUID | None = None,
    reviewed_candidate_order: int | None = None,
    candidate_pool_sha256: str | None = None,
) -> None:
    async with pool.acquire() as connection:
        if review_session_id is not None:
            session = await connection.fetchrow(
                """SELECT reference_key,search_mode,candidate_pool_candidate_ids,candidate_pool_sha256,
                      review_candidate_order_ids
                   FROM search_evaluation_sessions WHERE id=$1""",
                review_session_id,
            )
            if not session:
                raise ValueError("Blind review session does not exist.")
            if str(session["reference_key"]) != reference_key or session["search_mode"] != search_mode:
                raise ValueError("Feedback reference or search mode does not match the review session.")
            if candidate_asset_id not in set(session["candidate_pool_candidate_ids"]):
                raise ValueError("Feedback candidate is outside the blind review candidate pool.")
            expected_order = list(session["review_candidate_order_ids"]).index(candidate_asset_id)
            if reviewed_candidate_order is None or reviewed_candidate_order != expected_order:
                raise ValueError("Feedback review order does not match the persisted blind-review order.")
            if candidate_pool_sha256 and str(session["candidate_pool_sha256"]).strip() != candidate_pool_sha256:
                raise ValueError("Feedback candidate pool digest does not match the review session.")
        await connection.execute(
            """INSERT INTO relevance_feedback(
                 reference_key,candidate_asset_id,rating,reason,search_mode,
                 reviewer_id,review_session_id,reviewed_candidate_order,candidate_pool_sha256,reviewed_at)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,NOW())
               ON CONFLICT(reference_key,candidate_asset_id,search_mode,reviewer_id) DO UPDATE SET
                 rating=EXCLUDED.rating,reason=EXCLUDED.reason,
                 review_session_id=EXCLUDED.review_session_id,
                 reviewed_candidate_order=EXCLUDED.reviewed_candidate_order,
                 candidate_pool_sha256=EXCLUDED.candidate_pool_sha256,reviewed_at=NOW()""",
            reference_key, candidate_asset_id, rating, reason, search_mode,
            reviewer_id, review_session_id, reviewed_candidate_order, candidate_pool_sha256,
        )


async def export_evaluation_rows(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    """Export complete blind-review sessions, preserving all independent reviewers."""
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT s.*,f.reviewer_id,f.candidate_asset_id,f.rating,f.reviewed_at
               FROM search_evaluation_sessions s
               JOIN relevance_feedback f ON f.review_session_id=s.id
               ORDER BY s.created_at,f.reviewer_id,f.candidate_asset_id"""
        )
    sessions: dict[str, dict[str, Any]] = {}
    for row in rows:
        session_id = str(row["id"])
        session = sessions.setdefault(session_id, {
            "record": row,
            "reviewers": {},
        })
        reviewer_id = str(row["reviewer_id"])
        reviewer = session["reviewers"].setdefault(reviewer_id, {
            "grades": {},
            "judged_at": row["reviewed_at"],
        })
        reviewer["grades"][str(int(row["candidate_asset_id"]))] = (
            2 if row["rating"] == "relevant" else
            1 if row["rating"] == "somewhat_relevant" else 0
        )
        if row["reviewed_at"] > reviewer["judged_at"]:
            reviewer["judged_at"] = row["reviewed_at"]

    output: list[dict[str, Any]] = []
    for session_id, session in sessions.items():
        record = session["record"]
        pool_ids = [str(int(value)) for value in record["candidate_pool_candidate_ids"]]
        pool_set = set(pool_ids)
        complete_reviewers = {
            reviewer_id: reviewer
            for reviewer_id, reviewer in session["reviewers"].items()
            if set(reviewer["grades"]) == pool_set
        }
        # Incomplete reviewers are omitted rather than treating missing judgments
        # as irrelevant. A single complete reviewer remains useful, but agreement
        # is reported as non-estimable by the evaluator.
        if not complete_reviewers:
            continue

        reviewer_ids = sorted(complete_reviewers)
        reviewer_judgments = [
            {
                "reviewer_id": reviewer_id,
                "relevance_grades": complete_reviewers[reviewer_id]["grades"],
            }
            for reviewer_id in reviewer_ids
        ]
        consensus_grades: dict[str, int] = {}
        for candidate_id in pool_ids:
            votes = [reviewer["grades"][candidate_id] for reviewer in complete_reviewers.values()]
            counts = {grade: votes.count(grade) for grade in (0, 1, 2)}
            highest = max(counts.values())
            # Conservative tie-break: lower relevance grade wins.
            consensus_grades[candidate_id] = min(
                grade for grade, count in counts.items() if count == highest
            )
        relevant = [candidate_id for candidate_id, grade in consensus_grades.items() if grade > 0]
        judged_at = max(reviewer["judged_at"] for reviewer in complete_reviewers.values())
        output.append({
            "query_id": session_id,
            "query_family_id": str(record["query_family_id"]),
            "search_mode": record["search_mode"],
            "min_score_threshold": float(record["min_score_threshold"]),
            "split": record["split"],
            "synthetic": False,
            "fully_judged_negative": not relevant,
            "judgment_source": "human",
            "reviewer_ids": reviewer_ids,
            "reviewer_judgments": reviewer_judgments,
            "judgment_guideline_version": record["judgment_guideline_version"],
            "judged_at": judged_at.isoformat(),
            "candidate_pool_candidate_ids": pool_ids,
            "candidate_pool_sha256": str(record["candidate_pool_sha256"]).strip(),
            "ranking_evidence": (
                json.loads(record["ranking_evidence"])
                if isinstance(record.get("ranking_evidence"), str)
                else dict(record.get("ranking_evidence") or {})
            ),
            "relevant_candidate_ids": relevant,
            "relevance_grades": consensus_grades,
            "fashionclip_retrieved_candidate_ids": [
                str(int(value)) for value in record["fashionclip_retrieved_candidate_ids"]
            ],
            "moda_retrieved_candidate_ids": [
                str(int(value)) for value in record["moda_retrieved_candidate_ids"]
            ],
            "fashionclip_ranked_candidate_ids": [
                str(int(value)) for value in record["fashionclip_ranked_candidate_ids"]
            ],
            "moda_ranked_candidate_ids": [
                str(int(value)) for value in record["moda_ranked_candidate_ids"]
            ],
            "fashionclip_model_revision": record["fashionclip_model_revision"],
            "fashionclip_preprocessing_key": record["fashionclip_preprocessing_key"],
            "moda_model_revision": record["moda_model_revision"],
            "moda_preprocessing_key": record["moda_preprocessing_key"],
        })
    return output
