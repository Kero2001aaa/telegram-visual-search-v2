from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app import db


def test_postgres_schema_and_laptop_queue_round_trip():
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    async def exercise():
        pool = await db.open_pool(database_url)
        job_id = uuid4()
        second_job_id = uuid4()
        chat_id = -int(uuid4().int % 9_000_000_000) - 1
        host_hash = hashlib.sha256(uuid4().hex.encode()).hexdigest()
        try:
            # Initialization must be safe to repeat after deploys and restarts.
            await db.initialize(pool)
            await db.initialize(pool)
            async with pool.acquire() as connection:
                migrations = await connection.fetch(
                    "SELECT version,schema_sha256 FROM schema_migrations ORDER BY version"
                )
            assert [row["version"] for row in migrations] == [1, 2, 3, 4]
            assert all(len(str(row["schema_sha256"]).strip()) == 64 for row in migrations)

            await db.register_processing_host(pool, host_hash, "CI laptop host")
            assert await db.verify_processing_host(pool, host_hash)
            assert not await db.verify_processing_host(pool, "0" * 64)
            host_status = await db.get_processing_host_status(pool)
            assert host_status["registered"] is True
            assert host_status["online"] is True

            await db.replace_telegram_dialogs(pool, [{
                "id": chat_id,
                "title": "CI Telegram Group",
                "kind": "group",
                "username": None,
                "entityClass": "Channel",
            }])
            dialogs = await db.list_telegram_dialogs(pool)
            assert any(item["id"] == str(chat_id) for item in dialogs)

            await db.create_job(
                pool,
                job_id=job_id,
                title="CI host queue test",
                search_mode="same_outfit",
                selected_chat_ids=[chat_id],
                requested_since=None,
                top_k=60,
                max_messages=250,
                analysis_depth="deep",
            )
            await db.create_job(
                pool,
                job_id=second_job_id,
                title="Second queued job",
                search_mode="same_outfit",
                selected_chat_ids=[chat_id],
                requested_since=None,
                top_k=60,
            )
            claimed = await db.claim_next_job(pool)
            assert claimed == job_id
            # Even a second queued job cannot be claimed by another browser
            # window registered under the same host token while this lease is live.
            assert await db.claim_next_job(pool) is None

            await db.heartbeat_processing_host(pool, job_id)
            await db.checkpoint_chat(pool, job_id, {
                "chat_id": chat_id,
                "chat_title": "CI Telegram Group",
                "last_message_id": 120,
                "scanned_count": 30,
                "image_count": 8,
                "indexed_count": 7,
                "skipped_count": 1,
                "status": "running",
            })
            saved = await db.get_job(pool, job_id)
            assert saved is not None
            assert saved["max_messages"] == 250
            assert saved["analysis_depth"] == "deep"
            assert saved["status"] == "running"
            assert saved["chats"][0]["indexed_count"] == 7

            requested = await db.request_job_pause(pool, job_id)
            assert requested == {"status": "running", "pause_requested": True}
            # A late page checkpoint must not clear the phone's pause request.
            await db.checkpoint_chat(pool, job_id, {
                "chat_id": chat_id,
                "chat_title": "CI Telegram Group",
                "last_message_id": 90,
                "scanned_count": 60,
                "image_count": 15,
                "indexed_count": 14,
                "skipped_count": 1,
                "status": "running",
            })
            pending_pause = await db.get_job(pool, job_id)
            assert pending_pause["status"] == "running"
            assert pending_pause["pause_requested"] is True

            assert await db.set_job_status(pool, job_id, "paused")
            assert not (await db.get_job(pool, job_id))["pause_requested"]
            assert await db.requeue_job(pool, job_id)
            assert await db.claim_next_job(pool) == job_id
            running = await db.get_job(pool, job_id)
            assert running["status"] == "running"

            # Simulate the browser process sleeping or closing before its lease expires.
            async with pool.acquire() as connection:
                await connection.execute(
                    "UPDATE search_jobs SET worker_lease_until=NOW()-INTERVAL '1 second' WHERE id=$1",
                    job_id,
                )
            reclaimed = await db.claim_next_job(pool)
            assert reclaimed == job_id
            assert await db.claim_next_job(pool) is None
            reclaimed_job = await db.get_job(pool, job_id)
            assert reclaimed_job["status"] == "running"
        finally:
            async with pool.acquire() as connection:
                await connection.execute("DELETE FROM search_jobs WHERE id=ANY($1::uuid[])", [job_id, second_job_id])
                await connection.execute("DELETE FROM telegram_dialogs WHERE chat_id=$1", chat_id)
                await connection.execute("DELETE FROM processing_host WHERE id=1 AND token_hash=$1", host_hash)
            await pool.close()

    asyncio.run(exercise())

def test_postgres_fast_reingest_preserves_deep_enrichment_and_deep_replacement_removes_stale_crops():
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    async def exercise():
        pool = await db.open_pool(database_url)
        chat_id = -int(uuid4().int % 9_000_000_000) - 1
        message_id = int(uuid4().int % 2_000_000_000) + 1
        asset_key = f"tg:{chat_id}:{message_id}"
        model_key = "fashionclip2_vision_512_v1"
        model_revision = "main"
        preprocessing_key = "fashionclip224_center_v1"
        unit_x = [1.0] + [0.0] * 511
        unit_y = [0.0, 1.0] + [0.0] * 510
        unit_z = [0.0, 0.0, 1.0] + [0.0] * 509

        def embedding(kind, crop_index, vector):
            return {
                "model_key": model_key,
                "model_revision": model_revision,
                "preprocessing_key": preprocessing_key,
                "embedding_kind": kind,
                "crop_index": crop_index,
                "crop_label": None,
                "vector": vector,
                "is_l2_normalized": True,
            }

        try:
            await db.initialize(pool)
            async with pool.acquire() as connection:
                async with connection.transaction():
                    deep_payload = {
                        "asset_key": asset_key,
                        "source_type": "telegram_message",
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "message_caption": "original Telegram caption",
                        "annotation": {
                            "caption": "blue midi dress",
                            "detailed_description": "A blue midi dress with a defined waist",
                            "scan_pipeline_performance_ms": {"total_ms": 250},
                        },
                        "attributes": {
                            "garment_categories": ["dress"],
                            "colors": ["blue"],
                            "cuts": ["midi"],
                            "patterns": ["solid"],
                            "style_tags": ["minimal"],
                            "annotation_state": "ready",
                        },
                        "embeddings": [
                            embedding("global", -1, unit_x),
                            embedding("region_crop", 0, unit_y),
                        ],
                    }
                    asset_id = await db._upsert_asset_on_connection(connection, deep_payload)

                    fast_payload = {
                        "asset_key": asset_key,
                        "source_type": "telegram_message",
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "message_caption": "updated Telegram caption",
                        "annotation": {
                            "state": "embedding_only",
                            "deep_analysis": "not_requested",
                            "scan_pipeline_performance_ms": {"total_ms": 40},
                            "safety_analysis": {"status": "clear"},
                        },
                        "attributes": {
                            "garment_categories": [],
                            "colors": [],
                            "cuts": [],
                            "patterns": [],
                            "style_tags": [],
                            "annotation_state": "not_yet_analyzed",
                            "safety_analysis": {"status": "clear"},
                        },
                        "preserve_existing_enrichment": True,
                        "embeddings": [embedding("global", -1, unit_z)],
                    }
                    assert await db._upsert_asset_on_connection(connection, fast_payload) == asset_id

                    saved = await connection.fetchrow(
                        """SELECT annotation_json, attributes_json
                           FROM visual_assets WHERE id=$1""",
                        asset_id,
                    )
                    annotation = saved["annotation_json"]
                    attributes = saved["attributes_json"]
                    if isinstance(annotation, str):
                        import json
                        annotation = json.loads(annotation)
                    if isinstance(attributes, str):
                        import json
                        attributes = json.loads(attributes)
                    assert annotation["caption"] == "blue midi dress"
                    assert annotation["detailed_description"].startswith("A blue midi dress")
                    assert annotation["scan_pipeline_performance_ms"]["total_ms"] == 40
                    assert annotation["safety_analysis"]["status"] == "clear"
                    assert attributes["garment_categories"] == ["dress"]
                    assert attributes["colors"] == ["blue"]
                    assert attributes["cuts"] == ["midi"]

                    vectors = await connection.fetch(
                        """SELECT embedding_kind, crop_index, embedding::text AS vector_text
                           FROM visual_asset_embeddings WHERE asset_id=$1
                           ORDER BY embedding_kind, crop_index""",
                        asset_id,
                    )
                    assert len(vectors) == 2
                    assert [(row["embedding_kind"], row["crop_index"]) for row in vectors] == [
                        ("global", -1), ("region_crop", 0)
                    ]
                    assert vectors[0]["vector_text"].startswith("[0,0,1")
                    assert vectors[1]["vector_text"].startswith("[0,1,0")

                    failed_deep_payload = {
                        "asset_key": asset_key,
                        "source_type": "telegram_message",
                        "chat_id": chat_id,
                        "message_id": message_id,
                        "annotation": {
                            "caption": "",
                            "attributes": {
                                "annotation_state": "deep_analysis_failed",
                                "analysis_error": "SigLIP model failed to initialize",
                            },
                        },
                        "attributes": {
                            "annotation_state": "deep_analysis_failed",
                            "garment_categories": [],
                            "colors": [],
                        },
                        "embeddings": [embedding("global", -1, unit_z)],
                    }
                    assert await db._upsert_asset_on_connection(connection, failed_deep_payload) == asset_id
                    saved_after_failure = await connection.fetchrow(
                        """SELECT annotation_json, attributes_json
                           FROM visual_assets WHERE id=$1""",
                        asset_id,
                    )
                    failure_annotation = saved_after_failure["annotation_json"]
                    if isinstance(failure_annotation, str):
                        import json
                        failure_annotation = json.loads(failure_annotation)
                    assert failure_annotation["caption"] == "blue midi dress"
                    assert failure_annotation["last_partial_analysis_error"] == "SigLIP model failed to initialize"
                    failed_vectors = await connection.fetch(
                        """SELECT embedding_kind, crop_index
                           FROM visual_asset_embeddings WHERE asset_id=$1
                           ORDER BY embedding_kind, crop_index""",
                        asset_id,
                    )
                    assert len(failed_vectors) == 2
                    assert any(row["embedding_kind"] == "region_crop" and row["crop_index"] == 0
                               for row in failed_vectors)

                    complete_deep_payload = {
                        **deep_payload,
                        "annotation": {
                            "caption": "red wool coat",
                            "detailed_description": "A red wool coat with a single-breasted front",
                        },
                        "attributes": {
                            "garment_categories": ["coat"],
                            "colors": ["red"],
                            "cuts": ["long"],
                            "patterns": ["solid"],
                            "style_tags": ["classic"],
                            "annotation_state": "ready",
                        },
                        "embeddings": [
                            embedding("global", -1, unit_x),
                            embedding("region_crop", 1, unit_z),
                        ],
                    }
                    assert await db._upsert_asset_on_connection(connection, complete_deep_payload) == asset_id
                    final_vectors = await connection.fetch(
                        """SELECT embedding_kind, crop_index
                           FROM visual_asset_embeddings WHERE asset_id=$1
                           ORDER BY embedding_kind, crop_index""",
                        asset_id,
                    )
                    assert len(final_vectors) == 2
                    assert [(row["embedding_kind"], row["crop_index"]) for row in final_vectors] == [
                        ("global", -1), ("region_crop", 1)
                    ]
                    final_asset = await connection.fetchrow(
                        "SELECT attributes_json FROM visual_assets WHERE id=$1",
                        asset_id,
                    )
                    final_attributes = final_asset["attributes_json"]
                    if isinstance(final_attributes, str):
                        import json
                        final_attributes = json.loads(final_attributes)
                    assert final_attributes["garment_categories"] == ["coat"]
                    assert final_attributes["colors"] == ["red"]
        finally:
            async with pool.acquire() as connection:
                await connection.execute(
                    "DELETE FROM visual_assets WHERE asset_key=$1",
                    asset_key,
                )
            await pool.close()

    asyncio.run(exercise())


def test_postgres_model_index_coverage_is_exact_revision_and_chat_scoped():
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    async def exercise():
        pool = await db.open_pool(database_url)
        chat_a = -int(uuid4().int % 9_000_000_000) - 1
        chat_b = -int(uuid4().int % 9_000_000_000) - 1
        model_key = "moda_fashion_distilled_512d_v1"
        revision = "5db870476a54eb48b5c24b4e17243c953fd03056"
        other_revision = "1" * 40
        preprocessing = "moda_siglip224_squash_bicubic_v1"
        asset_keys = [f"tg:{chat_a}:{uuid4().int % 2_000_000_000}",
                      f"tg:{chat_a}:{uuid4().int % 2_000_000_000}",
                      f"tg:{chat_b}:{uuid4().int % 2_000_000_000}"]
        vector = [1.0] + [0.0] * 511
        try:
            await db.initialize(pool)
            async with pool.acquire() as connection:
                async with connection.transaction():
                    for index, (asset_key, chat_id) in enumerate(zip(asset_keys, [chat_a, chat_a, chat_b])):
                        payload = {
                            "asset_key": asset_key,
                            "source_type": "telegram_message",
                            "chat_id": chat_id,
                            "message_id": index + 1,
                            "message_date": datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc),
                            "attributes": {
                                "garment_categories": ["dress"] if index == 0 else [],
                                "colors": ["blue"] if index == 0 else [],
                                "cuts": [],
                            },
                            "annotation": {"detailed_description": "blue dress" if index == 0 else ""},
                            "embeddings": [],
                        }
                        await db._upsert_asset_on_connection(connection, payload)
                    asset_id = await connection.fetchval(
                        "SELECT id FROM visual_assets WHERE asset_key=$1", asset_keys[0]
                    )
                    await connection.execute(
                        """INSERT INTO visual_asset_embeddings(
                               asset_id,model_key,model_revision,preprocessing_key,
                               embedding_kind,crop_index,embedding,is_l2_normalized
                           ) VALUES($1,$2,$3,$4,'global',-1,$5::vector,TRUE)""",
                        asset_id, model_key, revision, preprocessing, "[" + ",".join(map(str, vector)) + "]",
                    )
                    await connection.execute(
                        """INSERT INTO visual_asset_embeddings(
                               asset_id,model_key,model_revision,preprocessing_key,
                               embedding_kind,crop_index,embedding,is_l2_normalized
                           ) VALUES($1,$2,$3,$4,'global',-1,$5::vector,TRUE)""",
                        asset_id, model_key, other_revision, preprocessing, "[" + ",".join(map(str, vector)) + "]",
                    )
            coverage = await db.get_search_index_coverage(
                pool, model_key=model_key, model_revision=revision,
                preprocessing_key=preprocessing, chat_ids=[chat_a],
            )
            assert coverage["candidate_asset_count"] == 2
            assert coverage["global_indexed_assets"] == 1
            assert coverage["deep_attribute_assets"] == 1
            assert coverage["missing_global_assets"] == 1
            assert coverage["global_coverage_percent"] == 50.0
            assert coverage["newest_message_date"] is not None
            all_scope = await db.get_search_index_coverage(
                pool, model_key=model_key, model_revision=revision,
                preprocessing_key=preprocessing, chat_ids=[],
            )
            assert all_scope["candidate_asset_count"] == 3
            assert all_scope["global_indexed_assets"] == 1

            # One candidate may be relevant in one mode and irrelevant in another.
            # Updating an existing judgment in the same mode should be idempotent.
            feedback_reference = f"coverage-test-{uuid4()}"
            await db.save_feedback(
                pool, reference_key=feedback_reference, candidate_asset_id=asset_id,
                rating="relevant", reason="same outfit match", search_mode="same_outfit",
            )
            await db.save_feedback(
                pool, reference_key=feedback_reference, candidate_asset_id=asset_id,
                rating="irrelevant", reason="different palette", search_mode="same_color_palette",
            )
            await db.save_feedback(
                pool, reference_key=feedback_reference, candidate_asset_id=asset_id,
                rating="somewhat_relevant", reason="revised same-outfit judgment", search_mode="same_outfit",
            )
            async with pool.acquire() as connection:
                feedback_rows = await connection.fetch(
                    """SELECT search_mode,rating FROM relevance_feedback
                       WHERE reference_key=$1 AND candidate_asset_id=$2
                       ORDER BY search_mode""",
                    feedback_reference, asset_id,
                )
            assert len(feedback_rows) == 2
            feedback_by_mode = {row["search_mode"]: row["rating"] for row in feedback_rows}
            assert feedback_by_mode == {
                "same_outfit": "somewhat_relevant",
                "same_color_palette": "irrelevant",
            }
        finally:
            async with pool.acquire() as connection:
                await connection.execute(
                    "DELETE FROM visual_assets WHERE asset_key = ANY($1::text[])", asset_keys
                )
            await pool.close()

    asyncio.run(exercise())


def test_postgres_blind_review_session_and_complete_export_round_trip():
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    async def exercise():
        pool = await db.open_pool(database_url)
        session_id = uuid4()
        chat_id = -int(uuid4().int % 9_000_000_000) - 1
        first_message_id = int(uuid4().int % 2_000_000_000) + 1
        second_message_id = first_message_id + 1
        first_asset_id = None
        second_asset_id = None
        reference_key = str(uuid4())
        candidate_ids = []
        try:
            await db.initialize(pool)
            async with pool.acquire() as connection:
                first_asset_id = await connection.fetchval(
                    """INSERT INTO visual_assets(asset_key,source_type,chat_id,message_id,chat_title)
                       VALUES($1,'telegram_message',$2,$3,'Blind review test')
                       RETURNING id""",
                    f"review-test:{chat_id}:{first_message_id}", chat_id, first_message_id,
                )
                second_asset_id = await connection.fetchval(
                    """INSERT INTO visual_assets(asset_key,source_type,chat_id,message_id,chat_title)
                       VALUES($1,'telegram_message',$2,$3,'Blind review test')
                       RETURNING id""",
                    f"review-test:{chat_id}:{second_message_id}", chat_id, second_message_id,
                )
            candidate_ids = [int(first_asset_id), int(second_asset_id)]
            digest = hashlib.sha256(
                "\n".join(sorted(str(value) for value in candidate_ids)).encode("utf-8")
            ).hexdigest()
            await db.create_evaluation_session(
                pool,
                session_id=session_id,
                reference_key=reference_key,
                query_family_id=reference_key,
                search_mode="same_outfit",
                split="test",
                judgment_guideline_version="fashion-relevance-v1",
                candidate_pool_candidate_ids=candidate_ids,
                review_candidate_order_ids=candidate_ids[::-1],
                candidate_pool_sha256=digest,
                fashionclip_retrieved_candidate_ids=candidate_ids,
                moda_retrieved_candidate_ids=candidate_ids[::-1],
                fashionclip_ranked_candidate_ids=candidate_ids,
                moda_ranked_candidate_ids=candidate_ids[::-1],
                fashionclip_model_revision="main",
                fashionclip_preprocessing_key="fashionclip224_center_v1",
                moda_model_revision="5db870476a54eb48b5c24b4e17243c953fd03056",
                moda_preprocessing_key="moda_siglip224_squash_bicubic_v1",
                min_score_threshold=0.25,
            )
            with pytest.raises(ValueError, match="persisted blind-review order"):
                await db.save_feedback(
                    pool, reference_key=reference_key, candidate_asset_id=candidate_ids[0],
                    rating="relevant", reason=None, search_mode="same_outfit",
                    reviewer_id="owner", review_session_id=session_id,
                    reviewed_candidate_order=0, candidate_pool_sha256=digest,
                )
            await db.save_feedback(
                pool, reference_key=reference_key, candidate_asset_id=candidate_ids[0],
                rating="relevant", reason=None, search_mode="same_outfit",
                reviewer_id="owner", review_session_id=session_id,
                reviewed_candidate_order=1, candidate_pool_sha256=digest,
            )
            # One missing judgment means the session must not enter the export.
            assert await db.export_evaluation_rows(pool) == []
            await db.save_feedback(
                pool, reference_key=reference_key, candidate_asset_id=candidate_ids[1],
                rating="somewhat_relevant", reason=None, search_mode="same_outfit",
                reviewer_id="owner", review_session_id=session_id,
                reviewed_candidate_order=0, candidate_pool_sha256=digest,
            )
            # A second reviewer records an independent complete set of judgments.
            await db.save_feedback(
                pool, reference_key=reference_key, candidate_asset_id=candidate_ids[0],
                rating="irrelevant", reason=None, search_mode="same_outfit",
                reviewer_id="reviewer-02", review_session_id=session_id,
                reviewed_candidate_order=1, candidate_pool_sha256=digest,
            )
            await db.save_feedback(
                pool, reference_key=reference_key, candidate_asset_id=candidate_ids[1],
                rating="relevant", reason=None, search_mode="same_outfit",
                reviewer_id="reviewer-02", review_session_id=session_id,
                reviewed_candidate_order=0, candidate_pool_sha256=digest,
            )
            exported = [
                row for row in await db.export_evaluation_rows(pool)
                if row["query_id"] == str(session_id)
            ]
            assert len(exported) == 1
            row = exported[0]
            assert row["fully_judged_negative"] is False
            assert row["candidate_pool_sha256"] == digest
            assert row["min_score_threshold"] == 0.25
            assert row["reviewer_ids"] == ["owner", "reviewer-02"]
            assert len(row["reviewer_judgments"]) == 2
            assert row["relevant_candidate_ids"] == [str(candidate_ids[1])]
            assert row["relevance_grades"][str(candidate_ids[0])] == 0
            assert row["relevance_grades"][str(candidate_ids[1])] == 1
            restored = await db.get_evaluation_session(pool, session_id, reviewer_id="owner")
            assert restored is not None
            assert restored["review_candidate_order_ids"] == candidate_ids[::-1]
            assert restored["reviewed_candidate_asset_ids"] == candidate_ids[::-1]
            assert [item["asset_id"] for item in restored["review_candidate_items"]] == candidate_ids[::-1]
            restored_second_reviewer = await db.get_evaluation_session(
                pool, session_id, reviewer_id="reviewer-02"
            )
            assert restored_second_reviewer is not None
            assert restored_second_reviewer["reviewed_candidate_asset_ids"] == candidate_ids[::-1]
            with pytest.raises(ValueError, match="already been reviewed"):
                await db.create_evaluation_session(
                    pool,
                    session_id=uuid4(),
                    reference_key=reference_key,
                    query_family_id=reference_key,
                    search_mode="same_outfit",
                    split="test",
                    judgment_guideline_version="fashion-relevance-v1",
                    candidate_pool_candidate_ids=candidate_ids,
                    review_candidate_order_ids=candidate_ids,
                    candidate_pool_sha256=digest,
                    fashionclip_retrieved_candidate_ids=candidate_ids,
                    moda_retrieved_candidate_ids=candidate_ids,
                    fashionclip_ranked_candidate_ids=candidate_ids,
                    moda_ranked_candidate_ids=candidate_ids,
                    fashionclip_model_revision="main",
                    fashionclip_preprocessing_key="fashionclip224_center_v1",
                    moda_model_revision="5db870476a54eb48b5c24b4e17243c953fd03056",
                    moda_preprocessing_key="moda_siglip224_squash_bicubic_v1",
                    min_score_threshold=0.25,
                )
        finally:
            async with pool.acquire() as connection:
                await connection.execute("DELETE FROM relevance_feedback WHERE review_session_id=$1", session_id)
                await connection.execute("DELETE FROM search_evaluation_sessions WHERE id=$1", session_id)
                if candidate_ids:
                    await connection.execute("DELETE FROM visual_assets WHERE id=ANY($1::bigint[])", candidate_ids)
            await pool.close()

    asyncio.run(exercise())



def test_postgres_chat_delete_serialization_and_object_cleanup_outbox():
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not configured")

    async def exercise():
        pool = await db.open_pool(database_url)
        job_id = uuid4()
        chat_id = -int(uuid4().int % 9_000_000_000) - 1
        reference_key = str(uuid4())
        bulk_reference_key = str(uuid4())
        preview_key = f"telegram-previews/{abs(chat_id)}/{uuid4().hex}.jpg"
        reference_key_path = f"references/{reference_key}/{uuid4().hex}.png"
        bulk_reference_path = f"references/{bulk_reference_key}/{uuid4().hex}.jpg"
        asset_key = f"tg:{chat_id}:1"
        try:
            await db.initialize(pool)

            async with pool.acquire() as connection:
                await connection.execute(
                    """INSERT INTO visual_assets(
                           asset_key,source_type,chat_id,message_id,mime_type,
                           preview_storage_key
                       ) VALUES($1,'telegram_message',$2,1,'image/jpeg',$3)""",
                    asset_key, chat_id, preview_key,
                )

            # The exact same transaction-scoped lock is used by create_job and
            # delete_telegram_assets_for_chat. Job creation must wait for the lock.
            async with pool.acquire() as connection:
                async with connection.transaction():
                    await connection.fetchval(
                        """SELECT pg_advisory_xact_lock(
                               hashtextextended('visual-search-chat-index:' || $1::text, 0)
                           )""",
                        str(chat_id),
                    )
                    creation = asyncio.create_task(
                        db.create_job(
                            pool, job_id=job_id, title="serialized chat job",
                            search_mode="exact_visual_match",
                            selected_chat_ids=[chat_id, chat_id],
                            requested_since=None, top_k=10,
                        )
                    )
                    await asyncio.sleep(0.05)
                    blocked_by_lock = not creation.done()
            await asyncio.wait_for(creation, timeout=5)
            assert blocked_by_lock

            with pytest.raises(db.ActiveTelegramChatJobError):
                await db.delete_telegram_assets_for_chat(pool, chat_id)

            assert await db.set_job_status(pool, job_id, "completed")
            deletion = await db.delete_telegram_assets_for_chat(pool, chat_id)
            assert deletion == {"deleted_assets": 1, "queued_previews": 1}

            async with pool.acquire() as connection:
                preview_cleanup = await connection.fetchrow(
                    """SELECT id,status,attempts FROM object_storage_cleanup_outbox
                       WHERE object_kind='telegram_preview' AND object_key=$1""",
                    preview_key,
                )
                assert preview_cleanup is not None
                assert preview_cleanup["status"] == "pending"
                assert await connection.fetchval(
                    "SELECT 1 FROM visual_assets WHERE asset_key=$1", asset_key
                ) is None

            claimed = await db.claim_storage_cleanup_items(pool, limit=10, lease_seconds=60)
            claimed_preview = next(item for item in claimed if item["object_key"] == preview_key)
            assert not await db.storage_object_is_referenced(
                pool, claimed_preview["object_kind"], claimed_preview["object_key"]
            )
            assert await db.retry_storage_cleanup(pool, int(claimed_preview["id"]), "OSError")
            async with pool.acquire() as connection:
                await connection.execute(
                    """UPDATE object_storage_cleanup_outbox SET available_at=NOW()-INTERVAL '1 second'
                       WHERE id=$1""",
                    claimed_preview["id"],
                )
            reclaimed = await db.claim_storage_cleanup_items(pool, limit=10, lease_seconds=60)
            reclaimed_preview = next(item for item in reclaimed if item["object_key"] == preview_key)
            assert reclaimed_preview["attempts"] == 2
            deleted_objects = []
            async def delete_object(kind, key):
                deleted_objects.append((kind, key))
            assert await db.process_storage_cleanup_item(
                pool, int(reclaimed_preview["id"]), delete_object
            )
            assert deleted_objects == [("telegram_preview", preview_key)]

            # New uploads reserve cleanup intent first. The metadata transaction
            # atomically cancels that staged cleanup; later deletion re-queues it.
            await db.reserve_storage_cleanup(pool, "reference", reference_key_path)
            await db.create_reference_asset(
                pool,
                reference_key=reference_key,
                original_filename="reference.png",
                mime_type="image/png",
                width=40,
                height=40,
                byte_size=100,
                sha256="a" * 64,
                storage_key=reference_key_path,
                require_staged=True,
            )
            async with pool.acquire() as connection:
                staged = await connection.fetchrow(
                    """SELECT status FROM object_storage_cleanup_outbox
                       WHERE object_kind='reference' AND object_key=$1""",
                    reference_key_path,
                )
                assert staged["status"] == "completed"

            assert await db.delete_reference_asset(pool, reference_key)
            async with pool.acquire() as connection:
                pending = await connection.fetchrow(
                    """SELECT status FROM object_storage_cleanup_outbox
                       WHERE object_kind='reference' AND object_key=$1""",
                    reference_key_path,
                )
                assert pending["status"] == "pending"

            reference_claims = await db.claim_storage_cleanup_items(pool, limit=10, lease_seconds=60)
            reference_claim = next(item for item in reference_claims if item["object_key"] == reference_key_path)
            assert await db.process_storage_cleanup_item(
                pool, int(reference_claim["id"]), delete_object
            )
            assert deleted_objects[-1] == ("reference", reference_key_path)

            await db.reserve_storage_cleanup(pool, "reference", bulk_reference_path)
            await db.create_reference_asset(
                pool,
                reference_key=bulk_reference_key,
                original_filename="bulk.jpg",
                mime_type="image/jpeg",
                width=40,
                height=40,
                byte_size=100,
                sha256="b" * 64,
                storage_key=bulk_reference_path,
                require_staged=True,
            )
            assert await db.delete_all_reference_assets(pool) == 1
            async with pool.acquire() as connection:
                bulk_pending = await connection.fetchrow(
                    """SELECT status FROM object_storage_cleanup_outbox
                       WHERE object_kind='reference' AND object_key=$1""",
                    bulk_reference_path,
                )
                assert bulk_pending["status"] == "pending"
            bulk_claims = await db.claim_storage_cleanup_items(pool, limit=10, lease_seconds=60)
            bulk_claim = next(item for item in bulk_claims if item["object_key"] == bulk_reference_path)
            assert await db.process_storage_cleanup_item(
                pool, int(bulk_claim["id"]), delete_object
            )
            assert deleted_objects[-1] == ("reference", bulk_reference_path)
        finally:
            async with pool.acquire() as connection:
                await connection.execute("DELETE FROM search_jobs WHERE id=$1", job_id)
                await connection.execute(
                    """DELETE FROM object_storage_cleanup_outbox
                       WHERE object_key=ANY($1::text[])""",
                    [preview_key, reference_key_path, bulk_reference_path],
                )
                await connection.execute(
                    "DELETE FROM visual_assets WHERE asset_key=$1", asset_key
                )
                await connection.execute(
                    "DELETE FROM visual_assets WHERE reference_key=ANY($1::text[])",
                    [reference_key, bulk_reference_key],
                )
            await pool.close()

    asyncio.run(exercise())
