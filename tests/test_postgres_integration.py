from __future__ import annotations

import asyncio
import hashlib
import os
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
        finally:
            async with pool.acquire() as connection:
                await connection.execute("DELETE FROM search_jobs WHERE id=ANY($1::uuid[])", [job_id, second_job_id])
                await connection.execute("DELETE FROM telegram_dialogs WHERE chat_id=$1", chat_id)
                await connection.execute("DELETE FROM processing_host WHERE id=1 AND token_hash=$1", host_hash)
            await pool.close()

    asyncio.run(exercise())
