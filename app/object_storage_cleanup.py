"""In-process retry loop for durable Object Storage cleanup intents."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from . import object_storage
from .database import storage_cleanup


async def discard_uncommitted_object(
    pool: Any, object_kind: str, object_key: str, logger: logging.Logger
) -> None:
    """Compensate an uncommitted upload without deleting an object still referenced by DB."""
    try:
        if await storage_cleanup.object_key_is_referenced(pool, object_kind, object_key):
            logger.warning(
                "Skipped compensation because the uploaded object is referenced kind=%s",
                object_kind,
            )
            return
    except Exception:
        # The write may have committed even if its response was lost. Do not delete
        # until a later worker pass can successfully check DB references.
        logger.warning(
            "Could not verify object references; persisting cleanup intent without deletion "
            "kind=%s",
            object_kind,
            exc_info=True,
        )
        try:
            await storage_cleanup.enqueue_object_cleanup(pool, object_kind, object_key)
        except Exception:
            logger.exception("Could not persist uncommitted object cleanup intent")
        return

    delete_object = (
        object_storage.delete_reference_object
        if object_kind == "reference"
        else object_storage.delete_preview_object
    )
    try:
        await asyncio.to_thread(delete_object, object_key)
    except Exception as error:
        logger.warning(
            "Immediate cleanup failed; storing durable retry intent kind=%s error_type=%s",
            object_kind, type(error).__name__,
        )
        try:
            await storage_cleanup.enqueue_object_cleanup(pool, object_kind, object_key)
        except Exception:
            logger.exception("Could not persist uncommitted object cleanup intent")


async def process_pending_object_cleanup_once(
    pool: Any, logger: logging.Logger, *, batch_size: int = 25
) -> dict[str, int]:
    items = await storage_cleanup.claim_due_object_cleanups(pool, batch_size)
    deleted = 0
    skipped = 0
    failed = 0
    for item in items:
        cleanup_id = int(item["id"])
        object_kind = str(item["object_kind"])
        object_key = str(item["object_key"])
        attempts = int(item["attempt_count"])
        try:
            # A stale cleanup intent must never delete an object still referenced by DB.
            if await storage_cleanup.object_key_is_referenced(pool, object_kind, object_key):
                await storage_cleanup.complete_object_cleanup(pool, cleanup_id)
                skipped += 1
                logger.warning(
                    "Skipped stale object cleanup intent id=%s kind=%s",
                    cleanup_id, object_kind,
                )
                continue

            delete_object = (
                object_storage.delete_reference_object
                if object_kind == "reference"
                else object_storage.delete_preview_object
            )
            await asyncio.to_thread(delete_object, object_key)
            await storage_cleanup.complete_object_cleanup(pool, cleanup_id)
            deleted += 1
        except asyncio.CancelledError:
            raise
        except Exception as error:
            await storage_cleanup.retry_object_cleanup(
                pool, cleanup_id, attempts, type(error).__name__
            )
            failed += 1
            logger.warning(
                "Object cleanup failed; retry scheduled id=%s kind=%s error_type=%s",
                cleanup_id, object_kind, type(error).__name__,
            )
    return {"claimed": len(items), "deleted": deleted, "skipped": skipped, "failed": failed}


async def run_object_storage_cleanup_loop(
    pool: Any, logger: logging.Logger, *, interval_seconds: float = 15.0
) -> None:
    while True:
        try:
            await process_pending_object_cleanup_once(pool, logger)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Object Storage cleanup cycle failed")
        await asyncio.sleep(interval_seconds)
