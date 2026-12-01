"""Compatibility facade for the database repositories.

Existing application modules keep importing `app.db`; implementations now live
in focused modules under `app.database`.
"""
from .database.common import (
    asyncpg, vector_literal, _parse_vector, _json_object,
)
from .database.connection import (
    BASE_DIR, SCHEMA_FILE, FEEDBACK_MODE_MIGRATION_FILE,
    BLIND_REVIEW_MIGRATION_FILE, open_pool, initialize,
)
from .database import assets as _assets
from .database.assets import (
    get_reference_search_data, _should_preserve_existing_enrichment,
    upsert_asset_and_embeddings, search_assets, get_search_index_coverage,
    delete_reference_asset, delete_all_reference_assets, update_asset_annotation,
    create_reference_asset, list_reference_assets, get_reference_storage_key,
    list_reference_storage_keys, update_reference_analysis_status,
    replace_telegram_asset_preview_key, get_telegram_asset_preview_key,
)
from .database.jobs import (
    create_job, get_job, checkpoint_chat, request_job_pause, requeue_job,
    set_job_status, claim_next_job, chat_asset_scope_lock,
)
from .database.storage_cleanup import (
    enqueue_object_cleanup, enqueue_object_cleanup_on_connection,
    claim_due_object_cleanups, object_key_is_referenced,
    complete_object_cleanup, retry_object_cleanup,
)
from .database.evaluation import (
    create_evaluation_session, get_evaluation_split, get_evaluation_session,
    has_incomplete_evaluation_session,
    save_feedback, export_evaluation_rows,
)
from .database.hosts import (
    register_processing_host, verify_processing_host, heartbeat_processing_host,
    get_processing_host_status,
)
from .database.telegram import (
    list_telegram_preview_keys_for_chat, list_telegram_preview_keys_for_chat_on_connection,
    delete_telegram_assets_for_chat, delete_telegram_assets_for_chat_on_connection,
    replace_telegram_dialogs, list_telegram_dialogs,
)

_upsert_asset_on_connection = _assets._upsert_asset_on_connection


async def upsert_assets_batch(pool, payloads):
    """Keep the historical monkeypatchable write hook for callers/tests."""
    return await _assets.upsert_assets_batch(
        pool, payloads, upsert_fn=_upsert_asset_on_connection,
    )


__all__ = [name for name in globals() if not name.startswith("__")]
