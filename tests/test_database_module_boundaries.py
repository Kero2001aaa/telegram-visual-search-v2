from __future__ import annotations

from app import db
from app.database import assets, connection, evaluation, hosts, jobs, telegram


def test_database_modules_import_without_initializing_a_connection():
    assert callable(connection.open_pool)
    assert callable(connection.initialize)
    assert callable(assets.search_assets)
    assert callable(assets.upsert_assets_batch)
    assert callable(jobs.create_job)
    assert callable(evaluation.create_evaluation_session)
    assert callable(hosts.register_processing_host)
    assert callable(telegram.replace_telegram_dialogs)


def test_legacy_db_facade_reexports_repository_operations():
    assert db.open_pool is connection.open_pool
    assert db.initialize is connection.initialize
    assert db.search_assets is assets.search_assets
    assert db.create_job is jobs.create_job
    assert db.get_job is jobs.get_job
    assert db.create_evaluation_session is evaluation.create_evaluation_session
    assert db.save_feedback is evaluation.save_feedback
    assert db.register_processing_host is hosts.register_processing_host
    assert db.get_processing_host_status is hosts.get_processing_host_status
    assert db.replace_telegram_dialogs is telegram.replace_telegram_dialogs
    assert db.list_telegram_dialogs is telegram.list_telegram_dialogs


def test_batch_asset_repository_keeps_explicit_compatibility_injection_point():
    import inspect

    parameters = inspect.signature(assets.upsert_assets_batch).parameters
    assert "upsert_fn" in parameters
    assert parameters["upsert_fn"].kind is inspect.Parameter.KEYWORD_ONLY
    assert callable(db.upsert_assets_batch)
