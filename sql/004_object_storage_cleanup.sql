-- Durable cleanup intents for objects stored outside PostgreSQL.
-- DB metadata changes and cleanup intent commit atomically; the app retries S3 deletes.
CREATE TABLE IF NOT EXISTS pending_object_storage_cleanup (
    id BIGSERIAL PRIMARY KEY,
    object_kind TEXT NOT NULL CHECK (object_kind IN ('reference', 'preview')),
    object_key TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    lease_until TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (object_kind, object_key)
);

CREATE INDEX IF NOT EXISTS ix_pending_object_storage_cleanup_due
    ON pending_object_storage_cleanup(next_attempt_at, lease_until, id);
