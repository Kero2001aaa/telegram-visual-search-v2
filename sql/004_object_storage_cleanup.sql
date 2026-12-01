-- Durable cleanup queue for objects whose metadata is removed or replaced.
-- A staged row is created before upload and becomes eligible only after a grace
-- period. Successful metadata commit cancels that staged row atomically.
CREATE TABLE IF NOT EXISTS object_storage_cleanup_outbox (
    id BIGSERIAL PRIMARY KEY,
    object_kind TEXT NOT NULL CHECK (object_kind IN ('reference', 'telegram_preview')),
    object_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('staged', 'pending', 'completed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    lease_until TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    UNIQUE (object_kind, object_key)
);

CREATE INDEX IF NOT EXISTS ix_object_storage_cleanup_due
    ON object_storage_cleanup_outbox(available_at, id)
    WHERE status IN ('staged', 'pending');
