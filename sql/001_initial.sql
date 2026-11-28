-- Telegram Visual Search v2: clean schema. No Telegram session material is stored here.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS visual_assets (
    id BIGSERIAL PRIMARY KEY,
    asset_key TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL CHECK (source_type IN ('reference', 'telegram_message')),
    reference_key TEXT,
    chat_id BIGINT,
    message_id BIGINT,
    chat_title TEXT,
    message_date TIMESTAMPTZ,
    message_url TEXT,
    message_caption TEXT NOT NULL DEFAULT '',
    mime_type TEXT,
    width INTEGER CHECK (width IS NULL OR width > 0),
    height INTEGER CHECK (height IS NULL OR height > 0),
    byte_size BIGINT CHECK (byte_size IS NULL OR byte_size >= 0),
    sha256 CHAR(64),
    perceptual_hash TEXT,
    annotation_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    attributes_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    annotation_version TEXT NOT NULL DEFAULT 'fashion-annotation-v2',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (
        (source_type = 'reference' AND reference_key IS NOT NULL AND chat_id IS NULL AND message_id IS NULL)
        OR
        (source_type = 'telegram_message' AND reference_key IS NULL AND chat_id IS NOT NULL AND message_id IS NOT NULL)
    )
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_visual_asset_telegram_message
    ON visual_assets(chat_id, message_id) WHERE source_type='telegram_message';
CREATE INDEX IF NOT EXISTS ix_visual_assets_chat_date
    ON visual_assets(chat_id, message_date DESC) WHERE source_type='telegram_message';
CREATE INDEX IF NOT EXISTS ix_visual_assets_attributes_gin
    ON visual_assets USING GIN(attributes_json jsonb_path_ops);
CREATE INDEX IF NOT EXISTS ix_visual_assets_annotation_gin
    ON visual_assets USING GIN(annotation_json jsonb_path_ops);
CREATE INDEX IF NOT EXISTS ix_visual_assets_sha256 ON visual_assets(sha256) WHERE sha256 IS NOT NULL;

CREATE TABLE IF NOT EXISTS visual_asset_embeddings (
    id BIGSERIAL PRIMARY KEY,
    asset_id BIGINT NOT NULL REFERENCES visual_assets(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    preprocessing_key TEXT NOT NULL,
    embedding_kind TEXT NOT NULL CHECK (embedding_kind IN ('global','garment_crop','region_crop')),
    crop_index INTEGER NOT NULL DEFAULT -1,
    crop_label TEXT,
    embedding VECTOR(512) NOT NULL,
    is_l2_normalized BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_visual_asset_embedding UNIQUE(asset_id,model_key,model_revision,preprocessing_key,embedding_kind,crop_index)
);
CREATE INDEX IF NOT EXISTS ix_visual_embedding_asset ON visual_asset_embeddings(asset_id);
CREATE INDEX IF NOT EXISTS ix_visual_embedding_model ON visual_asset_embeddings(model_key,model_revision,embedding_kind);
CREATE INDEX IF NOT EXISTS hnsw_fashionclip_global_cosine
    ON visual_asset_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m=16, ef_construction=64)
    WHERE model_key='fashionclip2_vision_512_v1' AND embedding_kind='global';
CREATE INDEX IF NOT EXISTS hnsw_fashionclip_garment_cosine
    ON visual_asset_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m=16, ef_construction=64)
    WHERE model_key='fashionclip2_vision_512_v1' AND embedding_kind IN ('garment_crop','region_crop');

CREATE INDEX IF NOT EXISTS hnsw_moda_global_cosine
    ON visual_asset_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m=16, ef_construction=64)
    WHERE model_key='moda_fashion_distilled_512d_v1' AND embedding_kind='global';
CREATE INDEX IF NOT EXISTS hnsw_moda_garment_cosine
    ON visual_asset_embeddings USING hnsw (embedding vector_cosine_ops)
    WITH (m=16, ef_construction=64)
    WHERE model_key='moda_fashion_distilled_512d_v1' AND embedding_kind IN ('garment_crop','region_crop');

CREATE TABLE IF NOT EXISTS search_jobs (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'Visual search',
    search_mode TEXT NOT NULL CHECK (search_mode IN ('exact_visual_match','same_outfit','same_category','similar_style','same_color_palette','same_cut_different_color','garment_specific')),
    selected_chat_ids BIGINT[] NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','paused','completed','failed','cancelled')),
    requested_since TIMESTAMPTZ,
    top_k INTEGER NOT NULL DEFAULT 60 CHECK (top_k BETWEEN 1 AND 500),
    progress_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_search_jobs_created ON search_jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS job_chat_checkpoints (
    job_id UUID NOT NULL REFERENCES search_jobs(id) ON DELETE CASCADE,
    chat_id BIGINT NOT NULL,
    chat_title TEXT NOT NULL DEFAULT '',
    last_message_id BIGINT,
    last_message_date TIMESTAMPTZ,
    scanned_count BIGINT NOT NULL DEFAULT 0,
    image_count BIGINT NOT NULL DEFAULT 0,
    indexed_count BIGINT NOT NULL DEFAULT 0,
    skipped_count BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','paused','completed','failed')),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY(job_id,chat_id)
);

CREATE TABLE IF NOT EXISTS relevance_feedback (
    id BIGSERIAL PRIMARY KEY,
    reference_key TEXT NOT NULL,
    candidate_asset_id BIGINT NOT NULL REFERENCES visual_assets(id) ON DELETE CASCADE,
    rating TEXT NOT NULL CHECK (rating IN ('relevant','somewhat_relevant','irrelevant')),
    reason TEXT,
    search_mode TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(reference_key,candidate_asset_id)
);
CREATE INDEX IF NOT EXISTS ix_feedback_reference ON relevance_feedback(reference_key,created_at DESC);

CREATE TABLE IF NOT EXISTS app_annotations (
    id BIGSERIAL PRIMARY KEY,
    asset_id BIGINT NOT NULL REFERENCES visual_assets(id) ON DELETE CASCADE,
    annotation_json JSONB NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('model','human','hybrid')),
    model_key TEXT,
    model_revision TEXT,
    prompt_version TEXT,
    human_approved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_annotations_asset ON app_annotations(asset_id,created_at DESC);

-- Never persist Telegram OTP, 2FA password, StringSession, auth key, or candidate image bytes.


-- Shared private reference image metadata. The image bytes are stored in the
-- private object bucket; vectors and annotations remain in this canonical row.
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS storage_key TEXT;
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS original_filename TEXT;
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS analysis_status TEXT NOT NULL DEFAULT 'ready';
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS analysis_error TEXT;
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS analysis_updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

CREATE UNIQUE INDEX IF NOT EXISTS uq_visual_assets_storage_key
    ON visual_assets(storage_key) WHERE storage_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_visual_assets_reference_status
    ON visual_assets(analysis_status, updated_at DESC) WHERE source_type='reference';


-- Small, recompressed previews for cross-device result rendering. Original
-- Telegram media remains in Telegram and is never copied to object storage.
ALTER TABLE visual_assets ADD COLUMN IF NOT EXISTS preview_storage_key TEXT;


-- A single registered laptop processes every inference and Telegram scan job.
ALTER TABLE search_jobs ADD COLUMN IF NOT EXISTS max_messages INTEGER NOT NULL DEFAULT 2000;
ALTER TABLE search_jobs ADD COLUMN IF NOT EXISTS analysis_depth TEXT NOT NULL DEFAULT 'deep'
    CHECK (analysis_depth IN ('fast','deep'));
ALTER TABLE search_jobs ADD COLUMN IF NOT EXISTS worker_lease_until TIMESTAMPTZ;
ALTER TABLE search_jobs ADD COLUMN IF NOT EXISTS pause_requested BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS processing_host (
    id SMALLINT PRIMARY KEY CHECK (id = 1),
    token_hash CHAR(64) NOT NULL,
    host_label TEXT NOT NULL DEFAULT 'Windows laptop',
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS telegram_dialogs (
    chat_id BIGINT PRIMARY KEY,
    title TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('group','channel')),
    username TEXT,
    entity_class TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_telegram_dialogs_title ON telegram_dialogs(title);
