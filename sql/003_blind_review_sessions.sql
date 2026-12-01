-- Auditable blind-review sessions for paired FashionCLIP/MODA retrieval evaluation.
-- This migration is additive and safe to apply more than once.

CREATE TABLE IF NOT EXISTS search_evaluation_sessions (
    id UUID PRIMARY KEY,
    reference_key TEXT NOT NULL,
    query_family_id TEXT NOT NULL,
    search_mode TEXT NOT NULL CHECK (search_mode IN (
        'exact_visual_match','same_outfit','same_category','similar_style',
        'same_color_palette','same_cut_different_color','garment_specific'
    )),
    min_score_threshold DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (min_score_threshold >= 0 AND min_score_threshold <= 1),
    split TEXT NOT NULL DEFAULT 'test' CHECK (split IN ('train','validation','test')),
    judgment_guideline_version TEXT NOT NULL DEFAULT 'fashion-relevance-v1',
    candidate_pool_candidate_ids BIGINT[] NOT NULL,
    review_candidate_order_ids BIGINT[] NOT NULL,
    candidate_pool_sha256 CHAR(64) NOT NULL,
    fashionclip_retrieved_candidate_ids BIGINT[] NOT NULL,
    moda_retrieved_candidate_ids BIGINT[] NOT NULL,
    fashionclip_ranked_candidate_ids BIGINT[] NOT NULL,
    moda_ranked_candidate_ids BIGINT[] NOT NULL,
    fashionclip_model_revision TEXT NOT NULL,
    fashionclip_preprocessing_key TEXT NOT NULL,
    moda_model_revision TEXT NOT NULL,
    moda_preprocessing_key TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (cardinality(candidate_pool_candidate_ids) > 0)
);

CREATE INDEX IF NOT EXISTS ix_evaluation_sessions_reference_mode
    ON search_evaluation_sessions(reference_key, search_mode, created_at DESC);

-- One independent reference-content family is evaluated only once per mode/split.
CREATE UNIQUE INDEX IF NOT EXISTS uq_evaluation_query_family_mode_split
    ON search_evaluation_sessions(query_family_id, search_mode, split);

ALTER TABLE relevance_feedback
    ADD COLUMN IF NOT EXISTS reviewer_id TEXT NOT NULL DEFAULT 'owner';
ALTER TABLE relevance_feedback
    ADD COLUMN IF NOT EXISTS review_session_id UUID;
ALTER TABLE relevance_feedback
    ADD COLUMN IF NOT EXISTS reviewed_candidate_order INTEGER;
ALTER TABLE relevance_feedback
    ADD COLUMN IF NOT EXISTS candidate_pool_sha256 CHAR(64);
ALTER TABLE relevance_feedback
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

ALTER TABLE relevance_feedback
    DROP CONSTRAINT IF EXISTS relevance_feedback_reference_key_candidate_asset_id_search_mode_key;
DROP INDEX IF EXISTS uq_relevance_feedback_reference_candidate_mode;

CREATE UNIQUE INDEX IF NOT EXISTS uq_relevance_feedback_reference_candidate_mode_reviewer
    ON relevance_feedback(reference_key, candidate_asset_id, search_mode, reviewer_id);

CREATE INDEX IF NOT EXISTS ix_feedback_review_session
    ON relevance_feedback(review_session_id, reviewer_id, reviewed_at DESC)
    WHERE review_session_id IS NOT NULL;
