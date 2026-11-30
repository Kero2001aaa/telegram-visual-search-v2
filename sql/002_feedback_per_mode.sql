-- Preserve separate human judgments for the same candidate in different search modes.
-- The previous unique(reference_key,candidate_asset_id) constraint overwrote cross-mode labels.
ALTER TABLE relevance_feedback
    DROP CONSTRAINT IF EXISTS relevance_feedback_reference_key_candidate_asset_id_key;

DROP INDEX IF EXISTS relevance_feedback_reference_key_candidate_asset_id_key;

CREATE UNIQUE INDEX IF NOT EXISTS uq_relevance_feedback_reference_candidate_mode
    ON relevance_feedback(reference_key, candidate_asset_id, search_mode);

CREATE INDEX IF NOT EXISTS ix_feedback_reference_mode_created
    ON relevance_feedback(reference_key, search_mode, created_at DESC);
