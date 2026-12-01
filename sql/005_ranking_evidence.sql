-- Persist server-generated score features for human-guided ranking calibration.
-- Evidence stays in the existing evaluation session record and is never returned by the blind-review API.
ALTER TABLE search_evaluation_sessions
    ADD COLUMN IF NOT EXISTS ranking_evidence JSONB NOT NULL DEFAULT '{}'::jsonb;
