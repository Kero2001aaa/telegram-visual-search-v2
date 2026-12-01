# Human Retrieval Evaluation Protocol

## Query-family identity and split assignment

A query family represents one independent reference image. When its SHA-256 is available, the family key is `sha256:<digest>`; otherwise the stored reference UUID is used as a fallback. All search modes for the same family share one split.

The server assigns a split deterministically from the first 64 bits of SHA-256 over the query-family key, modulo 100:

- 0–49: `train` (50%)
- 50–69: `validation` (20%)
- 70–99: `test` (30%)

The split is assigned by the server, never by the browser. Once the first evaluation session for a family exists, its stored split is immutable. Existing families created before this protocol are kept in their existing `test` split; they are not silently moved into training or validation.

The 50/20/30 split gives approximately 30 held-out query families from 100 independent families. The retrieval-comparison quality gate may require more test families; collect the required number rather than relaxing the gate.

## Human judgment

Every candidate in the server-generated common candidate pool must be reviewed before a session is exported. The stored grades are:

- `relevant`: 2
- `somewhat_relevant`: 1
- `irrelevant`: 0

Incomplete sessions are excluded from evaluation exports. Model identity, revision, ranking scores, and feature evidence remain server-side throughout review.

A single owner review is a valid single-rater dataset, but it cannot estimate inter-rater agreement. Do not describe single-rater results as consensus or reviewer reliability. If multiple independent reviewers are later available, report agreement separately.

## Ranking calibration

`models/calibrate_ranking.py` reads the human evaluation export. It:

1. Fits non-negative profile weights on `train` only.
2. Selects a recommendation using NDCG@5 on `validation`.
3. Ignores all test labels. Test rows are counted only to make the holdout explicit.
4. Rejects query-family overlap between splits and mixed model revisions or preprocessing identities.
5. Requires at least 30 independent training families and 20 validation families for each model and search mode.
6. Produces recommendations only; it never changes runtime weights automatically.

Example:

```powershell
python -m models.calibrate_ranking --input human-evaluation-export.json --output ranking-calibration.json
```

A result of `insufficient_data` is expected until the required real human judgments exist. Synthetic test fixtures are not evaluation data and must never be passed off as human results. A calibrated profile should only be applied after its held-out validation result has been reviewed; the test split remains untouched for final measurement.

## Current limitation

The application supports the single-owner workflow. Without additional independent raters, inter-rater agreement is not estimable. Actual weight calibration also remains pending until the train and validation family minimums are met.
