# Ranking Signal Ablation

This is an offline diagnostic for the production ranker in `app/core/ranking.py`. It answers a narrow question: **how much does each ranking score signal contribute when the candidate inventory and the production mode-eligibility decision are held fixed?**

It does not retrain weights, tune thresholds, measure retrieval recall, or establish that a model is production-quality. It requires a held-out, non-synthetic, human-judged dataset.

## Input format

One JSON object per JSONL line, representing one reference query:

```json
{
  "query_id": "query-0001",
  "query_family_id": "sha256:reference-image-digest",
  "search_mode": "similar_style",
  "split": "test",
  "synthetic": false,
  "judgment_source": "human",
  "reviewer_ids": ["reviewer-01"],
  "query_attributes": {
    "garment_categories": ["dress"],
    "style_tags": ["elegant"]
  },
  "candidate_pool_candidate_ids": ["asset-101", "asset-102"],
  "candidate_pool_sha256": "<sha256 of sorted IDs joined by newline>",
  "candidates": [
    {
      "asset_id": "asset-101",
      "sha256": "<optional 64-character image SHA-256>",
      "cosine_similarity": 0.81,
      "crop_similarity": 0.74,
      "attributes_json": {
        "garment_categories": ["dress"],
        "style_tags": ["elegant"]
      },
      "annotation_json": {},
      "relevance_grade": 2
    },
    {
      "asset_id": "asset-102",
      "cosine_similarity": 0.76,
      "crop_similarity": 0.51,
      "attributes_json": {
        "garment_categories": ["trousers"],
        "style_tags": ["minimal"]
      },
      "annotation_json": {},
      "relevance_grade": 0
    }
  ]
}
```

Required constraints:

- `split` must be `test`, `synthetic` must be `false`, and `judgment_source` must be `human`.
- Each row needs a unique `query_id` and a `query_family_id` unique within its search mode.
- `reviewer_ids` must identify at least one human reviewer.
- `candidate_pool_candidate_ids` must exactly match the candidate records in that row. The SHA-256 digest is calculated after lexically sorting the IDs and joining them with newline characters.
- Every candidate needs `asset_id`, `relevance_grade` (0 = irrelevant, 1 = somewhat relevant, 2 = relevant), and its production ranking inputs. Similarity values must be finite.
- Use the same held-out reference families and human labeling rubric across ranking profiles. Keep near-duplicates and related message-thread images in one split.
- The default minimum is 30 independent query families per search mode. A larger, diverse sample is required for decisions about product quality.

## Run

From the repository root:

```bash
python -m models.ranking_ablation \
  --input dataset/heldout_ranking_evidence.jsonl \
  --output dataset/ranking-ablation.json \
  --k 5 \
  --minimum-queries-per-mode 30 \
  --bootstrap-samples 2000
```

The report contains a baseline and one-at-a-time ablations for each active signal in each supplied search mode: global image similarity, crop similarity, category, cut, color, pattern, style, length, sleeves, neckline, fabric, accessories/footwear, and region evidence where applicable. It reports Precision@K, Recall@K and nDCG@K, paired deltas against baseline, and bootstrap 95% intervals.

Exact-byte duplicates are collapsed into one visual family, matching production result grouping. The family keeps the strongest human relevance grade.

## Interpretation and limits

- **Eligibility is fixed:** each run uses the production baseline `mode_match` decision. The tool isolates ranking-weight effects; it does not evaluate changes to mode gates or retrieval.
- **Candidate pools are fixed:** the tool cannot measure assets missed by retrieval. Use the separate corpus-recall audit in `RETRIEVAL_COMPARISON.md` for an independently enumerated corpus subset.
- Scores remain ranking signals, not probabilities. A delta is not a causal claim about every Telegram image distribution.
- Ablation results are diagnostic. Do not use them to tune and report performance on the same held-out test set. Select changes on validation data, then evaluate once on an untouched test set.
- No real human evidence file is bundled with the repository. Until one is collected and evaluated, model/ranker quality remains unmeasured; CI only verifies the tool and its correctness on controlled fixtures.
