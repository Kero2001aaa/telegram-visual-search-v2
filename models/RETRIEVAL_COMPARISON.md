# Paired FashionCLIP vs MODA retrieval quality evaluation

This evaluator compares both models on the **same human-judged held-out query families and exactly the same candidate pool**. It does not treat generated labels as ground truth.

## Required JSONL schema

Each line is one query in one search mode. Required fields:

- `query_id`: globally unique query identifier.
- `query_family_id`: independent reference family; unique within each search mode. Near-duplicate reference images must share a family.
- `search_mode`: one of `exact_visual_match`, `same_outfit`, `same_category`, `similar_style`, `same_color_palette`, `same_cut_different_color`, `garment_specific`.
- `split`: exactly `test`.
- `synthetic`: exactly `false`.
- `judgment_source`: exactly `human`.
- `reviewer_ids`: unique non-empty reviewer labels.
- `judgment_guideline_version`: one identical, non-empty guideline version across the dataset.
- `judged_at`: ISO-8601 timestamp including timezone offset.
- `candidate_pool_candidate_ids`: the complete candidate inventory used by both models, with unique IDs.
- `candidate_pool_sha256`: SHA-256 of the lexically sorted IDs joined with newline characters.
- `relevant_candidate_ids`: human-judged relevant assets in that candidate pool. Empty is permitted only with `fully_judged_negative: true`.
- `fashionclip_retrieved_candidate_ids` and `moda_retrieved_candidate_ids`: each model's pre-reranking retrieved IDs.
- `fashionclip_ranked_candidate_ids` and `moda_ranked_candidate_ids`: each model's final ordered IDs.
- `fashionclip_model_revision`, `moda_model_revision`, `fashionclip_preprocessing_key`, `moda_preprocessing_key`: fixed identities across all paired rows. FashionCLIP may use legacy `main`; MODA must use a pinned 40-character revision.

Optional but recommended fields:

- `relevance_grades`: complete candidate-pool map from candidate ID to grade 0, 1, or 2. Grade 0 = irrelevant, 1 = somewhat relevant, 2 = relevant. Positive grades must match `relevant_candidate_ids`.
- `reviewer_judgments`: complete per-reviewer grade maps. Each listed reviewer must have judged the complete candidate pool.
- The independent corpus-audit fields described below.

## Candidate-pool recall versus corpus recall

The existing `candidate_recall` metric is intentionally conditional on the **union of the two models' retrieved candidate pools**. It asks how many human-relevant items in that union were retrieved by each model before reranking. It cannot see relevant assets missed by both models.

To measure corpus-level recall, add all four fields to a row:

- `retrieval_corpus_candidate_ids`: the fully enumerated inventory of the held-out corpus subset searched for this query.
- `retrieval_corpus_candidate_ids_sha256`: SHA-256 of the lexically sorted corpus IDs joined with newline characters.
- `retrieval_corpus_relevant_candidate_ids`: all relevant assets in that complete corpus subset, judged independently of model output.
- `retrieval_corpus_judged_complete`: exactly `true`, confirming complete enumeration and human judgments.

The candidate pool must be a subset of the enumerated corpus. The candidate-pool relevance labels must exactly equal the intersection of the corpus relevance labels with that candidate pool. The report calls corpus recall `not_measured` when no complete audit data is supplied, `partial` when only some query families have complete audits, and `estimated` only when all rows have them. Never interpret candidate-pool-conditional recall as full-corpus recall.

## Evaluation requirements

- Minimum 30 independent query families in each search mode for diagnostic reporting.
- The quality gate requires 100 independent human-judged query families per mode by default.
- Use the same human labeling rubric, candidate universe, model revisions and preprocessing identities for paired rows.
- Keep near-duplicates, images from the same Telegram message thread, and related reference images within one split/family to avoid data leakage.
- Do not tune weights or thresholds on the final held-out test set. Use a separate validation set for changes and evaluate the final configuration once on an untouched test set.
- A passing code-level CI test is not evidence that either model meets the product quality target. Real human data must be collected before quality is measured.

## Run

From the repository root:

```bash
python models/compare_retrieval.py \
  --input dataset/heldout_retrieval_labels.jsonl \
  --ks 1,5,10,20 \
  --minimum-queries 30 \
  --minimum-queries-per-mode 30 \
  --minimum-quality-queries-per-mode 100 \
  --bootstrap-samples 2000 \
  --output dataset/model-comparison.json
```

The report includes Precision@K, Recall@K, MAP@K and nDCG@K, paired bootstrap 95% confidence intervals for MODA minus FashionCLIP, per-mode results, candidate-pool-conditional recall, optional corpus recall, reviewer agreement and quality-gate status. A positive model delta favors MODA on that metric; it does not imply universal superiority.

