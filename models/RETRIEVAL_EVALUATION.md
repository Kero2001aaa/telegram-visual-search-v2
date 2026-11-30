# Visual Retrieval Evaluation Protocol

## Current status

The repository's seed dataset contains four provisional image-grounded records and synthetic relationship examples. These are useful for schema and unit testing, but they are **not** an acceptable held-out relevance test set. No real search-quality score is claimed until human review data has been collected and the evaluator has passed it.

## Required design

Evaluate FashionCLIP and MODA on the **same reference query and the same candidate pool for each query/mode row**. Human relevance labels must be recorded independently of the ranking output. Do not generate labels from model scores, captions, synthetic fixtures, or the model's own top results.

For human review, the paired comparison is capped at the top 20 retrieved candidate rows per model before taking the union (maximum 40 candidate families before exact-digest deduplication). This keeps manual labeling manageable while still supporting the reported metrics through Recall@20; it does not measure relevance beyond the truncated pool.\n\nThe blind review UI groups byte-identical candidate images by SHA-256 into one candidate family and records the union of the candidates retrieved by either model. The ranked and pre-reranking candidate IDs are remapped to the same family representative before review. This avoids counting an identical Telegram repost as an independent judgment. Near-duplicates with changed bytes are **not** automatically grouped yet; they require duplicate-family review/curation.\n\nThe pre-reranking Candidate Recall reported by this tool is **conditional on the union of the two models' retrieved candidate pools**. It measures how much of the human-judged relevant set is present before reranking inside that fixed union; it is not global recall over every image indexed in Telegram, because a candidate missed by both models is not available to judge in this workflow. The report separately measures Candidate Recall after reranking/thresholding, again within the same judged union.\n\nThe evaluator's structural minimum is **30 independent query families in each of the seven search modes**. That is at least 210 query/mode rows, not 30 rows pooled across all modes. The **85% acceptance gate** is stricter: it requires at least **100 independent human-judged query families per mode** (700 query/mode rows) before evaluation. For both FashionCLIP and MODA, every mode must achieve mean Precision@5 of at least 0.85, and the lower endpoint of the query-family bootstrap 95% confidence interval must also be at least 0.85. Missing data or insufficient sample size is reported as `not_evaluated`, never as a pass. The same visual query family may be evaluated once in each mode and is counted once per mode; two near-duplicate references or images from the same Telegram message thread must share a family ID and cannot inflate the count within a mode. Thirty families per mode are a minimum engineering gate, not proof that a small or biased sample represents the user's real workload. Increase the sample and balance it across categories, chat sources and image conditions before making a broad quality claim.

The seven required modes are:

- `exact_visual_match`
- `same_outfit`
- `same_category`
- `similar_style`
- `same_color_palette`
- `same_cut_different_color`
- `garment_specific`

Each JSONL row represents one query family evaluated in one mode. It must include:

- `query_id`: unique identifier for this query/mode evaluation row.
- `query_family_id`: independent visual/product family ID (the UI derives a stable family from the reference image SHA-256 when available); unique within each search mode. The same family ID may appear once in each of the seven modes.
- `search_mode`: one of the seven modes listed above.
- `split`: exactly `test`.
- `synthetic`: exactly `false`.
- `judgment_source`: exactly `human`.
- `reviewer_ids`: one or more pseudonymous reviewer IDs, not names or personal information.
- `judgment_guideline_version`: one consistent version of the human labeling guide for the paired evaluation.
- `judged_at`: an ISO-8601 timestamp including timezone.
- `candidate_pool_candidate_ids`: exact deduplicated union candidate set both models were allowed to rank for this query/mode.
- `candidate_pool_sha256`: SHA-256 of UTF-8 bytes of the lexically sorted candidate IDs joined by newline, with no trailing newline. This detects candidate-pool drift.
- `relevant_candidate_ids`: non-empty human-judged relevant subset of the candidate pool under the selected search mode.
- `fashionclip_retrieved_candidate_ids` and `moda_retrieved_candidate_ids`: pre-reranking retrieval candidates, each a subset of the fixed union pool (an empty list is valid and records zero retrieval).\n- `fashionclip_ranked_candidate_ids` and `moda_ranked_candidate_ids`: unique post-reranking/threshold candidate IDs, each a subset of that same candidate pool (an empty list is valid).\n- `min_score_threshold`: the configured ranking-signal cut-off used for both models; this is not a calibrated probability.
- `fashionclip_model_revision`, `moda_model_revision`: exact model revisions used for these rankings.
- `fashionclip_preprocessing_key`, `moda_preprocessing_key`: exact preprocessing identities.

The evaluator rejects synthetic or non-test rows, missing/duplicate query IDs, duplicate query families within a mode, missing judgment metadata, incorrect pool digests, ranked IDs outside the candidate pool, unsupported search modes and mixed model identities across a paired run. It also rejects a dataset with fewer than the required number of independent query families in any mode.

**Provenance limitation:** `judgment_source="human"` and reviewer identifiers are recorded declarations. A JSONL file cannot cryptographically prove that a human made the judgments. Keep an external review/audit record for the labeling process, sampling method and disagreements; do not treat the metadata fields alone as proof.

## Metrics and report

For every mode independently, the evaluator reports Precision@K, Recall@K, MAP@K and graded nDCG@K for K=1,5,10,20, with bootstrap 95% confidence intervals for each model's absolute metric and paired bootstrap 95% confidence intervals for MODA minus FashionCLIP. The report includes Candidate Recall before and after reranking with bootstrap intervals, and Fleiss' Kappa for independent reviewers. If only one complete reviewer exists, agreement is reported as `not_estimable_single_or_missing_reviewer`; the evaluator does not invent an agreement score. The Precision@5 release gate is evaluated separately for each model in each mode. A strong pooled score cannot compensate for a mode that misses the target. The two models must use identical candidate pools for each query/mode row. The pooled metric across all modes is included only as a diagnostic; **release decisions must use the per-mode results**. Interpret Recall as candidate-finding ability and ranking metrics as ordering quality.

Graded relevance is encoded as 2 (relevant), 1 (somewhat relevant), and 0 (irrelevant); Precision/Recall/MAP use the positive-vs-zero boundary, while nDCG uses the graded values. The UI creates one immutable test query family per reference-content family and mode; the database rejects a second session for the same family/mode/split. The union-pool design is useful for paired ranking comparison but does not provide unbiased global corpus recall unless the candidate pool itself is sampled independently of both models.\n\nDo not treat cosine similarity or the custom reranking score as a calibrated probability. Also report zero-result rate, eligible candidate counts and latency for each mode; these operational metrics require a complete retrieval trace and are not inferred from this paired ranking file.

## Running the evaluator

After collecting and reviewing the real JSONL labels, run:

    python models/compare_retrieval.py \
      --input dataset/heldout_retrieval_labels.jsonl \
      --ks 1,5,10,20 \
      --minimum-queries 30 \
      --minimum-queries-per-mode 30 \
      --bootstrap-samples 2000 \
      --target-precision-at-5 0.85 \
      --minimum-quality-queries-per-mode 100 \
      --output dataset/model-comparison.json

Do not add made-up or synthetic rows to satisfy the 30-family gate. Unit tests use fixtures only to verify validation and metric calculations; they are not a product-quality result.
