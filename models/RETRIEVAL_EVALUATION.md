# Visual Retrieval Evaluation Protocol

## Current status

The repository's seed dataset contains four provisional image-grounded records and synthetic relationship examples. These are useful for schema and unit testing, but they are **not** an acceptable held-out relevance test set. No real search-quality score is claimed until human review data has been collected and the evaluator has passed it.

## Required design

Evaluate FashionCLIP and MODA on the **same reference queries and the same candidate pool per query**. Human relevance labels must be recorded independently of the ranking output. Do not generate labels from model scores, captions, synthetic fixtures, or the model's own top results.

The JSONL evaluator requires at least 30 unique query_family_id values in the held-out test split. Put near-duplicate references, the same garment/product family, or images from the same Telegram message thread into one family so they cannot inflate the independent-query count. Thirty families are a minimum engineering gate, not proof that a small or biased sample represents the user's real workload. Increase the sample and balance it across categories and search modes before making a broad quality claim.

Every row must include:

- query_id: unique identifier for this evaluated reference query.
- query_family_id: independent visual/product family identifier; unique in this evaluation set.
- split: exactly test.
- synthetic: exactly false.
- judgment_source: exactly human.
- reviewer_ids: one or more pseudonymous reviewer IDs, not names or personal information.
- judgment_guideline_version: version of the human labeling guide.
- judged_at: an ISO-8601 timestamp including timezone.
- candidate_pool_candidate_ids: exact candidate set both models were allowed to rank.
- candidate_pool_sha256: SHA-256 of UTF-8 bytes of the lexically sorted candidate IDs joined by newline, with no trailing newline. This detects candidate-pool drift.
- relevant_candidate_ids: non-empty human-judged relevant subset of the candidate pool.
- fashionclip_ranked_candidate_ids and moda_ranked_candidate_ids: unique ranked candidate IDs, each a subset of that same candidate pool.
- fashionclip_model_revision, moda_model_revision: exact model revisions used for these rankings.
- fashionclip_preprocessing_key, moda_preprocessing_key: exact preprocessing identities.

The evaluator rejects synthetic or non-test rows, duplicate query IDs or query families, missing judgment metadata, incorrect pool digests, ranked IDs outside the candidate pool, and mixed model identities across a paired run.

**Provenance limitation:** judgment_source=human and reviewer identifiers are recorded declarations. A JSONL file cannot cryptographically prove that a human made the judgments. Keep an external review/audit record for the labeling process, sampling method and disagreements; do not treat metadata fields alone as proof.

## Metrics and report

The evaluator reports Precision@K, Recall@K, MAP@K and nDCG@K for K=1,5,10,20, with paired bootstrap 95% confidence intervals for MODA minus FashionCLIP. The two models must use identical candidate pools for each query. Interpret Recall as candidate-finding ability and ranking metrics as ordering quality; do not collapse all modes into a single score without segment-level results.

Do not treat cosine similarity or the custom reranking score as a calibrated probability. Report results separately for each retrieval mode (exact visual match, same outfit, category, style, color palette, cut, garment-specific) and include zero-result rate, candidate/eligible counts and latency.

## Running the evaluator

After collecting and reviewing the real JSONL labels, run:

    python models/compare_retrieval.py \
      --input dataset/heldout_retrieval_labels.jsonl \
      --ks 1,5,10,20 \
      --minimum-queries 30 \
      --bootstrap-samples 2000 \
      --output dataset/model-comparison.json

Do not add made-up or synthetic rows to satisfy the 30-family gate. Unit tests use fixtures only to verify validation and metric calculations; they are not a product-quality result.