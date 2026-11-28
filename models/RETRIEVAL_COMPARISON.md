# Paired FashionCLIP vs MODA retrieval quality evaluation

Do not compare the models on different queries or use generated labels. The evaluator requires a human-judged held-out test set. Each JSONL line represents one reference image and contains:

- \`query_id\`: unique reference identifier
- \`split\`: exactly \`test\`
- \`synthetic\`: exactly \`false\`
- \`relevant_candidate_ids\`: assets marked relevant by a human, independent of which model found them
- \`fashionclip_ranked_candidate_ids\` and \`moda_ranked_candidate_ids\`: the two models' ranked lists for that same reference and candidate scope

The same human relevance labels are shared between both ranked lists. Keep near-duplicates or images from one Telegram message thread in a single split to avoid leakage. The default minimum is 30 independent test queries; use more (and a larger category-diverse set) for a defensible product decision.

Run:

\`\`\`bash
python models/compare_retrieval.py --input dataset/heldout_retrieval_labels.jsonl --ks 1,5,10,20 --minimum-queries 30 --output dataset/model-comparison.json
\`\`\`

The report includes Precision@K, Recall@K, MAP@K and nDCG@K, plus paired bootstrap 95% confidence intervals for MODA minus FashionCLIP. A positive delta favors MODA. Do not activate MODA as default on a small or unrepresentative sample, or solely from an upstream public benchmark. The evaluator intentionally refuses synthetic examples and train/validation rows.
