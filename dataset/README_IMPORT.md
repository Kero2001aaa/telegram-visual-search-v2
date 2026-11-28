# Telegram Visual Search — Raw Dataset Export

**Package version:** 1.0.0  
**Generated:** 2026-11-27  
**Purpose:** importable starter data contract for fashion-oriented image retrieval across Telegram chats.

## Package contents

- `dataset.schema.json`: JSON Schema Draft 2020-12; one nested record per image.
- `dataset_fields.csv`: recursively expanded field-path catalogue with type, enum, nullability, and annotation-source guidance.
- `labels.yaml`: controlled vocabularies for garments, cuts, colors, texture, headwear, coverage, style, pose and retrieval modes.
- `annotated_seed_records.jsonl`: four image-grounded seed records (one JSON object per line). These are **provisional visual annotations**, not verified ground truth and not model training weights.
- `annotated_seed_records.json`: same four records as a JSON array.
- `seed_records_flat.csv`: compact review/import table, one record per uploaded image. Nested garment/accessory arrays are JSON strings in CSV cells.
- `synthetic_training_pairs.jsonl`: explicitly synthetic positive/negative pair examples; never mix these into a real evaluation set.
- `api_examples.json`: illustrative query and response payloads.
- `current_app_schema.sql`: simplified mirror of the current inspected application tables.
- `proposed_target_schema.sql`: proposed future dataset/embedding/annotation-pair schema; **not** current app schema.
- `annotation_guidelines.md`: labeling and QA rules.
- `pipeline_and_reverse_engineering.md`: observed current code flow and target retrieval architecture.
- `package_manifest.json`: files and SHA-256 checksums.

## Critical distinction: current application vs target design

Repository inspection shows a browser-local zero-shot search MVP using SigLIP prompt/image scoring plus Florence-2 captioning, dense-region captioning and OCR. The search candidate score is prompt-to-image classification against the approved English reference caption/facets. It is **not** image-embedding cosine nearest-neighbor retrieval. The server-side Pillow `aHash`/RGB histogram is stored for reference-image features but does not drive the client candidate ranking path inspected. No vector table or ANN index is present in the inspected SQLAlchemy models.

The future design in this package adds global and garment-crop image embeddings, ANN retrieval and attribute reranking. Those are proposals, not existing code.

## Import recommendations

1. Load `dataset.schema.json` as the validation contract.
2. Ingest `annotated_seed_records.jsonl` as the initial review queue. Keep `annotation_status=human_review_required`.
3. Import `seed_records_flat.csv` to Excel/Sheets/Notion for manual QA, or keep JSONL as the canonical dataset.
4. Load `labels.yaml` as the controlled vocabulary. Store taxonomy version on every record.
5. Keep `synthetic_training_pairs.jsonl` in a separate namespace/table and `source=synthetic`.
6. Do not train on the four seed records as if they were ground truth. Use them to validate the schema and test annotation tooling.

## Data separation

- **Annotations:** field values describing visible content.
- **Embeddings:** numerical model outputs indexed for retrieval. They are not human labels.
- **Training pairs:** query/candidate relationships with human feedback or explicitly synthetic source.
- **Model weights:** parameters of a fine-tuned model; not present in this package.
- **Retrieval index:** rebuildable ANN data structure; not present in this package.

## Privacy and scope

Telegram source IDs/links are null in the four seed records because these samples were user-uploaded images, not Telegram messages. Do not insert private message links unless the connected account has access. Do not perform face recognition or infer sensitive attributes. Head-cover labels are visible-clothing descriptions only and do not represent religion or identity.
