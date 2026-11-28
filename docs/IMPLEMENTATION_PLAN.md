# Visual Search v3 — staged implementation plan

## Operating contract

- One canonical asset record in visual_assets; no duplicate reference-only metadata database.
- Original reference files live in a private object-storage bucket. PostgreSQL stores object keys, metadata, annotations, model-versioned vectors and job state.
- Heavy reference analysis runs on the laptop. Phones may upload and browse shared references and query already-indexed vectors without loading desktop models.
- Visual embeddings are the primary retrieval signal. Text annotations are secondary metadata/reranking signals.
- Department labels are women, men, unisex, or unknown; they describe the clothing department, not a person's gender. Low-confidence results fail open to broad retrieval.
- NSFW analysis is descriptive metadata only. It must never reject, delete, hide, or make an image ineligible for ingestion, reference selection, retrieval, or result display.
- Never compare embeddings across model keys, revisions, or preprocessing contracts.
- Every phase is gated by full Python tests, JavaScript tests, syntax checks, production build, database migration checks, deployment health, and regression tests of all previously accepted phases.

## Phase 0 — baseline audit (completed)

- Inspected GitHub main, Render service and recent deployment, Neon production branch, schema and row counts.
- Confirmed PostgreSQL/pgvector exists; the six application tables were present and the asset/vector tables were empty.
- Confirmed the prior browser-only reference Blob storage could not share originals across devices.
- Created a private Neon Object Storage bucket and scoped storage credential; added its environment variables to Render without placing secrets in source control.

## Phase 1 — shared original reference storage (completed)

- Add an S3-compatible storage adapter using server-only environment credentials.
- Upload original JPEG/PNG/WEBP reference bytes to a private object bucket.
- Keep storage key, original filename, content metadata and analysis status on the canonical visual_assets row.
- Restore references from the backend on every device; keep legacy IndexedDB references migratable.
- Keep image downloads authenticated and non-cacheable; object keys and storage credentials never reach the browser.
- Delete both metadata and the corresponding object.
- Gate: upload from one browser, list and download through authenticated API, restart/deploy persistence, filename/MIME/hash validation, cross-device user verification.

## Phase 2 — mobile search against saved vectors and shared previews (implementation in progress)

- The phone sends only a reference identifier and search options; the server loads its saved global vector, up to six crop/region vectors and attributes for the active model identity.
- An empty chat filter means all indexed Telegram conversations; a populated filter preserves selected-chat scoping.
- Keep the existing /api/search endpoint as a compatibility path.
- The mobile UI selects references by server-side embedding readiness, not by a local embedding object.
- Telegram candidates upload only a bounded recompressed JPEG preview (maximum 320×420 and 256 KiB) into the existing private object bucket; original candidate images remain in Telegram.
- Preview storage keys are stored on the existing visual_assets row; authenticated same-origin routes serve previews to mobile and desktop.
- A failed preview upload prevents the scan cursor from advancing, so the page is retried idempotently.
- Gate: no model download or Telegram login on the phone for an already-indexed reference; authenticated result previews work across devices; existing desktop scan/search regressions remain green.

## Phase 3 — MODA primary visual encoder

- Integrate the MODA Fashion Distilled 512D encoder on the laptop as the primary retrieval model.
- Verify preprocessing and output against the upstream implementation before persisting any vectors.
- Introduce a unique model key/revision/preprocessing identity and matching HNSW index; never relabel FashionCLIP vectors as MODA.
- Re-embed references and Telegram candidates incrementally with resumable state; retain the previous model index until acceptance.
- Gate: numerical parity, vector validation, same-model-only retrieval, held-out Recall@K/Precision@K/nDCG@K, and zero regressions.

## Phase 4 — clothing department classifier

- Add one classifier with women, men, unisex, and unknown outcomes.
- Treat the result as a soft routing/reranking hint, never as identity inference.
- Low confidence or unknown searches all departments.
- Gate: reviewed sample, per-class precision/recall, calibration/abstention checks, and no false hard exclusions.

## Phase 5 — multi-signal NSFW and visual-context analysis

- Combine an explicit-content image classifier, a region detector, and existing Florence-2/SigLIP visual-context analysis.
- Persist category scores, detected region boxes/classes, context tags, model provenance and review state.
- NSFW remains annotation only: no ingest/search eligibility filter, no automatic deletion, no blocking of NSFW reference queries or results.
- Gate: representative reviewed tests, class/region metrics, false-positive/false-negative review, and proof that NSFW items remain searchable.

## Phase 6 — unified visual retrieval and reranking

- Retrieve by MODA global image vector and garment/region vectors.
- Rerank using visual similarity first; department and clothing attributes are secondary, uncertainty-aware signals.
- NSFW annotations never act as an exclusion criterion and do not override visual similarity.
- Gate: held-out retrieval metrics by mode and department, NSFW-reference queries, and regression against baseline.

## Phase 7 — shared result previews (implemented as part of Phase 2)

- Uses the same private Neon Object Storage bucket and the existing visual_assets row; there is no second image store or parallel asset table.
- Uploads only bounded recompressed JPEG thumbnails; full Telegram candidate media is not copied from Telegram.
- Uses authenticated upload/download endpoints with private no-store responses.
- Phase 2 CI and deployment gates cover authorization, size/type/dimension limits, metadata locking, and cross-device rendering.

## Phase 8 — end-to-end acceptance

- Desktop: Telegram login, scan, local analysis, vector/annotation commit, interruption/resume.
- Mobile: shared reference upload, reference restoration, search with laptop powered off, result previews and chat links.
- Re-open after full browser close and after a fresh device profile.
- Live Telegram/account and real-phone browser checks require the user's actual devices; do not mark these accepted using unit tests alone.

## Change control

Each phase is a separate pull request and is not started until the preceding phase has a green CI run, clean schema/build checks, a live deployment smoke test, and no unresolved regression. Model weights and image datasets are never committed to Git.
