# Telegram Visual Search v2.1.0

A clean rebuild of the Telegram visual-search PWA. It indexes images from Telegram chats the signed-in account can access, creates local FashionCLIP image embeddings, performs vector retrieval, and reranks candidates using visible clothing attributes.

## What is implemented

- Mobile search can use a saved reference ID. The API loads its model-versioned global/crop embeddings and attributes from PostgreSQL; an empty chat scope searches all indexed Telegram conversations without a local Telegram session or browser model download.

- Shared reference images are stored as private objects in Neon Object Storage. The database stores object keys and metadata; authenticated same-origin routes retrieve the bytes. References uploaded from one browser are visible on another browser after login. The laptop performs local model analysis; unprocessed references remain queued.

- Browser-side Telegram QR login using Teleproto/MTProto (maintained GramJS-compatible fork with browser WebSocket transport). The Telegram `StringSession`, API ID/hash and account display data are encrypted in IndexedDB using AES-256-GCM with a non-extractable, browser-generated device key. The key and ciphertext remain in the same browser profile; these values are not sent to the application server. The application unlock password does **not** derive or wrap the v2 device key. Existing v1 PBKDF2/app-password vaults are migrated locally after the next successful app unlock. Clearing the browser profile or site data can permanently remove both the key and the stored Telegram session.
- Local image download, decoding, image embedding and annotation. Candidate image bytes are not uploaded to the API; the backend receives metadata, JSON annotations and normalized 512-D vectors only.
- PostgreSQL + pgvector storage, cosine HNSW indexes, global-image and region/crop embeddings, model/preprocessing version boundaries, and atomic 30-message batch ingest.
- Search modes: exact visual match, same outfit, same category, similar style, same palette, same cut/different color, and garment-specific retrieval.
- Explainable reranking: global image cosine, crop cosine, garment-region attribute overlap, garment category, cut, color, pattern, length, sleeves, neckline/construction, visual fabric appearance, accessories and footwear.
- Deep browser annotation using Florence-2 (detailed caption, dense regions, OCR with regions and object detection) and SigLIP zero-shot facets. Up to three distinct detected regions receive separate SigLIP attribute analysis and FashionCLIP embeddings.
- Human-editable annotations, review state/provenance, per-reference feedback, reference deletion, saved scan checkpoints and resumable jobs.
- PWA shell caching and local model cache. The service worker caches shell assets and the explicit FashionCLIP download; Transformers.js manages Florence-2/SigLIP model files.
- API validation for vector dimension, finiteness, L2 normalization, Telegram URL host, source identity and duplicate batch asset keys.

## Important model and data facts

The application currently uses the upstream FashionCLIP ONNX vision encoder (`Frapic/fashion-clip-onnx`), producing 512-dimensional vectors from 224×224 RGB images. Its vision file is approximately 353 MB and is **not bundled** in this source ZIP; it is downloaded on demand to browser storage. A new installation resolves the Hugging Face branch to an immutable repository commit, verifies the model file's LFS SHA-256 and size, then stores a local manifest. An existing cache without a manifest remains explicitly tagged with the legacy revision `main`; the application never silently replaces those weights or relabels old vectors. Reference search selects the persisted reference revision and searches only candidate vectors with the same model revision and preprocessing identity. Switching revisions requires a deliberate, resumable re-index of candidates.

Florence-2 and SigLIP model, processor and tokenizer files are downloaded through Transformers.js from immutable revisions pinned in `models/model_registry.json`; the browser cache is keyed by the model repository/revision. WebGPU is preferred on the laptop; WASM CPU is the supported degraded fallback. The app reports the provider actually used. On iOS Safari, model execution is not supported by this laptop-only host policy.

The included seed dataset contains four source images and provisional annotations. They are marked `human_review_required`. Synthetic relevance pairs are test fixtures only. **No custom fine-tuned weights are included or claimed.** The training manifest is deliberately `NOT_TRAINED`: four provisional image annotations and synthetic pairs are not sufficient evidence for a reliable model fine-tune. Real training requires human-judged positive/negative pairs, duplicate-family-aware splits and held-out Recall@K/mAP/nDCG evaluation.

All model scores are ranking signals, not calibrated probabilities. Material labels describe visual appearance and do not establish fiber composition. The software avoids identity, religion, age, health and fixed body-measurement inference.

## Local development

Requirements: Python 3.12+, Node.js 22+, npm, and PostgreSQL with pgvector.

1. Create a PostgreSQL database and enable pgvector. On API startup, the app applies numbered SQL migrations 001–003 through an immutable checksum ledger (`schema_migrations`). Applied migration files are never edited; new schema changes require a new numbered migration.
2. Copy `.env.example` to `.env` and set:
   - `APP_ENV=development`
   - `APP_PASSWORD` to a strong password (at least 16 characters recommended)
   - `COOKIE_SIGNING_KEY` to at least 32 random characters
   - `DATABASE_URL` to your PostgreSQL connection string
3. Install Python and browser dependencies, then build the browser application:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
npm --prefix web install
npm --prefix web run build
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. For mobile or external access, serve it over HTTPS. Telegram browser login and model loading require a modern browser with WebAssembly, Web Crypto, IndexedDB and WebSocket support.

## Provisioned database (v2)

A new Neon Free project has been provisioned in Frankfurt for this rebuild:

- Project: `telegram-visual-search-v2`
- Project ID: `restless-bonus-80728040`
- Branch: `production`
- Database: `telegram_visual_search`
- PostgreSQL 17; pgvector 0.8.7 enabled
- The baseline application tables, indexes and later additive schema changes are applied through the numbered migrations. The live database is not modified by repository CI.

The privileged connection string is intentionally not stored in this repository or printed in logs. Copy it from Neon when configuring the Render `DATABASE_URL` secret.

## Free deployment layout

The checked-in `render.yaml` describes a Render Free web service. The intended zero-dollar layout is:

- Render Free Web Service for FastAPI + compiled PWA shell.
- Neon Free Postgres for durable metadata, checkpoints and pgvector data.
- In Render, set `APP_PASSWORD` to a private value of at least 16 characters and `DATABASE_URL` to the Neon pooled connection string (with TLS/SSL enabled). `COOKIE_SIGNING_KEY` is generated by the Blueprint.
- Deploy the `main` branch through Render Blueprints after pushing the source repository to GitHub.

Free-tier caveats matter: Render Free web services spin down after 15 minutes without traffic and have an ephemeral filesystem; their local files are lost on restarts/redeploys. The app therefore does not depend on local server files for user data. Neon Free has finite compute, storage and transfer quotas and scales compute to zero after inactivity. This is a hobby/test deployment, not guaranteed always-on production infrastructure.

## Configuration

| Variable | Required | Purpose |
|---|---:|---|
| `APP_ENV` | yes | `development` or `production` |
| `APP_PASSWORD` | yes | Shared application unlock password; minimum 16 chars in production |
| `COOKIE_SIGNING_KEY` | yes | Signs the HttpOnly access cookie; minimum 32 chars in production |
| `DATABASE_URL` | yes | PostgreSQL/Neon connection string with pgvector |
| `COOKIE_NAME` | no | Defaults to `tvs_access` |
| `COOKIE_TTL_SECONDS` | no | Defaults to 43,200 seconds |

Do not commit `.env`, Telegram credentials, session strings, API hashes, Neon connection strings or browser model files.

## HNSW performance benchmark

Run the benchmark only against a disposable PostgreSQL database with pgvector. It creates a temporary table on one connection and reports insert/index build time, exact and HNSW P50/P95 latency, and Recall@K versus exact cosine search. It does not touch application tables.

```bash
# Point this at a dedicated test database, never at the production DATABASE_URL.
export TVS_BENCHMARK_DATABASE_URL="postgresql://..."
python models/benchmark_hnsw.py --sizes 1000,10000,50000 --queries 30 --k 10 --ef-search 200
```

The benchmark is an opt-in measurement harness; its results are not yet a production performance claim. Record the PostgreSQL/pgvector version and available memory alongside the JSON report.

## Verification commands

```bash
python -m pytest -q
python -m compileall -q app models tests
for f in web/src/*.js; do node --check "$f"; done
node --check web/webpack.config.js
npm --prefix web run build
```

`/health` reports process health and database connectivity separately. `/ready` returns HTTP 503 until PostgreSQL answers `SELECT 1`, and is used by Render health checks.

## Known limitations before production use

- The browser bundle is a build artifact. It must be generated by `npm --prefix web run build`; it is not checked into source control.
- Telegram QR login, long-history scanning, model downloads and vector retrieval need real-device end-to-end testing with the account and database you intend to use. Unit and static tests do not prove those external integrations.
- iOS browser process suspension can interrupt a running scan. The app commits progress after each page and can resume when reopened; it cannot keep executing JavaScript while the browser/app is fully suspended.
- A 353 MB model and multiple deep-analysis models can exhaust mobile storage/memory. Download and analyze in small runs. Fast scan mode uses FashionCLIP only.
- Search quality must be measured on your own reviewed relevance examples. No recall/precision target is claimed from the four provisional seed annotations.


## Model revisions and execution policy

`models/model_registry.json` is the canonical model identity source for MODA distribution, Florence-2, SigLIP, processor/tokenizer revisions, preprocessing keys and runtime policy. MODA is an experimental candidate, not quality-accepted; FashionCLIP remains the active fallback until every mode passes the human-judged retrieval gate. A successful import, ONNX session or synthetic-image smoke test proves runtime readiness only, not retrieval accuracy.

The browser reports JS heap values where available, storage quota/usage, device memory hints, hardware concurrency and inference timings. Browser APIs do not expose a portable GPU-memory counter; the application reports that measurement as unavailable rather than estimating it.

The single-user laptop host is the only Telegram and inference worker. The Windows installer requests process-scoped `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while its dedicated browser process runs; this temporarily prevents system sleep without changing the Windows power plan. The display may still turn off. The request is cleared when the browser process exits.

See [the personal laptop operations runbook](models/OPERATIONS_RUNBOOK.md) for heartbeat/lease recovery, network interruption, Telegram re-authorization, model policy and retention.

## Shared reference storage

The application uses the private Neon Object Storage bucket configured by
REFERENCE_STORAGE_ENDPOINT, REFERENCE_STORAGE_REGION,
REFERENCE_STORAGE_ACCESS_KEY_ID, REFERENCE_STORAGE_SECRET_ACCESS_KEY,
and REFERENCE_STORAGE_BUCKET. These credentials are server-only and must
never be exposed to the browser or committed to Git. The PWA uploads through
an authenticated FastAPI endpoint; downloads also pass through an authenticated
same-origin endpoint. Original reference image bytes are not stored in the
Render filesystem or browser IndexedDB after migration.

See docs/IMPLEMENTATION_PLAN.md for the staged MODA, department classification,
NSFW analysis, mobile search and validation plan.


## Cross-device Telegram result previews

For indexed Telegram candidates, the laptop uploads only a recompressed JPEG preview (maximum 320×420 pixels and 256 KiB) to the existing private Neon Object Storage bucket. The original candidate media remains in Telegram. Preview object keys are stored on the canonical visual_assets row and served through authenticated same-origin routes with private no-store response headers. No original Telegram candidate media is copied to the backend.


## Laptop-only processing mode

The Windows laptop is the sole Telegram and inference host. Mobile browsers are control surfaces only: they can upload reference images, submit or pause jobs, inspect results, and edit reference annotations. The mobile UI does not connect to Telegram, download model weights, or run inference.

### Windows host setup

1. Download [Install-VisualSearchHost.cmd](https://raw.githubusercontent.com/Kero2001aaa/telegram-visual-search-v2/main/windows/Install-VisualSearchHost.cmd) and save it to `G:\Visual Search`.
2. Double-click `Install-VisualSearchHost.cmd`. It downloads `Start-VisualSearchHost.ps1` into the same folder and opens the app in an isolated Chrome or Edge profile.
3. Sign in to the app on this laptop and connect Telegram once. The dedicated browser profile, encrypted Telegram vault, IndexedDB, Service Worker Cache Storage and model caches are held under `G:\Visual Search\BrowserProfile`; the Chromium disk cache is under `G:\Visual Search\BrowserCache`.
4. Keep the dedicated host browser window open while jobs are running. The installer temporarily suppresses Windows system sleep for that browser process without changing the user's power plan. If the browser is force-closed or the machine sleeps, the 60-second worker lease expires and the saved Telegram checkpoints allow the host to reclaim the job after restart.

The launcher uses an already-installed Google Chrome or Microsoft Edge. It does not install Python, Node.js, a second inference runtime, or another service. The `Models`, `Logs`, and `Backups` folders are reserved under `G:\Visual Search`. Browser-managed model files are physically stored inside the browser profile/cache directories on G:, not necessarily as loose ONNX files in the `Models` folder.

### Model persistence

FashionCLIP is downloaded once into the laptop browser's model cache during host setup. Image Safety is downloaded once if absent. Florence-2 and SigLIP are cached by Transformers.js using immutable model, processor and tokenizer revisions from `models/model_registry.json`. MODA is published as the immutable GitHub Release `moda-fashion-512d-onnx-v1.0.0` only after checkpoint integrity, ONNX export and numerical parity verification. The authenticated backend streams it through `/api/models/moda/onnx` with its matching manifest at `/api/models/moda/manifest`; the laptop verifies the model contract, byte size and SHA-256 before caching. If that Release has not yet been published, automatic first-install import returns a controlled 503 and manual ONNX + manifest import remains available. Reopening the dedicated host profile reuses the saved cache. Clearing the browser profile or its site data removes these caches.

### Worker queue and controls

- The laptop sends a heartbeat every 3 seconds and polls the queue every 4 seconds. The host is displayed online when its last heartbeat is within 30 seconds; a claimed job receives a renewable 60-second lease.
- The API and PostgreSQL keep the durable job queue, checkpoints, host registration, and a 60-second renewable worker lease.
- A random host token is generated on the laptop and only its SHA-256 hash is stored server-side. Endpoints that ingest embeddings, previews, or scan checkpoints require this host token.
- Mobile pause is a request, not an immediate status flip. The laptop finishes the current image/page boundary, stores the checkpoint, and then marks the job paused. Resume is only accepted after that confirmed pause.
- If the host disappears while running, its lease expires and another poll from the registered host can reclaim the running job from its last saved checkpoint.

### Indexed data retention

The application does not delete old indexed Telegram data automatically. To delete only the local index for one chat, use the authenticated endpoint `DELETE /api/telegram/chats/{chat_id}/indexed-assets`. It removes the indexed metadata, embeddings, human feedback and private result previews after blocking deletion while a related scan job is queued/running/paused. Original Telegram messages and media are not modified. The API retains database rows if preview-object deletion fails so the cleanup can be retried.

### Human retrieval evaluation

After running paired FashionCLIP/MODA comparisons, use the blind-review control to judge a shuffled union of candidate families without seeing model scores or ranks. Sessions preserve their randomized order and can resume after closing the browser. Export only fully judged sessions through the UI; the JSONL contains graded relevance, model revisions, preprocessing keys and the common candidate-pool digest. No evaluation labels are fabricated by the application.

### Verification

CI runs Python and JavaScript tests, syntax checks, the production Webpack build, and a separate PostgreSQL 17 + pgvector integration suite. The database integration test applies the schema twice and exercises host registration, queue claim, heartbeat, checkpoints, pause-request, confirmed pause and resume. A Windows runner also parses the PowerShell launcher and tests its directory preparation mode.

Hosted tests do not replace final testing with the user's Telegram account and physical Windows/iPhone/Android devices. Those real-device checks are required before claiming the complete deployed workflow has been accepted.
