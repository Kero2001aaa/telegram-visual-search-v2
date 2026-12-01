# Non-Security Remediation Plan

Baseline: `main` at `fd1da5294e954711ac36be7d31d588ee0b4ec4e3` (2026-12-01).

## Scope and change policy

This plan covers the non-security defects and evidence gaps identified in the engineering review. Security-hardening items are explicitly deferred at the owner's request. The implementation strategy is incremental: preserve the current Modular Monolith, avoid new services/frameworks, avoid parallel implementations, and do not replace working components without a demonstrated need.

Every stage is a separate, reviewable change set. A stage is complete only when:
1. Its focused regression tests pass.
2. The entire Python and JavaScript test suites pass.
3. Production frontend build and browser smoke/E2E tests pass.
4. PostgreSQL integration/migration tests pass where relevant.
5. Prior-stage regression tests remain green.
6. The PR diff contains no unrelated refactor or duplicate implementation.

A failing gate blocks the next stage. Fix the failure in the same stage and rerun the complete applicable gates.

## Stage 0 — Establish a reproducible baseline

- Confirm the exact base SHA, branch, existing tests, workflows and current open changes.
- Record the available CI evidence.
- Keep all work on a dedicated repair branch; do not write to `main`.
- Record unavailable local hardware checks separately instead of presenting CI as a substitute.

Status: COMPLETE. Baseline workflow `46703805134` passed both `python-and-web` and `postgres-integration` jobs. The baseline commit remains `fd1da5294e954711ac36be7d31d588ee0b4ec4e3`.

Acceptance: clean baseline, identifiable test commands, and no unreviewed changes included in the repair branch.

## Stage 1 — Make human relevance evaluation methodologically valid

- Move comparison execution and model-specific candidate/ranking metadata behind the API for the blind-review workflow.
- Persist the candidate pool, model revisions, preprocessing identities, retrieval lists, ranked lists, digest and randomized order server-side.
- Return only the minimum candidate fields needed for blind presentation; never send model labels, scores, per-model ordering or retrieval membership to the blind-review browser.
- Keep the ordinary diagnostic comparison separate from the blind-review session.
- Replace the fixed reviewer label in the browser with an explicit, stable reviewer identifier and use it consistently for session restore, feedback and export. Document that an identifier is not proof of a person's identity until authentication is separately implemented.
- Test that session creation, session restore, multiple reviewer records, completion, exports and duplicate-family constraints behave correctly.

Status: COMPLETE. CI run `46706508448` passed both `python-and-web` and `postgres-integration` on commit `d21193555c7fbdf0ee2eebb4c5bee4fbe41eba84`. The new blind-review route returns only sanitized candidate fields; model-specific candidate lists and revisions remain server-side. Multiple reviewer labels are supported by the existing persistence model. Reviewer IDs are labels, not authenticated identities; that authentication aspect remains deferred with the security scope. Existing legacy session routes remain available for compatibility.

Acceptance: blind-review payloads contain no model-attributable fields; multiple reviewers can submit independent judgments; exported data retains the comparison metadata and reviewer-level judgments; existing review sessions remain readable where schema compatibility permits.

## Stage 2 — Improve retrieval candidate quality and metric honesty

- Remove the crop-vector concentration bias where multiple crops from one asset consume most of the pre-deduplication nearest-neighbour window.
- Use bounded adaptive over-fetch/deduplication with explicit upper bounds and diagnostics; preserve HNSW index use.
- Make candidate-recall reporting explicit about its denominator. Add a separate corpus-level recall measurement on a held-out, fully enumerated test subset; do not relabel union-of-model-pools recall as corpus recall.
- Validate score/ranking components and add ablation tests/data formats so each feature's contribution can be measured independently.
- Keep similarity and ranking scores explicitly described as uncalibrated ranking signals.

Status: IMPLEMENTATION COMPLETE; empirical quality evidence pending. CI run `46709720040` passed both `python-and-web` and `postgres-integration` on commit `79df7ba8ad16c921dc6f49a27d65e8933dbfbc97`. The crop-vector search now adaptively expands its bounded HNSW window until unique-asset diversity is sufficient or the scoped vectors are exhausted. Candidate-pool recall is explicitly labeled as conditional on the union of model results. Corpus-level recall is separately computed only from a fully enumerated and fully human-judged held-out corpus subset; otherwise the report says `not_measured` or `partial`. Added a production-ranker one-signal-at-a-time ablation evaluator and its input/interpretation documentation. No real human dataset has been supplied or evaluated, so actual ranking/model quality remains unmeasured.

Acceptance: regression tests cover crop-heavy assets, duplicate families, sparse/exhausted scopes, adaptive bounds, and corpus-audit validation; reports distinguish candidate-pool-conditional recall from independently audited corpus recall. Exact-versus-ANN comparison is handled in Stage 5. Ranking quality remains pending until the independent human dataset is collected and evaluated.

## Stage 3 — Make DB and Object Storage lifecycle operations recoverable

- Replace delete-order assumptions with a durable, retryable cleanup/outbox record for external objects.
- Make chat deletion and job creation coordinate transactionally so a job cannot start for a chat while its indexed assets are being deleted.
- Ensure failed object deletion leaves a durable retry record, not only a log line.
- Ensure failed DB work cannot leave a committed state that references an already deleted object.
- Apply the same lifecycle pattern to single and bulk reference deletion and replaced preview objects.
- Add idempotency, retry, reconciliation and PostgreSQL concurrency tests.

Status: IMPLEMENTATION COMPLETE; operational observation on the real object-storage provider remains pending. CI run `46715398756` passed both `python-and-web` and `postgres-integration` on commit `dfdbe6972a4f3c5a9f0c20f6dfad3f4ba4477908`. Added migration 4 and a durable Outbox with staged/pending/completed states, bounded leases, retry backoff and worker processing. Reference and preview uploads reserve cleanup before upload; metadata changes cancel the staged record under a shared PostgreSQL lifecycle lock; replacement/deletion enqueues old objects in the same DB transaction. Chat deletion and job creation serialize on per-chat advisory locks; active jobs block deletion with HTTP 409. The cleanup worker rechecks references and deletes outside the API request path. PostgreSQL integration covers migration idempotency, job/delete lock contention, active-job conflict, enqueue, retry/reclaim and actual cleanup callback processing. API tests verify no inline external deletion.

Important limits: the worker makes storage deletion durable and retryable, but no live S3/Neon Object Storage end-to-end failure-injection test was run; the PostgreSQL test uses a deterministic delete callback. Multi-instance concurrency is covered at the DB lock/lease layer, but a production provider run is still needed. No production DB migration or object deletion was executed.

Acceptance: injected DB/storage failures and racing job/delete operations leave no dangling references or untracked objects; retrying cleanup converges to a consistent state. This stage is code/CI complete; real-provider validation is an operational gate for Stage 4/8.

## Stage 4 — Operational readiness, retries and recovery evidence

- Separate liveness from readiness and report each required dependency explicitly.
- Validate Object Storage readiness when storage is configured; report optional-feature degradation accurately instead of returning a misleading all-ready status.
- Define bounded retry/backoff behavior by failure class; do not retry permanent input/authentication failures.
- Test queue lease expiry, interrupted host work, checkpoint restoration, database loss and storage interruption.
- Provide executable backup/restore procedures for database metadata and object data, with restore verification on disposable resources only.
- Document retention and reconciliation behavior.

Acceptance: readiness reports actual dependencies, retry rules are deterministic, failure-injection tests pass, and a disposable end-to-end restore test verifies references and stored objects are consistent.

## Stage 5 — Measure retrieval performance at useful scales

- Expand HNSW benchmarks beyond the current 1k/10k, low-query CI sample.
- Compare exact and ANN latency and Recall@K on seeded workloads at configurable 1k, 10k, 50k and larger sizes when CI budget permits.
- Add workload profiles for chat filtering, duplicate-heavy corpora and crop-heavy assets.
- Record p50/p95, build time, recall, vector count, query count, k, and ef_search.
- Keep large stress runs opt-in/disposable; do not run benchmarks against production.

Acceptance: benchmark CI verifies the harness and a bounded performance profile; larger reports are reproducible and explicitly marked as synthetic until tested on representative user data.

## Stage 6 — Refactor boundaries without architectural overreach

- Keep the Modular Monolith; do not introduce microservices, Redis, Kubernetes or a second search stack without measured need.
- Split large modules by cohesive responsibility in small extractions while preserving public imports.
- Replace wildcard router imports with explicit dependencies and reduce shared mutable state.
- Separate asset search, asset persistence and storage lifecycle responsibilities.
- Centralize model identities and preprocessing contracts so the registry, backend and browser cannot silently drift.
- Add boundary tests before moving code.

Acceptance: no API behavior change; module-boundary tests pass; no duplicate logic or circular imports; full suite remains green after every extraction.

## Stage 7 — Reproducible builds and documentation consistency

- Generate and commit the JavaScript lockfile using the supported Node/npm versions, then use `npm ci` in CI.
- Align Python package metadata and deployment requirements so supported installation paths install the same runtime dependencies.
- Add automated checks for declared/installed dependency parity where practical.
- Correct the KeepAwake thread-scope explanation and clarify original Telegram media versus recompressed previews.
- Remove or update stale limitation notes and consolidate operational setup, recovery and known limitations.
- Add model-registry consistency validation.

Acceptance: clean lockfile-based install, Python install parity tests, successful production build, and documentation checks matching implementation.

## Stage 8 — Final regression and acceptance

Run the complete Python suite, JS suite, compile/syntax checks, production build, browser E2E, PostgreSQL migrations/integration, HNSW benchmark, and Windows host CI. Recheck every earlier stage's regression tests.

Hardware acceptance (real Windows laptop, GPU/WebGPU/WASM, sleep/wake, long-running host and actual Telegram session) is a separate required gate. It cannot be claimed passed until a SentinelX host is connected and the tests are run on that machine. Render live configuration and operational verification are also separate; no deployment or production mutation is included in this plan.

## Explicitly deferred security scope

At the owner's request, this plan does not implement security hardening such as launcher signature/pinning, vault recovery/key protection, app/session authentication and revocation, host-token replacement controls, MODA release immutability/provenance, or other security controls. Deferring them does not mean they are resolved.
