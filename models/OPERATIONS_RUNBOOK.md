# Personal laptop host operations runbook

## Operating model

This is a single-user, single-processing-host application. One Windows laptop owns the Telegram MTProto session, downloads original Telegram media, runs all inference, and writes vectors/checkpoints to the backend. Phones are control surfaces; they do not take over the Telegram session or run the laptop models.

The worker is intentionally single-concurrency:
- Browser heartbeat interval: 3 seconds.
- Queue poll interval: 4 seconds.
- Host status reports online when the last heartbeat is within 30 seconds.
- A claimed search job receives a 60-second renewable lease.
- The database serializes claims for the registered host and prevents another browser window using that host from claiming a second live job.
- On startup, the laptop restores its browser vault/profile, validates/downloads available models, runs the configured model smoke checks, then resumes polling.

## Normal startup

1. Start the Windows host using `windows/Install-VisualSearchHost.cmd` or `windows/Start-VisualSearchHost.ps1`.
2. Keep the dedicated Chrome/Edge application window and the launcher console open while work is running.
3. Confirm the host status is online in the application.
4. Confirm Telegram is authorized and the model status page reports the actual provider used.
5. Start scans only for the chats needed. Use Deep mode for detailed retrieval attributes; Fast mode produces only FashionCLIP vectors.
6. Check the model-specific index coverage before interpreting empty or weak search results.

## Sleep and host shutdown

The installer starts the host with `-KeepAwake`. This uses the Windows `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` request on the launcher thread while it waits for the dedicated browser process. The request is thread-scoped, not process-scoped; the launcher keeps the calling thread alive until the browser exits. It suppresses system sleep but allows the display to turn off. It does not modify the user's power plan; the request is cleared when the launcher thread exits.

If the computer sleeps, the browser JavaScript and heartbeat stop. The current job lease remains valid for at most 60 seconds after its last renewal, then becomes reclaimable. Reopen the dedicated browser profile; workspace restoration re-registers the host, restores Telegram from the local encrypted vault, and the queue can reclaim the saved job from its last committed checkpoint. A sleep/force-shutdown can interrupt the current image/page; only successfully committed checkpoints are guaranteed.

The in-app Lock operation is graceful:
- It prevents new queue polls.
- It requests a pause for the active job.
- It waits for the current safe checkpoint and for any in-flight queue poll.
- It stops the host heartbeat/poll timers and then disconnects Telegram.
- It waits up to 10 minutes. If the worker cannot reach a safe stopping point, the app refuses to lock rather than silently disconnecting mid-operation.

Do not terminate Chrome from Task Manager while the UI reports a running task unless forced shutdown is required. Forced termination relies on lease expiry and checkpoint recovery.

## Network interruptions

When the network disconnects:
- The browser cannot renew the host heartbeat or job lease.
- A download/ingest operation may fail; the scan's existing page/checkpoint flow determines what can be retried.
- After connectivity returns, the browser sends a heartbeat and polls again when the page is foregrounded or the browser emits the online event.
- If the lease expired, PostgreSQL can reclaim the running job. Batch ingest is idempotent by Telegram asset identity; checkpoints advance only after the page has been committed.

If the host remains offline, the backend queue remains durable but no inference runs until the registered laptop reconnects.

## Telegram authorization expiry

A valid application login cookie does not imply a valid Telegram session. If Telegram authorization expires or the session is revoked:
- Host heartbeat may remain online, but the worker refuses to process Telegram jobs until `checkAuthorization()` succeeds.
- Reconnect Telegram on the laptop using the normal QR/device-link flow.
- Do not delete the local vault as a first troubleshooting step. Clearing the dedicated browser profile/site data can permanently remove its non-extractable AES-GCM device key and the stored Telegram session.
- After authorization is restored, verify chat access and resume queued work.

## Model execution policy

- WebGPU is preferred on the laptop.
- WASM CPU is the supported degraded fallback for Florence-2/SigLIP when WebGPU is unavailable or fails.
- Automatic startup smoke tests report the provider that actually executed the model.
- The manual hardware diagnostic remains WebGPU-only so it can prove GPU execution.
- A successful import/session/smoke test proves runtime readiness, not retrieval quality.
- The browser reports JS heap/storage and runtime timings where APIs expose them. GPU memory usage is not available through a portable browser API and is reported as unavailable, not estimated.

## Retention and deletion

No automatic age-based deletion is performed. Indexed Telegram metadata, embeddings and private result previews remain until the user explicitly deletes a chat's index or performs a database/storage retention operation. This avoids silently deleting useful old search candidates.

To remove one chat's indexed data, call the authenticated endpoint:
`DELETE /api/telegram/chats/{chat_id}/indexed-assets`

The endpoint:
- refuses deletion while a queued, running or paused job references the chat;
- deletes the private preview objects before deleting database metadata;
- deletes candidate rows, embeddings, feedback and evaluation sessions that reference those candidates;
- does not delete or modify original Telegram messages or media.

If object storage deletion fails, database rows remain so the operation can be retried. Exact duplicate result families share a preview representation only at display time; original Telegram messages remain independently accessible until the indexed chat data is deleted.

## Diagnostics and recovery

For an unexpected stop:
1. Check the host heartbeat timestamp and online/offline status.
2. Check the job status, worker lease and per-chat checkpoint.
3. Confirm the dedicated browser profile is open and Telegram is authorized.
4. Verify local model cache/manifest state and available storage.
5. Reopen the host and allow queue reclaim; do not create a new full-history job unless the index coverage report shows that the existing model revision is missing.
6. For a missing MODA bundle on a clean profile, check that the immutable release `moda-fashion-512d-onnx-v1.0.0` exists. Until it is published, automatic first-install import returns a controlled 503 and the manual import path remains available.

## Acceptance boundary

CI can verify schemas, queue claims, lease expiry, checkpoint persistence, API contracts and static browser build. It cannot prove Telegram account authorization, Windows sleep behavior, GPU memory consumption, WebGPU kernel stability or real-world ranking quality. Those require the actual Windows laptop, account, browser profile and human-reviewed candidate set.
