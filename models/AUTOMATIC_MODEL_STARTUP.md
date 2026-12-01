# Automatic model startup

The laptop browser validates local model caches and performs local inference diagnostics after the authenticated workspace is restored.

## MODA ONNX + manifest

The permanent distribution source is the immutable GitHub Release recorded in `models/model_registry.json`:

- Release tag: `moda-fashion-512d-onnx-v1.0.0`
- Manifest endpoint: `/api/models/moda/manifest`
- ONNX endpoint: `/api/models/moda/onnx`

The API requires the application access cookie and streams the release asset from GitHub. It never stores the 800+ MB model in the Render filesystem or in Git. The browser:
1. Verifies a previously cached bundle using the manifest, SHA-256 and ONNX session initialization.
2. If no valid local bundle exists, fetches the manifest and ONNX from the two authenticated same-origin API paths.
3. Validates model key, pinned source revision, preprocessing contract, file size and SHA-256 before caching.
4. Checks that ONNX Runtime can create a session. If replacement fails, the previous cached pair is restored.
5. Keeps manual import as a fallback.

The export workflow publishes the permanent Release only after checkpoint SHA validation, ONNX export and PyTorch/ONNX numerical parity pass. The GitHub Actions artifact remains a short-lived CI artifact; it is not the production distribution URL. A clean laptop cannot auto-import MODA until the pinned Release exists. If the Release has not yet been published, the endpoint returns HTTP 503 and manual import remains available.

## Florence-2 + SigLIP

Both model IDs, immutable repository revisions, processor/tokenizer revisions, preprocessing keys and dtype policy are declared once in `models/model_registry.json`. The browser manifest adapter imports that registry; the Python model API returns the same metadata. The app pins the same revision on model, processor and tokenizer downloads.

Automatic laptop startup uses a locally generated synthetic image. It does not read Telegram media or saved reference images and does not upload the test image. The smoke test verifies the four configured Florence task outputs and non-empty SigLIP facets.

## Execution-provider policy

- WebGPU is the preferred execution provider.
- WASM CPU is an allowed fallback if WebGPU is unavailable or initialization/inference fails.
- The automatic readiness smoke test accepts and reports the provider that actually executed the models.
- The manual hardware diagnostic remains strict WebGPU so it can distinguish actual GPU execution from a CPU fallback.
- A successful model load or smoke test is not a retrieval-quality acceptance result.

## Resource diagnostics

The browser reports available measurements only: JavaScript heap values when Chromium exposes them, browser storage quota/usage, device memory hint, hardware concurrency, provider and model timings. Portable browser APIs do not expose a reliable GPU-memory usage counter; the diagnostic explicitly reports that value as unavailable rather than estimating it.

The Telegram queue is paused during startup import/inference checks and resumed after success or failure. The laptop remains the sole Telegram and inference host.
