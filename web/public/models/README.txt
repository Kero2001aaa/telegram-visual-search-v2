Model weights are intentionally not committed to this repository.

MODA is published as the immutable GitHub Release `moda-fashion-512d-onnx-v1.0.0`.
The backend exposes authenticated same-origin routes:
- `/api/models/moda/manifest`
- `/api/models/moda/onnx`

A first-run laptop fetches the manifest and ONNX through those routes. The browser validates the exact model key, revision, preprocessing contract, byte size and SHA-256 before writing to Cache Storage. If the pinned release is not yet published, the API returns HTTP 503 and manual file import remains available.

The release workflow runs the pinned upstream checkpoint SHA check, ONNX export and numerical parity test before publishing immutable release assets. The short-lived GitHub Actions artifact is for CI handoff only and is not the runtime distribution source.

FashionCLIP is downloaded from its pinned Hugging Face revision by the application.
Florence-2 and SigLIP model, processor and tokenizer revisions are pinned in `models/model_registry.json`.
WebGPU is preferred; WASM CPU is an explicit fallback.
