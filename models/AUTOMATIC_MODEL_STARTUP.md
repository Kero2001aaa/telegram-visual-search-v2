# Automatic model startup

The laptop browser now runs model startup checks after the authenticated workspace is restored.

## MODA ONNX + manifest

When the app starts on a laptop:
1. Verify the ONNX + manifest already stored in Cache Storage, including SHA-256 and ONNX session initialization.
2. If no valid local bundle exists, fetch both same-origin assets:
   - `/static/models/moda/moda-fashion-512d.onnx`
   - `/static/models/moda/moda-fashion-512d.onnx.manifest.json`
3. Validate the exact model revision, preprocessing contract, file size and SHA-256 before caching.
4. Verify that ONNX Runtime can construct a session. On failure, restore the previous cached bundle if one existed.
5. Keep the manual file import as a fallback when the static artifacts are not present.

The binary model is not committed to Git because it is large. The current `.github/workflows/moda-onnx-validation.yml` uploads it as a GitHub Actions artifact; that artifact is not automatically served by Render. The verified files must be included in the deployed static asset directory at `app/static/models/moda/` for first-time automatic import on a clean browser.

## Florence-2 + SigLIP

After workspace restore on a non-mobile laptop, the app runs one automatic WebGPU smoke test using a deterministic image drawn locally in a canvas. It does not read Telegram images, reference images, or upload the test sample. It checks:
- Florence-2 returns all four configured task outputs.
- SigLIP returns non-empty facet predictions.
- Both models report WebGPU as their actual provider; CPU/WASM fallback is not accepted by the smoke test.

Transformers.js downloads missing model files from the model repositories and reuses its browser cache on later starts. The test runs once per page load. The Telegram job queue is paused during the import/inference startup window and resumed immediately after success or failure.

This is an execution/readiness smoke test, not a measure of fashion retrieval accuracy or an assertion that the model's labels are correct.
