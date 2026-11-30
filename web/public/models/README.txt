Model weights are intentionally not committed to this repository.

Automatic MODA startup import:
- Place the verified export at `app/static/models/moda/moda-fashion-512d.onnx`.
- Place its matching `moda-fashion-512d.onnx.manifest.json` beside it.
- The browser fetches both same-origin static files only when no valid local MODA bundle is cached.
- The browser validates manifest contract, exact byte size and SHA-256 before writing to Cache Storage, then opens an ONNX session as an import smoke check.
- If either file is absent, startup reports HTTP 404/other error and keeps the manual file import available.

The current MODA validation workflow uploads the ONNX + manifest as a GitHub Actions artifact. That artifact is not automatically served by the application; it must be supplied to the deployment's static asset directory by the release/deployment process.

FashionCLIP is downloaded from its pinned Hugging Face revision by the application.
Transformers.js manages Florence-2 and SigLIP model caches in the browser.
Florence-2/SigLIP startup checks run on the laptop after the workspace is restored. They use a deterministic locally generated test image and require WebGPU; the sample image is not uploaded.
