MODA ONNX distribution is not stored in the Render static directory or Git history.

The immutable release `moda-fashion-512d-onnx-v1.0.0` is served through authenticated same-origin routes:
- `/api/models/moda/manifest`
- `/api/models/moda/onnx`

The browser validates the manifest contract, exact file size and SHA-256 before storing bytes in local Cache Storage. The app keeps manual import as a fallback.

The release is published only after checkpoint integrity, ONNX export and numerical parity verification pass.
See `models/AUTOMATIC_MODEL_STARTUP.md` and `models/model_registry.json`.