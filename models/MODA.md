# MODA-Fashion-Distilled-512d

- Upstream model: https://huggingface.co/HopitAI/moda-fashion-distilled-512d
- Pinned upstream revision: \`5db870476a54eb48b5c24b4e17243c953fd03056\`
- Official checkpoint SHA-256: \`8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7\`
- License: MIT; retain upstream attribution and license.
- Architecture: ViT-B/16-SigLIP visual encoder plus learned Linear(768→512) projection.
- Input: RGB 224×224, squash resize, bicubic interpolation, rescale by 1/255, then mean/std 0.5 per channel.
- Output: L2-normalized float32 vector with 512 dimensions.
- Checkpoint size: approximately 814 MB. Keep it on the laptop; it is not committed or uploaded to Render.
- The upstream LookBench figures (Fine Recall@1 67.63%, nDCG@5 54.11) are not evidence of performance on your Telegram images.

## Export and verify on the laptop

Use Python 3.12 and install the isolated, version-pinned model-tool dependencies (OpenCLIP 4.2.2 requires PyTorch 2.6 or newer):

\`\`\`bash
python -m pip install -r requirements-models.txt
hf download HopitAI/moda-fashion-distilled-512d model.safetensors --revision 5db870476a54eb48b5c24b4e17243c953fd03056 --local-dir weights/moda
python models/export_moda_onnx.py --weights weights/moda/model.safetensors --output weights/moda/moda-fashion-512d.onnx
python models/verify_moda_onnx.py --weights weights/moda/model.safetensors --onnx weights/moda/moda-fashion-512d.onnx
\`\`\`

For end-to-end preprocessing parity, pass a small representative set of real images:

\`\`\`bash
python models/verify_moda_onnx.py --weights weights/moda/model.safetensors --onnx weights/moda/moda-fashion-512d.onnx --images sample-1.jpg sample-2.jpg sample-3.jpg
\`\`\`

The verifier checks the model identity embedded in ONNX metadata, input/output names and dimensions, finite normalized vectors, maximum absolute numerical error, and minimum cosine agreement. The accepted defaults are max absolute error ≤ 0.0002 and minimum cosine ≥ 0.99999. A passing CI contract test is not a substitute for running these commands on the actual checkpoint.

The exporter also writes \`moda-fashion-512d.onnx.manifest.json\` beside the ONNX file. The app will validate the ONNX metadata before accepting the model file. Do not commit either binary artifact or upload it to Render or PostgreSQL.

The integration and retrieval-quality gates remain separate: the browser must use the matching preprocessing identity for both reference images and Telegram candidates, and the saved vectors must be evaluated on a labeled Telegram sample before MODA becomes the default search model.
