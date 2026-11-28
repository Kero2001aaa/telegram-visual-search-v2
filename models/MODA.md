# MODA-Fashion-Distilled-512d

- Upstream: https://huggingface.co/HopitAI/moda-fashion-distilled-512d
- License: MIT (retain upstream attribution and license).
- Architecture: ViT-B/16-SigLIP visual encoder plus learned Linear(768→512) projection.
- Input: RGB, 224×224, resize mode `squash`, bicubic in the upstream processor, rescale by 1/255, normalize each channel with mean/std 0.5.
- Output: L2-normalized float32 vector with 512 dimensions.
- Published checkpoint: approximately 777 MB. It is not committed to Git and must be stored locally on the laptop.
- Published LookBench claims: Fine Recall@1 67.63%, nDCG@5 54.11. These are upstream benchmark claims, not results on this Telegram corpus.

## Export on the laptop

```bash
python -m pip install -r requirements-models.txt
hf download HopitAI/moda-fashion-distilled-512d model.safetensors --local-dir weights/moda
python models/export_moda_onnx.py --weights weights/moda/model.safetensors --output weights/moda/moda-fashion-512d.onnx
python models/verify_moda_onnx.py --weights weights/moda/model.safetensors --onnx weights/moda/moda-fashion-512d.onnx
```

The verification command compares PyTorch and ONNX outputs on the same deterministic input batch. Do not activate this encoder or mix its vectors with FashionCLIP until this parity check passes and a labeled in-domain retrieval evaluation has been completed.

The exported ONNX file is a local artifact. Do not upload it to Render, Git, or the shared database. The browser integration and per-model indexing/search activation are separate gates.


## Current integration status

This PR adds the reproducible export and numerical parity gate only. It intentionally does not switch production indexing/search to MODA yet. The next integration gate must add local ONNX model persistence on the laptop, use the same MODA preprocessing for both reference and Telegram candidate images, store MODA vectors under the separate model key, and allow search to select only vectors from that model identity. Do not infer that this gate has passed from the export scripts or CI contract tests.
