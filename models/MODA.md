# MODA-Fashion-Distilled-512d

- Upstream: https://huggingface.co/HopitAI/moda-fashion-distilled-512d
- Pinned revision: `5db870476a54eb48b5c24b4e17243c953fd03056`
- Official checkpoint SHA-256: `8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7`
- License: MIT.
- Architecture: ViT-B/16-SigLIP visual encoder plus Linear(768→512) projection.
- Input: RGB 224×224, squash resize, bicubic, rescale 1/255, mean/std 0.5.
- Output: L2-normalized float32 vector with 512 dimensions.
- Checkpoint size: approximately 814 MB. Weights and ONNX stay on the laptop.
- Published LookBench metrics are not evidence of quality on Telegram images.

## Export and verify on Windows

Use an isolated Python 3.12 environment. Do not install these dependencies into ComfyUI or Render.

From PowerShell, in the repository folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\models\prepare_moda_windows.ps1
```

To also verify with real clothing images:

```powershell
.\models\prepare_moda_windows.ps1 -TestImages .\sample-1.jpg, .\sample-2.jpg, .\sample-3.jpg
```

The script creates `.venv-moda`, downloads the pinned checkpoint into the ignored `weights/moda` folder, exports ONNX and runs the parity gate. It does not touch the existing ComfyUI Python environment.

The exporter follows the official MODA implementation: `open_clip.create_model_and_transforms("ViT-B-16-SigLIP", pretrained=None)`, then loads the visual state dict included in MODA and the 768→512 projection. It does not download a second Marqo checkpoint. Source: https://huggingface.co/HopitAI/moda-fashion-distilled-512d/blob/5db870476a54eb48b5c24b4e17243c953fd03056/moda_fashion_512d.py

The verifier compares PyTorch and ONNX outputs, requiring max absolute error ≤ 0.0002 and minimum cosine similarity ≥ 0.99999; it checks 512D normalized outputs and ONNX metadata. A passing CI contract test is not a substitute for running the exporter with the actual checkpoint.

The exporter writes `moda-fashion-512d.onnx.manifest.json` beside the ONNX file. Import both files under Models on the laptop. Do not commit or upload either binary to Render/PostgreSQL.

MODA remains non-default until real checkpoint export/parity, Telegram indexing, server search and paired human-judged retrieval evaluation have passed.