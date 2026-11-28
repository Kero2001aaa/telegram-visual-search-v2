"""Verify MODA PyTorch and ONNX embeddings numerically on identical tensors."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from export_moda_onnx import load_moda


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.onnx.is_file():
        raise SystemExit("Both MODA safetensors and ONNX files must exist.")
    torch.manual_seed(2026)
    sample = torch.rand(3, 3, 224, 224, dtype=torch.float32) * 2.0 - 1.0
    model = load_moda(args.weights).cpu().eval()
    with torch.inference_mode():
        expected = model(sample).cpu().numpy()
    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "pixel_values":
        raise SystemExit(f"Unexpected ONNX input contract: {[x.name for x in inputs]}")
    if len(outputs) != 1 or outputs[0].name != "image_embeds":
        raise SystemExit(f"Unexpected ONNX output contract: {[x.name for x in outputs]}")
    actual = session.run(["image_embeds"], {"pixel_values": sample.numpy()})[0]
    if actual.shape != (3, 512):
        raise SystemExit(f"Expected output shape (3,512), received {actual.shape}")
    max_error = float(np.max(np.abs(expected - actual)))
    norms = np.linalg.norm(actual, axis=1)
    if not np.all(np.isfinite(actual)) or not np.allclose(norms, 1.0, atol=1e-4):
        raise SystemExit(f"Invalid ONNX embeddings; norms={norms}")
    if max_error > args.tolerance:
        raise SystemExit(f"PyTorch/ONNX parity failed: max_abs_error={max_error:.8g}")
    print(f"PASS: shape={actual.shape}, max_abs_error={max_error:.8g}, norms={norms.tolist()}")


if __name__ == "__main__":
    main()
