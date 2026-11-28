"""Verify PyTorch/ONNX numerical parity for MODA on synthetic and real images."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from export_moda_onnx import (
    EMBEDDING_DIMENSIONS,
    MODEL_KEY,
    MODEL_REVISION,
    PREPROCESSING_KEY,
    SOURCE_WEIGHTS_SHA256,
    load_moda,
)


def load_test_batch(image_paths: list[Path], preprocess) -> torch.Tensor:
    if not image_paths:
        torch.manual_seed(2026)
        return torch.rand(3, 3, 224, 224, dtype=torch.float32) * 2.0 - 1.0

    tensors = []
    for image_path in image_paths:
        if not image_path.is_file():
            raise FileNotFoundError(f"Test image not found: {image_path}")
        with Image.open(image_path) as image:
            tensors.append(preprocess(image.convert("RGB")))
    return torch.stack(tensors)


def verify_batch(
    model: torch.nn.Module,
    session: ort.InferenceSession,
    sample: torch.Tensor,
    tolerance: float,
    minimum_cosine: float,
    label: str,
) -> tuple[float, float, list[float]]:
    with torch.inference_mode():
        expected = model(sample).cpu().numpy().astype(np.float32)

    actual = session.run(
        ["image_embeds"], {"pixel_values": sample.cpu().numpy().astype(np.float32)}
    )[0]
    expected_shape = (sample.shape[0], EMBEDDING_DIMENSIONS)
    if actual.shape != expected_shape:
        raise SystemExit(
            f"{label}: expected output shape {expected_shape}, received {actual.shape}"
        )
    if expected.shape != actual.shape:
        raise SystemExit(
            f"{label}: PyTorch/ONNX shape mismatch: {expected.shape} versus {actual.shape}"
        )
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
        raise SystemExit(f"{label}: embeddings contain non-finite values.")

    expected_norms = np.linalg.norm(expected, axis=1)
    actual_norms = np.linalg.norm(actual, axis=1)
    if not np.allclose(expected_norms, 1.0, atol=1e-4):
        raise SystemExit(f"{label}: PyTorch embeddings are not normalized: {expected_norms}")
    if not np.allclose(actual_norms, 1.0, atol=1e-4):
        raise SystemExit(f"{label}: ONNX embeddings are not normalized: {actual_norms}")

    max_abs_error = float(np.max(np.abs(expected - actual)))
    cosine = np.sum(expected * actual, axis=1) / (
        np.linalg.norm(expected, axis=1) * np.linalg.norm(actual, axis=1)
    )
    min_cosine = float(np.min(cosine))
    if max_abs_error > tolerance or min_cosine < minimum_cosine:
        raise SystemExit(
            f"{label}: PyTorch/ONNX parity failed: "
            f"max_abs_error={max_abs_error:.8g}, min_cosine={min_cosine:.8g}"
        )
    print(
        f"PASS {label}: batch={actual.shape[0]}, dimensions={actual.shape[1]}, "
        f"max_abs_error={max_abs_error:.8g}, min_cosine={min_cosine:.8g}, "
        f"norms={actual_norms.tolist()}"
    )
    return max_abs_error, min_cosine, actual_norms.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="*", default=[])
    parser.add_argument("--tolerance", type=float, default=2e-4)
    parser.add_argument("--minimum-cosine", type=float, default=0.99999)
    args = parser.parse_args()

    if not args.weights.is_file() or not args.onnx.is_file():
        raise SystemExit("Both MODA safetensors and ONNX files must exist.")

    model, preprocess = load_moda(args.weights)
    model = model.cpu().eval()
    sample = load_test_batch(args.images, preprocess)
    if sample.ndim != 4 or tuple(sample.shape[1:]) != (3, 224, 224):
        raise SystemExit(f"Invalid preprocessed image batch: {tuple(sample.shape)}")
    if sample.shape[0] < 1:
        raise SystemExit("At least one test image is required.")
    if not torch.isfinite(sample).all():
        raise SystemExit("Preprocessed test images contain non-finite values.")
    if float(sample.min()) < -1.001 or float(sample.max()) > 1.001:
        raise SystemExit("Preprocessed input is outside the expected [-1,1] range.")

    session = ort.InferenceSession(
        str(args.onnx), providers=["CPUExecutionProvider"]
    )
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != "pixel_values":
        raise SystemExit(f"Unexpected ONNX input contract: {[x.name for x in inputs]}")
    if len(outputs) != 1 or outputs[0].name != "image_embeds":
        raise SystemExit(f"Unexpected ONNX output contract: {[x.name for x in outputs]}")
    metadata = session.get_modelmeta().custom_metadata_map
    required_metadata = {
        "model_key": MODEL_KEY,
        "model_revision": MODEL_REVISION,
        "preprocessing_key": PREPROCESSING_KEY,
        "source_weights_sha256": SOURCE_WEIGHTS_SHA256,
        "embedding_dimensions": str(EMBEDDING_DIMENSIONS),
        "input_range": "[-1,1]",
        "resize_mode": "squash",
        "interpolation": "bicubic",
        "output_normalization": "L2",
    }
    for key, expected_value in required_metadata.items():
        if metadata.get(key) != expected_value:
            raise SystemExit(
                f"ONNX metadata mismatch for {key}: "
                f"expected {expected_value!r}, got {metadata.get(key)!r}"
            )

    # The browser's laptop worker invokes MODA once per image. Test batch=1
    # explicitly, then test the full batch to catch dynamic-axis regressions.
    verify_batch(
        model, session, sample[:1], args.tolerance, args.minimum_cosine, "single-image"
    )
    if sample.shape[0] > 1:
        verify_batch(
            model, session, sample, args.tolerance, args.minimum_cosine, "multi-image"
        )
    print("PASS MODA ONNX contract and parity checks.")


if __name__ == "__main__":
    main()
