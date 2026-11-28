"""Export the official MODA-Fashion-Distilled-512d checkpoint to ONNX.

This command is intended for the laptop only. The 814 MB checkpoint and the
exported ONNX model are local artifacts and must not be committed or sent to
Render. The input tensor contract is RGB NCHW float32 in [-1, 1], using the
upstream 224x224 squash/bicubic preprocessing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MODEL_KEY = "moda_fashion_distilled_512d_v1"
MODEL_REVISION = "5db870476a54eb48b5c24b4e17243c953fd03056"
PREPROCESSING_KEY = "moda_siglip224_squash_bicubic_v1"
SOURCE_REPOSITORY = "HopitAI/moda-fashion-distilled-512d"
SOURCE_WEIGHTS_SHA256 = "8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7"
IMAGE_SIZE = 224
EMBEDDING_DIMENSIONS = 512


class ModaEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, projection: nn.Linear):
        super().__init__()
        self.backbone = backbone
        self.projection = projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.backbone.encode_image(pixel_values)
        return F.normalize(self.projection(features), p=2, dim=-1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_backbone_without_download() -> tuple[nn.Module, object]:
    """Use the exact official MODA/OpenCLIP architecture without pretrained weights."""
    backbone, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16-SigLIP",
        pretrained=None,
    )
    return backbone, preprocess


def load_moda(weights_path: Path) -> tuple[ModaEncoder, object]:
    """Load the exact 512D checkpoint without downloading a second backbone."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"MODA weights not found: {weights_path}")
    actual_sha = sha256_file(weights_path)
    if actual_sha != SOURCE_WEIGHTS_SHA256:
        raise RuntimeError(
            "Checkpoint SHA-256 mismatch. Expected the pinned official "
            f"MODA revision {MODEL_REVISION}; received {actual_sha}."
        )

    backbone, preprocess = build_backbone_without_download()
    state = load_file(str(weights_path), device="cpu")

    # The official checkpoint stores one-element scalar tensors as metadata.
    scalars = {}
    for key in list(state):
        if state[key].dim() == 1 and state[key].numel() == 1:
            scalars[key] = state.pop(key).squeeze(0)
    state.update(scalars)

    projection_weight = state.pop("proj.weight", None)
    if projection_weight is None or tuple(projection_weight.shape) != (512, 768):
        raise RuntimeError(
            "Checkpoint mismatch: expected proj.weight with shape [512, 768]."
        )

    expected_visual = {
        key for key in backbone.state_dict() if key.startswith("visual.")
    }
    provided_visual = {
        key for key in state if key.startswith("visual.")
    }
    missing_visual = sorted(expected_visual - provided_visual)
    unexpected_visual = sorted(provided_visual - expected_visual)
    if missing_visual or unexpected_visual:
        raise RuntimeError(
            "MODA visual checkpoint does not match the OpenCLIP architecture: "
            f"missing={missing_visual[:8]}, unexpected={unexpected_visual[:8]}"
        )

    incompatible = backbone.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint tensors: "
            f"{incompatible.unexpected_keys[:8]}"
        )
    remaining_visual = [
        key for key in incompatible.missing_keys if key.startswith("visual.")
    ]
    if remaining_visual:
        raise RuntimeError(
            f"Visual backbone was not fully loaded: {remaining_visual[:8]}"
        )

    projection = nn.Linear(768, EMBEDDING_DIMENSIONS, bias=False)
    with torch.no_grad():
        projection.weight.copy_(projection_weight)
    backbone.eval().requires_grad_(False)
    projection.eval().requires_grad_(False)
    return ModaEncoder(backbone, projection).eval(), preprocess


def add_onnx_metadata(onnx_path: Path, weights_sha256: str) -> None:
    model = onnx.load(str(onnx_path))
    onnx.helper.set_model_props(
        model,
        {
            "model_key": MODEL_KEY,
            "model_revision": MODEL_REVISION,
            "preprocessing_key": PREPROCESSING_KEY,
            "source_repository": SOURCE_REPOSITORY,
            "source_weights_sha256": weights_sha256,
            "embedding_dimensions": str(EMBEDDING_DIMENSIONS),
            "input_name": "pixel_values",
            "input_layout": "NCHW",
            "input_dtype": "float32",
            "input_size": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            "input_range": "[-1,1]",
            "resize_mode": "squash",
            "interpolation": "bicubic",
            "normalization": "mean=[0.5,0.5,0.5];std=[0.5,0.5,0.5]",
            "output_name": "image_embeds",
            "output_normalization": "L2",
            "license": "MIT",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.opset < 17:
        raise SystemExit("ONNX opset 17 or later is required.")
    if not args.weights.is_file():
        raise SystemExit(f"MODA weights not found: {args.weights}")

    weights_sha256 = sha256_file(args.weights)
    if weights_sha256 != SOURCE_WEIGHTS_SHA256:
        raise SystemExit(
            "Checkpoint SHA-256 mismatch. Download the pinned official revision "
            f"{MODEL_REVISION}; received {weights_sha256}."
        )

    model, _ = load_moda(args.weights)
    model = model.cpu().eval()
    dummy = torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "image_embeds": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    add_onnx_metadata(args.output, weights_sha256)
    output_sha256 = sha256_file(args.output)
    manifest = {
        "schema_version": 1,
        "model_key": MODEL_KEY,
        "model_revision": MODEL_REVISION,
        "preprocessing_key": PREPROCESSING_KEY,
        "source_repository": SOURCE_REPOSITORY,
        "source_weights_sha256": weights_sha256,
        "onnx_file": args.output.name,
        "onnx_sha256": output_sha256,
        "onnx_bytes": args.output.stat().st_size,
        "opset": args.opset,
        "input": {
            "name": "pixel_values",
            "shape": [None, 3, IMAGE_SIZE, IMAGE_SIZE],
            "layout": "NCHW",
            "dtype": "float32",
            "range": [-1, 1],
            "rgb": True,
            "resize": "squash",
            "interpolation": "bicubic",
            "rescale": 1 / 255,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "output": {
            "name": "image_embeds",
            "shape": [None, EMBEDDING_DIMENSIONS],
            "normalization": "L2",
        },
        "license": "MIT",
    }
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Exported {args.output} ({args.output.stat().st_size} bytes); "
        f"SHA-256={output_sha256}. Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
