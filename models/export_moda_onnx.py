"""Export HopitAI MODA-Fashion-Distilled-512d to a browser-ready ONNX encoder.

Run on the laptop, not on Render:
  python -m pip install -r requirements-models.txt
  hf download HopitAI/moda-fashion-distilled-512d model.safetensors --local-dir weights/moda
  python models/export_moda_onnx.py --weights weights/moda/model.safetensors --output weights/moda/moda-fashion-512d.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class ModaEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, projection: nn.Linear):
        super().__init__()
        self.backbone = backbone
        self.projection = projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.backbone.encode_image(pixel_values)
        return F.normalize(self.projection(features), p=2, dim=-1)


def load_moda(weights_path: Path) -> ModaEncoder:
    # pretrained=None is intentional: MODA's checkpoint contains all visual.* weights.
    backbone, _, _ = open_clip.create_model_and_transforms("ViT-B-16-SigLIP", pretrained=None)
    state = load_file(str(weights_path), device="cpu")
    # Accommodate scalar metadata tensors emitted by the published checkpoint.
    scalars = {}
    for key in list(state):
        if state[key].dim() == 1 and state[key].numel() == 1:
            scalars[key] = state.pop(key).squeeze(0)
    state.update(scalars)
    projection_weight = state.pop("proj.weight", None)
    if projection_weight is None or tuple(projection_weight.shape) != (512, 768):
        raise RuntimeError("Checkpoint is not MODA-Fashion-Distilled-512d: expected proj.weight [512,768]")
    incompatible = backbone.load_state_dict(state, strict=False)
    missing_visual = [key for key in incompatible.missing_keys if key.startswith("visual.")]
    unexpected = list(incompatible.unexpected_keys)
    if missing_visual or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing visual keys={missing_visual[:8]}, "
            f"unexpected keys={unexpected[:8]}"
        )
    projection = nn.Linear(768, 512, bias=False)
    projection.weight.data.copy_(projection_weight)
    return ModaEncoder(backbone.eval(), projection.eval()).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise SystemExit(f"MODA weights not found: {args.weights}")
    model = load_moda(args.weights).cpu().eval()
    dummy = torch.zeros(2, 3, 224, 224, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(args.output),
        input_names=["pixel_values"], output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=args.opset, do_constant_folding=True, dynamo=False,
    )
    print(f"Exported {args.output}; MODA 512D; RGB 224x224; input range [-1,1]; output L2-normalized.")


if __name__ == "__main__":
    main()
