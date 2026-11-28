"""Export a locally fine-tuned FashionCLIP vision tower to ONNX."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn
from transformers import CLIPModel, AutoProcessor

class VisionEncoder(nn.Module):
    def __init__(self, model: CLIPModel):
        super().__init__()
        self.vision_model = model.vision_model
        self.visual_projection = model.visual_projection

    def forward(self, pixel_values):
        outputs = self.vision_model(pixel_values=pixel_values, return_dict=True)
        pooled = outputs.pooler_output
        return self.visual_projection(pooled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Directory created by fine_tune.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    model = CLIPModel.from_pretrained(args.model_dir).eval().cpu()
    if int(model.config.projection_dim) != 512:
        raise RuntimeError("Expected 512-dimensional projection")
    encoder = VisionEncoder(model).eval()
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        encoder, dummy, args.output,
        input_names=["pixel_values"], output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=args.opset, do_constant_folding=True,
        dynamo=False,
    )
    AutoProcessor.from_pretrained(args.model_dir).save_pretrained(Path(args.output).parent)
    print(f"Exported {args.output}; output is raw 512-dim image features; L2-normalize before pgvector.")

if __name__ == "__main__":
    main()
