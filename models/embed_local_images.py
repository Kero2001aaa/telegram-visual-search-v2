"""Generate normalized FashionCLIP image vectors from local image files."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, CLIPModel

MODEL_ID = "patrickjohncyh/fashion-clip"
MODEL_KEY = "fashionclip2_vision_512_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="JSONL rows with local_path and source metadata")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    config_dim = int(model.config.projection_dim)
    if config_dim != 512:
        raise RuntimeError(f"Model output dimension changed: expected 512, got {config_dim}")

    count = 0
    with open(args.output, "w", encoding="utf-8") as output, open(args.manifest, encoding="utf-8") as manifest:
        for line_no, line in enumerate(manifest, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            path = Path(row["local_path"])
            if not path.is_file():
                raise FileNotFoundError(f"Line {line_no}: {path}")
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                inputs = processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            with torch.inference_mode():
                vector = model.get_image_features(pixel_values=pixel_values)
                vector = torch.nn.functional.normalize(vector.float(), p=2, dim=-1)
            vector = vector[0].cpu().tolist()
            if len(vector) != 512:
                raise RuntimeError("Unexpected embedding dimensions")
            result = {k: v for k, v in row.items() if k != "local_path"}
            result.update({
                "model_key": MODEL_KEY,
                "model_id": args.model,
                "model_revision": row.get("model_revision", "main"),
                "embedding_kind": row.get("embedding_kind", "global"),
                "crop_index": int(row.get("crop_index", -1)),
                "preprocessing_key": "fashionclip224_center_v1",
                "image_sha256": row.get("image_sha256") or sha256(path),
                "embedding": vector,
            })
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            count += 1
            if count % 25 == 0:
                print(f"Embedded {count} images")
    print(f"Wrote {count} normalized 512-dimensional vectors to {args.output}")

if __name__ == "__main__":
    main()
