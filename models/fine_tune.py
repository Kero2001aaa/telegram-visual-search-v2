"""Triplet fine-tuning for FashionCLIP using REAL human-judged image triplets only.

JSONL row required keys: query_image, positive_image, negative_image, split,
synthetic:false, label_source:'human'.
Paths are local files. Do not use synthetic pairs for validation/test evidence.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from transformers import AutoProcessor, CLIPModel

MODEL_ID = "patrickjohncyh/fashion-clip"

class TripletDataset(Dataset):
    def __init__(self, path: str, split: str):
        self.rows = []
        for line_no, line in enumerate(open(path, encoding="utf-8"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("synthetic", False) or row.get("label_source") != "human":
                continue
            if row.get("split") != split:
                continue
            for key in ("query_image", "positive_image", "negative_image"):
                if not row.get(key) or not Path(row[key]).is_file():
                    raise ValueError(f"Line {line_no}: missing/invalid {key}")
            self.rows.append(row)
        if len(self.rows) < 10:
            raise ValueError(f"Need at least 10 real human-judged triplets for split={split}; found {len(self.rows)}")

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def load_image(path: str):
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB").copy()

    def __getitem__(self, index):
        row = self.rows[index]
        return {key: self.load_image(row[key]) for key in ("query_image", "positive_image", "negative_image")}


def collate(batch, processor):
    result = {}
    for key in ("query_image", "positive_image", "negative_image"):
        result[key] = processor(images=[row[key] for row in batch], return_tensors="pt")["pixel_values"]
    return result


def evaluate_triplets(model, loader, device, margin: float) -> dict[str, float]:
    """Evaluate pair ordering and triplet loss without updating weights."""
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    margin_sum = 0.0
    with torch.no_grad():
        for batch in loader:
            q = F.normalize(model.get_image_features(pixel_values=batch["query_image"].to(device)).float(), dim=-1)
            p = F.normalize(model.get_image_features(pixel_values=batch["positive_image"].to(device)).float(), dim=-1)
            n = F.normalize(model.get_image_features(pixel_values=batch["negative_image"].to(device)).float(), dim=-1)
            positive = (q * p).sum(dim=-1)
            negative = (q * n).sum(dim=-1)
            losses = F.relu(negative - positive + margin)
            count = int(q.shape[0])
            total += count
            correct += int((positive > negative).sum().item())
            loss_sum += float(losses.sum().cpu())
            margin_sum += float((positive - negative).sum().cpu())
    if total == 0:
        raise ValueError("Evaluation loader is empty")
    return {
        "triplet_loss": loss_sum / total,
        "pairwise_accuracy": correct / total,
        "mean_cosine_margin": margin_sum / total,
        "triplets": float(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triplets", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--output-model-key", default="custom_fashionclip_512_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device)
    if int(model.config.projection_dim) != 512:
        raise RuntimeError("This SQL migration expects 512-dimensional FashionCLIP vectors")

    # Fine-tune the vision branch and projection only. Keep the text tower frozen.
    for parameter in model.text_model.parameters():
        parameter.requires_grad = False
    if model.text_projection is not None:
        for parameter in model.text_projection.parameters():
            parameter.requires_grad = False
    for parameter in model.vision_model.parameters():
        parameter.requires_grad = True
    for parameter in model.visual_projection.parameters():
        parameter.requires_grad = True

    # Require independent train/validation/test data before any weight update.
    train_dataset = TripletDataset(args.triplets, "train")
    validation_dataset = TripletDataset(args.triplets, "validation")
    test_dataset = TripletDataset(args.triplets, "test")
    rows = [json.loads(line) for line in open(args.triplets, encoding="utf-8") if line.strip()]
    duplicate_splits: dict[str, set[str]] = {}
    for row in rows:
        if row.get("synthetic", False) or row.get("label_source") != "human":
            continue
        family = row.get("duplicate_family_id")
        split = row.get("split")
        if family and split in {"train", "validation", "test"}:
            duplicate_splits.setdefault(family, set()).add(split)
    leaked = [family for family, splits in duplicate_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Duplicate-family leakage across splits: {len(leaked)} families")
    dataset = train_dataset
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda batch: collate(batch, processor))
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False,
                                   collate_fn=lambda batch: collate(batch, processor))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             collate_fn=lambda batch: collate(batch, processor))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        seen = 0
        for batch in loader:
            q = F.normalize(model.get_image_features(pixel_values=batch["query_image"].to(device)).float(), dim=-1)
            p = F.normalize(model.get_image_features(pixel_values=batch["positive_image"].to(device)).float(), dim=-1)
            n = F.normalize(model.get_image_features(pixel_values=batch["negative_image"].to(device)).float(), dim=-1)
            pos_distance = 1.0 - (q * p).sum(dim=-1)
            neg_distance = 1.0 - (q * n).sum(dim=-1)
            loss = F.relu(pos_distance - neg_distance + args.margin).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            batch_count = int(q.shape[0])
            running += float(loss.detach().cpu()) * batch_count
            seen += batch_count
        train_loss = running / max(1, seen)
        validation_metrics = evaluate_triplets(model, validation_loader, device, args.margin)
        print(
            f"epoch={epoch+1} train_triplet_loss={train_loss:.6f} "
            f"validation_triplet_loss={validation_metrics['triplet_loss']:.6f} "
            f"validation_pairwise_accuracy={validation_metrics['pairwise_accuracy']:.4f}"
        )
        model.train()

    test_metrics = evaluate_triplets(model, test_loader, device, args.margin)
    print(
        f"held_out_test_triplet_loss={test_metrics['triplet_loss']:.6f} "
        f"held_out_test_pairwise_accuracy={test_metrics['pairwise_accuracy']:.4f} "
        f"held_out_test_mean_cosine_margin={test_metrics['mean_cosine_margin']:.6f}"
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    (out / "training_metadata.json").write_text(json.dumps({
        "base_model": args.model, "output_model_key": args.output_model_key, "output_dimension": 512, "loss": "triplet_margin_cosine",
        "epochs": args.epochs, "learning_rate": args.lr, "margin": args.margin,
        "training_triplets": len(train_dataset),
        "validation_triplets": len(validation_dataset),
        "test_triplets": len(test_dataset),
        "synthetic_rows_excluded": True,
        "held_out_test_metrics": test_metrics,
        "note": "Pairwise triplet metrics are not Recall@K/mAP; evaluate retrieval separately on held-out query ranking data."
    }, indent=2), encoding="utf-8")
    print(f"Saved custom fine-tuned checkpoint: {out}")

if __name__ == "__main__":
    main()
