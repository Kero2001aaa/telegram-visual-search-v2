"""Import JSONL vectors produced by embed_local_images.py into pgvector."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from vector_store import upsert_embedding, upsert_reference_asset, upsert_telegram_asset, MODEL_KEY, MODEL_REVISION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--input", required=True, help="JSONL with asset metadata and 512-float embedding")
    args = parser.parse_args()
    engine = create_engine(args.database_url, pool_pre_ping=True)
    count = 0
    with Session(engine) as session, open(args.input, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            source_type = row.get("source_type")
            if source_type == "reference":
                asset_id = upsert_reference_asset(
                    session,
                    reference_image_id=int(row["reference_image_id"]),
                    caption=row.get("caption", ""),
                    attributes=row.get("attributes") or {},
                )
            elif source_type == "telegram_message":
                asset_id = upsert_telegram_asset(
                    session, chat_id=int(row["chat_id"]), message_id=int(row["message_id"]),
                    message_url=row.get("message_url"), message_date=row.get("message_date"),
                    caption=row.get("caption", ""), attributes=row.get("attributes") or {},
                    image_sha256=row.get("image_sha256"), image_width=row.get("image_width"),
                    image_height=row.get("image_height"), mime_type=row.get("mime_type"),
                )
            else:
                raise ValueError(f"Line {line_no}: source_type must be reference or telegram_message")
            upsert_embedding(
                session, asset_id=asset_id, embedding=row["embedding"],
                model_key=row.get("model_key", MODEL_KEY),
                model_revision=row.get("model_revision", MODEL_REVISION),
                embedding_kind=row.get("embedding_kind", "global"),
                crop_index=int(row.get("crop_index", -1)),
                crop_label=row.get("crop_label"),
                preprocessing_key=row.get("preprocessing_key", "fashionclip224_center_v1"),
            )
            count += 1
            if count % 100 == 0:
                session.commit()
                print(f"Imported {count} vectors")
        session.commit()
    print(f"Imported {count} vectors")

if __name__ == "__main__":
    main()
