import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_seed_images_match_their_provenance_hashes():
    records = json.loads((ROOT / "dataset/annotated_seed_records.json").read_text(encoding="utf-8"))
    images = ROOT / "dataset/images"
    assert len(records) == 4
    for record in records:
        expected = record["provenance"]["source_image_sha256"]
        filename = record["provenance"]["source_image_filename"]
        candidates = list(images.glob("*.jpg"))
        matching = [path for path in candidates if hashlib.sha256(path.read_bytes()).hexdigest() == expected]
        assert len(matching) == 1, filename


def test_provisional_annotations_are_not_claimed_as_human_approved():
    records = json.loads((ROOT / "dataset/annotated_seed_records.json").read_text(encoding="utf-8"))
    assert all(record["annotation_status"] == "human_review_required" for record in records)


def test_synthetic_pairs_are_explicitly_excluded_from_real_training():
    path = ROOT / "dataset/synthetic_training_pairs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and all(row.get("synthetic") is True for row in rows)
    manifest = json.loads((ROOT / "models/training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["custom_training_status"] == "NOT_TRAINED"


def test_schema_has_512_dimensional_vector_storage_and_hnsw_indexes():
    sql = (ROOT / "sql/001_initial.sql").read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "embedding VECTOR(512)" in sql
    assert "USING hnsw" in sql
    assert "telegram_session" not in sql.lower()
    assert "string_session" not in sql.lower()


def test_all_seed_images_are_present_and_provisional():
    images = list((ROOT / "dataset/images").glob("*.jpg"))
    records = json.loads((ROOT / "dataset/annotated_seed_records.json").read_text(encoding="utf-8"))
    assert len(images) == 4
    assert len(records) == 4
    assert all(record.get("annotation_status") == "human_review_required" for record in records)


def test_model_bundle_manifest_does_not_claim_local_weights_are_bundled():
    manifest = json.loads((ROOT / "models/model_registry.json").read_text(encoding="utf-8"))
    fashionclip = manifest["active_embedding_model"]
    assert fashionclip["weights"]["bundled"] is False
    assert fashionclip["embedding_dimensions"] == 512
