import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "visual_search_backup.py"
spec = importlib.util.spec_from_file_location("visual_search_backup", MODULE_PATH)
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def _write_backup(root: Path):
    dump = root / "database.dump"
    dump.write_bytes(b"postgres custom format fixture")
    object_key = "references/example/reference.jpg"
    object_path = backup.safe_object_path(root / "objects", object_key)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_bytes = b"reference image fixture"
    object_path.write_bytes(object_bytes)
    manifest = {
        "schema_version": backup.BACKUP_SCHEMA_VERSION,
        "created_at": "2026-12-01T00:00:00+00:00",
        "database_dump": "database.dump",
        "database_dump_size": dump.stat().st_size,
        "database_dump_sha256": backup.sha256_file(dump),
        "object_count": 1,
        "objects": [{
            "kind": "reference",
            "key": object_key,
            "local_path": "objects/" + object_key,
            "size": len(object_bytes),
            "sha256": hashlib.sha256(object_bytes).hexdigest(),
            "content_type": "image/jpeg",
        }],
    }
    (root / backup.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, object_path


def test_backup_verifies_database_dump_and_every_object(tmp_path):
    _write_backup(tmp_path)
    result = backup.verify_backup(tmp_path)
    assert result["database_dump_verified"] is True
    assert result["objects_verified"] == 1


def test_backup_rejects_database_dump_checksum_mismatch(tmp_path):
    _write_backup(tmp_path)
    (tmp_path / "database.dump").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Database dump checksum"):
        backup.verify_backup(tmp_path)


def test_backup_rejects_missing_or_modified_object(tmp_path):
    manifest, object_path = _write_backup(tmp_path)
    object_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch|checksum mismatch"):
        backup.verify_backup(tmp_path)


@pytest.mark.parametrize("key", [
    "../escape.txt",
    "/absolute/key",
    "a/../../escape",
    "a\\..\\escape",
])
def test_backup_rejects_unsafe_object_paths(tmp_path, key):
    with pytest.raises(ValueError, match="Unsafe"):
        backup.safe_object_path(tmp_path / "objects", key)


def test_restore_requires_explicit_opt_in_and_disposable_database_and_bucket():
    valid_url = "postgresql://test:test@localhost:5432/tvs_restore_local"
    backup.validate_disposable_restore_targets(
        valid_url, "tvs-restore-local", allow_restore="1"
    )
    with pytest.raises(ValueError, match="explicitly"):
        backup.validate_disposable_restore_targets(
            valid_url, "tvs-restore-local", allow_restore=None
        )
    with pytest.raises(ValueError, match="database"):
        backup.validate_disposable_restore_targets(
            "postgresql://test:test@localhost:5432/production",
            "tvs-restore-local",
            allow_restore="1",
        )
    with pytest.raises(ValueError, match="bucket"):
        backup.validate_disposable_restore_targets(
            valid_url, "production-assets", allow_restore="1"
        )


def test_backup_requires_explicit_offline_maintenance_ack(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/test")
    monkeypatch.setenv("REFERENCE_STORAGE_BUCKET", "private-assets")
    monkeypatch.delenv("VS_BACKUP_MAINTENANCE_ACK", raising=False)
    with pytest.raises(ValueError, match="VS_BACKUP_MAINTENANCE_ACK"):
        backup.create_backup(tmp_path / "new-backup")


def test_restore_rejects_production_database_before_loading_provider_client(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/production")
    monkeypatch.setenv("REFERENCE_STORAGE_BUCKET", "private-assets")
    monkeypatch.setenv("VS_ALLOW_DISPOSABLE_RESTORE", "1")
    with pytest.raises(ValueError, match="database"):
        backup.restore_backup(tmp_path)
