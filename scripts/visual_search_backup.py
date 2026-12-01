#!/usr/bin/env python3
"""Backup and restore Visual Search DB + referenced private objects.

Restore is intentionally restricted to disposable targets. It never creates a
bucket or database and requires an explicit environment opt-in.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

MANIFEST_NAME = "visual-search-backup-manifest.json"
BACKUP_SCHEMA_VERSION = 1
OBJECT_KIND_REFERENCE = "reference"
OBJECT_KIND_PREVIEW = "telegram_preview"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def database_name_from_url(database_url: str) -> str:
    parsed = urlsplit(database_url)
    name = unquote(parsed.path.lstrip("/"))
    if not name or "/" in name:
        raise ValueError("DATABASE_URL must contain exactly one database name.")
    return name


def validate_disposable_restore_targets(
    database_url: str,
    bucket: str,
    *,
    allow_restore: str | None = None,
) -> None:
    if allow_restore != "1":
        raise ValueError("Restore blocked: set VS_ALLOW_DISPOSABLE_RESTORE=1 explicitly.")
    database_name = database_name_from_url(database_url)
    if not re.fullmatch(r"tvs_restore_[a-z0-9_]{1,40}", database_name):
        raise ValueError("Restore target database must be named tvs_restore_<suffix>.")
    if not re.fullmatch(r"tvs-restore-[a-z0-9-]{1,50}", bucket):
        raise ValueError("Restore target bucket must be named tvs-restore-<suffix>.")


def safe_object_path(root: Path, object_key: str) -> Path:
    key = str(object_key)
    path = PurePosixPath(key)
    if not key or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Unsafe object key in backup manifest.")
    if "\\" in key or "\x00" in key:
        raise ValueError("Unsafe object key in backup manifest.")
    destination = (root / Path(*path.parts)).resolve()
    resolved_root = root.resolve()
    if destination != resolved_root and resolved_root not in destination.parents:
        raise ValueError("Object path escapes backup root.")
    return destination


def load_manifest(backup_dir: Path) -> dict[str, Any]:
    path = backup_dir / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BACKUP_SCHEMA_VERSION:
        raise ValueError("Unsupported backup manifest schema version.")
    return manifest


def verify_backup(backup_dir: Path) -> dict[str, Any]:
    backup_dir = backup_dir.resolve()
    manifest = load_manifest(backup_dir)
    dump_path = backup_dir / "database.dump"
    if not dump_path.is_file() or sha256_file(dump_path) != manifest.get("database_dump_sha256"):
        raise ValueError("Database dump checksum verification failed.")
    entries = manifest.get("objects")
    if not isinstance(entries, list):
        raise ValueError("Backup manifest has no object inventory.")
    seen: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Invalid object inventory entry.")
        key = str(item.get("key", ""))
        if key in seen:
            raise ValueError("Duplicate object key in backup manifest.")
        seen.add(key)
        path = safe_object_path(backup_dir / "objects", key)
        if not path.is_file():
            raise ValueError(f"Backup object is missing: {key}")
        if path.stat().st_size != int(item.get("size", -1)):
            raise ValueError(f"Backup object size mismatch: {key}")
        if sha256_file(path) != item.get("sha256"):
            raise ValueError(f"Backup object checksum mismatch: {key}")
    return {
        "database_dump_verified": True,
        "objects_verified": len(entries),
        "created_at": manifest.get("created_at"),
    }


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Required environment variable is missing: {name}")
    return value


def _s3_client():
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=_required_env("REFERENCE_STORAGE_ENDPOINT"),
        region_name=os.environ.get("REFERENCE_STORAGE_REGION", "auto"),
        aws_access_key_id=_required_env("REFERENCE_STORAGE_ACCESS_KEY_ID"),
        aws_secret_access_key=_required_env("REFERENCE_STORAGE_SECRET_ACCESS_KEY"),
    )


async def _read_backup_inventory(database_url: str) -> list[dict[str, str]]:
    import asyncpg

    connection = await asyncpg.connect(database_url)
    try:
        active_jobs = await connection.fetchval(
            """SELECT EXISTS(
                   SELECT 1 FROM search_jobs
                   WHERE status IN ('queued','running','paused')
               )"""
        )
        if active_jobs:
            raise RuntimeError("Backup blocked: queued, running, or paused scan jobs exist.")
        unfinished_cleanup = await connection.fetchval(
            """SELECT EXISTS(
                   SELECT 1 FROM object_storage_cleanup_outbox
                   WHERE status IN ('staged','pending')
               )"""
        )
        if unfinished_cleanup:
            raise RuntimeError("Backup blocked: object-storage cleanup outbox is not empty.")
        rows = await connection.fetch(
            """SELECT 'reference' AS object_kind, storage_key AS object_key
               FROM visual_assets
               WHERE source_type='reference' AND storage_key IS NOT NULL
               UNION
               SELECT 'telegram_preview' AS object_kind,
                      preview_storage_key AS object_key
               FROM visual_assets
               WHERE source_type='telegram_message'
                 AND preview_storage_key IS NOT NULL
               ORDER BY object_kind, object_key"""
        )
        return [
            {"kind": str(row["object_kind"]), "key": str(row["object_key"])}
            for row in rows
        ]
    finally:
        await connection.close()


def create_backup(destination: Path) -> dict[str, Any]:
    database_url = _required_env("DATABASE_URL")
    bucket = _required_env("REFERENCE_STORAGE_BUCKET")
    if os.environ.get("VS_BACKUP_MAINTENANCE_ACK") != "1":
        raise ValueError(
            "Backup blocked: stop the web service and host worker, then set "
            "VS_BACKUP_MAINTENANCE_ACK=1 for an offline backup window."
        )
    if destination.exists():
        raise ValueError("Backup destination already exists; choose a new empty directory.")
    inventory = asyncio.run(_read_backup_inventory(database_url))
    destination.mkdir(parents=True, exist_ok=False)
    objects_root = destination / "objects"
    objects_root.mkdir()
    dump_path = destination / "database.dump"

    subprocess.run(
        [
            "pg_dump", "--format=custom", "--no-owner", "--no-privileges",
            "--file", str(dump_path), database_url,
        ],
        check=True,
    )
    client = _s3_client()
    manifest_objects: list[dict[str, Any]] = []
    for item in inventory:
        key = item["key"]
        path = safe_object_path(objects_root, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        response = client.get_object(Bucket=bucket, Key=key)
        body = response["Body"]
        try:
            with path.open("wb") as handle:
                for chunk in iter(lambda: body.read(1024 * 1024), b""):
                    handle.write(chunk)
        finally:
            body.close()
        manifest_objects.append({
            "kind": item["kind"],
            "key": key,
            "local_path": path.relative_to(destination).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
            "content_type": response.get("ContentType") or "application/octet-stream",
        })

    manifest = {
        "schema_version": BACKUP_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "database_name": database_name_from_url(database_url),
        "database_dump": "database.dump",
        "database_dump_size": dump_path.stat().st_size,
        "database_dump_sha256": sha256_file(dump_path),
        "object_count": len(manifest_objects),
        "objects": manifest_objects,
        "consistency": (
            "application and host stopped; no queued/running/paused jobs; "
            "no staged or pending object cleanup; manifest hashes verified"
        ),
    }
    (destination / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result = verify_backup(destination)
    return {"backup_dir": str(destination), **result}


def restore_backup(backup_dir: Path) -> dict[str, Any]:
    database_url = _required_env("DATABASE_URL")
    bucket = _required_env("REFERENCE_STORAGE_BUCKET")
    validate_disposable_restore_targets(
        database_url,
        bucket,
        allow_restore=os.environ.get("VS_ALLOW_DISPOSABLE_RESTORE"),
    )
    verification = verify_backup(backup_dir)
    client = _s3_client()
    response = client.list_objects_v2(Bucket=bucket, MaxKeys=1)
    if response.get("KeyCount", 0) > 0:
        raise ValueError("Restore target bucket must be empty.")
    dump_path = backup_dir.resolve() / "database.dump"
    subprocess.run(
        [
            "pg_restore", "--exit-on-error", "--clean", "--if-exists",
            "--no-owner", "--no-privileges", "--dbname", database_url,
            str(dump_path),
        ],
        check=True,
    )
    manifest = load_manifest(backup_dir)
    for item in manifest["objects"]:
        local_path = safe_object_path(backup_dir.resolve() / "objects", item["key"])
        with local_path.open("rb") as handle:
            client.put_object(
                Bucket=bucket,
                Key=item["key"],
                Body=handle,
                ContentType=item.get("content_type") or "application/octet-stream",
            )
    return {
        "restored_database": database_name_from_url(database_url),
        "restored_bucket": bucket,
        "objects_uploaded": len(manifest["objects"]),
        **verification,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    backup = sub.add_parser("backup", help="Create a complete DB + referenced object backup.")
    backup.add_argument("--destination", required=True, type=Path)
    verify = sub.add_parser("verify", help="Verify dump and object SHA-256 checksums.")
    verify.add_argument("--backup-dir", required=True, type=Path)
    restore = sub.add_parser("restore", help="Restore only to a disposable DB and empty bucket.")
    restore.add_argument("--backup-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            result = create_backup(args.destination)
        elif args.command == "verify":
            result = verify_backup(args.backup_dir)
        else:
            result = restore_backup(args.backup_dir)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"visual-search backup/restore failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
