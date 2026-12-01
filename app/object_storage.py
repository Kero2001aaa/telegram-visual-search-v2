from __future__ import annotations

from functools import lru_cache
import re
from uuid import UUID, uuid4

import boto3
from botocore.config import Config

from .config import get_settings


def is_configured() -> bool:
    settings = get_settings()
    return all((
        settings.reference_storage_endpoint,
        settings.reference_storage_region,
        settings.reference_storage_access_key_id,
        settings.reference_storage_secret_access_key,
        settings.reference_storage_bucket,
    ))


@lru_cache(maxsize=1)
def _client():
    settings = get_settings()
    if not is_configured():
        raise RuntimeError("Private reference storage is not configured")
    return boto3.client(
        "s3",
        endpoint_url=settings.reference_storage_endpoint,
        region_name=settings.reference_storage_region,
        aws_access_key_id=settings.reference_storage_access_key_id,
        aws_secret_access_key=settings.reference_storage_secret_access_key,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 4, "mode": "standard"},
            connect_timeout=8,
            read_timeout=30,
        ),
    )


def _bucket() -> str:
    settings = get_settings()
    if not settings.reference_storage_bucket:
        raise RuntimeError("Private reference storage bucket is not configured")
    return settings.reference_storage_bucket


def build_reference_object_key(
    reference_key: str, digest: str, extension: str, version_id: str | None = None
) -> str:
    """Build a unique, traversal-safe key for one uploaded reference-image version."""
    normalized_id = str(UUID(reference_key))
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Invalid SHA-256 digest")
    suffix = extension.lower()
    if suffix not in {".jpg", ".png", ".webp"}:
        raise ValueError("Unsupported reference image extension")
    version = version_id or uuid4().hex
    if not re.fullmatch(r"[0-9a-fA-F]{32}", version):
        raise ValueError("Invalid object version identifier")
    return f"references/{normalized_id}/{digest.lower()}-{version.lower()}{suffix}"


def upload_reference_object(object_key: str, content: bytes, content_type: str) -> None:
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError("Unsupported reference image content type")
    _client().put_object(
        Bucket=_bucket(),
        Key=object_key,
        Body=content,
        ContentType=content_type,
        CacheControl="private, no-store",
        Metadata={"kind": "reference-image"},
    )


def download_reference_object(object_key: str) -> tuple[bytes, str]:
    response = _client().get_object(Bucket=_bucket(), Key=object_key)
    body = response["Body"]
    try:
        content = body.read()
    finally:
        body.close()
    return content, response.get("ContentType") or "application/octet-stream"


def delete_reference_object(object_key: str) -> None:
    _client().delete_object(Bucket=_bucket(), Key=object_key)



def build_preview_object_key(
    asset_id: int, digest: str, version_id: str | None = None
) -> str:
    """Build a unique opaque key for one recompressed Telegram preview version."""
    if not isinstance(asset_id, int) or asset_id <= 0:
        raise ValueError("Invalid asset ID")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Invalid SHA-256 digest")
    version = version_id or uuid4().hex
    if not re.fullmatch(r"[0-9a-fA-F]{32}", version):
        raise ValueError("Invalid object version identifier")
    return f"telegram-previews/{asset_id}/{digest.lower()}-{version.lower()}.jpg"


def upload_preview_object(object_key: str, content: bytes) -> None:
    if not content or len(content) > 256 * 1024:
        raise ValueError("Preview must be between 1 byte and 256 KiB")
    _client().put_object(
        Bucket=_bucket(),
        Key=object_key,
        Body=content,
        ContentType="image/jpeg",
        CacheControl="private, no-store",
        Metadata={"kind": "telegram-result-preview"},
    )


def download_preview_object(object_key: str) -> tuple[bytes, str]:
    response = _client().get_object(Bucket=_bucket(), Key=object_key)
    body = response["Body"]
    try:
        content = body.read(256 * 1024 + 1)
    finally:
        body.close()
    if len(content) > 256 * 1024:
        raise ValueError("Stored preview exceeds the allowed size")
    return content, response.get("ContentType") or "application/octet-stream"


def delete_preview_object(object_key: str) -> None:
    _client().delete_object(Bucket=_bucket(), Key=object_key)
