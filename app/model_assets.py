from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any, BinaryIO

REGISTRY_PATH = Path(__file__).resolve().parent.parent / "models" / "model_registry.json"
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_ONNX_BYTES = 1500 * 1024 * 1024
HTTP_TIMEOUT_SECONDS = 60


class ModelAssetUnavailable(RuntimeError):
    """The immutable model release or one of its assets is not published."""


class ModelAssetInvalid(RuntimeError):
    """The release manifest or its static metadata violates the registry contract."""


def _moda_distribution() -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    distribution = registry.get("moda_distribution")
    if not isinstance(distribution, dict):
        raise ModelAssetInvalid("MODA distribution is missing from the canonical model registry.")
    required = ("release_tag", "release_repository", "onnx_asset", "manifest_asset")
    if any(not isinstance(distribution.get(key), str) or not distribution[key] for key in required):
        raise ModelAssetInvalid("MODA release metadata is incomplete.")
    return distribution


def _release_asset_url(asset_name: str) -> str:
    distribution = _moda_distribution()
    if asset_name not in {distribution["onnx_asset"], distribution["manifest_asset"]}:
        raise ModelAssetInvalid("The requested MODA asset is not in the pinned release allowlist.")
    owner_repo = distribution["release_repository"]
    tag = distribution["release_tag"]
    return f"https://github.com/{owner_repo}/releases/download/{tag}/{asset_name}"


def _open_release_asset(asset_name: str) -> BinaryIO:
    request = Request(
        _release_asset_url(asset_name),
        headers={
            "Accept": "application/octet-stream",
            "User-Agent": "Telegram-Visual-Search-Model-Loader/1.0",
        },
        method="GET",
    )
    try:
        return urlopen(request, timeout=HTTP_TIMEOUT_SECONDS)
    except HTTPError as error:
        if error.code in (404, 410):
            raise ModelAssetUnavailable(
                "The pinned MODA release is not published or its asset is unavailable. "
                "Run the MODA export-and-release workflow."
            ) from error
        raise ModelAssetUnavailable(f"GitHub model release returned HTTP {error.code}.") from error
    except URLError as error:
        raise ModelAssetUnavailable(f"Could not reach the pinned MODA release: {error.reason}") from error


def validate_moda_release_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ModelAssetInvalid("MODA release manifest must be a JSON object.")
    distribution = _moda_distribution()
    expected = {
        "model_key": "moda_fashion_distilled_512d_v1",
        "model_revision": distribution["source_weights_revision"],
        "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
        "onnx_file": distribution["onnx_asset"],
        "source_weights_sha256": "8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7",
        "schema_version": 1,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ModelAssetInvalid(f"MODA release manifest has an unexpected {key}.")
    onnx_bytes = manifest.get("onnx_bytes")
    if not isinstance(onnx_bytes, int) or isinstance(onnx_bytes, bool) or not 0 < onnx_bytes <= MAX_ONNX_BYTES:
        raise ModelAssetInvalid("MODA ONNX file size is missing or outside the allowed range.")
    if not isinstance(manifest.get("onnx_sha256"), str) or not re.fullmatch(
        r"[a-f0-9]{64}", manifest["onnx_sha256"], flags=re.IGNORECASE
    ):
        raise ModelAssetInvalid("MODA ONNX SHA-256 is missing or invalid.")
    input_meta = manifest.get("input") or {}
    output_meta = manifest.get("output") or {}
    if input_meta.get("name") != "pixel_values" or input_meta.get("shape") != [None, 3, 224, 224]:
        raise ModelAssetInvalid("MODA input contract differs from the pinned registry.")
    if manifest.get("source_repository") != "HopitAI/moda-fashion-distilled-512d":
        raise ModelAssetInvalid("MODA source repository differs from the pinned registry.")
    if input_meta.get("layout") != "NCHW" or input_meta.get("dtype") != "float32" or input_meta.get("range") != [-1, 1]:
        raise ModelAssetInvalid("MODA input tensor format differs from the pinned registry.")
    if (
        input_meta.get("rgb") is not True
        or input_meta.get("resize") != "squash"
        or input_meta.get("interpolation") != "bicubic"
        or input_meta.get("rescale") != 1 / 255
        or input_meta.get("mean") != [0.5, 0.5, 0.5]
        or input_meta.get("std") != [0.5, 0.5, 0.5]
    ):
        raise ModelAssetInvalid("MODA preprocessing metadata differs from the pinned browser contract.")
    if output_meta.get("name") != "image_embeds" or output_meta.get("shape") != [None, 512] or output_meta.get("normalization") != "L2":
        raise ModelAssetInvalid("MODA output contract differs from the pinned registry.")
    if manifest.get("license") != "MIT":
        raise ModelAssetInvalid("The upstream MODA license metadata is missing.")
    return manifest


def fetch_moda_release_manifest() -> dict[str, Any]:
    distribution = _moda_distribution()
    with _open_release_asset(distribution["manifest_asset"]) as response:
        raw = response.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ModelAssetInvalid("MODA release manifest exceeds the 1MB limit.")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelAssetInvalid("MODA release manifest is not valid UTF-8 JSON.") from error
    return validate_moda_release_manifest(manifest)


def open_moda_release_onnx() -> tuple[BinaryIO, int | None]:
    distribution = _moda_distribution()
    response = _open_release_asset(distribution["onnx_asset"])
    header = response.headers.get("Content-Length")
    try:
        content_length = int(header) if header is not None else None
    except (TypeError, ValueError):
        response.close()
        raise ModelAssetInvalid("GitHub returned an invalid MODA Content-Length header.")
    if content_length is not None and not 0 < content_length <= MAX_ONNX_BYTES:
        response.close()
        raise ModelAssetInvalid("The published MODA ONNX size is outside the allowed range.")
    return response, content_length
