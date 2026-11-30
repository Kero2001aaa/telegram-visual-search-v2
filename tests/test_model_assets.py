import io

import pytest

from app import model_assets


def valid_manifest():
    return {
        "schema_version": 1,
        "model_key": "moda_fashion_distilled_512d_v1",
        "model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
        "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
        "source_repository": "HopitAI/moda-fashion-distilled-512d",
        "source_weights_sha256": "8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7",
        "onnx_file": "moda-fashion-512d.onnx",
        "onnx_sha256": "a" * 64,
        "onnx_bytes": 1024,
        "input": {
            "name": "pixel_values",
            "shape": [None, 3, 224, 224],
            "layout": "NCHW",
            "dtype": "float32",
            "range": [-1, 1],
            "rgb": True,
            "resize": "squash",
            "interpolation": "bicubic",
            "rescale": 1 / 255,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "output": {
            "name": "image_embeds",
            "shape": [None, 512],
            "normalization": "L2",
        },
        "license": "MIT",
    }


def test_pinned_moda_release_url_is_versioned_and_allowlisted():
    distribution = model_assets._moda_distribution()
    url = model_assets._release_asset_url(distribution["onnx_asset"])
    assert "/releases/download/moda-fashion-512d-onnx-v1.0.0/" in url
    assert url.endswith("/moda-fashion-512d.onnx")
    with pytest.raises(model_assets.ModelAssetInvalid):
        model_assets._release_asset_url("other-model.onnx")


def test_moda_release_manifest_accepts_exact_pinned_contract():
    manifest = valid_manifest()
    assert model_assets.validate_moda_release_manifest(manifest) is manifest


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_revision", "main"),
        ("preprocessing_key", "different-preprocessing"),
        ("onnx_file", "renamed.onnx"),
        ("source_weights_sha256", "0" * 64),
        ("onnx_sha256", "not-a-sha"),
        ("onnx_bytes", 0),
    ],
)
def test_moda_release_manifest_rejects_wrong_identity_or_integrity_metadata(field, value):
    manifest = valid_manifest()
    manifest[field] = value
    with pytest.raises(model_assets.ModelAssetInvalid):
        model_assets.validate_moda_release_manifest(manifest)


def test_moda_release_manifest_rejects_incompatible_tensor_shape():
    manifest = valid_manifest()
    manifest["input"]["shape"] = [None, 3, 256, 256]
    with pytest.raises(model_assets.ModelAssetInvalid):
        model_assets.validate_moda_release_manifest(manifest)


def test_onnx_release_stream_opens_only_a_bounded_asset(monkeypatch):
    class FakeResponse(io.BytesIO):
        headers = {"Content-Length": "1024"}

    fake = FakeResponse(b"x" * 1024)
    monkeypatch.setattr(model_assets, "_open_release_asset", lambda name: fake)
    stream, content_length = model_assets.open_moda_release_onnx()
    assert content_length == 1024
    assert stream.read() == b"x" * 1024


def test_onnx_release_stream_rejects_oversized_content_length(monkeypatch):
    class FakeResponse(io.BytesIO):
        headers = {"Content-Length": str(model_assets.MAX_ONNX_BYTES + 1)}

    fake = FakeResponse(b"")
    monkeypatch.setattr(model_assets, "_open_release_asset", lambda name: fake)
    with pytest.raises(model_assets.ModelAssetInvalid):
        model_assets.open_moda_release_onnx()
    assert fake.closed
