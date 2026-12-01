import pytest

from app.object_storage import build_reference_object_key


def test_reference_object_key_uses_uuid_digest_and_supported_extension():
    key = build_reference_object_key(
        "123e4567-e89b-12d3-a456-426614174000", "a" * 64, ".JPG"
    )
    assert key.startswith("references/123e4567-e89b-12d3-a456-426614174000/" + "a" * 64 + "-")
    assert key.endswith(".jpg")
    assert len(key.rsplit("-", 1)[-1].split(".")[0]) == 32


@pytest.mark.parametrize(
    "reference_key,digest,extension",
    [
        ("../../etc/passwd", "a" * 64, ".jpg"),
        ("123e4567-e89b-12d3-a456-426614174000", "invalid", ".jpg"),
        ("123e4567-e89b-12d3-a456-426614174000", "a" * 64, ".svg"),
    ],
)
def test_reference_object_key_rejects_unsafe_identifiers(reference_key, digest, extension):
    with pytest.raises(ValueError):
        build_reference_object_key(reference_key, digest, extension)


def test_preview_object_key_uses_asset_id_and_sha256():
    from app.object_storage import build_preview_object_key
    first = build_preview_object_key(17, "b" * 64)
    second = build_preview_object_key(17, "b" * 64)
    assert first.startswith("telegram-previews/17/" + "b" * 64 + "-")
    assert first.endswith(".jpg")
    assert first != second


@pytest.mark.parametrize("asset_id,digest", [(0, "b" * 64), (-1, "b" * 64), (17, "bad")])
def test_preview_object_key_rejects_invalid_values(asset_id, digest):
    from app.object_storage import build_preview_object_key
    with pytest.raises(ValueError):
        build_preview_object_key(asset_id, digest)