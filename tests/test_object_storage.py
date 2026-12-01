import pytest

from app.object_storage import build_reference_object_key


def test_reference_object_key_uses_uuid_digest_and_supported_extension():
    key = build_reference_object_key(
        "123e4567-e89b-12d3-a456-426614174000", "a" * 64, ".JPG", "c" * 32
    )
    assert key == "references/123e4567-e89b-12d3-a456-426614174000/" + "a" * 64 + "-" + "c" * 32 + ".jpg"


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
    assert build_preview_object_key(17, "b" * 64, "d" * 32) == "telegram-previews/17/" + "b" * 64 + "-" + "d" * 32 + ".jpg"


@pytest.mark.parametrize("asset_id,digest", [(0, "b" * 64), (-1, "b" * 64), (17, "bad")])
def test_preview_object_key_rejects_invalid_values(asset_id, digest):
    from app.object_storage import build_preview_object_key
    with pytest.raises(ValueError):
        build_preview_object_key(asset_id, digest)


def test_object_keys_generate_distinct_versions_for_same_content():
    from app.object_storage import build_preview_object_key, build_reference_object_key

    reference_id = "123e4567-e89b-12d3-a456-426614174000"
    reference_a = build_reference_object_key(reference_id, "a" * 64, ".jpg")
    reference_b = build_reference_object_key(reference_id, "a" * 64, ".jpg")
    preview_a = build_preview_object_key(17, "b" * 64)
    preview_b = build_preview_object_key(17, "b" * 64)

    assert reference_a != reference_b
    assert preview_a != preview_b
