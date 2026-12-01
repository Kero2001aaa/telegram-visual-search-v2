import asyncio

import pytest

from app.database import assets


class FakeTransaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class FakeAcquire:
    def __init__(self, connection):
        self.connection = connection

    async def __aenter__(self):
        return self.connection

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class FakeConnection:
    def __init__(self, *, exhaust_after_first_window=False):
        self.crop_fetch_limits = []
        self.exhaust_after_first_window = exhaust_after_first_window

    def transaction(self):
        return FakeTransaction()

    async def execute(self, *_args):
        return "OK"

    async def fetch(self, query, *args):
        if "WITH nearest AS MATERIALIZED" not in query:
            return []

        fetch_limit = int(args[4])
        self.crop_fetch_limits.append(fetch_limit)
        if self.exhaust_after_first_window:
            asset_ids = range(1, 6)
            fetched_vector_count = fetch_limit - 1
        elif fetch_limit < 300:
            # Simulate one asset owning hundreds of nearest crop vectors.
            asset_ids = [1]
            fetched_vector_count = fetch_limit
        else:
            asset_ids = range(1, 21)
            fetched_vector_count = fetch_limit

        return [
            {
                "asset_id": asset_id,
                "asset_key": f"tg:-100:{asset_id}",
                "chat_id": -100,
                "message_id": asset_id,
                "chat_title": "Test chat",
                "message_date": None,
                "message_url": None,
                "message_caption": "",
                "mime_type": "image/jpeg",
                "sha256": f"{asset_id:064x}",
                "width": 320,
                "height": 480,
                "byte_size": 1024,
                "annotation_json": {},
                "attributes_json": {},
                "crop_similarity": 0.99 - asset_id / 1000,
                "cosine_similarity": 0.0,
                "fetched_vector_count": fetched_vector_count,
            }
            for asset_id in asset_ids
        ]


class FakePool:
    def __init__(self, connection):
        self.connection = connection

    def acquire(self):
        return FakeAcquire(self.connection)


def test_adaptive_crop_window_doubles_only_when_underfilled_and_is_bounded():
    assert assets._next_crop_vector_fetch_limit(
        100, fetched_vector_count=100, unique_asset_count=2, target_asset_count=20
    ) == 200
    assert assets._next_crop_vector_fetch_limit(
        6_000, fetched_vector_count=6_000, unique_asset_count=2,
        target_asset_count=20,
    ) == 12_000
    assert assets._next_crop_vector_fetch_limit(
        100, fetched_vector_count=100, unique_asset_count=20, target_asset_count=20
    ) is None
    assert assets._next_crop_vector_fetch_limit(
        100, fetched_vector_count=99, unique_asset_count=2, target_asset_count=20
    ) is None
    assert assets._next_crop_vector_fetch_limit(
        12_000, fetched_vector_count=12_000, unique_asset_count=2,
        target_asset_count=20,
    ) is None


@pytest.mark.parametrize(
    ("current_limit", "fetched_count", "unique_count", "target", "max_limit"),
    [
        (0, 0, 0, 10, 100),
        (10, -1, 0, 10, 100),
        (10, 10, 0, 0, 100),
        (10, 10, 0, 10, 0),
    ],
)
def test_adaptive_crop_window_rejects_invalid_limits(
    current_limit, fetched_count, unique_count, target, max_limit
):
    with pytest.raises(ValueError):
        assets._next_crop_vector_fetch_limit(
            current_limit,
            fetched_vector_count=fetched_count,
            unique_asset_count=unique_count,
            target_asset_count=target,
            max_limit=max_limit,
        )


def test_search_assets_expands_when_many_nearest_crops_belong_to_one_asset():
    connection = FakeConnection()
    result = asyncio.run(
        assets.search_assets(
            FakePool(connection),
            query_vector=[0.0] * 512,
            crop_vectors=[[1.0] + [0.0] * 511],
            chat_ids=[],
            model_key="fashionclip2_vision_512_v1",
            model_revision="main",
            preprocessing_key="fashionclip224_center_v1",
            candidate_limit=10,
        )
    )

    assert connection.crop_fetch_limits == [100, 200, 400]
    assert len(result) == 20
    assert {item["asset_id"] for item in result} == set(range(1, 21))
    assert all("fetched_vector_count" not in item for item in result)


def test_search_assets_stops_when_the_scope_has_no_more_crop_vectors():
    connection = FakeConnection(exhaust_after_first_window=True)
    result = asyncio.run(
        assets.search_assets(
            FakePool(connection),
            query_vector=[0.0] * 512,
            crop_vectors=[[1.0] + [0.0] * 511],
            chat_ids=[],
            model_key="fashionclip2_vision_512_v1",
            model_revision="main",
            preprocessing_key="fashionclip224_center_v1",
            candidate_limit=10,
        )
    )

    assert connection.crop_fetch_limits == [100]
    assert len(result) == 5
