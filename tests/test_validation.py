import math
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from app.main import app, BatchIngestBody, EmbeddingItem, IngestBody, SearchBody


def unit_vector():
    values = [0.0] * 512
    values[0] = 1.0
    return values


def test_search_body_accepts_normalized_global_and_crop_vectors():
    body = SearchBody(
        query_embedding=unit_vector(),
        query_crop_embeddings=[unit_vector(), unit_vector()],
        selected_chat_ids=[-1001234567890, -1001234567890],
    )
    assert len(body.query_crop_embeddings) == 2
    assert body.selected_chat_ids == [-1001234567890]


def test_search_body_rejects_bad_crop_dimensions_and_nan():
    with pytest.raises(ValidationError):
        SearchBody(query_embedding=unit_vector(), query_crop_embeddings=[[1.0] * 511], selected_chat_ids=[-100123])
    bad = unit_vector(); bad[3] = math.nan
    with pytest.raises(ValidationError):
        SearchBody(query_embedding=unit_vector(), query_crop_embeddings=[bad], selected_chat_ids=[-100123])


def test_embedding_item_rejects_non_unit_vector_and_duplicate_source_shape():
    with pytest.raises(ValidationError):
        EmbeddingItem(model_key="fashionclip2", model_revision="main", preprocessing_key="v1", vector=[0.0] * 512)
    with pytest.raises(ValidationError):
        EmbeddingItem(model_key="fashionclip2", model_revision="main", preprocessing_key="v1", embedding_kind="region_crop", vector=unit_vector(), crop_index=-1)


def test_ingest_requires_one_global_vector_and_source_ids():
    base = dict(model_key="fashionclip2_vision_512_v1", model_revision="main", preprocessing_key="fashionclip224_center_v1", vector=unit_vector())
    with pytest.raises(ValidationError):
        IngestBody(source_type="telegram_message", asset_key="tg:1:2", chat_id=-100123, message_id=2, message_url="https://t.me/c/123/2", embeddings=[])
    with pytest.raises(ValidationError):
        IngestBody(source_type="reference", asset_key="ref:one", reference_key="one", embeddings=[{**base, "embedding_kind":"region_crop", "crop_index":0}])


def test_health_endpoint_is_available_without_database_driver_or_database():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "database_connected" not in response.json()
    assert response.json()["ok"] is True


def test_private_api_routes_require_access_cookie():
    client = TestClient(app)
    response = client.get("/api/state")
    assert response.status_code == 401


def test_embedding_item_rejects_false_normalization_flag():
    with pytest.raises(ValidationError):
        EmbeddingItem(
            model_key="fashionclip2", model_revision="main", preprocessing_key="v1",
            vector=unit_vector(), is_l2_normalized=False,
        )


def test_telegram_asset_rejects_non_telegram_message_url():
    base = dict(
        model_key="fashionclip2_vision_512_v1", model_revision="main",
        preprocessing_key="fashionclip224_center_v1", vector=unit_vector(),
    )
    with pytest.raises(ValidationError):
        IngestBody(
            source_type="telegram_message", asset_key="tg:-100123:2",
            chat_id=-100123, message_id=2, message_url="javascript:alert(1)",
            embeddings=[base],
        )


def test_models_endpoint_reports_upstream_model_and_custom_training_gate():
    client = TestClient(app)
    response = client.get("/api/models")
    assert response.status_code == 200
    body = response.json()
    assert body["embedding"]["dimensions"] == 512
    assert body["custom_finetuning"]["status"] == "NOT_TRAINED"


def valid_ingest(asset_key="tg:-100123:2"):
    base = {
        "model_key": "fashionclip2_vision_512_v1",
        "model_revision": "main",
        "preprocessing_key": "fashionclip224_center_v1",
        "vector": unit_vector(),
    }
    return IngestBody(
        source_type="telegram_message",
        asset_key=asset_key,
        chat_id=-100123,
        message_id=int(asset_key.rsplit(":", 1)[-1]),
        message_url=f"https://t.me/c/123/{asset_key.rsplit(':', 1)[-1]}",
        embeddings=[base],
    )


def test_partial_enrichment_preservation_is_allowed_only_for_telegram_assets():
    message = valid_ingest("tg:-100123:77").model_dump()
    message["preserve_existing_enrichment"] = True
    assert IngestBody(**message).preserve_existing_enrichment is True

    reference = IngestBody.model_construct(
        source_type="reference",
        asset_key="ref:123e4567-e89b-12d3-a456-426614174000",
        reference_key="123e4567-e89b-12d3-a456-426614174000",
        preserve_existing_enrichment=True,
        embeddings=[EmbeddingItem(
            model_key="fashionclip2_vision_512_v1",
            model_revision="main",
            preprocessing_key="fashionclip224_center_v1",
            vector=unit_vector(),
        )],
    )
    with pytest.raises(ValidationError):
        IngestBody.model_validate(reference.model_dump())


def test_batch_ingest_rejects_duplicates_and_non_telegram_assets():
    from app.main import BatchIngestBody

    with pytest.raises(ValidationError):
        BatchIngestBody(assets=[valid_ingest(), valid_ingest()])

    reference = IngestBody(
        source_type="reference",
        asset_key="ref:one",
        reference_key="one",
        embeddings=[{
            "model_key": "fashionclip2_vision_512_v1",
            "model_revision": "main",
            "preprocessing_key": "fashionclip224_center_v1",
            "vector": unit_vector(),
        }],
    )
    with pytest.raises(ValidationError):
        BatchIngestBody(assets=[reference])


def test_batch_ingest_accepts_at_most_thirty_unique_messages():
    from app.main import BatchIngestBody

    assets = [valid_ingest(f"tg:-100123:{index}") for index in range(1, 31)]
    assert len(BatchIngestBody(assets=assets).assets) == 30
    with pytest.raises(ValidationError):
        BatchIngestBody(assets=assets + [valid_ingest("tg:-100123:31")])


def test_batch_ingest_rejects_runtime_only_embedding_fields():
    clean = valid_ingest("tg:-100123:88").model_dump()
    accepted = BatchIngestBody(assets=[clean])
    assert len(accepted.assets) == 1

    fashionclip_with_runtime_metadata = valid_ingest("tg:-100123:89").model_dump()
    fashionclip_with_runtime_metadata["embeddings"][0]["execution_provider"] = "webgpu"
    with pytest.raises(ValidationError):
        BatchIngestBody(assets=[fashionclip_with_runtime_metadata])

    moda_with_runtime_metadata = valid_ingest("tg:-100123:90").model_dump()
    moda = {
        "model_key": "moda_fashion_distilled_512d_v1",
        "model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
        "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
        "embedding_kind": "global",
        "crop_index": -1,
        "crop_label": None,
        "vector": unit_vector(),
        "is_l2_normalized": True,
        "execution_provider": "webgpu",
        "bytes": 4096,
    }
    moda_with_runtime_metadata["embeddings"].append(moda)
    with pytest.raises(ValidationError):
        BatchIngestBody(assets=[moda_with_runtime_metadata])


def test_ready_endpoint_fails_closed_when_database_is_unavailable():
    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 503



def test_reference_search_body_accepts_empty_scope_and_deduplicates_chat_ids():
    from app.main import ReferenceSearchBody

    assert ReferenceSearchBody().selected_chat_ids == []
    scoped = ReferenceSearchBody(selected_chat_ids=[-100123, -100123])
    assert scoped.selected_chat_ids == [-100123]


def test_reference_search_body_rejects_zero_chat_id_and_unknown_payload_fields():
    from app.main import ReferenceSearchBody

    with pytest.raises(ValidationError):
        ReferenceSearchBody(selected_chat_ids=[0])
    with pytest.raises(ValidationError):
        ReferenceSearchBody(query_embedding=unit_vector())

def test_reference_search_body_accepts_only_registered_embedding_models():
    from app.main import ReferenceSearchBody

    moda = ReferenceSearchBody(model_key="moda_fashion_distilled_512d_v1")
    fallback = ReferenceSearchBody()
    assert moda.model_key == "moda_fashion_distilled_512d_v1"
    assert fallback.model_key == "fashionclip2_vision_512_v1"

    with pytest.raises(ValidationError):
        ReferenceSearchBody(model_key="unregistered_model")


def test_models_endpoint_lists_separate_modas_search_profile():
    client = TestClient(app)
    response = client.get("/api/models")
    assert response.status_code == 200
    profiles = {item["key"]: item for item in response.json()["embedding_models"]}
    fashionclip = profiles["fashionclip2_vision_512_v1"]
    assert fashionclip["role"] == "fallback"
    assert fashionclip["revision_strategy"] == "immutable_huggingface_commit_sha_at_download"
    assert fashionclip["legacy_revision"] == "main"
    assert response.json()["embedding"]["revision_strategy"] == "immutable_huggingface_commit_sha_at_download"
    moda = profiles["moda_fashion_distilled_512d_v1"]
    assert moda["dimensions"] == 512
    assert moda["preprocessing_key"] == "moda_siglip224_squash_bicubic_v1"
    assert moda["local_onnx_import_required"] is True




def test_create_job_accepts_worker_options_and_rejects_invalid_analysis_depth():
    from app.main import CreateJobBody

    body = CreateJobBody(selected_chat_ids=[-100123], max_messages=0, analysis_depth="fast")
    assert body.max_messages == 0
    assert body.analysis_depth == "fast"
    with pytest.raises(ValidationError):
        CreateJobBody(selected_chat_ids=[-100123], analysis_depth="local-only")


def test_host_registration_body_validates_token_length():
    from app.main import HostRegistrationBody

    body = HostRegistrationBody(token="x" * 48)
    assert body.host_label == "Windows laptop"
    with pytest.raises(ValidationError):
        HostRegistrationBody(token="short")


def test_telegram_dialog_sync_rejects_zero_and_duplicate_ids():
    from app.main import TelegramDialogItem, TelegramDialogsBody

    with pytest.raises(ValidationError):
        TelegramDialogItem(id=0, title="Invalid", kind="group")
    item = TelegramDialogItem(id=-100123, title="Group", kind="group")
    with pytest.raises(ValidationError):
        TelegramDialogsBody(items=[item, item])


def test_job_status_allows_requeue_for_mobile_resume():
    from app.main import JobStatusBody

    assert JobStatusBody(status="queued").status == "queued"


def test_model_asset_download_routes_require_the_app_access_cookie():
    client = TestClient(app)
    assert client.get("/api/models/moda/manifest").status_code == 401
    assert client.get("/api/models/moda/onnx").status_code == 401


def test_models_endpoint_exposes_pinned_analysis_revisions_and_unaccepted_moda_state():
    client = TestClient(app)
    response = client.get("/api/models")
    assert response.status_code == 200
    body = response.json()
    assert body["analysis"][0]["revision"] == "e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f"
    assert body["analysis"][1]["revision"] == "4649052661e53c7000355844105f8a1792088239"
    moda = next(item for item in body["embedding_models"] if item["key"] == "moda_fashion_distilled_512d_v1")
    assert moda["quality_accepted"] is False
    assert moda["activation_status"] == "experimental_not_quality_accepted"
    assert body["runtime_policy"]["preferred_execution_provider"] == "webgpu"
    assert body["runtime_policy"]["fallback_execution_provider"] == "wasm"
