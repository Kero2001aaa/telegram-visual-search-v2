"""Pydantic request schemas shared by the FastAPI routers."""
from __future__ import annotations
import math
import re
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class UnlockBody(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_key: str = Field(min_length=3, max_length=100)
    model_revision: str = Field(min_length=1, max_length=120)
    preprocessing_key: str = Field(min_length=3, max_length=100)
    embedding_kind: Literal["global", "garment_crop", "region_crop"] = "global"
    crop_index: int = Field(default=-1, ge=-1, le=64)
    crop_label: str | None = Field(default=None, max_length=200)
    vector: list[float] = Field(min_length=512, max_length=512)
    is_l2_normalized: bool = True

    @field_validator("vector")
    @classmethod
    def validate_vector(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite numbers")
        norm = math.sqrt(sum(value * value for value in values))
        if not 0.98 <= norm <= 1.02:
            raise ValueError("Embedding must be L2-normalized (norm between 0.98 and 1.02)")
        return values

    @model_validator(mode="after")
    def validate_crop_identity(self):
        if not self.is_l2_normalized:
            raise ValueError("Only L2-normalized vectors are accepted")
        if self.embedding_kind == "global" and self.crop_index != -1:
            raise ValueError("Global embedding must use crop_index=-1")
        if self.embedding_kind != "global" and self.crop_index < 0:
            raise ValueError("Crop embedding requires a non-negative crop_index")
        return self


class IngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["reference", "telegram_message"]
    asset_key: str = Field(min_length=3, max_length=220)
    reference_key: str | None = Field(default=None, max_length=180)
    chat_id: int | None = None
    message_id: int | None = None
    chat_title: str | None = Field(default=None, max_length=512)
    message_date: datetime | None = None
    message_url: str | None = Field(default=None, max_length=2048)
    message_caption: str = Field(default="", max_length=4096)
    mime_type: str | None = Field(default=None, max_length=120)
    width: int | None = Field(default=None, gt=0, le=30000)
    height: int | None = Field(default=None, gt=0, le=30000)
    byte_size: int | None = Field(default=None, ge=0, le=100_000_000)
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    perceptual_hash: str | None = Field(default=None, max_length=100)
    annotation: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)
    # Fast or partial analysis may refresh the global embedding without replacing prior deep enrichment.
    preserve_existing_enrichment: bool = False
    embeddings: list[EmbeddingItem] = Field(min_length=1, max_length=12)

    @field_validator("message_url")
    @classmethod
    def validate_message_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme != "https" or parsed.hostname not in {"t.me", "telegram.me"}:
            raise ValueError("Telegram message URL must be an HTTPS t.me link")
        return value

    @model_validator(mode="after")
    def validate_source(self):
        if self.source_type == "reference":
            if self.preserve_existing_enrichment:
                raise ValueError("Enrichment preservation is only supported for Telegram message assets")
            if not self.reference_key or self.chat_id is not None or self.message_id is not None:
                raise ValueError("Reference assets require reference_key and no Telegram IDs")
        else:
            if self.reference_key is not None or self.chat_id is None or self.message_id is None:
                raise ValueError("Telegram assets require chat_id and message_id")
            if self.chat_id == 0 or self.message_id <= 0:
                raise ValueError("Invalid Telegram chat/message identifier")
            if not self.message_url:
                raise ValueError("Telegram asset requires a message URL")
        if not any(item.embedding_kind == "global" for item in self.embeddings):
            raise ValueError("At least one global image embedding is required")
        identities = [(item.model_key, item.model_revision, item.preprocessing_key,
                       item.embedding_kind, item.crop_index) for item in self.embeddings]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate embedding identity in one asset")
        return self


SEARCH_MODES = {
    "exact_visual_match", "same_outfit", "same_category", "similar_style",
    "same_color_palette", "same_cut_different_color", "garment_specific",
}


class ReferenceCompareBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)
    search_mode: str = Field(default="same_outfit", max_length=80)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_reference_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class ReferenceBlindReviewBody(ReferenceCompareBody):
    judgment_guideline_version: str = Field(
        default="fashion-relevance-v1", min_length=1, max_length=80
    )


class ReferenceCoverageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped


class ReferenceSearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)
    model_key: Literal[
        "fashionclip2_vision_512_v1",
        "moda_fashion_distilled_512d_v1",
    ] = "fashionclip2_vision_512_v1"
    search_mode: str = Field(default="same_outfit", max_length=80)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_reference_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class SearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_embedding: list[float] = Field(min_length=512, max_length=512)
    query_crop_embeddings: list[list[float]] = Field(default_factory=list, max_length=6)
    selected_chat_ids: list[int] = Field(min_length=1, max_length=200)
    model_key: str = Field(default="fashionclip2_vision_512_v1", max_length=100)
    model_revision: str = Field(default="main", max_length=120)
    preprocessing_key: str = Field(default="fashionclip224_center_v1", max_length=100)
    search_mode: str = Field(default="same_outfit", max_length=80)
    query_attributes: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("query_embedding")
    @classmethod
    def check_query_vector(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Query embedding contains non-finite values")
        norm = math.sqrt(sum(value * value for value in values))
        if not 0.98 <= norm <= 1.02:
            raise ValueError("Query embedding must be L2-normalized")
        return values

    @field_validator("query_crop_embeddings")
    @classmethod
    def check_crop_vectors(cls, vectors: list[list[float]]) -> list[list[float]]:
        for index, vector in enumerate(vectors):
            if len(vector) != 512:
                raise ValueError(f"Crop embedding {index} must have exactly 512 dimensions")
            if any(not math.isfinite(value) for value in vector):
                raise ValueError(f"Crop embedding {index} contains non-finite values")
            norm = math.sqrt(sum(value * value for value in vector))
            if not 0.98 <= norm <= 1.02:
                raise ValueError(f"Crop embedding {index} must be L2-normalized")
        return vectors

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class ReferenceAnalysisStatusBody(BaseModel):
    status: Literal["pending", "processing", "failed"]
    error: str | None = Field(default=None, max_length=1000)


class AnnotationBody(BaseModel):
    annotation: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)


class CreateJobBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="Visual search", min_length=1, max_length=160)
    search_mode: str = "same_outfit"
    selected_chat_ids: list[int] = Field(min_length=1, max_length=200)
    requested_since: datetime | None = None
    top_k: int = Field(default=60, ge=1, le=500)
    max_messages: int = Field(default=2000, ge=0, le=100000)
    analysis_depth: Literal["fast", "deep"] = "deep"

    @field_validator("search_mode")
    @classmethod
    def check_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class BatchIngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assets: list[IngestBody] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def unique_asset_keys(self):
        keys = [item.asset_key for item in self.assets]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate asset_key in ingest batch")
        if any(item.source_type != "telegram_message" for item in self.assets):
            raise ValueError("Batch ingest accepts Telegram message assets only")
        return self


class CheckpointBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chat_id: int
    chat_title: str = Field(default="", max_length=512)
    last_message_id: int | None = Field(default=None, ge=1)
    last_message_date: datetime | None = None
    scanned_count: int = Field(default=0, ge=0)
    image_count: int = Field(default=0, ge=0)
    indexed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    status: Literal["running", "paused", "completed", "failed"] = "running"


class JobStatusBody(BaseModel):
    status: Literal["queued", "paused", "completed", "failed", "cancelled"]


class HostRegistrationBody(BaseModel):
    token: str = Field(min_length=40, max_length=128)
    host_label: str = Field(default="Windows laptop", min_length=1, max_length=120)


class HostHeartbeatBody(BaseModel):
    active_job_id: UUID | None = None


class TelegramDialogItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    title: str = Field(min_length=1, max_length=512)
    kind: Literal["group", "channel"]
    username: str | None = Field(default=None, max_length=120)
    entityClass: str = Field(default="", max_length=120)

    @field_validator("id")
    @classmethod
    def nonzero_chat_id(cls, value: int) -> int:
        if value == 0:
            raise ValueError("Chat ID cannot be zero")
        return value


class TelegramDialogsBody(BaseModel):
    items: list[TelegramDialogItem] = Field(max_length=1000)

    @model_validator(mode="after")
    def unique_chat_ids(self):
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Telegram dialog IDs must be unique")
        return self


class EvaluationSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_key: str = Field(min_length=1, max_length=180)
    query_family_id: str = Field(min_length=1, max_length=180)
    search_mode: str
    min_score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    candidate_pool_candidate_ids: list[int] = Field(min_length=1, max_length=2000)
    review_candidate_order_ids: list[int] = Field(min_length=1, max_length=2000)
    fashionclip_retrieved_candidate_ids: list[int] = Field(max_length=2000)
    moda_retrieved_candidate_ids: list[int] = Field(max_length=2000)
    fashionclip_ranked_candidate_ids: list[int] = Field(max_length=1000)
    moda_ranked_candidate_ids: list[int] = Field(max_length=1000)
    fashionclip_model_revision: str = Field(min_length=1, max_length=80)
    fashionclip_preprocessing_key: str = Field(min_length=1, max_length=120)
    moda_model_revision: str = Field(min_length=40, max_length=40)
    moda_preprocessing_key: str = Field(min_length=1, max_length=120)
    judgment_guideline_version: str = Field(default="fashion-relevance-v1", min_length=1, max_length=80)

    @field_validator("search_mode")
    @classmethod
    def evaluation_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value

    @model_validator(mode="after")
    def validate_candidate_membership(self):
        pool = self.candidate_pool_candidate_ids
        if any(value <= 0 for value in pool) or len(pool) != len(set(pool)):
            raise ValueError("Candidate pool must contain unique positive asset IDs")
        pool_set = set(pool)
        if len(self.review_candidate_order_ids) != len(pool) or set(self.review_candidate_order_ids) != pool_set:
            raise ValueError("review_candidate_order_ids must be a permutation of the candidate pool")
        for field_name in (
            "fashionclip_retrieved_candidate_ids", "moda_retrieved_candidate_ids",
            "fashionclip_ranked_candidate_ids", "moda_ranked_candidate_ids",
        ):
            values = getattr(self, field_name)
            if any(value <= 0 for value in values) or len(values) != len(set(values)):
                raise ValueError(f"{field_name} must contain unique positive asset IDs")
            if not set(values).issubset(pool_set):
                raise ValueError(f"{field_name} contains candidates outside the common pool")
        if self.fashionclip_model_revision != "main" and not re.fullmatch(
            r"[a-fA-F0-9]{40}", self.fashionclip_model_revision
        ):
            raise ValueError("FashionCLIP revision must be an immutable SHA or legacy main")
        if not re.fullmatch(r"[a-fA-F0-9]{40}", self.moda_model_revision):
            raise ValueError("MODA revision must be an immutable SHA")
        return self


class FeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_key: str = Field(min_length=1, max_length=180)
    candidate_asset_id: int = Field(gt=0)
    rating: Literal["relevant", "somewhat_relevant", "irrelevant"]
    reason: str | None = Field(default=None, max_length=500)
    search_mode: str = "same_outfit"
    reviewer_id: str = Field(default="owner", min_length=1, max_length=80)
    review_session_id: UUID | None = None
    reviewed_candidate_order: int | None = Field(default=None, ge=0, le=2000)
    candidate_pool_sha256: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("search_mode")
    @classmethod
    def feedback_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value

    @field_validator("candidate_pool_sha256")
    @classmethod
    def valid_candidate_pool_digest(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", value):
            raise ValueError("candidate_pool_sha256 must be a SHA-256 hex digest")
        return value

__all__ = [
 "SEARCH_MODES","UnlockBody","EmbeddingItem","IngestBody","ReferenceCompareBody",
 "ReferenceCoverageBody","ReferenceSearchBody","SearchBody","ReferenceAnalysisStatusBody",
 "AnnotationBody","CreateJobBody","BatchIngestBody","CheckpointBody","JobStatusBody",
 "HostRegistrationBody","HostHeartbeatBody","TelegramDialogItem","TelegramDialogsBody",
 "EvaluationSessionBody","FeedbackBody","ReferenceBlindReviewBody",
]
