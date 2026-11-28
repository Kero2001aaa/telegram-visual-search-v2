from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"
    # Empty defaults keep import/unit tests possible; startup rejects them in production.
    app_password: str = ""
    cookie_signing_key: str = ""
    database_url: str = ""
    reference_storage_endpoint: str = ""
    reference_storage_region: str = "eu-central-1"
    reference_storage_access_key_id: str = ""
    reference_storage_secret_access_key: str = ""
    reference_storage_bucket: str = "tvs-reference-images"
    cookie_name: str = "tvs_access"
    cookie_ttl_seconds: int = Field(default=12 * 60 * 60, ge=300, le=30 * 24 * 60 * 60)

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @model_validator(mode="after")
    def validate_production_secrets(self):
        if self.is_production:
            if len(self.app_password) < 16:
                raise ValueError("APP_PASSWORD must contain at least 16 characters in production")
            if len(self.cookie_signing_key) < 32:
                raise ValueError("COOKIE_SIGNING_KEY must contain at least 32 characters in production")
        elif bool(self.app_password) != bool(self.cookie_signing_key):
            raise ValueError("APP_PASSWORD and COOKIE_SIGNING_KEY must be configured together")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
