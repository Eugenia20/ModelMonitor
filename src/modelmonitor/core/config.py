"""Application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ModelMonitor"
    app_version: str = "0.1.0"

    environment: Literal[
        "development",
        "testing",
        "staging",
        "production",
    ] = "development"

    api_v1_prefix: str = "/api/v1"

    database_url: str
    test_database_url: str | None = None

    # Enterprise OIDC authentication configuration.
    oidc_issuer: str | None = None
    oidc_audience: str | None = None

    @model_validator(mode="after")
    def validate_oidc_configuration(self) -> "Settings":
        """Require OIDC configuration in deployed environments."""

        if self.environment in {"staging", "production"}:
            if not self.oidc_issuer or not self.oidc_audience:
                raise ValueError(
                    "OIDC issuer and audience must be configured "
                    "in staging and production."
                )

            if not self.oidc_issuer.startswith("https://"):
                raise ValueError(
                    "OIDC issuer must use HTTPS in staging and production."
                )

        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MODELMONITOR_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
