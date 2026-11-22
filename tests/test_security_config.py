"""Tests for enterprise authentication configuration."""

import pytest
from pydantic import ValidationError

from modelmonitor.core.config import Settings


@pytest.mark.parametrize(
    "environment",
    ["development", "testing"],
)
def test_local_environments_allow_unconfigured_oidc(environment):
    """Local environments may initialize before OIDC is configured."""

    settings = Settings(
        _env_file=None,
        environment=environment,
        database_url="postgresql+asyncpg://localhost/modelmonitor",
        oidc_issuer=None,
        oidc_audience=None,
    )

    assert settings.oidc_issuer is None
    assert settings.oidc_audience is None


@pytest.mark.parametrize(
    "environment",
    ["staging", "production"],
)
def test_deployed_environments_require_oidc(environment):
    """Deployed environments must reject missing OIDC configuration."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment=environment,
            database_url="postgresql+asyncpg://localhost/modelmonitor",
            oidc_issuer=None,
            oidc_audience=None,
        )


def test_production_accepts_valid_oidc_configuration():
    """Production accepts a configured HTTPS OIDC issuer."""

    settings = Settings(
        _env_file=None,
        environment="production",
        database_url="postgresql+asyncpg://localhost/modelmonitor",
        oidc_issuer="https://identity.example.com/",
        oidc_audience="modelmonitor-api",
    )

    assert settings.oidc_issuer == "https://identity.example.com/"
    assert settings.oidc_audience == "modelmonitor-api"


def test_production_rejects_insecure_oidc_issuer():
    """Production must reject an HTTP issuer."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="production",
            database_url="postgresql+asyncpg://localhost/modelmonitor",
            oidc_issuer="http://identity.example.com/",
            oidc_audience="modelmonitor-api",
        )
