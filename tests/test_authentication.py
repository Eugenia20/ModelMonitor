"""Tests for the FastAPI OIDC authentication dependency."""

from typing import Annotated
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from modelmonitor.core.authentication import (
    AuthenticatedIdentity,
    get_current_identity,
)
from modelmonitor.core.config import Settings, get_settings
from modelmonitor.core.oidc_discovery import OIDCDiscoveryError
from modelmonitor.core.token_verifier import TokenVerificationError


@pytest.fixture
def auth_app():
    """Create an isolated FastAPI application for authentication tests."""

    app = FastAPI()

    @app.get("/protected")
    async def protected(
        identity: Annotated[
            AuthenticatedIdentity,
            Depends(get_current_identity),
        ],
    ):
        return {
            "issuer": identity.issuer,
            "subject": identity.subject,
        }

    yield app

    app.dependency_overrides.clear()


@pytest.fixture
def configured_settings():
    """Provide testing settings with OIDC configured."""

    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://localhost/test",
        environment="testing",
        oidc_issuer="https://identity.example.com/",
        oidc_audience="modelmonitor-api",
    )


@pytest.fixture
def mock_verifier(monkeypatch):
    """Replace the real JWT verifier with a mock."""

    verifier = Mock()
    verifier.verify_async = AsyncMock()

    monkeypatch.setattr(
        "modelmonitor.core.authentication.get_token_verifier",
        Mock(return_value=verifier),
    )

    return verifier


@pytest.fixture
def mock_discovery(monkeypatch):
    """Replace network-based OIDC discovery with a mock."""

    discovery = AsyncMock(return_value="https://identity.example.com/keys")

    monkeypatch.setattr(
        "modelmonitor.core.authentication.get_discovered_jwks_uri",
        discovery,
    )

    return discovery


@pytest.mark.asyncio
async def test_valid_bearer_token(
    auth_app,
    configured_settings,
    mock_verifier,
    mock_discovery,
):
    """A valid bearer token should authenticate successfully."""

    auth_app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_verifier.verify_async.return_value = {
        "iss": "https://identity.example.com/",
        "sub": "enterprise-user-123",
    }

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer valid-token"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "issuer": "https://identity.example.com/",
        "subject": "enterprise-user-123",
    }

    mock_discovery.assert_awaited_once_with("https://identity.example.com/")

    mock_verifier.verify_async.assert_awaited_once_with("valid-token")


@pytest.mark.asyncio
async def test_missing_token_returns_401(auth_app):
    """Requests without bearer credentials should be rejected."""

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get("/protected")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_invalid_token_returns_401(
    auth_app,
    configured_settings,
    mock_verifier,
    mock_discovery,
):
    """Invalid JWTs should be rejected."""

    auth_app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_verifier.verify_async.side_effect = TokenVerificationError("Invalid token")

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer invalid-token"},
        )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_missing_oidc_configuration_returns_503(auth_app):
    """Missing OIDC configuration should fail closed."""

    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://localhost/test",
        environment="testing",
        oidc_issuer=None,
        oidc_audience=None,
    )

    auth_app.dependency_overrides[get_settings] = lambda: settings

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer some-token"},
        )

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_missing_subject_returns_401(
    auth_app,
    configured_settings,
    mock_verifier,
    mock_discovery,
):
    """Tokens without a valid subject should be rejected."""

    auth_app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_verifier.verify_async.return_value = {
        "iss": "https://identity.example.com/",
    }

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer some-token"},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_wrong_issuer_returns_401(
    auth_app,
    configured_settings,
    mock_verifier,
    mock_discovery,
):
    """Tokens with an unexpected issuer should be rejected."""

    auth_app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_verifier.verify_async.return_value = {
        "iss": "https://untrusted.example.com/",
        "sub": "enterprise-user-123",
    }

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer some-token"},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_non_bearer_scheme_returns_401(auth_app):
    """Non-Bearer authorization schemes should be rejected."""

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Basic abc123"},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_discovery_failure_returns_401(
    auth_app,
    configured_settings,
    mock_discovery,
):
    """Failed provider discovery should reject authentication."""

    auth_app.dependency_overrides[get_settings] = lambda: configured_settings

    mock_discovery.side_effect = OIDCDiscoveryError("Provider unavailable")

    async with AsyncClient(
        transport=ASGITransport(app=auth_app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers={"Authorization": "Bearer some-token"},
        )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_discovery_cache(monkeypatch):
    """Repeated discovery for the same issuer should use the cache."""

    from modelmonitor.core.authentication import (
        _discovered_jwks,
        get_discovered_jwks_uri,
    )

    _discovered_jwks.clear()

    discovery = AsyncMock(return_value="https://identity.example.com/keys")

    monkeypatch.setattr(
        "modelmonitor.core.authentication.discover_jwks_uri",
        discovery,
    )

    try:
        first = await get_discovered_jwks_uri("https://identity.example.com/")

        second = await get_discovered_jwks_uri("https://identity.example.com/")

        assert first == second
        assert first == "https://identity.example.com/keys"
        assert discovery.await_count == 1

    finally:
        _discovered_jwks.clear()
