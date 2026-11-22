"""Tests for trusted OIDC provider discovery."""

from unittest.mock import patch

import httpx
import pytest

from modelmonitor.core.oidc_discovery import (
    OIDCDiscoveryError,
    discover_jwks_uri,
)

ISSUER = "https://identity.example.com/"
JWKS_URI = "https://identity.example.com/keys"


def mock_provider(
    metadata=None,
    status_code=200,
):
    """Build an isolated HTTP client for discovery tests."""

    if metadata is None:
        metadata = {
            "issuer": ISSUER,
            "jwks_uri": JWKS_URI,
        }

    def handler(request):
        return httpx.Response(
            status_code=status_code,
            json=metadata,
        )

    transport = httpx.MockTransport(handler)

    return httpx.AsyncClient(
        transport=transport,
        base_url=ISSUER,
    )


@pytest.mark.asyncio
async def test_valid_oidc_discovery():
    client = mock_provider()

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        result = await discover_jwks_uri(ISSUER)

    assert result == JWKS_URI


@pytest.mark.asyncio
async def test_issuer_mismatch_is_rejected():
    client = mock_provider(
        metadata={
            "issuer": "https://untrusted.example.com/",
            "jwks_uri": JWKS_URI,
        }
    )

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_missing_jwks_uri_is_rejected():
    client = mock_provider(metadata={"issuer": ISSUER})

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_insecure_jwks_uri_is_rejected():
    client = mock_provider(
        metadata={
            "issuer": ISSUER,
            "jwks_uri": "http://identity.example.com/keys",
        }
    )

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_insecure_issuer_is_rejected():
    with pytest.raises(OIDCDiscoveryError):
        await discover_jwks_uri("http://identity.example.com/")


@pytest.mark.asyncio
async def test_invalid_metadata_type_is_rejected():
    client = mock_provider(metadata=["not", "a", "dictionary"])

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_provider_http_error_is_rejected():
    client = mock_provider(status_code=503)

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_provider_timeout_is_rejected():
    def handler(request):
        raise httpx.ConnectTimeout("Provider timeout")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_redirect_is_rejected():
    client = mock_provider(status_code=302)

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_discovery_rejects_http_204():
    client = mock_provider(status_code=204)

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        with pytest.raises(OIDCDiscoveryError):
            await discover_jwks_uri(ISSUER)


@pytest.mark.asyncio
async def test_discovery_rejects_issuer_with_query():
    with pytest.raises(OIDCDiscoveryError):
        await discover_jwks_uri("https://identity.example.com/?redirect=untrusted")


@pytest.mark.asyncio
async def test_discovery_supports_issuer_with_path():
    issuer = "https://identity.example.com/tenant/example"

    def handler(request):
        assert str(request.url) == (issuer + "/.well-known/openid-configuration")

        return httpx.Response(
            200,
            json={
                "issuer": issuer,
                "jwks_uri": issuer + "/keys",
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with patch(
        "modelmonitor.core.oidc_discovery.httpx.AsyncClient",
        return_value=client,
    ):
        result = await discover_jwks_uri(issuer)

    assert result == issuer + "/keys"
