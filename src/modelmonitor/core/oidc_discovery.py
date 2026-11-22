"""Trusted OpenID Connect provider discovery."""

from typing import Any
from urllib.parse import urlsplit

import httpx


class OIDCDiscoveryError(Exception):
    """Raised when trusted provider metadata cannot be obtained."""


def _validate_https_url(url: str) -> None:
    """Require a well-formed HTTPS URL without embedded credentials."""

    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise OIDCDiscoveryError("Invalid provider URL.") from exc

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or parsed.query
        or port == 0
        or any(char.isspace() for char in url)
    ):
        raise OIDCDiscoveryError("Invalid HTTPS provider URL.")


async def discover_jwks_uri(issuer: str) -> str:
    """Discover a trusted JWKS endpoint for the configured issuer."""

    _validate_https_url(issuer)

    discovery_url = issuer.rstrip("/") + "/.well-known/openid-configuration"

    try:
        async with httpx.AsyncClient(
            timeout=5.0,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            response = await client.get(discovery_url)

            if response.status_code != 200:
                raise OIDCDiscoveryError(
                    "OIDC provider discovery returned an unexpected status."
                )

            metadata: Any = response.json()

    except (httpx.HTTPError, ValueError) as exc:
        raise OIDCDiscoveryError("Unable to retrieve OIDC provider metadata.") from exc

    if not isinstance(metadata, dict):
        raise OIDCDiscoveryError("Invalid OIDC provider metadata.")

    if metadata.get("issuer") != issuer:
        raise OIDCDiscoveryError("OIDC issuer mismatch.")

    jwks_uri = metadata.get("jwks_uri")

    if not isinstance(jwks_uri, str):
        raise OIDCDiscoveryError("Missing JWKS URI.")

    _validate_https_url(jwks_uri)

    return jwks_uri
