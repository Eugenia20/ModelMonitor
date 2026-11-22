"""FastAPI authentication dependencies for enterprise OIDC."""

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from modelmonitor.core.config import Settings, get_settings
from modelmonitor.core.oidc_discovery import (
    OIDCDiscoveryError,
    discover_jwks_uri,
)
from modelmonitor.core.token_verifier import (
    OIDCTokenVerifier,
    TokenVerificationError,
)


@dataclass(frozen=True)
class AuthenticatedIdentity:
    """A verified external identity."""

    issuer: str
    subject: str


bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache
def get_token_verifier(
    issuer: str,
    audience: str,
    jwks_url: str,
) -> OIDCTokenVerifier:
    """Reuse the JWKS client and its signing-key cache."""
    return OIDCTokenVerifier(
        issuer=issuer,
        audience=audience,
        jwks_url=jwks_url,
    )


@lru_cache
def _discovery_lock() -> asyncio.Lock:
    return asyncio.Lock()


_discovered_jwks: dict[str, str] = {}


async def get_discovered_jwks_uri(issuer: str) -> str:
    """Discover once per issuer and reuse the trusted JWKS URI."""

    cached = _discovered_jwks.get(issuer)
    if cached is not None:
        return cached

    async with _discovery_lock():
        cached = _discovered_jwks.get(issuer)
        if cached is not None:
            return cached

        jwks_uri = await discover_jwks_uri(issuer)
        _discovered_jwks[issuer] = jwks_uri

        return jwks_uri


def unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_identity(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthenticatedIdentity:
    """Authenticate a request using a verified OIDC access token."""

    if credentials is None:
        raise unauthorized()

    if not settings.oidc_issuer or not settings.oidc_audience:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured.",
        )

    try:
        jwks_uri = await get_discovered_jwks_uri(settings.oidc_issuer)

        verifier = get_token_verifier(
            issuer=settings.oidc_issuer,
            audience=settings.oidc_audience,
            jwks_url=jwks_uri,
        )

        claims = await verifier.verify_async(credentials.credentials)

    except (OIDCDiscoveryError, TokenVerificationError) as exc:
        raise unauthorized() from exc

    subject = claims.get("sub")
    issuer = claims.get("iss")

    if not isinstance(subject, str) or not subject:
        raise unauthorized()

    if not isinstance(issuer, str) or issuer != settings.oidc_issuer:
        raise unauthorized()

    return AuthenticatedIdentity(
        issuer=issuer,
        subject=subject,
    )
