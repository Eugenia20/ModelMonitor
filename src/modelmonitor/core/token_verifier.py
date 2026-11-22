"""Verification of enterprise OIDC access tokens."""

import asyncio
from typing import Any

import jwt
from jwt import InvalidTokenError, PyJWKClient
from jwt.exceptions import PyJWKClientError


class TokenVerificationError(Exception):
    """Raised when an access token cannot be verified."""


class OIDCTokenVerifier:
    """Verify signed JWT access tokens against trusted JWKS keys."""

    def __init__(
        self,
        issuer: str,
        audience: str,
        jwks_url: str,
    ) -> None:
        if not issuer.startswith("https://"):
            raise ValueError("OIDC issuer must use HTTPS.")

        if not jwks_url.startswith("https://"):
            raise ValueError("JWKS URL must use HTTPS.")

        if not audience:
            raise ValueError("OIDC audience must not be empty.")

        self.issuer = issuer
        self.audience = audience

        self.jwks_client = PyJWKClient(
            jwks_url,
            cache_jwk_set=True,
            lifespan=300,
            timeout=5,
        )

    def verify(self, token: str) -> dict[str, Any]:
        """Verify a token synchronously, failing closed on errors."""

        if not token:
            raise TokenVerificationError("Missing access token.")

        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)

            claims: dict[str, Any] = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=self.audience,
                issuer=self.issuer,
                options={
                    "require": [
                        "exp",
                        "iat",
                        "iss",
                        "aud",
                        "sub",
                    ],
                },
            )

            return claims

        except (
            InvalidTokenError,
            PyJWKClientError,
            ValueError,
            OSError,
            TimeoutError,
        ) as exc:
            raise TokenVerificationError("Access token verification failed.") from exc

    async def verify_async(self, token: str) -> dict[str, Any]:
        """Verify without blocking the asynchronous event loop."""

        return await asyncio.to_thread(self.verify, token)
