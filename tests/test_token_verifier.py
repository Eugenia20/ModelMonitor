"""Security tests for OIDC JWT verification."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError

from modelmonitor.core.token_verifier import (
    OIDCTokenVerifier,
    TokenVerificationError,
)

ISSUER = "https://identity.example.com/"
AUDIENCE = "modelmonitor-api"
JWKS_URL = "https://identity.example.com/keys"


@pytest.fixture
def private_key():
    return rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )


@pytest.fixture
def verifier(private_key):
    instance = OIDCTokenVerifier(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_url=JWKS_URL,
    )

    # Supply a trusted test public key without network access.
    instance.jwks_client.get_signing_key_from_jwt = Mock(
        return_value=Mock(key=private_key.public_key())
    )

    return instance


def make_token(private_key, **overrides):
    now = datetime.now(UTC)

    claims = {
        "sub": "enterprise-user-123",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": now + timedelta(minutes=10),
    }

    claims.update(overrides)

    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )


def test_valid_token(verifier, private_key):
    token = make_token(private_key)

    claims = verifier.verify(token)

    assert claims["sub"] == "enterprise-user-123"
    assert claims["iss"] == ISSUER
    assert claims["aud"] == AUDIENCE


def test_expired_token_is_rejected(verifier, private_key):
    token = make_token(
        private_key,
        exp=datetime.now(UTC) - timedelta(minutes=1),
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_wrong_audience_is_rejected(verifier, private_key):
    token = make_token(
        private_key,
        aud="another-api",
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_wrong_issuer_is_rejected(verifier, private_key):
    token = make_token(
        private_key,
        iss="https://untrusted.example.com/",
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_invalid_signature_is_rejected(verifier):
    other_private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    token = make_token(other_private_key)

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_unsupported_algorithm_is_rejected(verifier):
    now = datetime.now(UTC)

    token = jwt.encode(
        {
            "sub": "enterprise-user-123",
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": now,
            "exp": now + timedelta(minutes=10),
        },
        "untrusted-secret-for-testing-only-32-bytes",
        algorithm="HS256",
        headers={"kid": "test-key"},
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_missing_token_is_rejected(verifier):
    with pytest.raises(TokenVerificationError):
        verifier.verify("")


def test_missing_subject_is_rejected(verifier, private_key):
    token = make_token(private_key)
    claims = jwt.decode(
        token,
        options={"verify_signature": False},
        algorithms=["RS256"],
    )
    del claims["sub"]

    token = jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_insecure_issuer_is_rejected():
    with pytest.raises(ValueError):
        OIDCTokenVerifier(
            issuer="http://identity.example.com/",
            audience=AUDIENCE,
            jwks_url=JWKS_URL,
        )


def test_insecure_jwks_url_is_rejected():
    with pytest.raises(ValueError):
        OIDCTokenVerifier(
            issuer=ISSUER,
            audience=AUDIENCE,
            jwks_url="http://identity.example.com/keys",
        )


def test_jwks_connection_failure_is_rejected(verifier, private_key):
    token = make_token(private_key)

    verifier.jwks_client.get_signing_key_from_jwt.side_effect = (
        PyJWKClientConnectionError("JWKS unavailable")
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_jwks_timeout_is_rejected(verifier, private_key):
    token = make_token(private_key)

    verifier.jwks_client.get_signing_key_from_jwt.side_effect = TimeoutError(
        "JWKS request timed out"
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_unknown_signing_key_is_rejected(verifier, private_key):
    token = make_token(private_key)

    verifier.jwks_client.get_signing_key_from_jwt.side_effect = PyJWKClientError(
        "Unable to find a signing key"
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_malformed_token_is_rejected(verifier):
    with pytest.raises(TokenVerificationError):
        verifier.verify("not.a.valid.jwt")


def test_malformed_jwks_is_rejected(verifier, private_key):
    token = make_token(private_key)

    verifier.jwks_client.get_signing_key_from_jwt.side_effect = PyJWKClientError(
        "Invalid JWKS"
    )

    with pytest.raises(TokenVerificationError):
        verifier.verify(token)


def test_jwks_signing_key_rotation(private_key):
    """A new key ID triggers retrieval of updated signing keys."""

    replacement_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    def jwks_for(key, kid):
        public_jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
        public_jwk["kid"] = kid
        public_jwk["alg"] = "RS256"
        public_jwk["use"] = "sig"

        return {"keys": [public_jwk]}

    instance = OIDCTokenVerifier(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_url=JWKS_URL,
    )

    instance.jwks_client.fetch_data = Mock(
        side_effect=[
            jwks_for(private_key, "old-key"),
            jwks_for(replacement_key, "new-key"),
        ]
    )

    old_token = jwt.encode(
        {
            "sub": "enterprise-user-123",
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=10),
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "old-key"},
    )

    new_token = jwt.encode(
        {
            "sub": "enterprise-user-123",
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=10),
        },
        replacement_key,
        algorithm="RS256",
        headers={"kid": "new-key"},
    )

    assert instance.verify(old_token)["sub"] == "enterprise-user-123"
    assert instance.verify(new_token)["sub"] == "enterprise-user-123"
    assert instance.jwks_client.fetch_data.call_count == 2


@pytest.mark.asyncio
async def test_async_token_verification(verifier, private_key):
    token = make_token(private_key)

    claims = await verifier.verify_async(token)

    assert claims["sub"] == "enterprise-user-123"
