"""HTTP integration tests for numerical drift monitoring."""

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.organization import Organization
from tests.test_numerical_drift_integration import (
    REFERENCE_SAMPLES,
    insert_predictions,
    register_reference,
)

# Reuse the existing database fixture for these API tests.
pytest_plugins = ("tests.test_numerical_drift_integration",)


def drift_url(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> str:
    """Build the numerical drift API URL."""

    return (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/numerical-drift"
    )


@pytest.mark.asyncio
async def test_numerical_drift_endpoint_returns_report(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    """The API should return drift metrics from stored predictions."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        REFERENCE_SAMPLES,
    )

    response = await client.get(drift_url(test_organization.id, model_id, version_id))

    assert response.status_code == 200

    report = response.json()

    assert report["organization_id"] == str(test_organization.id)
    assert report["model_id"] == str(model_id)
    assert report["version_id"] == str(version_id)
    assert report["reference_revision"] == 1
    assert report["event_count"] == 4
    assert report["features"]["temperature"]["psi"] == pytest.approx(0.0)
    assert report["features"]["pressure"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_numerical_drift_endpoint_requires_reference(
    client: AsyncClient,
    test_organization: Organization,
    drift_model,
) -> None:
    """A model without a reference baseline should return HTTP 404."""

    model_id, version_id = drift_model

    response = await client.get(drift_url(test_organization.id, model_id, version_id))

    assert response.status_code == 404
    assert "No reference dataset" in response.json()["detail"]


@pytest.mark.asyncio
async def test_numerical_drift_endpoint_rejects_wrong_organization(
    client: AsyncClient,
    drift_model,
) -> None:
    """A different organization must not access the model's drift data."""

    model_id, version_id = drift_model

    response = await client.get(drift_url(uuid.uuid4(), model_id, version_id))

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_numerical_drift_endpoint_rejects_invalid_pagination(
    client: AsyncClient,
    test_organization: Organization,
    drift_model,
) -> None:
    """Invalid pagination parameters should return HTTP 422."""

    model_id, version_id = drift_model
    url = drift_url(test_organization.id, model_id, version_id)

    for params in (
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
    ):
        response = await client.get(url, params=params)
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_numerical_drift_endpoint_handles_empty_events(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    """No prediction events should produce null PSI values."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    response = await client.get(drift_url(test_organization.id, model_id, version_id))

    assert response.status_code == 200

    report = response.json()

    assert report["event_count"] == 0
    assert report["features"]["temperature"]["psi"] is None
    assert report["features"]["pressure"]["psi"] is None
