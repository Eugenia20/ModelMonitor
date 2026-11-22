"""HTTP integration tests for categorical drift monitoring."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.organization import Organization
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


def categorical_drift_url(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> str:
    """Build the categorical drift API URL."""

    return (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/categorical-drift"
    )


@pytest.mark.asyncio
async def test_categorical_endpoint_returns_report(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    registration_model,
) -> None:
    """The API should return categorical metrics from stored events."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_categorical_events(
        test_session_factory,
        version_id,
        REFERENCE_SAMPLES,
    )

    response = await client.get(
        categorical_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200

    report = response.json()
    category = report["features"]["category"]

    assert report["organization_id"] == str(test_organization.id)
    assert report["model_id"] == str(model_id)
    assert report["version_id"] == str(version_id)
    assert report["reference_revision"] == 1
    assert report["event_count"] == 3
    assert category["psi"] == pytest.approx(0.0)
    assert category["current_counts"] == {"A": 2, "B": 1}
    assert category["unseen_categories"] == []


@pytest.mark.asyncio
async def test_categorical_endpoint_reports_unseen_categories(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    registration_model,
) -> None:
    """The API should expose previously unseen category values."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {"category": "A"},
            {"category": "C"},
            {"category": "C"},
        ],
    )

    response = await client.get(
        categorical_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200

    category = response.json()["features"]["category"]

    assert category["unseen_categories"] == ["C"]
    assert category["unseen_category_count"] == 2
    assert category["unseen_category_rate"] == pytest.approx(2 / 3)
    assert category["psi"] > 0.0


@pytest.mark.asyncio
async def test_categorical_endpoint_requires_reference(
    client: AsyncClient,
    test_organization: Organization,
    registration_model,
) -> None:
    """A model without a reference baseline should return HTTP 404."""

    model_id, version_id = registration_model

    response = await client.get(
        categorical_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 404
    assert "No reference dataset" in response.json()["detail"]


@pytest.mark.asyncio
async def test_categorical_endpoint_rejects_wrong_organization(
    client: AsyncClient,
    registration_model,
) -> None:
    """An unrelated organization must not access categorical monitoring."""

    model_id, version_id = registration_model

    response = await client.get(
        categorical_drift_url(uuid.uuid4(), model_id, version_id)
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_categorical_endpoint_rejects_invalid_pagination(
    client: AsyncClient,
    test_organization: Organization,
    registration_model,
) -> None:
    """Invalid pagination parameters should return HTTP 422."""

    model_id, version_id = registration_model
    url = categorical_drift_url(test_organization.id, model_id, version_id)

    for params in (
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
    ):
        response = await client.get(url, params=params)
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_categorical_endpoint_rejects_invalid_time_windows(
    client: AsyncClient,
    test_organization: Organization,
    registration_model,
) -> None:
    """Invalid or timezone-naive monitoring windows return HTTP 422."""

    model_id, version_id = registration_model
    url = categorical_drift_url(test_organization.id, model_id, version_id)

    invalid_parameters = [
        {
            "start_time": "2026-11-21T00:00:00Z",
            "end_time": "2026-11-20T00:00:00Z",
        },
        {
            "start_time": "2026-11-20T00:00:00Z",
            "end_time": "2026-11-20T00:00:00Z",
        },
        {"start_time": "2026-11-20T00:00:00"},
        {"end_time": "2026-11-21T00:00:00"},
    ]

    for params in invalid_parameters:
        response = await client.get(url, params=params)
        assert response.status_code == 422, (
            f"Expected 422 for {params}, got {response.status_code}"
        )


@pytest.mark.asyncio
async def test_categorical_endpoint_respects_time_window(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    registration_model,
) -> None:
    """Only events inside the requested window should contribute to drift."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    start = datetime(2026, 11, 20, tzinfo=UTC)
    end = start + timedelta(days=1)

    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {"category": "C"},
            {"category": "A"},
            {"category": "B"},
            {"category": "D"},
        ],
        timestamps=[
            start - timedelta(seconds=1),
            start,
            end - timedelta(seconds=1),
            end,
        ],
    )

    response = await client.get(
        categorical_drift_url(test_organization.id, model_id, version_id),
        params={
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
        },
    )

    assert response.status_code == 200

    report = response.json()
    category = report["features"]["category"]

    assert report["event_count"] == 2
    assert category["current_counts"] == {"A": 1, "B": 1}
    assert category["unseen_categories"] == []
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()


@pytest.mark.asyncio
async def test_categorical_endpoint_handles_empty_events(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    registration_model,
) -> None:
    """An empty monitoring report should contain null PSI."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    response = await client.get(
        categorical_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200

    report = response.json()
    category = report["features"]["category"]

    assert report["event_count"] == 0
    assert category["psi"] is None
    assert category["current_sample_count"] == 0
    assert category["unseen_category_rate"] is None
