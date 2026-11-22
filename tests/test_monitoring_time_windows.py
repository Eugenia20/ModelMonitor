"""HTTP integration tests for numerical drift monitoring windows."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent
from tests.test_numerical_drift_integration import (
    REFERENCE_SAMPLES,
    register_reference,
)

pytest_plugins = ("tests.test_numerical_drift_integration",)


def monitoring_url(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> str:
    """Build the numerical drift endpoint URL."""
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/numerical-drift"
    )


async def add_events(
    factory: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    timestamps: list[datetime],
) -> None:
    """Insert events with explicitly controlled prediction timestamps."""
    async with factory.begin() as session:
        for timestamp in timestamps:
            session.add(
                PredictionEvent(
                    model_version_id=version_id,
                    request_id=str(uuid.uuid4()),
                    features={
                        "temperature": 5.0,
                        "pressure": 105.0,
                    },
                    prediction={"prediction": 1},
                    predicted_at=timestamp,
                )
            )


async def setup_reference(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> None:
    """Create a baseline for the model version."""
    await register_reference(
        factory,
        organization_id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )


@pytest.mark.asyncio
async def test_only_events_inside_window_are_included(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    model_id, version_id = drift_model
    await setup_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    start = datetime(2026, 11, 20, tzinfo=UTC)
    end = start + timedelta(days=1)

    await add_events(
        test_session_factory,
        version_id,
        [
            start - timedelta(hours=1),
            start + timedelta(hours=1),
            start + timedelta(hours=2),
            end + timedelta(hours=1),
        ],
    )

    response = await client.get(
        monitoring_url(test_organization.id, model_id, version_id),
        params={
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
        },
    )

    assert response.status_code == 200
    report = response.json()
    assert report["event_count"] == 2
    assert report["features"]["temperature"]["current_sample_count"] == 2
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()


@pytest.mark.asyncio
async def test_start_boundary_is_inclusive(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    model_id, version_id = drift_model
    await setup_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    start = datetime(2026, 11, 20, tzinfo=UTC)

    await add_events(
        test_session_factory,
        version_id,
        [
            start - timedelta(seconds=1),
            start,
        ],
    )

    response = await client.get(
        monitoring_url(test_organization.id, model_id, version_id),
        params={
            "start_time": start.isoformat(),
        },
    )

    assert response.status_code == 200
    assert response.json()["event_count"] == 1


@pytest.mark.asyncio
async def test_end_boundary_is_exclusive(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    model_id, version_id = drift_model
    await setup_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    end = datetime(2026, 11, 21, tzinfo=UTC)

    await add_events(
        test_session_factory,
        version_id,
        [
            end - timedelta(seconds=1),
            end,
        ],
    )

    response = await client.get(
        monitoring_url(test_organization.id, model_id, version_id),
        params={
            "end_time": end.isoformat(),
        },
    )

    assert response.status_code == 200
    assert response.json()["event_count"] == 1


@pytest.mark.asyncio
async def test_invalid_time_windows_return_422(
    client: AsyncClient,
    test_organization: Organization,
    drift_model,
) -> None:
    model_id, version_id = drift_model
    url = monitoring_url(test_organization.id, model_id, version_id)

    invalid_parameters = [
        {
            "start_time": "2026-11-21T00:00:00Z",
            "end_time": "2026-11-20T00:00:00Z",
        },
        {
            "start_time": "2026-11-20T00:00:00Z",
            "end_time": "2026-11-20T00:00:00Z",
        },
        {
            "start_time": "2026-11-20T00:00:00",
        },
        {
            "end_time": "2026-11-21T00:00:00",
        },
    ]

    for params in invalid_parameters:
        response = await client.get(url, params=params)
        assert response.status_code == 422, (
            f"Expected 422 for {params}, got {response.status_code}"
        )


@pytest.mark.asyncio
async def test_empty_window_returns_null_psi(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    drift_model,
) -> None:
    model_id, version_id = drift_model
    await setup_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    await add_events(
        test_session_factory,
        version_id,
        [datetime(2026, 11, 19, tzinfo=UTC)],
    )

    response = await client.get(
        monitoring_url(test_organization.id, model_id, version_id),
        params={
            "start_time": "2026-11-20T00:00:00Z",
            "end_time": "2026-11-21T00:00:00Z",
        },
    )

    assert response.status_code == 200

    report = response.json()
    assert report["event_count"] == 0
    assert report["features"]["temperature"]["psi"] is None
    assert report["features"]["pressure"]["psi"] is None
