"""Integration tests for the monitoring HTTP API."""

import uuid

import pytest
from httpx import AsyncClient

pytest_plugins = ("tests.test_monitoring",)


@pytest.mark.asyncio
async def test_data_quality_endpoint_returns_report(
    client: AsyncClient,
    monitored_model,
) -> None:
    """A valid request should return metrics from stored predictions."""

    organization_id, model_id, version_id = monitored_model

    response = await client.get(
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/data-quality"
    )

    assert response.status_code == 200

    report = response.json()

    assert report["organization_id"] == str(organization_id)
    assert report["model_id"] == str(model_id)
    assert report["version_id"] == str(version_id)
    assert report["total_events"] == 2
    assert report["events_with_missing_values"] == 0
    assert report["missing_counts"] == {
        "temperature": 0,
        "category": 0,
    }
    assert report["missing_rates"] == {
        "temperature": 0.0,
        "category": 0.0,
    }


@pytest.mark.asyncio
async def test_data_quality_endpoint_rejects_wrong_organization(
    client: AsyncClient,
    monitored_model,
) -> None:
    """A model must not be accessible through a different organization ID."""

    _, model_id, version_id = monitored_model

    response = await client.get(
        f"/api/v1/organizations/{uuid.uuid4()}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/data-quality"
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_data_quality_endpoint_rejects_invalid_limit(
    client: AsyncClient,
    monitored_model,
) -> None:
    """Invalid pagination values should return HTTP 422."""

    organization_id, model_id, version_id = monitored_model

    response = await client.get(
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/data-quality",
        params={"limit": 0},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_data_quality_endpoint_respects_pagination(
    client: AsyncClient,
    monitored_model,
) -> None:
    """The API should analyze only the requested page of events."""

    organization_id, model_id, version_id = monitored_model

    url = (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/data-quality"
    )

    response = await client.get(
        url,
        params={"limit": 1, "offset": 0},
    )

    assert response.status_code == 200

    report = response.json()

    assert report["limit"] == 1
    assert report["offset"] == 0
    assert report["total_events"] == 1

    second_response = await client.get(
        url,
        params={"limit": 1, "offset": 1},
    )

    assert second_response.status_code == 200

    second_report = second_response.json()

    assert second_report["limit"] == 1
    assert second_report["offset"] == 1
    assert second_report["total_events"] == 1

    empty_response = await client.get(
        url,
        params={"limit": 1, "offset": 2},
    )

    assert empty_response.status_code == 200
    assert empty_response.json()["total_events"] == 0
