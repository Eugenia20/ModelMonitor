"""HTTP integration tests for the unified drift endpoint."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


def unified_drift_url(organization_id, model_id, version_id):
    return (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}/versions/{version_id}"
        "/monitoring/drift"
    )


@pytest.mark.asyncio
async def test_unified_endpoint_returns_both_feature_types(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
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
        unified_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200, response.text

    report = response.json()

    assert report["event_count"] == 3
    assert report["reference_revision"] == 1
    assert set(report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }

    assert report["features"]["temperature"]["type"] == "numerical"
    assert report["features"]["pressure"]["type"] == "numerical"
    assert report["features"]["category"]["type"] == "categorical"

    for feature in report["features"].values():
        assert feature["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_unified_endpoint_detects_unseen_categories(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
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
            {"temperature": 20.0, "pressure": 100.0, "category": "NEW"},
        ],
    )

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200, response.text

    category = response.json()["features"]["category"]

    assert "NEW" in category["unseen_categories"]
    assert category["unseen_category_count"] == 1


@pytest.mark.asyncio
async def test_unified_endpoint_returns_404_without_reference(
    client,
    test_organization,
    registration_model,
):
    model_id, version_id = registration_model

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_unified_endpoint_enforces_organization_isolation(
    client,
    test_organization,
    registration_model,
):
    model_id, version_id = registration_model

    response = await client.get(unified_drift_url(uuid.uuid4(), model_id, version_id))

    assert response.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters",
    [
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
    ],
)
async def test_unified_endpoint_rejects_invalid_pagination(
    client,
    test_organization,
    registration_model,
    parameters,
):
    model_id, version_id = registration_model

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id),
        params=parameters,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters",
    [
        {"start_time": "2026-11-20T10:00:00"},
        {
            "start_time": "2026-11-21T10:00:00Z",
            "end_time": "2026-11-20T10:00:00Z",
        },
        {
            "start_time": "2026-11-20T10:00:00Z",
            "end_time": "2026-11-20T10:00:00Z",
        },
    ],
)
async def test_unified_endpoint_rejects_invalid_time_windows(
    client,
    test_organization,
    registration_model,
    parameters,
):
    model_id, version_id = registration_model

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id),
        params=parameters,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unified_endpoint_filters_time_window(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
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
            {"temperature": 20.0, "pressure": 100.0, "category": "A"},
            {"temperature": 25.0, "pressure": 105.0, "category": "B"},
            {"temperature": 30.0, "pressure": 110.0, "category": "A"},
        ],
        timestamps=[
            start - timedelta(seconds=1),
            start,
            end,
        ],
    )

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id),
        params={
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
        },
    )

    assert response.status_code == 200, response.text

    report = response.json()

    assert report["event_count"] == 1
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()


@pytest.mark.asyncio
async def test_unified_endpoint_respects_pagination(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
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
        unified_drift_url(test_organization.id, model_id, version_id),
        params={"limit": 1, "offset": 0},
    )

    assert response.status_code == 200, response.text

    report = response.json()

    assert report["event_count"] == 1
    assert report["limit"] == 1
    assert report["offset"] == 0


@pytest.mark.asyncio
async def test_unified_endpoint_handles_no_events(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    response = await client.get(
        unified_drift_url(test_organization.id, model_id, version_id)
    )

    assert response.status_code == 200, response.text

    report = response.json()

    assert report["event_count"] == 0

    for feature in report["features"].values():
        assert feature["psi"] is None
