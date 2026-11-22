"""Acceptance tests for the unified monitoring API."""

import uuid

import pytest

from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_unified_monitoring_api_acceptance(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
    """The monitoring API returns a valid unified drift report."""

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
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model_id}"
            f"/versions/{version_id}/monitoring/drift"
        ),
        params={"limit": 100, "offset": 0},
    )

    assert response.status_code == 200, response.text

    report = response.json()

    assert report["organization_id"] == str(test_organization.id)
    assert report["model_id"] == str(model_id)
    assert report["version_id"] == str(version_id)

    assert report["event_count"] == len(REFERENCE_SAMPLES)
    assert report["reference_revision"] == 1

    assert report["limit"] == 100
    assert report["offset"] == 0

    assert set(report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }

    assert report["features"]["temperature"]["type"] == "numerical"
    assert report["features"]["pressure"]["type"] == "numerical"
    assert report["features"]["category"]["type"] == "categorical"

    for feature in report["features"].values():
        assert feature["current_sample_count"] == len(REFERENCE_SAMPLES)
        assert feature["invalid_count"] == 0
        assert feature["missing_rate"] == 0.0


@pytest.mark.asyncio
async def test_unified_monitoring_rejects_wrong_organization(
    client,
    test_session_factory,
    test_organization,
    registration_model,
):
    """Another organization's ID must not expose monitoring data."""

    model_id, version_id = registration_model

    # Register reference data for the actual owning organization.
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

    # Simulate a request scoped to a different organization.
    other_organization_id = uuid.uuid4()

    response = await client.get(
        f"/api/v1/organizations/{other_organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}/monitoring/drift"
    )

    # Do not disclose the model's existence or monitoring data.
    assert response.status_code == 404, response.text

    response_body = response.json()

    assert "features" not in response_body
    assert "event_count" not in response_body

    # Verify that the legitimate organization still has access.
    owner_response = await client.get(
        f"/api/v1/organizations/{test_organization.id}"
        f"/models/{model_id}"
        f"/versions/{version_id}/monitoring/drift"
    )

    assert owner_response.status_code == 200, owner_response.text

    owner_report = owner_response.json()

    assert owner_report["event_count"] == len(REFERENCE_SAMPLES)
    assert set(owner_report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "expected_status"),
    [
        ({"limit": 0}, 422),
        ({"limit": 1001}, 422),
        ({"limit": -1}, 422),
        ({"offset": -1}, 422),
        ({"limit": "invalid"}, 422),
        ({"offset": "invalid"}, 422),
        (
            {
                "start_time": "2026-11-20T13:00:00Z",
                "end_time": "2026-11-20T12:00:00Z",
            },
            422,
        ),
        (
            {
                "start_time": "2026-11-20T12:00:00Z",
                "end_time": "2026-11-20T12:00:00Z",
            },
            422,
        ),
    ],
)
async def test_unified_monitoring_rejects_invalid_parameters(
    client,
    test_organization,
    registration_model,
    params,
    expected_status,
):
    """Invalid monitoring query parameters must return HTTP 422."""

    model_id, version_id = registration_model

    response = await client.get(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model_id}"
            f"/versions/{version_id}/monitoring/drift"
        ),
        params=params,
    )

    assert response.status_code == expected_status, response.text

    # Invalid requests must not return monitoring data.
    response_body = response.json()

    assert "features" not in response_body
    assert "event_count" not in response_body


@pytest.mark.asyncio
async def test_unified_monitoring_requires_reference_dataset(
    client,
    test_organization,
    registration_model,
):
    """Monitoring must reject model versions without a reference dataset."""

    model_id, version_id = registration_model

    # The model version exists, but no reference dataset is registered.
    response = await client.get(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model_id}"
            f"/versions/{version_id}/monitoring/drift"
        ),
    )

    assert response.status_code == 404, response.text

    response_body = response.json()

    # No fabricated monitoring results should be returned.
    assert "features" not in response_body
    assert "event_count" not in response_body

    # The API should return a meaningful error response.
    assert "detail" in response_body
    assert "reference" in str(response_body["detail"]).lower()
