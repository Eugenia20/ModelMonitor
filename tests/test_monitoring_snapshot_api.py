"""End-to-end PostgreSQL snapshot consistency tests for monitoring."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from modelmonitor.repositories.reference_dataset import (
    ReferenceDatasetRepository,
)
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_unified_api_uses_consistent_snapshot(
    client,
    test_session_factory,
    test_organization,
    registration_model,
    monkeypatch,
):
    """Concurrent inserts must not alter an active monitoring snapshot."""

    model_id, version_id = registration_model

    # Step 1: Register the initial reference dataset.
    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    start_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

    # Step 2: Insert the initial prediction event.
    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {
                "temperature": 20.0,
                "pressure": 100.0,
                "category": "A",
            }
        ],
        timestamps=[start_time],
    )

    reference_loaded = asyncio.Event()
    continue_monitoring = asyncio.Event()

    original_get_latest = ReferenceDatasetRepository.get_latest

    # Step 3: Pause monitoring after reading the reference dataset.
    async def paused_get_latest(self, model_version_id):
        reference = await original_get_latest(
            self,
            model_version_id=model_version_id,
        )

        reference_loaded.set()

        await asyncio.wait_for(
            continue_monitoring.wait(),
            timeout=10,
        )

        return reference

    monkeypatch.setattr(
        ReferenceDatasetRepository,
        "get_latest",
        paused_get_latest,
    )

    endpoint = (
        f"/api/v1/organizations/{test_organization.id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/monitoring/drift"
    )

    # Step 4: Start the monitoring request asynchronously.
    monitoring_task = asyncio.create_task(client.get(endpoint))
    reference_wait_task = asyncio.create_task(reference_loaded.wait())

    try:
        done, _ = await asyncio.wait(
            {monitoring_task, reference_wait_task},
            timeout=10,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if monitoring_task in done:
            response = await monitoring_task

            pytest.fail(
                "Monitoring request completed before reaching the "
                "reference repository. "
                f"Status: {response.status_code}, "
                f"Body: {response.text}"
            )

        if reference_wait_task not in done:
            pytest.fail(
                "Monitoring request did not reach the reference "
                "repository within 10 seconds."
            )

        # Step 5: Commit a new prediction using another DB session.
        # This happens after monitoring established its snapshot.
        await insert_categorical_events(
            test_session_factory,
            version_id,
            [
                {
                    "temperature": 30.0,
                    "pressure": 110.0,
                    "category": "B",
                }
            ],
            timestamps=[start_time + timedelta(minutes=1)],
        )

    finally:
        # Always release the paused monitoring request.
        continue_monitoring.set()

        reference_wait_task.cancel()

        await asyncio.gather(
            reference_wait_task,
            return_exceptions=True,
        )

    # Step 6: Allow monitoring to finish normally.
    try:
        response = await asyncio.wait_for(
            monitoring_task,
            timeout=10,
        )
    except BaseException:
        if not monitoring_task.done():
            monitoring_task.cancel()

        await asyncio.gather(
            monitoring_task,
            return_exceptions=True,
        )
        raise

    assert response.status_code == 200, response.text

    report = response.json()

    # The active report must retain its original snapshot.
    assert report["event_count"] == 1
    assert report["reference_revision"] == 1

    assert report["features"]["temperature"]["current_sample_count"] == 1

    assert report["features"]["category"]["current_sample_count"] == 1

    # Step 7: A fresh request should see both committed events.
    second_response = await client.get(endpoint)

    assert second_response.status_code == 200, second_response.text

    second_report = second_response.json()

    assert second_report["event_count"] == 2
    assert second_report["reference_revision"] == 1
