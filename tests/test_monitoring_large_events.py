"""Large-event reliability tests for unified ML monitoring."""

from datetime import UTC, datetime, timedelta

import pytest

from modelmonitor.repositories.prediction_event import PredictionEventRepository
from modelmonitor.services.monitoring import MonitoringService
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_unified_drift_handles_1000_events(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unified monitoring should correctly process 1,000 events."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    base_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

    samples = [
        {
            "temperature": 20.0 + (index % 3) * 5,
            "pressure": 100.0 + (index % 3) * 5,
            "category": "A" if index % 2 == 0 else "B",
        }
        for index in range(1000)
    ]

    timestamps = [base_time + timedelta(seconds=index) for index in range(1000)]

    await insert_categorical_events(
        test_session_factory,
        version_id,
        samples,
        timestamps=timestamps,
    )

    async with test_session_factory() as session:
        service = MonitoringService(session)

        report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=1000,
        )

    assert report["event_count"] == 1000
    assert report["limit"] == 1000
    assert report["offset"] == 0
    assert report["reference_revision"] == 1

    assert set(report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }

    for feature in report["features"].values():
        assert feature["current_sample_count"] == 1000
        assert feature["invalid_count"] == 0
        assert feature["missing_rate"] == 0.0

    assert report["features"]["temperature"]["type"] == "numerical"
    assert report["features"]["pressure"]["type"] == "numerical"
    assert report["features"]["category"]["type"] == "categorical"


@pytest.mark.asyncio
async def test_unified_drift_pagination(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Pagination should select the correct prediction-event subset."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    base_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

    samples = [
        {
            "temperature": 20.0 + index,
            "pressure": 100.0 + index,
            "category": "A" if index % 2 == 0 else "B",
        }
        for index in range(10)
    ]

    timestamps = [base_time + timedelta(minutes=index) for index in range(10)]

    await insert_categorical_events(
        test_session_factory,
        version_id,
        samples,
        timestamps=timestamps,
    )

    async with test_session_factory() as session:
        service = MonitoringService(session)

        first_page = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=5,
            offset=0,
        )

        second_page = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=5,
            offset=5,
        )

    assert first_page["event_count"] == 5
    assert second_page["event_count"] == 5

    assert first_page["offset"] == 0
    assert second_page["offset"] == 5

    assert first_page["features"]["temperature"]["current_sample_count"] == 5

    assert second_page["features"]["temperature"]["current_sample_count"] == 5

    # The pages must represent different event selections.
    assert (
        first_page["features"]["temperature"]["psi"]
        != second_page["features"]["temperature"]["psi"]
    )


@pytest.mark.asyncio
async def test_unified_drift_time_window_boundaries(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Monitoring windows must include start and exclude end timestamps."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    base_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

    samples = [
        {
            "temperature": 20.0,
            "pressure": 100.0,
            "category": "A",
        },
        {
            "temperature": 25.0,
            "pressure": 105.0,
            "category": "B",
        },
        {
            "temperature": 30.0,
            "pressure": 110.0,
            "category": "A",
        },
    ]

    timestamps = [
        base_time,
        base_time + timedelta(minutes=1),
        base_time + timedelta(minutes=2),
    ]

    await insert_categorical_events(
        test_session_factory,
        version_id,
        samples,
        timestamps=timestamps,
    )

    async with test_session_factory() as session:
        service = MonitoringService(session)

        report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=100,
            start_time=base_time,
            end_time=base_time + timedelta(minutes=2),
        )

    # Includes 12:00 and 12:01, excludes 12:02.
    assert report["event_count"] == 2

    for feature in report["features"].values():
        assert feature["current_sample_count"] == 2
        assert feature["invalid_count"] == 0

    assert report["start_time"] == base_time.isoformat()
    assert report["end_time"] == (base_time + timedelta(minutes=2)).isoformat()


@pytest.mark.asyncio
async def test_prediction_event_order_is_deterministic(
    test_session_factory,
    registration_model,
):
    """Events sharing a timestamp must have stable UUID ordering."""

    _, version_id = registration_model

    shared_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)

    samples = [
        {
            "temperature": 20.0 + index,
            "pressure": 100.0 + index,
            "category": "A",
        }
        for index in range(10)
    ]

    await insert_categorical_events(
        test_session_factory,
        version_id,
        samples,
        timestamps=[shared_time] * len(samples),
    )

    async with test_session_factory() as session:
        repository = PredictionEventRepository(session)

        first_read = await repository.list_by_model_version(
            model_version_id=version_id,
            limit=10,
        )

        second_read = await repository.list_by_model_version(
            model_version_id=version_id,
            limit=10,
        )

    first_ids = [event.id for event in first_read]
    second_ids = [event.id for event in second_read]

    assert len(first_ids) == 10
    assert first_ids == second_ids
    assert len(set(first_ids)) == 10

    # UUID descending is the secondary ordering.
    assert first_ids == sorted(first_ids, reverse=True)

    # Pagination must preserve the same deterministic order.
    async with test_session_factory() as session:
        repository = PredictionEventRepository(session)

        first_page = await repository.list_by_model_version(
            model_version_id=version_id,
            limit=5,
            offset=0,
        )

        second_page = await repository.list_by_model_version(
            model_version_id=version_id,
            limit=5,
            offset=5,
        )

    combined_ids = [event.id for event in first_page + second_page]

    assert combined_ids == first_ids
