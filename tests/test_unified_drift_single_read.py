"""Regression tests for single-read unified drift monitoring."""

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from modelmonitor.services.monitoring import MonitoringService


@pytest.fixture
def monitoring_setup():
    """Create a monitoring service with instrumented repositories."""

    organization_id = uuid.uuid4()
    model_id = uuid.uuid4()
    version_id = uuid.uuid4()
    reference_id = uuid.uuid4()

    model_version = SimpleNamespace(id=version_id)

    reference = SimpleNamespace(
        id=reference_id,
        revision=2,
        feature_statistics={
            "temperature": {
                "type": "numerical",
                "sample_count": 2,
                "min": 10.0,
                "max": 20.0,
                "histogram": {
                    "bin_edges": [10.0, 15.0, 20.0],
                    "counts": [1, 1],
                },
            },
            "category": {
                "type": "categorical",
                "sample_count": 2,
                "category_counts": {"A": 1, "B": 1},
            },
        },
    )

    events = [
        SimpleNamespace(features={"temperature": 12.0, "category": "A"}),
        SimpleNamespace(features={"temperature": 18.0, "category": "B"}),
    ]

    service = MonitoringService(MagicMock())

    service.model_versions.get_version = AsyncMock(return_value=model_version)
    service.references.get_latest = AsyncMock(return_value=reference)
    service.predictions.list_by_model_version = AsyncMock(return_value=events)

    return {
        "service": service,
        "organization_id": organization_id,
        "model_id": model_id,
        "version_id": version_id,
        "reference_id": reference_id,
        "events": events,
    }


@pytest.mark.asyncio
async def test_unified_drift_reads_each_repository_once(
    monitoring_setup,
):
    """Unified drift must retrieve each resource exactly once."""

    setup = monitoring_setup
    service = setup["service"]

    report = await service.get_unified_drift_report(
        organization_id=setup["organization_id"],
        model_id=setup["model_id"],
        version_id=setup["version_id"],
    )

    service.model_versions.get_version.assert_awaited_once_with(
        organization_id=setup["organization_id"],
        model_id=setup["model_id"],
        version_id=setup["version_id"],
    )

    service.references.get_latest.assert_awaited_once_with(
        model_version_id=setup["version_id"],
    )

    service.predictions.list_by_model_version.assert_awaited_once_with(
        model_version_id=setup["version_id"],
        limit=100,
        offset=0,
        start_time=None,
        end_time=None,
    )

    assert report["event_count"] == 2
    assert report["reference_revision"] == 2
    assert report["reference_dataset_id"] == str(setup["reference_id"])

    assert set(report["features"]) == {
        "temperature",
        "category",
    }

    assert report["features"]["temperature"]["type"] == "numerical"
    assert report["features"]["category"]["type"] == "categorical"

    assert report["features"]["temperature"]["psi"] == pytest.approx(0.0)
    assert report["features"]["category"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_unified_drift_preserves_query_parameters(
    monitoring_setup,
):
    """Pagination and time windows must reach the event repository."""

    setup = monitoring_setup
    service = setup["service"]

    start = datetime(2026, 11, 20, tzinfo=UTC)
    end = datetime(2026, 11, 21, tzinfo=UTC)

    report = await service.get_unified_drift_report(
        organization_id=setup["organization_id"],
        model_id=setup["model_id"],
        version_id=setup["version_id"],
        limit=25,
        offset=10,
        start_time=start,
        end_time=end,
    )

    service.model_versions.get_version.assert_awaited_once()
    service.references.get_latest.assert_awaited_once()

    service.predictions.list_by_model_version.assert_awaited_once_with(
        model_version_id=setup["version_id"],
        limit=25,
        offset=10,
        start_time=start,
        end_time=end,
    )

    assert report["limit"] == 25
    assert report["offset"] == 10
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()


@pytest.mark.asyncio
async def test_unified_drift_does_not_read_events_without_reference(
    monitoring_setup,
):
    """Missing references must fail before prediction events are queried."""

    setup = monitoring_setup
    service = setup["service"]

    service.references.get_latest.return_value = None

    with pytest.raises(
        ValueError,
        match="No reference dataset is registered",
    ):
        await service.get_unified_drift_report(
            organization_id=setup["organization_id"],
            model_id=setup["model_id"],
            version_id=setup["version_id"],
        )

    service.model_versions.get_version.assert_awaited_once()
    service.references.get_latest.assert_awaited_once()
    service.predictions.list_by_model_version.assert_not_awaited()


@pytest.mark.asyncio
async def test_unified_drift_handles_empty_events_with_single_read(
    monitoring_setup,
):
    """Empty event selections must retain features and null PSI."""

    setup = monitoring_setup
    service = setup["service"]

    service.predictions.list_by_model_version.return_value = []

    report = await service.get_unified_drift_report(
        organization_id=setup["organization_id"],
        model_id=setup["model_id"],
        version_id=setup["version_id"],
    )

    service.model_versions.get_version.assert_awaited_once()
    service.references.get_latest.assert_awaited_once()
    service.predictions.list_by_model_version.assert_awaited_once()

    assert report["event_count"] == 0
    assert set(report["features"]) == {"temperature", "category"}

    for feature in report["features"].values():
        assert feature["psi"] is None
        assert feature["current_sample_count"] == 0
        assert feature["missing_rate"] is None
