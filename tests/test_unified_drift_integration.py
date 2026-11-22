"""PostgreSQL integration tests for unified drift monitoring."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.monitoring import MonitoringService
from modelmonitor.services.reference_dataset import ReferenceDatasetService
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


async def get_unified_report(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    **kwargs,
) -> dict:
    """Generate a unified drift report using a database session."""

    async with factory() as session:
        service = MonitoringService(session)

        return await service.get_unified_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            **kwargs,
        )


@pytest.mark.asyncio
async def test_unified_report_contains_both_feature_types(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Numerical and categorical features appear in one report."""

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

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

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

    assert report["features"]["temperature"]["psi"] == pytest.approx(0.0)
    assert report["features"]["pressure"]["psi"] == pytest.approx(0.0)
    assert report["features"]["category"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_unified_report_handles_missing_values(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Invalid values should be counted independently per feature."""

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
            {"temperature": 20.0, "pressure": 100.0, "category": "A"},
            {"temperature": None, "pressure": 105.0, "category": "B"},
            {"temperature": 30.0, "category": None},
        ],
    )

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["event_count"] == 3

    assert report["features"]["temperature"]["invalid_count"] == 1
    assert report["features"]["pressure"]["invalid_count"] == 1
    assert report["features"]["category"]["invalid_count"] == 1


@pytest.mark.asyncio
async def test_unified_report_handles_empty_time_window(
    test_session_factory,
    test_organization,
    registration_model,
):
    """No events inside the requested window should produce null PSI."""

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
        [{"temperature": 20.0, "pressure": 100.0, "category": "A"}],
        timestamps=[datetime(2026, 11, 19, tzinfo=UTC)],
    )

    start = datetime(2026, 11, 20, tzinfo=UTC)
    end = start + timedelta(days=1)

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        start_time=start,
        end_time=end,
    )

    assert report["event_count"] == 0
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()

    for feature in report["features"].values():
        assert feature["psi"] is None


@pytest.mark.asyncio
async def test_unified_report_uses_latest_reference_revision(
    test_session_factory,
    test_organization,
    registration_model,
):
    """The newest reference revision must be used."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    updated_samples = [
        {"temperature": 100.0, "pressure": 200.0, "category": "C"},
        {"temperature": 110.0, "pressure": 210.0, "category": "C"},
        {"temperature": 120.0, "pressure": 220.0, "category": "B"},
    ]

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        updated_samples,
    )

    await insert_categorical_events(
        test_session_factory,
        version_id,
        updated_samples,
    )

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["reference_revision"] == 2
    assert report["features"]["category"]["reference_counts"] == {
        "C": 2,
        "B": 1,
    }
    assert report["features"]["category"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_unified_report_enforces_organization_isolation(
    test_session_factory,
    registration_model,
):
    """An unrelated organization cannot access another model's drift."""

    model_id, version_id = registration_model

    with pytest.raises(ModelNotFoundError):
        await get_unified_report(
            test_session_factory,
            uuid.uuid4(),
            model_id,
            version_id,
        )


@pytest.mark.asyncio
async def test_unified_report_supports_numerical_only_reference(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unified monitoring should support numerical-only baselines."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        await service.register_numerical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=[
                {"temperature": 20.0, "pressure": 100.0},
                {"temperature": 30.0, "pressure": 110.0},
            ],
            bin_count=2,
        )

    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {"temperature": 20.0, "pressure": 100.0},
            {"temperature": 30.0, "pressure": 110.0},
        ],
    )

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert set(report["features"]) == {"temperature", "pressure"}
    assert all(
        feature["type"] == "numerical" for feature in report["features"].values()
    )


@pytest.mark.asyncio
async def test_unified_report_supports_categorical_only_reference(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unified monitoring should support categorical-only baselines."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        await service.register_categorical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=[
                {"category": "A"},
                {"category": "B"},
                {"category": "A"},
            ],
        )

    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {"category": "A"},
            {"category": "B"},
            {"category": "A"},
        ],
    )

    report = await get_unified_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert set(report["features"]) == {"category"}
    assert report["features"]["category"]["type"] == "categorical"
    assert report["features"]["category"]["psi"] == pytest.approx(0.0)
