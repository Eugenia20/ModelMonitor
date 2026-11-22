"""Failure recovery tests for unified ML monitoring."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from modelmonitor.services.monitoring import MonitoringService
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_invalid_limit_does_not_break_monitoring_session(
    test_session_factory,
    test_organization,
    registration_model,
):
    """A rejected limit must not prevent a subsequent valid report."""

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

    async with test_session_factory() as session:
        service = MonitoringService(session)

        with pytest.raises(ValueError):
            await service.get_unified_drift_report(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                limit=1001,
            )

        # Reuse the same session after the rejected request.
        report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=100,
        )

    assert report["event_count"] == len(REFERENCE_SAMPLES)
    assert report["limit"] == 100
    assert set(report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }


@pytest.mark.asyncio
async def test_monitoring_recovers_after_database_rollback(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Monitoring works after rolling back a failed PostgreSQL transaction."""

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

    async with test_session_factory() as session:
        service = MonitoringService(session)

        # Deliberately execute invalid PostgreSQL SQL.
        with pytest.raises(DBAPIError):
            await session.execute(text("SELECT * FROM modelmonitor_missing_test_table"))

        # PostgreSQL requires an explicit rollback after
        # a statement error inside a transaction.
        await session.rollback()

        # The same session should now be usable again.
        report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=100,
        )

    assert report["event_count"] == len(REFERENCE_SAMPLES)
    assert report["reference_revision"] == 1

    assert set(report["features"]) == {
        "temperature",
        "pressure",
        "category",
    }


@pytest.mark.asyncio
async def test_unified_drift_report_is_deterministic(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unchanged monitoring data must produce identical reports."""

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

    async with test_session_factory() as session:
        service = MonitoringService(session)

        first_report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=100,
        )

        second_report = await service.get_unified_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            limit=100,
        )

    # The complete reports must be identical.
    assert first_report == second_report

    assert first_report["event_count"] == len(REFERENCE_SAMPLES)
    assert first_report["reference_revision"] == 1

    # Numerical and categorical metrics must remain reproducible.
    for feature_name in ("temperature", "pressure", "category"):
        assert (
            first_report["features"][feature_name]
            == second_report["features"][feature_name]
        )
