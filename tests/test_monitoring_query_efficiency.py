"""Regression tests for unified monitoring repository-read efficiency."""

from unittest.mock import patch

import pytest
from sqlalchemy import event

from modelmonitor.repositories.prediction_event import PredictionEventRepository
from modelmonitor.repositories.reference_dataset import ReferenceDatasetRepository
from modelmonitor.services.model_version import ModelVersionService
from modelmonitor.services.monitoring import MonitoringService
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_unified_drift_reads_each_repository_once(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unified drift should perform one read per repository operation."""

    model_id, version_id = registration_model

    # Step 1: Register a reference dataset containing
    # numerical and categorical features.
    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    # Step 2: Insert prediction events.
    await insert_categorical_events(
        test_session_factory,
        version_id,
        REFERENCE_SAMPLES,
    )

    # Preserve the original implementations.
    original_get_version = ModelVersionService.get_version
    original_get_latest = ReferenceDatasetRepository.get_latest
    original_list_events = PredictionEventRepository.list_by_model_version

    # Step 3: Instrument repository methods while retaining
    # their real database behavior.
    with (
        patch.object(
            ModelVersionService,
            "get_version",
            autospec=True,
        ) as mock_get_version,
        patch.object(
            ReferenceDatasetRepository,
            "get_latest",
            autospec=True,
        ) as mock_get_latest,
        patch.object(
            PredictionEventRepository,
            "list_by_model_version",
            autospec=True,
        ) as mock_list_events,
    ):
        mock_get_version.side_effect = original_get_version
        mock_get_latest.side_effect = original_get_latest
        mock_list_events.side_effect = original_list_events

        # Step 4: Generate the unified monitoring report.
        async with test_session_factory() as session:
            service = MonitoringService(session)

            report = await service.get_unified_drift_report(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
            )

        # Step 5: Verify the report contains the expected data.
        assert report["event_count"] == len(REFERENCE_SAMPLES)

        assert set(report["features"]) == {
            "temperature",
            "pressure",
            "category",
        }

        # Step 6: Verify each repository operation was awaited once.
        assert mock_get_version.await_count == 1
        assert mock_get_latest.await_count == 1
        assert mock_list_events.await_count == 1


@pytest.mark.asyncio
async def test_unified_drift_sql_select_count(
    test_engine,
    test_session_factory,
    test_organization,
    registration_model,
):
    """Unified monitoring should use a bounded number of SELECT queries."""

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

    select_statements = []

    def count_selects(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            select_statements.append(statement)

    event.listen(
        test_engine.sync_engine,
        "before_cursor_execute",
        count_selects,
    )

    try:
        async with test_session_factory() as session:
            service = MonitoringService(session)

            report = await service.get_unified_drift_report(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
            )

        assert report["event_count"] == len(REFERENCE_SAMPLES)
        assert len(select_statements) == 4

        print(f"\nUnified drift SELECT count: {len(select_statements)}")

        for index, statement in enumerate(select_statements, start=1):
            print(f"\nSELECT {index}:\n{statement}")

    finally:
        event.remove(
            test_engine.sync_engine,
            "before_cursor_execute",
            count_selects,
        )
