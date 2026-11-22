"""Real PostgreSQL transaction-isolation tests for monitoring.

These tests compare READ COMMITTED with REPEATABLE READ using
independent database sessions and committed concurrent writes.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from modelmonitor.repositories.prediction_event import (
    PredictionEventRepository,
)
from modelmonitor.repositories.reference_dataset import (
    ReferenceDatasetRepository,
)
from modelmonitor.services.reference_dataset import (
    ReferenceDatasetService,
)
from tests.test_categorical_monitoring import (
    REFERENCE_SAMPLES,
    insert_categorical_events,
    register_unified_reference,
)

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("isolation_level", "expected_revision"),
    [
        ("READ COMMITTED", 2),
        ("REPEATABLE READ", 1),
    ],
)
async def test_reference_revision_visibility_across_transactions(
    test_session_factory,
    test_organization,
    registration_model,
    isolation_level,
    expected_revision,
):
    """Verify reference visibility after another session commits."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    async with test_session_factory() as reader:
        async with reader.begin():
            # Must be set before the transaction's first query.
            await reader.execute(
                text(f"SET TRANSACTION ISOLATION LEVEL {isolation_level}")
            )

            repository = ReferenceDatasetRepository(reader)

            first_reference = await repository.get_latest(
                model_version_id=version_id,
            )

            assert first_reference is not None
            assert first_reference.revision == 1

            # A separate session registers and commits revision 2.
            async with test_session_factory() as writer:
                service = ReferenceDatasetService(writer)

                second_reference = await service.register_reference(
                    organization_id=test_organization.id,
                    model_id=model_id,
                    version_id=version_id,
                    samples=[
                        {
                            "temperature": 100.0,
                            "pressure": 200.0,
                            "category": "C",
                        },
                        {
                            "temperature": 110.0,
                            "pressure": 210.0,
                            "category": "C",
                        },
                        {
                            "temperature": 120.0,
                            "pressure": 220.0,
                            "category": "B",
                        },
                    ],
                    bin_count=2,
                )

                assert second_reference.revision == 2

            latest_reference = await repository.get_latest(
                model_version_id=version_id,
            )

            assert latest_reference is not None
            assert latest_reference.revision == expected_revision


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("isolation_level", "expected_count"),
    [
        ("READ COMMITTED", 2),
        ("REPEATABLE READ", 1),
    ],
)
async def test_prediction_visibility_across_transactions(
    test_session_factory,
    test_organization,
    registration_model,
    isolation_level,
    expected_count,
):
    """Verify prediction visibility after another session commits."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    first_time = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
    second_time = first_time + timedelta(minutes=1)

    await insert_categorical_events(
        test_session_factory,
        version_id,
        [
            {
                "temperature": 20.0,
                "pressure": 100.0,
                "category": "A",
            },
        ],
        timestamps=[first_time],
    )

    async with test_session_factory() as reader:
        async with reader.begin():
            await reader.execute(
                text(f"SET TRANSACTION ISOLATION LEVEL {isolation_level}")
            )

            repository = PredictionEventRepository(reader)

            first_events = await repository.list_by_model_version(
                model_version_id=version_id,
                limit=100,
            )

            assert len(first_events) == 1

            # A separate transaction inserts and commits another event.
            await insert_categorical_events(
                test_session_factory,
                version_id,
                [
                    {
                        "temperature": 25.0,
                        "pressure": 105.0,
                        "category": "B",
                    },
                ],
                timestamps=[second_time],
            )

            later_events = await repository.list_by_model_version(
                model_version_id=version_id,
                limit=100,
            )

            assert len(later_events) == expected_count

            if isolation_level == "REPEATABLE READ":
                assert later_events[0].id == first_events[0].id
