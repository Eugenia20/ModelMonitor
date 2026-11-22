"""PostgreSQL integration tests for categorical drift monitoring."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.monitoring import MonitoringService
from modelmonitor.services.reference_dataset import ReferenceDatasetService

pytest_plugins = ("tests.test_reference_registration",)


async def register_unified_reference(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    samples: list[dict[str, Any]],
) -> None:
    """Register a mixed numerical and categorical baseline."""

    async with factory() as session:
        service = ReferenceDatasetService(session)

        await service.register_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=samples,
            bin_count=2,
        )


async def insert_categorical_events(
    factory: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    samples: list[dict[str, Any]],
    timestamps: list[datetime] | None = None,
) -> None:
    """Persist prediction events with optional controlled timestamps."""

    if timestamps is not None and len(timestamps) != len(samples):
        raise ValueError("Each sample must have a corresponding timestamp.")

    async with factory.begin() as session:
        for index, sample in enumerate(samples):
            timestamp = (
                timestamps[index] if timestamps is not None else datetime.now(UTC)
            )

            session.add(
                PredictionEvent(
                    model_version_id=version_id,
                    request_id=str(uuid.uuid4()),
                    features=sample,
                    prediction={"prediction": 1},
                    predicted_at=timestamp,
                )
            )


async def get_categorical_report(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    **kwargs: Any,
) -> dict[str, Any]:
    """Retrieve categorical drift results from PostgreSQL."""

    async with factory() as session:
        service = MonitoringService(session)

        return await service.get_categorical_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            **kwargs,
        )


REFERENCE_SAMPLES = [
    {"temperature": 20.0, "pressure": 100.0, "category": "A"},
    {"temperature": 25.0, "pressure": 105.0, "category": "B"},
    {"temperature": 30.0, "pressure": 110.0, "category": "A"},
]


@pytest.mark.asyncio
async def test_matching_categorical_distribution_has_zero_drift(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Matching categorical distributions should produce zero PSI."""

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

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    category = report["features"]["category"]

    assert report["event_count"] == 3
    assert report["reference_revision"] == 1
    assert category["psi"] == pytest.approx(0.0)
    assert category["current_counts"] == {"A": 2, "B": 1}
    assert category["unseen_categories"] == []
    assert category["unseen_category_count"] == 0


@pytest.mark.asyncio
async def test_shifted_categorical_distribution_has_positive_drift(
    test_session_factory,
    test_organization,
    registration_model,
):
    """A changed categorical distribution should produce positive PSI."""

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
            {"category": "B"},
            {"category": "B"},
            {"category": "B"},
        ],
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["features"]["category"]["psi"] > 0.0


@pytest.mark.asyncio
async def test_unseen_categories_are_reported(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Previously unseen categorical values must be identified."""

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
            {"category": "A"},
            {"category": "C"},
            {"category": "C"},
        ],
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    category = report["features"]["category"]

    assert category["unseen_categories"] == ["C"]
    assert category["unseen_category_count"] == 2
    assert category["unseen_category_rate"] == pytest.approx(2 / 3)
    assert category["psi"] > 0.0


@pytest.mark.asyncio
async def test_missing_and_invalid_categories_are_excluded(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Missing, empty, and non-string values must not enter PSI."""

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
            {"category": "A"},
            {"category": None},
            {"category": ""},
            {"category": 42},
            {"temperature": 20.0},
        ],
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    category = report["features"]["category"]

    assert report["event_count"] == 5
    assert category["current_sample_count"] == 1
    assert category["invalid_count"] == 4
    assert category["missing_rate"] == pytest.approx(0.8)
    assert category["current_counts"] == {"A": 1}


@pytest.mark.asyncio
async def test_no_events_returns_null_categorical_psi(
    test_session_factory,
    test_organization,
    registration_model,
):
    """No prediction events should produce a null PSI."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    category = report["features"]["category"]

    assert report["event_count"] == 0
    assert category["psi"] is None
    assert category["current_sample_count"] == 0
    assert category["invalid_count"] == 0
    assert category["missing_rate"] is None
    assert category["unseen_category_rate"] is None


@pytest.mark.asyncio
async def test_categorical_monitoring_respects_time_window(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Monitoring uses start-inclusive and end-exclusive timestamps."""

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
            {"category": "C"},
            {"category": "A"},
            {"category": "B"},
            {"category": "D"},
        ],
        timestamps=[
            start - timedelta(seconds=1),
            start,
            end - timedelta(seconds=1),
            end,
        ],
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        start_time=start,
        end_time=end,
    )

    category = report["features"]["category"]

    assert report["event_count"] == 2
    assert category["current_counts"] == {"A": 1, "B": 1}
    assert category["unseen_categories"] == []
    assert report["start_time"] == start.isoformat()
    assert report["end_time"] == end.isoformat()


@pytest.mark.asyncio
async def test_empty_categorical_time_window_returns_null_psi(
    test_session_factory,
    test_organization,
    registration_model,
):
    """An empty monitoring window should return null PSI."""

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
        [{"category": "A"}],
        timestamps=[datetime(2026, 11, 19, tzinfo=UTC)],
    )

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        start_time=datetime(2026, 11, 20, tzinfo=UTC),
        end_time=datetime(2026, 11, 21, tzinfo=UTC),
    )

    assert report["event_count"] == 0
    assert report["features"]["category"]["psi"] is None


@pytest.mark.asyncio
async def test_wrong_organization_cannot_access_categorical_monitoring(
    test_session_factory,
    registration_model,
):
    """Categorical monitoring must enforce tenant isolation."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = MonitoringService(session)

        with pytest.raises(ModelNotFoundError):
            await service.get_categorical_drift_report(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
            )


@pytest.mark.asyncio
async def test_categorical_report_uses_latest_unified_revision(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Categorical monitoring must select the latest baseline revision."""

    model_id, version_id = registration_model

    await register_unified_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    updated_samples = [
        {"temperature": 20.0, "pressure": 100.0, "category": "C"},
        {"temperature": 25.0, "pressure": 105.0, "category": "C"},
        {"temperature": 30.0, "pressure": 110.0, "category": "B"},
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

    report = await get_categorical_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["reference_revision"] == 2
    assert report["features"]["category"]["psi"] == pytest.approx(0.0)
    assert report["features"]["category"]["reference_counts"] == {
        "C": 2,
        "B": 1,
    }


@pytest.mark.asyncio
async def test_unified_reference_supports_both_drift_reports(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Numerical and categorical monitoring share the same baseline."""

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

        numerical = await service.get_numerical_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        categorical = await service.get_categorical_drift_report(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

    assert numerical["reference_dataset_id"] == categorical["reference_dataset_id"]
    assert numerical["reference_revision"] == categorical["reference_revision"]
    assert set(numerical["features"]) == {"temperature", "pressure"}
    assert set(categorical["features"]) == {"category"}
