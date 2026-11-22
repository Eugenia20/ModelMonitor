"""Database integration tests for numerical drift monitoring."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.models.reference_dataset import ReferenceDataset
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.monitoring import MonitoringService
from modelmonitor.services.reference_dataset import ReferenceDatasetService


@pytest.fixture
async def drift_model(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
) -> tuple[uuid.UUID, uuid.UUID]:
    """Create and clean up a model version for drift tests."""

    async with test_session_factory.begin() as session:
        model = Model(
            organization_id=test_organization.id,
            name=f"drift-test-{uuid.uuid4().hex}",
            task_type="classification",
        )
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                    "pressure": {"type": "number"},
                },
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "prediction": {"type": "integer"},
                },
            },
        )
        session.add(version)
        await session.flush()

        model_id = model.id
        version_id = version.id

    try:
        yield model_id, version_id
    finally:
        async with test_session_factory.begin() as session:
            await session.execute(
                delete(PredictionEvent).where(
                    PredictionEvent.model_version_id == version_id
                )
            )
            await session.execute(
                delete(ReferenceDataset).where(
                    ReferenceDataset.model_version_id == version_id
                )
            )
            await session.execute(
                delete(ModelVersion).where(ModelVersion.id == version_id)
            )
            await session.execute(delete(Model).where(Model.id == model_id))


async def register_reference(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    samples: list[dict[str, Any]],
) -> ReferenceDataset:
    """Register a reference baseline using a database session."""

    async with factory() as session:
        service = ReferenceDatasetService(session)

        return await service.register_numerical_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=samples,
            bin_count=2,
        )


async def insert_predictions(
    factory: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    samples: list[dict[str, Any]],
) -> None:
    """Insert prediction events into the test database."""

    async with factory.begin() as session:
        for sample in samples:
            session.add(
                PredictionEvent(
                    model_version_id=version_id,
                    request_id=str(uuid.uuid4()),
                    features=sample,
                    prediction={"prediction": 1},
                    predicted_at=datetime.now(UTC),
                )
            )


async def get_report(
    factory: async_sessionmaker[AsyncSession],
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> dict[str, Any]:
    """Retrieve a numerical drift monitoring report."""

    async with factory() as session:
        service = MonitoringService(session)

        return await service.get_numerical_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )


REFERENCE_SAMPLES = [
    {"temperature": 0.0, "pressure": 100.0},
    {"temperature": 5.0, "pressure": 105.0},
    {"temperature": 15.0, "pressure": 115.0},
    {"temperature": 20.0, "pressure": 120.0},
]


@pytest.mark.asyncio
async def test_matching_distribution_has_zero_drift(
    test_session_factory,
    test_organization,
    drift_model,
):
    """Matching distributions should produce approximately zero PSI."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        REFERENCE_SAMPLES,
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["event_count"] == 4
    assert report["reference_revision"] == 1
    assert report["features"]["temperature"]["psi"] == pytest.approx(0.0)
    assert report["features"]["pressure"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_shifted_distribution_has_positive_drift(
    test_session_factory,
    test_organization,
    drift_model,
):
    """Shifted distributions should produce positive PSI."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        [
            {"temperature": 1.0, "pressure": 101.0},
            {"temperature": 12.0, "pressure": 112.0},
            {"temperature": 16.0, "pressure": 116.0},
            {"temperature": 19.0, "pressure": 119.0},
        ],
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["features"]["temperature"]["psi"] > 0.0


@pytest.mark.asyncio
async def test_out_of_range_values_are_reported(
    test_session_factory,
    test_organization,
    drift_model,
):
    """Values outside the baseline range should be counted."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        [
            {"temperature": -100.0, "pressure": 100.0},
            {"temperature": 100.0, "pressure": 120.0},
        ],
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    temperature = report["features"]["temperature"]

    assert temperature["below_reference_count"] == 1
    assert temperature["above_reference_count"] == 1
    assert temperature["out_of_range_rate"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_missing_values_are_reported(
    test_session_factory,
    test_organization,
    drift_model,
):
    """Missing feature values should be excluded from PSI."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        [
            {"temperature": 5.0, "pressure": 105.0},
            {"pressure": 115.0},
        ],
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    temperature = report["features"]["temperature"]

    assert temperature["current_sample_count"] == 1
    assert temperature["invalid_count"] == 1
    assert temperature["missing_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_no_prediction_events_returns_no_psi(
    test_session_factory,
    test_organization,
    drift_model,
):
    """No observations should produce a null PSI value."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["event_count"] == 0
    assert report["features"]["temperature"]["psi"] is None


@pytest.mark.asyncio
async def test_latest_reference_revision_is_used(
    test_session_factory,
    test_organization,
    drift_model,
):
    """Monitoring should select the newest baseline revision."""

    model_id, version_id = drift_model

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        REFERENCE_SAMPLES,
    )

    await register_reference(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
        [
            {"temperature": 100.0, "pressure": 200.0},
            {"temperature": 110.0, "pressure": 210.0},
        ],
    )

    await insert_predictions(
        test_session_factory,
        version_id,
        [
            {"temperature": 100.0, "pressure": 200.0},
            {"temperature": 110.0, "pressure": 210.0},
        ],
    )

    report = await get_report(
        test_session_factory,
        test_organization.id,
        model_id,
        version_id,
    )

    assert report["reference_revision"] == 2
    assert report["features"]["temperature"]["psi"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_wrong_organization_cannot_access_drift(
    test_session_factory,
    drift_model,
):
    """Monitoring must reject access from an unrelated organization."""

    model_id, version_id = drift_model

    async with test_session_factory() as session:
        service = MonitoringService(session)

        with pytest.raises(ModelNotFoundError):
            await service.get_numerical_drift_report(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
            )
