"""Integration tests for database-backed monitoring."""

import uuid
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import ModelVersionNotFoundError
from modelmonitor.services.monitoring import MonitoringService


@pytest_asyncio.fixture
async def monitored_model(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """Create a model version with two stored prediction events."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Monitoring Test {uuid.uuid4().hex}",
        description="Model-agnostic monitoring integration test.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                    "category": {"type": "string"},
                },
                "required": ["temperature", "category"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "score": {"type": "number"},
                },
                "required": ["score"],
            },
        )

        session.add(version)
        await session.flush()

        session.add_all(
            [
                PredictionEvent(
                    model_version_id=version.id,
                    request_id=f"monitoring-{uuid.uuid4().hex}",
                    features={
                        "temperature": 20.0,
                        "category": "A",
                    },
                    prediction={"score": 0.8},
                    predicted_at=datetime.now(UTC),
                ),
                PredictionEvent(
                    model_version_id=version.id,
                    request_id=f"monitoring-{uuid.uuid4().hex}",
                    features={
                        "temperature": 21.0,
                        "category": "B",
                    },
                    prediction={"score": 0.6},
                    predicted_at=datetime.now(UTC),
                ),
            ]
        )

    return test_organization.id, model.id, version.id


@pytest.mark.asyncio
async def test_monitoring_reads_stored_predictions(
    monitored_model,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """Monitoring should analyze predictions from PostgreSQL."""

    organization_id, model_id, version_id = monitored_model

    async with test_session_factory() as session:
        service = MonitoringService(session)

        report = await service.get_data_quality_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

    assert report["organization_id"] == str(organization_id)
    assert report["model_id"] == str(model_id)
    assert report["version_id"] == str(version_id)
    assert report["total_events"] == 2
    assert report["events_with_missing_values"] == 0
    assert report["missing_counts"] == {
        "temperature": 0,
        "category": 0,
    }


@pytest.mark.asyncio
async def test_monitoring_respects_limit(
    monitored_model,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """Monitoring should respect the requested event limit."""

    organization_id, model_id, version_id = monitored_model

    async with test_session_factory() as session:
        service = MonitoringService(session)

        report = await service.get_data_quality_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            limit=1,
        )

    assert report["total_events"] == 1
    assert report["limit"] == 1


@pytest.mark.asyncio
async def test_monitoring_rejects_unknown_version(
    monitored_model,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """Unknown model versions should not produce reports."""

    organization_id, model_id, _ = monitored_model

    async with test_session_factory() as session:
        service = MonitoringService(session)

        with pytest.raises(
            ModelVersionNotFoundError,
            match="Model version",
        ):
            await service.get_data_quality_report(
                organization_id=organization_id,
                model_id=model_id,
                version_id=uuid.uuid4(),
            )


@pytest.mark.asyncio
async def test_monitoring_rejects_wrong_organization(
    monitored_model,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """A different organization must not access a model's monitoring data."""

    _, model_id, version_id = monitored_model

    wrong_organization_id = uuid.uuid4()

    async with test_session_factory() as session:
        service = MonitoringService(session)

        with pytest.raises(ModelNotFoundError):
            await service.get_data_quality_report(
                organization_id=wrong_organization_id,
                model_id=model_id,
                version_id=version_id,
            )


@pytest.mark.asyncio
async def test_monitoring_isolates_model_versions(
    monitored_model,
    test_session_factory: async_sessionmaker[AsyncSession],
):
    """Monitoring must not mix predictions from different model versions."""

    organization_id, model_id, first_version_id = monitored_model

    async with test_session_factory.begin() as session:
        second_version = ModelVersion(
            model_id=model_id,
            version="2.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                    "category": {"type": "string"},
                },
                "required": ["temperature", "category"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "score": {"type": "number"},
                },
                "required": ["score"],
            },
        )

        session.add(second_version)
        await session.flush()

        second_version_id = second_version.id

        session.add(
            PredictionEvent(
                model_version_id=second_version_id,
                request_id=f"version-isolation-{uuid.uuid4().hex}",
                features={
                    "temperature": 30.0,
                    "category": "C",
                },
                prediction={"score": 0.9},
                predicted_at=datetime.now(UTC),
            )
        )

    async with test_session_factory() as session:
        service = MonitoringService(session)

        first_report = await service.get_data_quality_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=first_version_id,
        )

        second_report = await service.get_data_quality_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=second_version_id,
        )

    assert first_report["total_events"] == 2
    assert second_report["total_events"] == 1

    assert first_report["version_id"] == str(first_version_id)
    assert second_report["version_id"] == str(second_version_id)
