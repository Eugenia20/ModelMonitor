import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.schemas.prediction_event import PredictionEventCreate
from modelmonitor.services.prediction_event import (
    DuplicatePredictionEventError,
    InvalidPredictionEventError,
    PredictionEventService,
)


@pytest.mark.asyncio
async def test_create_prediction_event(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A valid prediction should be stored in PostgreSQL."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Prediction Test {uuid.uuid4().hex}",
        description="Testing prediction ingestion.",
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
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    payload = PredictionEventCreate(
        request_id=f"request-{uuid.uuid4().hex}",
        features={"temperature": 85.5},
        prediction={"failure_probability": 0.87},
        predicted_at=datetime.now(UTC),
    )

    async with test_session_factory() as session:
        service = PredictionEventService(session)

        event = await service.create_event(
            organization_id=test_organization.id,
            model_id=model.id,
            version_id=version_id,
            data=payload,
        )

        event_id = event.id

    async with test_session_factory() as session:
        result = await session.execute(
            select(PredictionEvent).where(PredictionEvent.id == event_id)
        )

        stored_event = result.scalar_one()

        assert stored_event.model_version_id == version_id
        assert stored_event.request_id == payload.request_id
        assert stored_event.features == {"temperature": 85.5}
        assert stored_event.prediction == {"failure_probability": 0.87}


@pytest.mark.asyncio
async def test_reject_invalid_prediction_features(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Invalid feature types must be rejected and not stored."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Features Test {uuid.uuid4().hex}",
        description="Testing prediction feature validation.",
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
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    payload = PredictionEventCreate(
        request_id=f"invalid-features-{uuid.uuid4().hex}",
        features={"temperature": "very hot"},
        prediction={"failure_probability": 0.87},
        predicted_at=datetime.now(UTC),
    )

    async with test_session_factory() as session:
        service = PredictionEventService(session)

        with pytest.raises(
            InvalidPredictionEventError,
            match="Invalid prediction features",
        ):
            await service.create_event(
                organization_id=test_organization.id,
                model_id=model.id,
                version_id=version_id,
                data=payload,
            )

    async with test_session_factory() as session:
        result = await session.scalar(
            select(func.count())
            .select_from(PredictionEvent)
            .where(
                PredictionEvent.model_version_id == version_id,
                PredictionEvent.request_id == payload.request_id,
            )
        )

        assert result == 0


@pytest.mark.asyncio
async def test_reject_invalid_prediction_output(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Invalid prediction outputs must not be stored."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Output Test {uuid.uuid4().hex}",
        description="Testing prediction output validation.",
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
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    payload = PredictionEventCreate(
        request_id=f"invalid-output-{uuid.uuid4().hex}",
        features={"temperature": 85.5},
        prediction={"failure_probability": "very likely"},
        predicted_at=datetime.now(UTC),
    )

    async with test_session_factory() as session:
        service = PredictionEventService(session)

        with pytest.raises(
            InvalidPredictionEventError,
            match="Invalid prediction output",
        ):
            await service.create_event(
                organization_id=test_organization.id,
                model_id=model.id,
                version_id=version_id,
                data=payload,
            )

    async with test_session_factory() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(PredictionEvent)
            .where(
                PredictionEvent.model_version_id == version_id,
                PredictionEvent.request_id == payload.request_id,
            )
        )

        assert count == 0


@pytest.mark.asyncio
async def test_reject_duplicate_prediction_request(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """The same request ID must not be stored twice per model version."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Duplicate Request Test {uuid.uuid4().hex}",
        description="Testing duplicate prediction protection.",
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
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    payload = PredictionEventCreate(
        request_id=f"duplicate-{uuid.uuid4().hex}",
        features={"temperature": 85.5},
        prediction={"failure_probability": 0.87},
        predicted_at=datetime.now(UTC),
    )

    async with test_session_factory() as session:
        service = PredictionEventService(session)

        await service.create_event(
            organization_id=test_organization.id,
            model_id=model.id,
            version_id=version_id,
            data=payload,
        )

    async with test_session_factory() as session:
        service = PredictionEventService(session)

        with pytest.raises(DuplicatePredictionEventError):
            await service.create_event(
                organization_id=test_organization.id,
                model_id=model.id,
                version_id=version_id,
                data=payload,
            )

    async with test_session_factory() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(PredictionEvent)
            .where(
                PredictionEvent.model_version_id == version_id,
                PredictionEvent.request_id == payload.request_id,
            )
        )

        assert count == 1
