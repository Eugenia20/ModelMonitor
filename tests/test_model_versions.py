import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.schemas.model_version import ModelVersionCreate
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import (
    ModelVersionAlreadyExistsError,
    ModelVersionNotFoundError,
    ModelVersionService,
)


def make_version_payload() -> ModelVersionCreate:
    return ModelVersionCreate(
        version="1.0.0",
        feature_schema={
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
                "pressure": {"type": "number"},
            },
            "required": ["temperature", "pressure"],
            "additionalProperties": False,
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
            "additionalProperties": False,
        },
    )


async def create_test_model(
    organization: Organization,
    session_factory: async_sessionmaker[AsyncSession],
) -> Model:
    model = Model(
        organization_id=organization.id,
        name=f"Predictive Maintenance {uuid.uuid4().hex}",
        description="Test binary classification model.",
        task_type="classification",
    )

    async with session_factory.begin() as session:
        session.add(model)
        await session.flush()

    return model


async def test_create_model_version(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )
    payload = make_version_payload()

    async with test_session_factory() as session:
        service = ModelVersionService(session)
        created = await service.create_version(
            organization_id=test_organization.id,
            model_id=model.id,
            data=payload,
        )
        version_id = created.id

    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.id == version_id)
        )
        saved = result.scalar_one()

        assert saved.model_id == model.id
        assert saved.version == "1.0.0"
        assert saved.feature_schema == payload.feature_schema
        assert saved.prediction_schema == payload.prediction_schema
        assert saved.created_at is not None


async def test_duplicate_model_version(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )
    payload = make_version_payload()

    async with test_session_factory() as session:
        service = ModelVersionService(session)
        await service.create_version(
            organization_id=test_organization.id,
            model_id=model.id,
            data=payload,
        )

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        with pytest.raises(ModelVersionAlreadyExistsError):
            await service.create_version(
                organization_id=test_organization.id,
                model_id=model.id,
                data=payload,
            )

    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )
        versions = result.scalars().all()

        assert len(versions) == 1
        assert versions[0].version == "1.0.0"


async def test_create_version_for_nonexistent_model(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    payload = make_version_payload()

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        with pytest.raises(ModelNotFoundError):
            await service.create_version(
                organization_id=test_organization.id,
                model_id=uuid.uuid4(),
                data=payload,
            )


async def test_cannot_create_version_for_another_organization(
    test_organization: Organization,
    second_test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )
    payload = make_version_payload()

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        with pytest.raises(ModelNotFoundError):
            await service.create_version(
                organization_id=second_test_organization.id,
                model_id=model.id,
                data=payload,
            )

    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )
        assert result.scalars().all() == []


async def test_get_model_version(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )

    payload = make_version_payload()

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        created = await service.create_version(
            organization_id=test_organization.id,
            model_id=model.id,
            data=payload,
        )

        version_id = created.id

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        retrieved = await service.get_version(
            organization_id=test_organization.id,
            model_id=model.id,
            version_id=version_id,
        )

        assert retrieved.id == version_id
        assert retrieved.model_id == model.id
        assert retrieved.version == "1.0.0"
        assert retrieved.feature_schema == payload.feature_schema
        assert retrieved.prediction_schema == payload.prediction_schema


async def test_get_nonexistent_model_version(
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )

    nonexistent_version_id = uuid.uuid4()

    async with test_session_factory() as session:
        service = ModelVersionService(session)

        with pytest.raises(ModelVersionNotFoundError):
            await service.get_version(
                organization_id=test_organization.id,
                model_id=model.id,
                version_id=nonexistent_version_id,
            )


async def test_cannot_get_version_from_another_organization(
    test_organization: Organization,
    second_test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Create a model belonging to Organization A.
    model = await create_test_model(
        test_organization,
        test_session_factory,
    )

    payload = make_version_payload()

    # Register a version under Organization A.
    async with test_session_factory() as session:
        service = ModelVersionService(session)

        created = await service.create_version(
            organization_id=test_organization.id,
            model_id=model.id,
            data=payload,
        )

        version_id = created.id

    # Organization B attempts to retrieve Organization A's version.
    async with test_session_factory() as session:
        service = ModelVersionService(session)

        with pytest.raises(ModelNotFoundError):
            await service.get_version(
                organization_id=second_test_organization.id,
                model_id=model.id,
                version_id=version_id,
            )
