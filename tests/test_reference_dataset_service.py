"""Integration tests for reference dataset service."""

import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.repositories.reference_dataset import (
    ReferenceDatasetRepository,
)
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.reference_dataset import (
    ReferenceDatasetNotFoundError,
    ReferenceDatasetService,
)


@pytest.fixture
async def reference_service_data(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
    """Create a model, two versions, and a reference baseline."""

    async with test_session_factory.begin() as session:
        model = Model(
            organization_id=test_organization.id,
            name=f"reference-service-{uuid.uuid4().hex}",
            task_type="classification",
        )
        session.add(model)
        await session.flush()

        versions = [
            ModelVersion(
                model_id=model.id,
                version=version,
                feature_schema={
                    "type": "object",
                    "properties": {
                        "temperature": {"type": "number"},
                    },
                },
                prediction_schema={
                    "type": "object",
                    "properties": {
                        "prediction": {"type": "integer"},
                    },
                },
            )
            for version in ("1.0.0", "2.0.0")
        ]

        session.add_all(versions)
        await session.flush()

        repository = ReferenceDatasetRepository(session)

        reference = await repository.create(
            model_version_id=versions[0].id,
            revision=1,
            feature_statistics={
                "temperature": {
                    "type": "numerical",
                    "mean": 25.0,
                },
            },
            sample_count=100,
        )

        return (
            model.id,
            versions[0].id,
            versions[1].id,
            reference.id,
        )


@pytest.mark.asyncio
async def test_get_reference_dataset(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    reference_service_data: tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID],
):
    """Retrieve a reference dataset within its correct scope."""

    model_id, version_id, _, reference_id = reference_service_data

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        reference = await service.get_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            reference_dataset_id=reference_id,
        )

        assert reference.id == reference_id
        assert reference.revision == 1
        assert reference.sample_count == 100


@pytest.mark.asyncio
async def test_get_latest_reference_dataset(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    reference_service_data: tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID],
):
    """Retrieve the latest reference revision."""

    model_id, version_id, _, _ = reference_service_data

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        latest = await service.get_latest_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert latest is not None
        assert latest.revision == 1


@pytest.mark.asyncio
async def test_list_reference_datasets(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    reference_service_data: tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID],
):
    """List reference datasets for the correct model version."""

    model_id, version_id, _, _ = reference_service_data

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        references = await service.list_reference_datasets(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert len(references) == 1
        assert references[0].revision == 1


@pytest.mark.asyncio
async def test_reference_dataset_isolated_by_version(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    reference_service_data: tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID],
):
    """A reference cannot be retrieved through another version."""

    model_id, _, other_version_id, reference_id = reference_service_data

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.get_reference_dataset(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=other_version_id,
                reference_dataset_id=reference_id,
            )


@pytest.mark.asyncio
async def test_wrong_organization_cannot_retrieve_reference(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_service_data: tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID],
):
    """An incorrect organization ID must fail model lookup."""

    model_id, version_id, _, reference_id = reference_service_data

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ModelNotFoundError):
            await service.get_reference_dataset(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
                reference_dataset_id=reference_id,
            )
