"""Integration tests for reference dataset persistence."""

import uuid

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.repositories.reference_dataset import (
    ReferenceDatasetRepository,
)


@pytest.fixture
async def reference_model_versions(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
) -> tuple[uuid.UUID, uuid.UUID]:
    """Create two model versions for repository tests."""

    async with test_session_factory.begin() as session:
        model = Model(
            organization_id=test_organization.id,
            name=f"reference-test-{uuid.uuid4().hex}",
            task_type="classification",
        )
        session.add(model)
        await session.flush()

        version_one = ModelVersion(
            model_id=model.id,
            version="1.0.0",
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

        version_two = ModelVersion(
            model_id=model.id,
            version="2.0.0",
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

        session.add_all([version_one, version_two])
        await session.flush()

        return version_one.id, version_two.id


@pytest.mark.asyncio
async def test_create_and_retrieve_reference_dataset(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """A stored baseline should be retrievable by ID."""

    version_id, _ = reference_model_versions

    statistics = {
        "temperature": {
            "type": "numerical",
            "mean": 25.0,
            "min": 10.0,
            "max": 40.0,
        },
    }

    async with test_session_factory.begin() as session:
        repository = ReferenceDatasetRepository(session)

        created = await repository.create(
            model_version_id=version_id,
            revision=1,
            feature_statistics=statistics,
            sample_count=100,
        )

        reference_id = created.id

    async with test_session_factory() as session:
        repository = ReferenceDatasetRepository(session)

        retrieved = await repository.get_by_id(
            reference_dataset_id=reference_id,
            model_version_id=version_id,
        )

        assert retrieved is not None
        assert retrieved.id == reference_id
        assert retrieved.revision == 1
        assert retrieved.sample_count == 100
        assert retrieved.feature_statistics == statistics


@pytest.mark.asyncio
async def test_get_latest_reference_revision(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """The latest baseline should have the highest revision."""

    version_id, _ = reference_model_versions

    async with test_session_factory.begin() as session:
        repository = ReferenceDatasetRepository(session)

        for revision in (1, 2, 3):
            await repository.create(
                model_version_id=version_id,
                revision=revision,
                feature_statistics={"revision": revision},
                sample_count=100,
            )

    async with test_session_factory() as session:
        repository = ReferenceDatasetRepository(session)

        latest = await repository.get_latest(version_id)

        assert latest is not None
        assert latest.revision == 3

        revisions = await repository.list_by_model_version(version_id)

        assert [item.revision for item in revisions] == [3, 2, 1]


@pytest.mark.asyncio
async def test_reference_datasets_are_isolated_by_model_version(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """A baseline must not be returned for another model version."""

    version_one_id, version_two_id = reference_model_versions

    async with test_session_factory.begin() as session:
        repository = ReferenceDatasetRepository(session)

        created = await repository.create(
            model_version_id=version_one_id,
            revision=1,
            feature_statistics={"temperature": {"mean": 20.0}},
            sample_count=50,
        )

        reference_id = created.id

    async with test_session_factory() as session:
        repository = ReferenceDatasetRepository(session)

        result = await repository.get_by_id(
            reference_dataset_id=reference_id,
            model_version_id=version_two_id,
        )

        assert result is None

        assert await repository.get_latest(version_two_id) is None


@pytest.mark.asyncio
async def test_duplicate_reference_revision_is_rejected(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """PostgreSQL must reject duplicate revisions for one model version."""

    version_id, _ = reference_model_versions

    async with test_session_factory.begin() as session:
        repository = ReferenceDatasetRepository(session)

        await repository.create(
            model_version_id=version_id,
            revision=1,
            feature_statistics={"temperature": {"mean": 25.0}},
            sample_count=100,
        )

    with pytest.raises(IntegrityError):
        async with test_session_factory.begin() as session:
            repository = ReferenceDatasetRepository(session)

            await repository.create(
                model_version_id=version_id,
                revision=1,
                feature_statistics={"temperature": {"mean": 30.0}},
                sample_count=100,
            )


@pytest.mark.asyncio
async def test_zero_sample_count_is_rejected(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """Reference datasets must contain at least one observation."""

    version_id, _ = reference_model_versions

    with pytest.raises(IntegrityError):
        async with test_session_factory.begin() as session:
            repository = ReferenceDatasetRepository(session)

            await repository.create(
                model_version_id=version_id,
                revision=1,
                feature_statistics={"temperature": {"mean": 25.0}},
                sample_count=0,
            )


@pytest.mark.asyncio
async def test_zero_revision_is_rejected(
    test_session_factory: async_sessionmaker[AsyncSession],
    reference_model_versions: tuple[uuid.UUID, uuid.UUID],
):
    """Reference dataset revisions must be positive integers."""

    version_id, _ = reference_model_versions

    with pytest.raises(IntegrityError):
        async with test_session_factory.begin() as session:
            repository = ReferenceDatasetRepository(session)

            await repository.create(
                model_version_id=version_id,
                revision=0,
                feature_statistics={"temperature": {"mean": 25.0}},
                sample_count=100,
            )
