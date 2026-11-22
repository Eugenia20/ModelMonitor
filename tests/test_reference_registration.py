"""Integration tests for numerical reference registration."""

import asyncio
import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.services.reference_dataset import (
    ReferenceDatasetNotFoundError,
    ReferenceDatasetService,
)
from modelmonitor.services.reference_validation import ReferenceValidationError


@pytest.fixture
async def registration_model(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
) -> tuple[uuid.UUID, uuid.UUID]:
    """Create a model version for baseline registration."""

    async with test_session_factory.begin() as session:
        model = Model(
            organization_id=test_organization.id,
            name=f"registration-test-{uuid.uuid4().hex}",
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
                    "category": {"type": "string"},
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

        return model.id, version.id


@pytest.fixture
def reference_samples():
    """Numerical reference observations."""

    return [
        {
            "temperature": 20.0,
            "pressure": 100.0,
            "category": "A",
        },
        {
            "temperature": 25.0,
            "pressure": 105.0,
            "category": "B",
        },
        {
            "temperature": 30.0,
            "pressure": 110.0,
            "category": "A",
        },
    ]


@pytest.mark.asyncio
async def test_register_reference_dataset(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Registration persists numerical baseline statistics."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        reference = await service.register_numerical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
            bin_count=2,
        )

        reference_id = reference.id

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        stored = await service.get_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            reference_dataset_id=reference_id,
        )

        assert stored.revision == 1
        assert stored.sample_count == 3

        temperature = stored.feature_statistics["temperature"]

        assert temperature["mean"] == pytest.approx(25.0)
        assert temperature["histogram"]["counts"] == [1, 2]


@pytest.mark.asyncio
async def test_registration_increments_revision(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Successive registrations receive increasing revisions."""

    model_id, version_id = registration_model

    revisions = []

    for _ in range(3):
        async with test_session_factory() as session:
            service = ReferenceDatasetService(session)

            reference = await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )

            revisions.append(reference.revision)

    assert revisions == [1, 2, 3]


@pytest.mark.asyncio
async def test_invalid_registration_does_not_persist(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Invalid samples must not create a reference dataset."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=[{"temperature": None, "pressure": 100.0}],
            )

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        latest = await service.get_latest_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert latest is None


@pytest.mark.asyncio
async def test_invalid_bin_count_does_not_persist(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Invalid histogram configuration must not persist."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ValueError):
            await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
                bin_count=1,
            )

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        latest = await service.get_latest_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert latest is None


@pytest.mark.asyncio
async def test_concurrent_registration_assigns_unique_revisions(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Concurrent registrations must receive unique revisions."""

    model_id, version_id = registration_model

    async def register_reference():
        async with test_session_factory() as session:
            service = ReferenceDatasetService(session)

            reference = await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
                bin_count=2,
            )

            return reference.revision

    revisions = await asyncio.gather(
        register_reference(),
        register_reference(),
    )

    assert sorted(revisions) == [1, 2]

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        references = await service.list_reference_datasets(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert [item.revision for item in references] == [2, 1]


@pytest.mark.asyncio
async def test_wrong_organization_cannot_register_reference(
    test_session_factory,
    registration_model,
    reference_samples,
):
    """An incorrect organization cannot register a baseline."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_numerical_reference(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_wrong_model_cannot_register_reference(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A model version cannot be registered under another model."""

    _, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=uuid.uuid4(),
                version_id=version_id,
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_nonexistent_version_cannot_register_reference(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A nonexistent model version must be rejected."""

    model_id, _ = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=uuid.uuid4(),
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_failed_registration_does_not_consume_revision(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A failed registration must not consume a revision number."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        first = await service.register_numerical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert first.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_numerical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=[
                    {
                        "temperature": None,
                        "pressure": 100.0,
                    }
                ],
            )

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        second = await service.register_numerical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert second.revision == 2

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        references = await service.list_reference_datasets(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert [item.revision for item in references] == [2, 1]
