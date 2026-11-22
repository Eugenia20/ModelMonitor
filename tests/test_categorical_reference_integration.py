"""PostgreSQL integration tests for categorical reference registration."""

import asyncio
import uuid

import pytest

from modelmonitor.services.reference_dataset import (
    ReferenceDatasetNotFoundError,
    ReferenceDatasetService,
)
from modelmonitor.services.reference_validation import ReferenceValidationError

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_categorical_reference_persists(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Categorical statistics survive a new database session."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        reference = await service.register_categorical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        reference_id = reference.id
        assert reference.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        stored = await service.get_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            reference_dataset_id=reference_id,
        )

        assert stored.sample_count == 3
        assert stored.feature_statistics["category"] == {
            "type": "categorical",
            "sample_count": 3,
            "category_counts": {"A": 2, "B": 1},
            "category_proportions": {
                "A": pytest.approx(2 / 3),
                "B": pytest.approx(1 / 3),
            },
            "unique_category_count": 2,
        }
        assert "temperature" not in stored.feature_statistics
        assert "pressure" not in stored.feature_statistics


@pytest.mark.asyncio
async def test_categorical_registration_increments_revisions(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Repeated categorical registrations use sequential revisions."""

    model_id, version_id = registration_model
    revisions = []

    for _ in range(3):
        async with test_session_factory() as session:
            service = ReferenceDatasetService(session)

            reference = await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )

            revisions.append(reference.revision)

    assert revisions == [1, 2, 3]

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        references = await service.list_reference_datasets(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert [reference.revision for reference in references] == [3, 2, 1]


@pytest.mark.asyncio
async def test_invalid_categorical_registration_does_not_persist(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Invalid categorical observations must not be persisted."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=[
                    {
                        "category": None,
                        "temperature": 20.0,
                        "pressure": 100.0,
                    }
                ],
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
async def test_failed_categorical_registration_does_not_consume_revision(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A failed registration must not consume the next revision."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        first = await service.register_categorical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert first.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=[{"category": ""}],
            )

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        second = await service.register_categorical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert second.revision == 2


@pytest.mark.asyncio
async def test_concurrent_categorical_registrations_have_unique_revisions(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Concurrent registrations must not generate duplicate revisions."""

    model_id, version_id = registration_model

    async def register():
        async with test_session_factory() as session:
            service = ReferenceDatasetService(session)

            reference = await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )

            return reference.revision

    revisions = await asyncio.gather(register(), register())

    assert sorted(revisions) == [1, 2]


@pytest.mark.asyncio
async def test_wrong_organization_cannot_register_categorical_reference(
    test_session_factory,
    registration_model,
    reference_samples,
):
    """Registration cannot cross organization boundaries."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_categorical_reference(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_wrong_model_cannot_register_categorical_reference(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A version cannot be registered under an unrelated model."""

    _, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=uuid.uuid4(),
                version_id=version_id,
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_nonexistent_version_cannot_register_categorical_reference(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A nonexistent model version cannot receive a baseline."""

    model_id, _ = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_categorical_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=uuid.uuid4(),
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_numerical_and_categorical_share_revision_sequence(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Both reference types share the model version's revision sequence."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        numerical = await service.register_numerical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert numerical.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        categorical = await service.register_categorical_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert categorical.revision == 2

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        latest = await service.get_latest_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert latest.revision == 2
        assert "category" in latest.feature_statistics
        assert "temperature" not in latest.feature_statistics
