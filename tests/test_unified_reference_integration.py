"""PostgreSQL integration tests for unified reference registration."""

import uuid

import pytest

from modelmonitor.services.reference_dataset import (
    ReferenceDatasetNotFoundError,
    ReferenceDatasetService,
)
from modelmonitor.services.reference_validation import ReferenceValidationError

pytest_plugins = ("tests.test_reference_registration",)


@pytest.mark.asyncio
async def test_unified_reference_persists_both_feature_types(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """A single revision stores numerical and categorical statistics."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        reference = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
            bin_count=2,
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
        assert set(stored.feature_statistics) == {
            "temperature",
            "pressure",
            "category",
        }

        temperature = stored.feature_statistics["temperature"]
        pressure = stored.feature_statistics["pressure"]
        category = stored.feature_statistics["category"]

        assert temperature["type"] == "numerical"
        assert temperature["mean"] == pytest.approx(25.0)
        assert temperature["histogram"]["counts"] == [1, 2]

        assert pressure["type"] == "numerical"
        assert pressure["mean"] == pytest.approx(105.0)

        assert category["type"] == "categorical"
        assert category["category_counts"] == {"A": 2, "B": 1}
        assert category["sample_count"] == 3


@pytest.mark.asyncio
async def test_unified_reference_increments_revision(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Unified registrations share the existing revision sequence."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        first = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert first.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        second = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert second.revision == 2

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        latest = await service.get_latest_reference_dataset(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
        )

        assert latest.revision == 2
        assert "temperature" in latest.feature_statistics
        assert "category" in latest.feature_statistics


@pytest.mark.asyncio
async def test_invalid_categorical_feature_rolls_back_unified_registration(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Invalid categorical data must prevent all statistics from persisting."""

    model_id, version_id = registration_model

    invalid_samples = [
        {
            "temperature": 20.0,
            "pressure": 100.0,
            "category": None,
        }
    ]

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=invalid_samples,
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
async def test_invalid_numerical_feature_rolls_back_unified_registration(
    test_session_factory,
    test_organization,
    registration_model,
):
    """Invalid numerical data must prevent categorical statistics persisting."""

    model_id, version_id = registration_model

    invalid_samples = [
        {
            "temperature": None,
            "pressure": 100.0,
            "category": "A",
        }
    ]

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=invalid_samples,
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
async def test_failed_unified_registration_does_not_consume_revision(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Failed registration must not consume a revision number."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        first = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert first.revision == 1

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceValidationError):
            await service.register_reference(
                organization_id=test_organization.id,
                model_id=model_id,
                version_id=version_id,
                samples=[
                    {
                        "temperature": 20.0,
                        "pressure": 100.0,
                        "category": None,
                    }
                ],
            )

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        second = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert second.revision == 2


@pytest.mark.asyncio
async def test_wrong_organization_cannot_register_unified_reference(
    test_session_factory,
    registration_model,
    reference_samples,
):
    """Unified registration enforces organization isolation."""

    model_id, version_id = registration_model

    async with test_session_factory() as session:
        service = ReferenceDatasetService(session)

        with pytest.raises(ReferenceDatasetNotFoundError):
            await service.register_reference(
                organization_id=uuid.uuid4(),
                model_id=model_id,
                version_id=version_id,
                samples=reference_samples,
            )


@pytest.mark.asyncio
async def test_unified_registration_preserves_existing_numerical_revisions(
    test_session_factory,
    test_organization,
    registration_model,
    reference_samples,
):
    """Unified registration must coexist with legacy numerical references."""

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

        unified = await service.register_reference(
            organization_id=test_organization.id,
            model_id=model_id,
            version_id=version_id,
            samples=reference_samples,
        )

        assert unified.revision == 2
        assert "temperature" in unified.feature_statistics
        assert "category" in unified.feature_statistics
