"""Service layer for versioned reference datasets."""

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.reference_dataset import ReferenceDataset
from modelmonitor.repositories.reference_dataset import ReferenceDatasetRepository
from modelmonitor.services.model_version import ModelVersionService
from modelmonitor.services.reference_statistics import (
    calculate_categorical_reference_statistics,
    calculate_numerical_reference_statistics,
)
from modelmonitor.services.reference_validation import (
    validate_categorical_reference,
    validate_numerical_reference,
    validate_unified_reference,
)


class ReferenceDatasetNotFoundError(Exception):
    """Raised when a reference dataset or model version is not found."""


class ReferenceDatasetService:
    """Manage versioned reference datasets."""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = ReferenceDatasetRepository(session)
        self.model_versions = ModelVersionService(session)

    async def get_reference_dataset(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        reference_dataset_id: uuid.UUID,
    ) -> ReferenceDataset:
        """Retrieve a reference dataset within its organization scope."""
        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        reference = await self.repository.get_by_id(
            reference_dataset_id=reference_dataset_id,
            model_version_id=model_version.id,
        )

        if reference is None:
            raise ReferenceDatasetNotFoundError(
                "Reference dataset not found in the specified scope."
            )

        return reference

    async def get_latest_reference_dataset(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
    ) -> ReferenceDataset | None:
        """Retrieve the latest reference dataset revision."""
        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        return await self.repository.get_latest(
            model_version_id=model_version.id,
        )

    async def list_reference_datasets(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ReferenceDataset]:
        """List reference dataset revisions for a model version."""
        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        return await self.repository.list_by_model_version(
            model_version_id=model_version.id,
        )

    async def _register_reference(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        samples: Sequence[Mapping[str, Any]],
        reference_type: str,
        bin_count: int = 10,
    ) -> ReferenceDataset:
        """Register a numerical, categorical, or unified reference atomically."""
        if self.session.in_transaction():
            raise RuntimeError("Reference registration requires a new transaction.")

        async with self.session.begin():
            statement = (
                select(ModelVersion)
                .join(Model, ModelVersion.model_id == Model.id)
                .where(
                    ModelVersion.id == version_id,
                    ModelVersion.model_id == model_id,
                    Model.organization_id == organization_id,
                )
                .with_for_update(of=ModelVersion)
            )

            result = await self.session.execute(statement)
            model_version = result.scalar_one_or_none()

            if model_version is None:
                raise ReferenceDatasetNotFoundError(
                    "Model version not found in the specified scope."
                )

            if reference_type == "unified":
                numerical_features, categorical_features = validate_unified_reference(
                    samples=samples,
                    feature_schema=model_version.feature_schema,
                )

                feature_statistics: dict[str, dict[str, Any]] = {}

                if numerical_features:
                    feature_statistics.update(
                        calculate_numerical_reference_statistics(
                            validated_features=numerical_features,
                            bin_count=bin_count,
                        )
                    )

                if categorical_features:
                    feature_statistics.update(
                        calculate_categorical_reference_statistics(
                            validated_features=categorical_features,
                        )
                    )

            elif reference_type == "numerical":
                validated_numerical = validate_numerical_reference(
                    samples=samples,
                    feature_schema=model_version.feature_schema,
                )

                feature_statistics = calculate_numerical_reference_statistics(
                    validated_features=validated_numerical,
                    bin_count=bin_count,
                )

            elif reference_type == "categorical":
                validated_categorical = validate_categorical_reference(
                    samples=samples,
                    feature_schema=model_version.feature_schema,
                )

                feature_statistics = calculate_categorical_reference_statistics(
                    validated_features=validated_categorical,
                )

            else:
                raise ValueError(f"Unsupported reference type: {reference_type}")

            latest = await self.repository.get_latest(
                model_version_id=model_version.id,
            )

            next_revision = latest.revision + 1 if latest is not None else 1

            reference_dataset = await self.repository.create(
                model_version_id=model_version.id,
                revision=next_revision,
                feature_statistics=feature_statistics,
                sample_count=len(samples),
            )

            return reference_dataset

    async def register_numerical_reference(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        samples: Sequence[Mapping[str, Any]],
        bin_count: int = 10,
    ) -> ReferenceDataset:
        """Register numerical reference statistics."""
        return await self._register_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=samples,
            reference_type="numerical",
            bin_count=bin_count,
        )

    async def register_categorical_reference(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        samples: Sequence[Mapping[str, Any]],
    ) -> ReferenceDataset:
        """Register categorical reference statistics."""
        return await self._register_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=samples,
            reference_type="categorical",
        )

    async def register_reference(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        samples: Sequence[Mapping[str, Any]],
        bin_count: int = 10,
    ) -> ReferenceDataset:
        """Register a unified numerical and categorical reference baseline."""
        return await self._register_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=samples,
            reference_type="unified",
            bin_count=bin_count,
        )
