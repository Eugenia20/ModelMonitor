"""Database operations for versioned reference datasets."""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.reference_dataset import ReferenceDataset


class ReferenceDatasetRepository:
    """Persistence operations for model-version reference baselines."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        model_version_id: uuid.UUID,
        revision: int,
        feature_statistics: dict[str, Any],
        sample_count: int,
    ) -> ReferenceDataset:
        """Create a new reference dataset revision."""

        reference_dataset = ReferenceDataset(
            model_version_id=model_version_id,
            revision=revision,
            feature_statistics=feature_statistics,
            sample_count=sample_count,
        )

        self.session.add(reference_dataset)
        await self.session.flush()

        return reference_dataset

    async def get_by_id(
        self,
        reference_dataset_id: uuid.UUID,
        model_version_id: uuid.UUID,
    ) -> ReferenceDataset | None:
        """Retrieve a reference dataset within a model version."""

        statement = select(ReferenceDataset).where(
            ReferenceDataset.id == reference_dataset_id,
            ReferenceDataset.model_version_id == model_version_id,
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def get_latest(
        self,
        model_version_id: uuid.UUID,
    ) -> ReferenceDataset | None:
        """Retrieve the latest reference dataset revision."""

        statement = (
            select(ReferenceDataset)
            .where(
                ReferenceDataset.model_version_id == model_version_id,
            )
            .order_by(ReferenceDataset.revision.desc())
            .limit(1)
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def list_by_model_version(
        self,
        model_version_id: uuid.UUID,
    ) -> list[ReferenceDataset]:
        """List reference revisions, newest first."""

        statement = (
            select(ReferenceDataset)
            .where(
                ReferenceDataset.model_version_id == model_version_id,
            )
            .order_by(ReferenceDataset.revision.desc())
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())
