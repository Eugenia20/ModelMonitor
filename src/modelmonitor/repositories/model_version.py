import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.model_version import ModelVersion


class ModelVersionRepository:
    """Database operations for registered model versions."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_version(
        self,
        model_id: uuid.UUID,
        version: str,
    ) -> ModelVersion | None:
        statement = select(ModelVersion).where(
            ModelVersion.model_id == model_id,
            ModelVersion.version == version,
        )

        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def create(
        self,
        model_id: uuid.UUID,
        version: str,
        feature_schema: dict[str, Any],
        prediction_schema: dict[str, Any],
    ) -> ModelVersion:
        model_version = ModelVersion(
            model_id=model_id,
            version=version,
            feature_schema=feature_schema,
            prediction_schema=prediction_schema,
        )

        self.session.add(model_version)
        await self.session.flush()
        await self.session.refresh(model_version)

        return model_version

    async def get_by_id(
        self,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
    ) -> ModelVersion | None:
        statement = select(ModelVersion).where(
            ModelVersion.model_id == model_id,
            ModelVersion.id == version_id,
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()
