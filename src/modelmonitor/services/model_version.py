import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.model_version import ModelVersion
from modelmonitor.repositories.model_version import ModelVersionRepository
from modelmonitor.schemas.model_version import ModelVersionCreate
from modelmonitor.services.model import ModelNotFoundError, ModelService


class ModelVersionAlreadyExistsError(Exception):
    """Raised when a version already exists for a model."""


class ModelVersionNotFoundError(Exception):
    """Raised when a requested model version does not exist."""


class ModelVersionService:
    """Business logic for registering and retrieving model versions."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repository = ModelVersionRepository(session)
        self.model_service = ModelService(session)

    async def create_version(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        data: ModelVersionCreate,
    ) -> ModelVersion:
        """Register a new immutable version for an existing model."""
        try:
            async with self.session.begin():
                await self.model_service.get_model(
                    organization_id=organization_id,
                    model_id=model_id,
                )

                existing = await self.repository.get_by_version(
                    model_id=model_id,
                    version=data.version,
                )

                if existing is not None:
                    raise ModelVersionAlreadyExistsError(
                        f"Version '{data.version}' already exists for this model."
                    )

                model_version = await self.repository.create(
                    model_id=model_id,
                    version=data.version,
                    feature_schema=data.feature_schema,
                    prediction_schema=data.prediction_schema,
                )

            return model_version

        except IntegrityError as exc:
            sqlstate = getattr(exc.orig, "sqlstate", None)

            if sqlstate == "23505":
                raise ModelVersionAlreadyExistsError(
                    f"Version '{data.version}' already exists for this model."
                ) from exc

            if sqlstate == "23503":
                raise ModelNotFoundError(
                    f"Model '{model_id}' not found in this organization."
                ) from exc

            raise

    async def get_version(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
    ) -> ModelVersion:
        """Retrieve a model version within its organization."""
        await self.model_service.get_model(
            organization_id=organization_id,
            model_id=model_id,
        )

        model_version = await self.repository.get_by_id(
            model_id=model_id,
            version_id=version_id,
        )

        if model_version is None:
            raise ModelVersionNotFoundError(f"Model version '{version_id}' not found.")

        return model_version
