import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.model import Model
from modelmonitor.models.organization import Organization
from modelmonitor.repositories.model import ModelRepository
from modelmonitor.schemas.model import ModelCreate


class OrganizationNotFoundError(Exception):
    """Raised when an organization does not exist."""


class ModelAlreadyExistsError(Exception):
    """Raised when a model name already exists."""


class ModelNotFoundError(Exception):
    """Raised when a model does not exist."""


class ModelService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repository = ModelRepository(session)

    async def _ensure_organization_exists(
        self,
        organization_id: uuid.UUID,
    ) -> None:
        organization = await self.session.get(
            Organization,
            organization_id,
        )

        if organization is None:
            raise OrganizationNotFoundError(
                f"Organization '{organization_id}' not found."
            )

    async def create_model(
        self,
        organization_id: uuid.UUID,
        data: ModelCreate,
    ) -> Model:
        try:
            async with self.session.begin():
                await self._ensure_organization_exists(organization_id)

                existing = await self.repository.get_by_name(
                    organization_id=organization_id,
                    name=data.name,
                )

                if existing is not None:
                    raise ModelAlreadyExistsError(
                        f"Model '{data.name}' already exists in this organization."
                    )

                model = await self.repository.create(
                    organization_id=organization_id,
                    name=data.name,
                    description=data.description,
                    task_type=data.task_type,
                )

            return model

        except IntegrityError as exc:
            sqlstate = getattr(exc.orig, "sqlstate", None)

            if sqlstate == "23505":
                raise ModelAlreadyExistsError(
                    f"Model '{data.name}' already exists in this organization."
                ) from exc

            if sqlstate == "23503":
                raise OrganizationNotFoundError(
                    f"Organization '{organization_id}' not found."
                ) from exc

            raise

    async def list_models(
        self,
        organization_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Model]:
        await self._ensure_organization_exists(organization_id)

        return await self.repository.list_by_organization(
            organization_id=organization_id,
            limit=limit,
            offset=offset,
        )

    async def get_model(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
    ) -> Model:
        model = await self.repository.get_by_id(
            organization_id=organization_id,
            model_id=model_id,
        )

        if model is None:
            raise ModelNotFoundError(
                f"Model '{model_id}' not found in this organization."
            )

        return model
