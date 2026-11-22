import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.model import Model


class ModelRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_name(
        self,
        organization_id: uuid.UUID,
        name: str,
    ) -> Model | None:
        statement = select(Model).where(
            Model.organization_id == organization_id,
            Model.name == name,
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def get_by_id(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
    ) -> Model | None:
        statement = select(Model).where(
            Model.organization_id == organization_id,
            Model.id == model_id,
        )

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def list_by_organization(
        self,
        organization_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Model]:
        statement = (
            select(Model)
            .where(Model.organization_id == organization_id)
            .order_by(
                Model.created_at.desc(),
                Model.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())

    async def create(
        self,
        organization_id: uuid.UUID,
        name: str,
        description: str | None,
        task_type: str,
    ) -> Model:
        model = Model(
            organization_id=organization_id,
            name=name,
            description=description,
            task_type=task_type,
        )

        self.session.add(model)

        await self.session.flush()
        await self.session.refresh(model)

        return model
