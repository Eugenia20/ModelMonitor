from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.organization import Organization
from modelmonitor.repositories.organization import OrganizationRepository
from modelmonitor.schemas.organization import OrganizationCreate


class OrganizationAlreadyExistsError(Exception):
    """Raised when an organization slug already exists."""


class OrganizationService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repository = OrganizationRepository(session)

    async def create_organization(
        self,
        data: OrganizationCreate,
    ) -> Organization:
        try:
            async with self.session.begin():
                existing = await self.repository.get_by_slug(data.slug)

                if existing is not None:
                    raise OrganizationAlreadyExistsError(
                        f"Organization with slug '{data.slug}' already exists."
                    )

                organization = await self.repository.create(
                    name=data.name,
                    slug=data.slug,
                )

            return organization

        except IntegrityError as exc:
            sqlstate = getattr(exc.orig, "sqlstate", None)

            if sqlstate == "23505":
                raise OrganizationAlreadyExistsError(
                    f"Organization with slug '{data.slug}' already exists."
                ) from exc

            raise
