import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from modelmonitor.core.config import get_settings
from modelmonitor.infrastructure.database import get_db, get_monitoring_db
from modelmonitor.main import app
from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.models.reference_dataset import ReferenceDataset


@pytest.fixture
async def test_engine() -> AsyncIterator[AsyncEngine]:
    settings = get_settings()

    if not settings.test_database_url:
        raise RuntimeError("Test database URL is not configured.")

    url = make_url(settings.test_database_url)

    if url.database != "modelmonitor_test":
        raise RuntimeError("Tests must use the modelmonitor_test database.")

    engine = create_async_engine(
        settings.test_database_url,
        poolclass=NullPool,
    )

    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def test_session_factory(
    test_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


@pytest.fixture
async def organization_slug(
    test_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[str]:
    slug = f"test-organization-{uuid.uuid4().hex}"

    try:
        yield slug
    finally:
        async with test_session_factory.begin() as session:
            await session.execute(delete(Organization).where(Organization.slug == slug))


@pytest.fixture
async def client(
    test_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncClient]:
    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with test_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    async def override_get_monitoring_db() -> AsyncIterator[AsyncSession]:
        async with test_session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                )
                yield session

    app.dependency_overrides[get_monitoring_db] = override_get_monitoring_db
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_monitoring_db, None)


@pytest.fixture
async def test_organization(
    test_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[Organization]:
    organization = Organization(
        name="Model Registry Test Organization",
        slug=f"test-model-org-{uuid.uuid4().hex}",
    )

    async with test_session_factory.begin() as session:
        session.add(organization)
        await session.flush()
        await session.refresh(organization)

    try:
        yield organization

    finally:
        async with test_session_factory.begin() as session:
            model_ids = select(Model.id).where(Model.organization_id == organization.id)
            version_ids = select(ModelVersion.id).where(
                ModelVersion.model_id.in_(model_ids)
            )

            await session.execute(
                delete(PredictionEvent).where(
                    PredictionEvent.model_version_id.in_(version_ids)
                )
            )

            await session.execute(
                delete(ReferenceDataset).where(
                    ReferenceDataset.model_version_id.in_(version_ids)
                )
            )

            await session.execute(
                delete(ModelVersion).where(ModelVersion.model_id.in_(model_ids))
            )

            await session.execute(
                delete(Model).where(Model.organization_id == organization.id)
            )

            await session.execute(
                delete(Organization).where(Organization.id == organization.id)
            )


@pytest.fixture
async def second_test_organization(
    test_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[Organization]:
    organization = Organization(
        name="Second Test Organization",
        slug=f"test-second-org-{uuid.uuid4().hex}",
    )

    async with test_session_factory.begin() as session:
        session.add(organization)
        await session.flush()
        await session.refresh(organization)

    try:
        yield organization

    finally:
        async with test_session_factory.begin() as session:
            await session.execute(
                delete(Organization).where(Organization.id == organization.id)
            )
