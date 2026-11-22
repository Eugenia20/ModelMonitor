import uuid

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
)

from modelmonitor.models.organization import Organization


async def test_create_organization(
    client: AsyncClient,
    organization_slug: str,
) -> None:
    response = await client.post(
        "/api/v1/organizations",
        json={
            "name": "Test Organization",
            "slug": organization_slug,
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["name"] == "Test Organization"
    assert data["slug"] == organization_slug
    assert data["id"]
    assert data["created_at"]

    uuid.UUID(data["id"])


async def test_duplicate_organization(
    client: AsyncClient,
    organization_slug: str,
) -> None:
    payload = {
        "name": "Test Organization",
        "slug": organization_slug,
    }

    first_response = await client.post(
        "/api/v1/organizations",
        json=payload,
    )

    assert first_response.status_code == 201

    second_response = await client.post(
        "/api/v1/organizations",
        json=payload,
    )

    assert second_response.status_code == 409
    assert "already exists" in second_response.json()["detail"]


async def test_invalid_organization(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/organizations",
        json={
            "name": "",
            "slug": "Invalid Slug!",
        },
    )

    assert response.status_code == 422

    errors = response.json()["detail"]
    invalid_fields = {error["loc"][-1] for error in errors}

    assert "name" in invalid_fields
    assert "slug" in invalid_fields


async def test_organization_persistence(
    client: AsyncClient,
    organization_slug: str,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    response = await client.post(
        "/api/v1/organizations",
        json={
            "name": "Persistence Test",
            "slug": organization_slug,
        },
    )

    assert response.status_code == 201

    organization_id = uuid.UUID(response.json()["id"])

    async with test_session_factory() as session:
        result = await session.execute(
            select(Organization).where(Organization.id == organization_id)
        )

        organization = result.scalar_one_or_none()

        assert organization is not None
        assert organization.name == "Persistence Test"
        assert organization.slug == organization_slug
