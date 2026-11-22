import uuid

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization


async def test_create_model_version_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"API Test Model {uuid.uuid4().hex}",
        description="Testing model version API.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
                "pressure": {"type": "number"},
            },
            "required": ["temperature", "pressure"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"

    response = await client.post(url, json=payload)

    assert response.status_code == 201, response.text

    data = response.json()

    assert data["model_id"] == str(model.id)
    assert data["version"] == "1.0.0"
    assert data["feature_schema"] == payload["feature_schema"]
    assert data["prediction_schema"] == payload["prediction_schema"]
    assert "id" in data
    assert "created_at" in data


async def test_duplicate_model_version_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"Duplicate API Test {uuid.uuid4().hex}",
        description="Testing duplicate model version registration.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"

    first_response = await client.post(url, json=payload)

    assert first_response.status_code == 201, first_response.text

    second_response = await client.post(url, json=payload)

    assert second_response.status_code == 409, second_response.text
    assert "already exists" in second_response.json()["detail"]


async def test_create_version_for_nonexistent_model_api(
    client: AsyncClient,
    test_organization: Organization,
) -> None:
    nonexistent_model_id = uuid.uuid4()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = (
        f"/api/v1/organizations/{test_organization.id}"
        f"/models/{nonexistent_model_id}/versions"
    )

    response = await client.post(url, json=payload)

    assert response.status_code == 404, response.text
    assert "not found" in response.json()["detail"].lower()


async def test_cannot_create_version_for_another_organization_api(
    client: AsyncClient,
    test_organization: Organization,
    second_test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"Organization Isolation API Test {uuid.uuid4().hex}",
        description="Testing cross-organization model version access.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = (
        f"/api/v1/organizations/{second_test_organization.id}"
        f"/models/{model.id}/versions"
    )

    response = await client.post(url, json=payload)

    assert response.status_code == 404, response.text

    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )

        assert result.scalars().all() == []


async def test_invalid_model_version_format_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Version API Test {uuid.uuid4().hex}",
        description="Testing model version format validation.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "version-one",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"

    response = await client.post(url, json=payload)

    assert response.status_code == 422, response.text

    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )

        assert result.scalars().all() == []


async def test_invalid_feature_schema_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Feature Schema Test {uuid.uuid4().hex}",
        description="Testing invalid feature JSON Schema.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "not_a_real_type",
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    url = f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"

    response = await client.post(url, json=payload)

    assert response.status_code == 422, response.text

    # Invalid schemas must not be saved.
    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )

        assert result.scalars().all() == []


async def test_invalid_prediction_schema_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Prediction Schema Test {uuid.uuid4().hex}",
        description="Testing invalid prediction JSON Schema.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "not_a_real_type",
        },
    }

    url = f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"

    response = await client.post(url, json=payload)

    assert response.status_code == 422, response.text

    # Ensure the invalid version was not saved.
    async with test_session_factory() as session:
        result = await session.execute(
            select(ModelVersion).where(ModelVersion.model_id == model.id)
        )

        assert result.scalars().all() == []


async def test_get_model_version_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = Model(
        organization_id=test_organization.id,
        name=f"GET Version API Test {uuid.uuid4().hex}",
        description="Testing model version retrieval.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    base_url = (
        f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"
    )

    create_response = await client.post(base_url, json=payload)

    assert create_response.status_code == 201, create_response.text

    version_id = create_response.json()["id"]

    get_response = await client.get(f"{base_url}/{version_id}")

    assert get_response.status_code == 200, get_response.text

    data = get_response.json()

    assert data["id"] == version_id
    assert data["model_id"] == str(model.id)
    assert data["version"] == "1.0.0"
    assert data["feature_schema"] == payload["feature_schema"]
    assert data["prediction_schema"] == payload["prediction_schema"]
    assert "created_at" in data


async def test_get_nonexistent_model_version_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Create an existing model.
    model = Model(
        organization_id=test_organization.id,
        name=f"Missing Version API Test {uuid.uuid4().hex}",
        description="Testing HTTP 404 for a nonexistent version.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    # Generate a version ID that does not exist.
    nonexistent_version_id = uuid.uuid4()

    url = (
        f"/api/v1/organizations/{test_organization.id}"
        f"/models/{model.id}/versions/{nonexistent_version_id}"
    )

    response = await client.get(url)

    assert response.status_code == 404, response.text
    assert "not found" in response.json()["detail"].lower()


async def test_cannot_get_version_from_another_organization_api(
    client: AsyncClient,
    test_organization: Organization,
    second_test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Create a model belonging to Organization A.
    model = Model(
        organization_id=test_organization.id,
        name=f"Cross-Org GET Test {uuid.uuid4().hex}",
        description="Testing model version GET isolation.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

    payload = {
        "version": "1.0.0",
        "feature_schema": {
            "type": "object",
            "properties": {
                "temperature": {"type": "number"},
            },
            "required": ["temperature"],
        },
        "prediction_schema": {
            "type": "object",
            "properties": {
                "failure_probability": {"type": "number"},
            },
            "required": ["failure_probability"],
        },
    }

    # Organization A registers the version.
    owner_url = (
        f"/api/v1/organizations/{test_organization.id}/models/{model.id}/versions"
    )

    create_response = await client.post(owner_url, json=payload)
    assert create_response.status_code == 201, create_response.text

    version_id = create_response.json()["id"]

    # Organization B attempts to retrieve Organization A's version.
    other_org_url = (
        f"/api/v1/organizations/{second_test_organization.id}"
        f"/models/{model.id}/versions/{version_id}"
    )

    response = await client.get(other_org_url)

    assert response.status_code == 404, response.text
    assert "not found" in response.json()["detail"].lower()
