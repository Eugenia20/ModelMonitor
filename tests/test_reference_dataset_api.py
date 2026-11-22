"""HTTP integration tests for reference dataset registration."""

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.repositories.reference_dataset import (
    ReferenceDatasetRepository,
)


@pytest.fixture
async def api_reference_model(
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
) -> tuple[uuid.UUID, uuid.UUID]:
    """Create a registered model version for HTTP tests."""

    async with test_session_factory.begin() as session:
        model = Model(
            organization_id=test_organization.id,
            name=f"reference-api-{uuid.uuid4().hex}",
            task_type="classification",
        )
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                    "pressure": {"type": "number"},
                },
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "prediction": {"type": "integer"},
                },
            },
        )

        session.add(version)
        await session.flush()

        return model.id, version.id


@pytest.fixture
def reference_payload():
    """Valid numerical reference samples."""

    return {
        "samples": [
            {"temperature": 20.0, "pressure": 100.0},
            {"temperature": 25.0, "pressure": 105.0},
            {"temperature": 30.0, "pressure": 110.0},
        ],
        "bin_count": 2,
    }


def reference_url(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
) -> str:
    """Build the reference dataset endpoint URL."""

    return (
        f"/api/v1/organizations/{organization_id}"
        f"/models/{model_id}"
        f"/versions/{version_id}"
        "/reference-datasets"
    )


@pytest.mark.asyncio
async def test_register_reference_returns_201(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """Successful registration returns a stored baseline."""

    model_id, version_id = api_reference_model

    response = await client.post(
        reference_url(test_organization.id, model_id, version_id),
        json=reference_payload,
    )

    assert response.status_code == 201, response.text

    data = response.json()

    assert data["revision"] == 1
    assert data["sample_count"] == 3
    assert data["model_version_id"] == str(version_id)

    temperature = data["feature_statistics"]["temperature"]

    assert temperature["mean"] == pytest.approx(25.0)
    assert temperature["histogram"]["counts"] == [1, 2]

    assert data["id"]
    assert data["created_at"]


@pytest.mark.asyncio
async def test_registered_reference_persists(
    client: AsyncClient,
    test_session_factory: async_sessionmaker[AsyncSession],
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """The HTTP endpoint must persist its result to PostgreSQL."""

    model_id, version_id = api_reference_model

    response = await client.post(
        reference_url(test_organization.id, model_id, version_id),
        json=reference_payload,
    )

    assert response.status_code == 201, response.text

    reference_id = uuid.UUID(response.json()["id"])

    async with test_session_factory() as session:
        repository = ReferenceDatasetRepository(session)

        stored = await repository.get_by_id(
            reference_dataset_id=reference_id,
            model_version_id=version_id,
        )

        assert stored is not None
        assert stored.revision == 1
        assert stored.sample_count == 3


@pytest.mark.asyncio
async def test_invalid_reference_returns_422(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
):
    """Invalid numerical observations return HTTP 422."""

    model_id, version_id = api_reference_model

    response = await client.post(
        reference_url(test_organization.id, model_id, version_id),
        json={
            "samples": [{"temperature": None, "pressure": 100.0}],
            "bin_count": 2,
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_nonexistent_version_returns_404(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """Unknown model versions return HTTP 404."""

    model_id, _ = api_reference_model

    response = await client.post(
        reference_url(
            test_organization.id,
            model_id,
            uuid.uuid4(),
        ),
        json=reference_payload,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_list_reference_datasets_returns_revisions(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """GET collection returns revisions newest first."""

    model_id, version_id = api_reference_model
    url = reference_url(test_organization.id, model_id, version_id)

    for _ in range(3):
        response = await client.post(url, json=reference_payload)
        assert response.status_code == 201, response.text

    response = await client.get(url)

    assert response.status_code == 200, response.text
    assert [item["revision"] for item in response.json()] == [3, 2, 1]


@pytest.mark.asyncio
async def test_get_latest_reference_dataset(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """GET latest returns the newest registered baseline."""

    model_id, version_id = api_reference_model
    url = reference_url(test_organization.id, model_id, version_id)

    first = await client.post(url, json=reference_payload)
    second = await client.post(url, json=reference_payload)

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text

    response = await client.get(f"{url}/latest")

    assert response.status_code == 200, response.text
    assert response.json()["revision"] == 2
    assert response.json()["id"] == second.json()["id"]


@pytest.mark.asyncio
async def test_get_reference_dataset_by_id(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """GET by ID returns the requested baseline."""

    model_id, version_id = api_reference_model
    url = reference_url(test_organization.id, model_id, version_id)

    created = await client.post(url, json=reference_payload)
    assert created.status_code == 201, created.text

    reference_id = created.json()["id"]

    response = await client.get(f"{url}/{reference_id}")

    assert response.status_code == 200, response.text
    assert response.json()["id"] == reference_id
    assert response.json()["sample_count"] == 3
    assert (
        response.json()["feature_statistics"] == (created.json()["feature_statistics"])
    )


@pytest.mark.asyncio
async def test_latest_reference_returns_404_when_empty(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
):
    """GET latest returns 404 when no baseline exists."""

    model_id, version_id = api_reference_model
    url = reference_url(test_organization.id, model_id, version_id)

    response = await client.get(f"{url}/latest")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_unknown_reference_id_returns_404(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
):
    """GET by ID returns 404 for an unknown baseline."""

    model_id, version_id = api_reference_model
    url = reference_url(test_organization.id, model_id, version_id)

    response = await client.get(f"{url}/{uuid.uuid4()}")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_wrong_organization_cannot_read_references(
    client: AsyncClient,
    test_organization: Organization,
    api_reference_model,
    reference_payload,
):
    """An incorrect organization ID cannot access model baselines."""

    model_id, version_id = api_reference_model

    correct_url = reference_url(
        test_organization.id,
        model_id,
        version_id,
    )

    created = await client.post(
        correct_url,
        json=reference_payload,
    )

    assert created.status_code == 201, created.text

    wrong_url = reference_url(
        uuid.uuid4(),
        model_id,
        version_id,
    )

    list_response = await client.get(wrong_url)
    latest_response = await client.get(f"{wrong_url}/latest")
    specific_response = await client.get(f"{wrong_url}/{created.json()['id']}")

    assert list_response.status_code == 404
    assert latest_response.status_code == 404
    assert specific_response.status_code == 404
