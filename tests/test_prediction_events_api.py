import uuid
from datetime import UTC, datetime

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from modelmonitor.models.model import Model
from modelmonitor.models.model_version import ModelVersion
from modelmonitor.models.organization import Organization
from modelmonitor.models.prediction_event import PredictionEvent


@pytest.mark.asyncio
async def test_create_prediction_event_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Verify that the API stores a valid prediction event."""

    model = Model(
        organization_id=test_organization.id,
        name=f"API Prediction Test {uuid.uuid4().hex}",
        description="Testing HTTP prediction ingestion.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    request_id = f"api-prediction-{uuid.uuid4().hex}"

    payload = {
        "request_id": request_id,
        "features": {"temperature": 85.5},
        "prediction": {"failure_probability": 0.87},
        "predicted_at": datetime.now(UTC).isoformat(),
    }

    response = await client.post(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model.id}"
            f"/versions/{version_id}"
            "/predictions"
        ),
        json=payload,
    )

    assert response.status_code == 201, response.text

    data = response.json()

    assert data["request_id"] == request_id
    assert data["model_version_id"] == str(version_id)
    assert data["features"] == payload["features"]
    assert data["prediction"] == payload["prediction"]
    assert "id" in data
    assert "created_at" in data

    async with test_session_factory() as session:
        result = await session.execute(
            select(PredictionEvent).where(PredictionEvent.id == uuid.UUID(data["id"]))
        )

        stored_event = result.scalar_one_or_none()

        assert stored_event is not None
        assert stored_event.request_id == request_id
        assert stored_event.model_version_id == version_id
        assert stored_event.features == payload["features"]
        assert stored_event.prediction == payload["prediction"]


@pytest.mark.asyncio
async def test_reject_invalid_prediction_features_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Reject prediction features that violate the model schema."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Features API Test {uuid.uuid4().hex}",
        description="Testing invalid prediction features.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    request_id = f"invalid-features-{uuid.uuid4().hex}"

    response = await client.post(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model.id}"
            f"/versions/{version_id}"
            "/predictions"
        ),
        json={
            "request_id": request_id,
            "features": {"temperature": "very hot"},
            "prediction": {"failure_probability": 0.87},
            "predicted_at": datetime.now(UTC).isoformat(),
        },
    )

    assert response.status_code == 422, response.text
    assert "Invalid prediction features" in response.json()["detail"]

    async with test_session_factory() as session:
        result = await session.scalar(
            select(PredictionEvent.id).where(PredictionEvent.request_id == request_id)
        )

        assert result is None


@pytest.mark.asyncio
async def test_reject_duplicate_prediction_request_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Return HTTP 409 when a prediction request is duplicated."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Duplicate API Test {uuid.uuid4().hex}",
        description="Testing duplicate prediction API requests.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    request_id = f"duplicate-api-{uuid.uuid4().hex}"

    payload = {
        "request_id": request_id,
        "features": {"temperature": 85.5},
        "prediction": {"failure_probability": 0.87},
        "predicted_at": datetime.now(UTC).isoformat(),
    }

    url = (
        f"/api/v1/organizations/{test_organization.id}"
        f"/models/{model.id}"
        f"/versions/{version_id}"
        "/predictions"
    )

    first_response = await client.post(url, json=payload)

    assert first_response.status_code == 201, first_response.text

    second_response = await client.post(url, json=payload)

    assert second_response.status_code == 409, second_response.text
    assert "request ID already exists" in second_response.json()["detail"]

    async with test_session_factory() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(PredictionEvent)
            .where(
                PredictionEvent.model_version_id == version_id,
                PredictionEvent.request_id == request_id,
            )
        )

        assert count == 1


@pytest.mark.asyncio
async def test_prediction_api_model_version_not_found(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Return HTTP 404 for a nonexistent model version."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Missing Version API Test {uuid.uuid4().hex}",
        description="Testing missing model version handling.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()
        model_id = model.id

    missing_version_id = uuid.uuid4()

    payload = {
        "request_id": f"missing-version-{uuid.uuid4().hex}",
        "features": {"temperature": 85.5},
        "prediction": {"failure_probability": 0.87},
        "predicted_at": datetime.now(UTC).isoformat(),
    }

    response = await client.post(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model_id}"
            f"/versions/{missing_version_id}"
            "/predictions"
        ),
        json=payload,
    )

    assert response.status_code == 404, response.text
    assert "detail" in response.json()

    async with test_session_factory() as session:
        stored_event = await session.scalar(
            select(PredictionEvent.id).where(
                PredictionEvent.request_id == payload["request_id"]
            )
        )

        assert stored_event is None


@pytest.mark.asyncio
async def test_reject_invalid_prediction_output_api(
    client: AsyncClient,
    test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Return HTTP 422 when prediction output violates its schema."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Invalid Output API Test {uuid.uuid4().hex}",
        description="Testing invalid prediction output.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    request_id = f"invalid-output-{uuid.uuid4().hex}"

    response = await client.post(
        (
            f"/api/v1/organizations/{test_organization.id}"
            f"/models/{model.id}"
            f"/versions/{version_id}"
            "/predictions"
        ),
        json={
            "request_id": request_id,
            "features": {"temperature": 85.5},
            "prediction": {"failure_probability": "very likely"},
            "predicted_at": datetime.now(UTC).isoformat(),
        },
    )

    assert response.status_code == 422, response.text
    assert "Invalid prediction output" in response.json()["detail"]

    async with test_session_factory() as session:
        stored_event = await session.scalar(
            select(PredictionEvent.id).where(PredictionEvent.request_id == request_id)
        )

        assert stored_event is None


@pytest.mark.asyncio
async def test_prediction_api_rejects_other_organization(
    client: AsyncClient,
    test_organization: Organization,
    second_test_organization: Organization,
    test_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Reject access to a model through another organization's ID."""

    model = Model(
        organization_id=test_organization.id,
        name=f"Organization Isolation Test {uuid.uuid4().hex}",
        description="Testing prediction organization isolation.",
        task_type="classification",
    )

    async with test_session_factory.begin() as session:
        session.add(model)
        await session.flush()

        version = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            feature_schema={
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
                "required": ["temperature"],
            },
            prediction_schema={
                "type": "object",
                "properties": {
                    "failure_probability": {"type": "number"},
                },
                "required": ["failure_probability"],
            },
        )

        session.add(version)
        await session.flush()
        version_id = version.id

    request_id = f"cross-org-{uuid.uuid4().hex}"

    response = await client.post(
        (
            f"/api/v1/organizations/{second_test_organization.id}"
            f"/models/{model.id}"
            f"/versions/{version_id}"
            "/predictions"
        ),
        json={
            "request_id": request_id,
            "features": {"temperature": 85.5},
            "prediction": {"failure_probability": 0.87},
            "predicted_at": datetime.now(UTC).isoformat(),
        },
    )

    assert response.status_code == 404, response.text

    async with test_session_factory() as session:
        stored_event = await session.scalar(
            select(PredictionEvent.id).where(PredictionEvent.request_id == request_id)
        )

        assert stored_event is None
