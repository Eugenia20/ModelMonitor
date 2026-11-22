"""Edge-case regression tests for unified drift monitoring."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from modelmonitor.services.monitoring import MonitoringService


@pytest.fixture
def monitoring_service():
    """Build a monitoring service with controlled reference and events."""

    organization_id = uuid.uuid4()
    model_id = uuid.uuid4()
    version_id = uuid.uuid4()

    reference = SimpleNamespace(
        id=uuid.uuid4(),
        revision=1,
        feature_statistics={
            "temperature": {
                "type": "numerical",
                "sample_count": 4,
                "min": 10.0,
                "max": 40.0,
                "histogram": {
                    "bin_edges": [10.0, 25.0, 40.0],
                    "counts": [2, 2],
                },
            },
            "category": {
                "type": "categorical",
                "sample_count": 4,
                "category_counts": {"A": 2, "B": 2},
            },
        },
    )

    service = MonitoringService(MagicMock())

    service.model_versions.get_version = AsyncMock(
        return_value=SimpleNamespace(id=version_id)
    )
    service.references.get_latest = AsyncMock(return_value=reference)
    service.predictions.list_by_model_version = AsyncMock(return_value=[])

    return service, organization_id, model_id, version_id


async def generate_report(monitoring_service, samples):
    service, organization_id, model_id, version_id = monitoring_service

    service.predictions.list_by_model_version.return_value = [
        SimpleNamespace(features=features) for features in samples
    ]

    return await service.get_unified_drift_report(
        organization_id=organization_id,
        model_id=model_id,
        version_id=version_id,
    )


@pytest.mark.asyncio
async def test_missing_numerical_values(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": 15.0, "category": "A"},
            {"category": "B"},
            {"temperature": None, "category": "A"},
            {"temperature": 30.0, "category": "B"},
        ],
    )

    result = report["features"]["temperature"]

    assert result["current_sample_count"] == 2
    assert result["invalid_count"] == 2
    assert result["missing_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_boolean_is_not_numerical(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": True, "category": "A"},
            {"temperature": False, "category": "B"},
            {"temperature": 15.0, "category": "A"},
        ],
    )

    result = report["features"]["temperature"]

    assert result["current_sample_count"] == 1
    assert result["invalid_count"] == 2


@pytest.mark.asyncio
async def test_non_finite_numbers_are_invalid(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": float("nan"), "category": "A"},
            {"temperature": float("inf"), "category": "B"},
            {"temperature": float("-inf"), "category": "A"},
            {"temperature": 20.0, "category": "B"},
        ],
    )

    result = report["features"]["temperature"]

    assert result["current_sample_count"] == 1
    assert result["invalid_count"] == 3
    assert result["missing_rate"] == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_out_of_reference_range(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": 5.0, "category": "A"},
            {"temperature": 45.0, "category": "B"},
            {"temperature": 20.0, "category": "A"},
            {"temperature": 30.0, "category": "B"},
        ],
    )

    result = report["features"]["temperature"]

    assert result["below_reference_count"] == 1
    assert result["above_reference_count"] == 1
    assert result["out_of_range_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_all_invalid_numerical_values(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": None, "category": "A"},
            {"temperature": "invalid", "category": "B"},
            {"temperature": True, "category": "A"},
        ],
    )

    result = report["features"]["temperature"]

    assert result["psi"] is None
    assert result["current_sample_count"] == 0
    assert result["invalid_count"] == 3
    assert result["missing_rate"] == pytest.approx(1.0)
    assert result["out_of_range_rate"] is None


@pytest.mark.asyncio
async def test_unseen_category(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": 15.0, "category": "A"},
            {"temperature": 20.0, "category": "C"},
        ],
    )

    result = report["features"]["category"]

    assert result["unseen_categories"] == ["C"]
    assert result["unseen_category_count"] == 1
    assert result["unseen_category_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_all_invalid_categorical_values(monitoring_service):
    report = await generate_report(
        monitoring_service,
        [
            {"temperature": 15.0, "category": None},
            {"temperature": 20.0, "category": ""},
            {"temperature": 25.0, "category": 123},
        ],
    )

    result = report["features"]["category"]

    assert result["psi"] is None
    assert result["current_sample_count"] == 0
    assert result["invalid_count"] == 3
    assert result["missing_rate"] == pytest.approx(1.0)
    assert result["unseen_category_rate"] is None
