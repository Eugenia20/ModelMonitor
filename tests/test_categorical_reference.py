"""Unit tests for categorical reference validation and statistics."""

import pytest

from modelmonitor.services.reference_statistics import (
    ReferenceStatisticsError,
    calculate_categorical_reference_statistics,
)
from modelmonitor.services.reference_validation import (
    ReferenceValidationError,
    validate_categorical_reference,
)

FEATURE_SCHEMA = {
    "type": "object",
    "properties": {
        "device": {"type": "string"},
        "region": {"type": "string"},
        "temperature": {"type": "number"},
    },
}


def test_valid_categorical_reference_is_extracted() -> None:
    samples = [
        {"device": "mobile", "region": "north", "temperature": 10.0},
        {"device": "desktop", "region": "south", "temperature": 20.0},
    ]

    result = validate_categorical_reference(samples, FEATURE_SCHEMA)

    assert result == {
        "device": ["mobile", "desktop"],
        "region": ["north", "south"],
    }


def test_numerical_features_are_ignored() -> None:
    samples = [{"device": "mobile", "region": "north", "temperature": None}]

    result = validate_categorical_reference(samples, FEATURE_SCHEMA)

    assert result["device"] == ["mobile"]
    assert result["region"] == ["north"]
    assert "temperature" not in result


def test_empty_samples_are_rejected() -> None:
    with pytest.raises(ReferenceValidationError, match="empty"):
        validate_categorical_reference([], FEATURE_SCHEMA)


def test_schema_without_properties_is_rejected() -> None:
    with pytest.raises(ReferenceValidationError, match="properties"):
        validate_categorical_reference(
            [{"device": "mobile"}],
            {"type": "object"},
        )


def test_schema_without_categorical_features_is_rejected() -> None:
    with pytest.raises(ReferenceValidationError, match="categorical"):
        validate_categorical_reference(
            [{"temperature": 10.0}],
            {
                "type": "object",
                "properties": {
                    "temperature": {"type": "number"},
                },
            },
        )


def test_missing_categorical_feature_is_rejected() -> None:
    with pytest.raises(ReferenceValidationError, match="missing feature"):
        validate_categorical_reference(
            [{"device": "mobile"}],
            FEATURE_SCHEMA,
        )


@pytest.mark.parametrize("invalid_value", [None, 123, True, "", [], {}])
def test_invalid_categorical_values_are_rejected(invalid_value) -> None:
    with pytest.raises(ReferenceValidationError, match="invalid categorical"):
        validate_categorical_reference(
            [
                {
                    "device": invalid_value,
                    "region": "north",
                }
            ],
            FEATURE_SCHEMA,
        )


def test_non_object_sample_is_rejected() -> None:
    with pytest.raises(ReferenceValidationError, match="must be an object"):
        validate_categorical_reference(
            ["not an object"],
            FEATURE_SCHEMA,
        )


def test_categorical_counts_and_proportions() -> None:
    result = calculate_categorical_reference_statistics(
        {
            "device": ["mobile", "desktop", "mobile", "tablet"],
        }
    )

    device = result["device"]

    assert device["type"] == "categorical"
    assert device["sample_count"] == 4
    assert device["category_counts"] == {
        "desktop": 1,
        "mobile": 2,
        "tablet": 1,
    }
    assert device["category_proportions"] == {
        "desktop": 0.25,
        "mobile": 0.5,
        "tablet": 0.25,
    }
    assert device["unique_category_count"] == 3


def test_multiple_categorical_features() -> None:
    result = calculate_categorical_reference_statistics(
        {
            "device": ["mobile", "desktop"],
            "region": ["north", "north"],
        }
    )

    assert result["device"]["unique_category_count"] == 2
    assert result["region"]["category_counts"] == {"north": 2}


def test_empty_categorical_statistics_are_rejected() -> None:
    with pytest.raises(ReferenceStatisticsError, match="At least one"):
        calculate_categorical_reference_statistics({})


def test_feature_without_observations_is_rejected() -> None:
    with pytest.raises(ReferenceStatisticsError, match="no observations"):
        calculate_categorical_reference_statistics({"device": []})


@pytest.mark.parametrize("invalid_value", [None, 123, True, "", [], {}])
def test_invalid_statistics_values_are_rejected(invalid_value) -> None:
    with pytest.raises(ReferenceStatisticsError, match="invalid categories"):
        calculate_categorical_reference_statistics(
            {"device": ["mobile", invalid_value]}
        )
