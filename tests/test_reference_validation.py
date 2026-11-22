"""Unit tests for numerical reference dataset validation."""

import math

import pytest

from modelmonitor.services.reference_validation import (
    ReferenceValidationError,
    validate_numerical_reference,
)


@pytest.fixture
def feature_schema():
    """A model-agnostic feature schema."""
    return {
        "type": "object",
        "properties": {
            "temperature": {"type": "number"},
            "pressure": {"type": "number"},
            "machine_type": {"type": "string"},
        },
    }


def test_valid_numerical_reference(feature_schema):
    """Valid numerical samples should be extracted."""

    samples = [
        {
            "temperature": 20.5,
            "pressure": 100.0,
            "machine_type": "A",
        },
        {
            "temperature": 22.0,
            "pressure": 105.0,
            "machine_type": "B",
        },
    ]

    result = validate_numerical_reference(
        samples=samples,
        feature_schema=feature_schema,
    )

    assert result == {
        "temperature": [20.5, 22.0],
        "pressure": [100.0, 105.0],
    }


def test_empty_reference_rejected(feature_schema):
    """Empty reference datasets must be rejected."""

    with pytest.raises(ReferenceValidationError):
        validate_numerical_reference(
            samples=[],
            feature_schema=feature_schema,
        )


def test_missing_numerical_feature_rejected(feature_schema):
    """Required numerical baseline values cannot be missing."""

    samples = [
        {
            "temperature": 20.5,
            "machine_type": "A",
        }
    ]

    with pytest.raises(
        ReferenceValidationError,
        match="missing feature",
    ):
        validate_numerical_reference(
            samples=samples,
            feature_schema=feature_schema,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        "not-a-number",
        None,
        True,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_numerical_values_rejected(
    feature_schema,
    invalid_value,
):
    """Invalid or non-finite numerical values must be rejected."""

    samples = [
        {
            "temperature": invalid_value,
            "pressure": 100.0,
        }
    ]

    with pytest.raises(ReferenceValidationError):
        validate_numerical_reference(
            samples=samples,
            feature_schema=feature_schema,
        )


def test_integer_feature_accepts_integer():
    """Integer features should accept valid integer values."""

    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
        },
    }

    result = validate_numerical_reference(
        samples=[{"count": 5}, {"count": 10}],
        feature_schema=schema,
    )

    assert result == {"count": [5.0, 10.0]}


def test_integer_feature_rejects_float():
    """Integer features must reject floating-point values."""

    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
        },
    }

    with pytest.raises(
        ReferenceValidationError,
        match="requires an integer",
    ):
        validate_numerical_reference(
            samples=[{"count": 5.5}],
            feature_schema=schema,
        )


def test_schema_without_numerical_features_rejected():
    """Numerical validation requires at least one numerical feature."""

    schema = {
        "type": "object",
        "properties": {
            "category": {"type": "string"},
        },
    }

    with pytest.raises(
        ReferenceValidationError,
        match="No numerical features",
    ):
        validate_numerical_reference(
            samples=[{"category": "A"}],
            feature_schema=schema,
        )


def test_invalid_feature_schema_rejected():
    """Schemas without properties must be rejected."""

    with pytest.raises(
        ReferenceValidationError,
        match="must define properties",
    ):
        validate_numerical_reference(
            samples=[{"temperature": 20.0}],
            feature_schema={"type": "object"},
        )
