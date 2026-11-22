"""Validation of reference samples for model monitoring."""

import math
from collections.abc import Mapping, Sequence
from typing import Any


class ReferenceValidationError(ValueError):
    """Raised when reference samples are invalid."""


def validate_numerical_reference(
    samples: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
) -> dict[str, list[float]]:
    """Validate and extract numerical features from reference samples."""

    if not samples:
        raise ReferenceValidationError("Reference samples cannot be empty.")

    properties = feature_schema.get("properties")

    if not isinstance(properties, dict):
        raise ReferenceValidationError("Feature schema must define properties.")

    numerical_features = {
        name
        for name, definition in properties.items()
        if isinstance(definition, dict)
        and definition.get("type") in ("number", "integer")
    }

    if not numerical_features:
        raise ReferenceValidationError(
            "No numerical features found in the feature schema."
        )

    validated: dict[str, list[float]] = {name: [] for name in numerical_features}

    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ReferenceValidationError(f"Sample {index} must be an object.")

        for feature in numerical_features:
            if feature not in sample:
                raise ReferenceValidationError(
                    f"Sample {index} is missing feature '{feature}'."
                )

            value = sample[feature]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ReferenceValidationError(
                    f"Sample {index} has an invalid numerical value for '{feature}'."
                )

            if properties[feature]["type"] == "integer" and not isinstance(value, int):
                raise ReferenceValidationError(
                    f"Sample {index} requires an integer for '{feature}'."
                )

            validated[feature].append(float(value))

    return validated


def validate_categorical_reference(
    samples: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Validate and extract categorical string features."""

    if not samples:
        raise ReferenceValidationError("Reference samples cannot be empty.")

    properties = feature_schema.get("properties")

    if not isinstance(properties, dict):
        raise ReferenceValidationError("Feature schema must define properties.")

    categorical_features = {
        name
        for name, definition in properties.items()
        if isinstance(definition, dict) and definition.get("type") == "string"
    }

    if not categorical_features:
        raise ReferenceValidationError(
            "No categorical features found in the feature schema."
        )

    validated: dict[str, list[str]] = {name: [] for name in categorical_features}

    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ReferenceValidationError(f"Sample {index} must be an object.")

        for feature in categorical_features:
            if feature not in sample:
                raise ReferenceValidationError(
                    f"Sample {index} is missing feature '{feature}'."
                )

            value = sample[feature]

            if not isinstance(value, str) or not value:
                raise ReferenceValidationError(
                    f"Sample {index} has an invalid categorical value for '{feature}'."
                )

            validated[feature].append(value)

    return validated


def validate_unified_reference(
    samples: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
) -> tuple[dict[str, list[float]], dict[str, list[str]]]:
    """Validate numerical and categorical features in one reference dataset."""

    properties = feature_schema.get("properties")

    if not isinstance(properties, dict):
        raise ReferenceValidationError("Feature schema must define properties.")

    has_numerical = any(
        isinstance(definition, dict) and definition.get("type") in ("number", "integer")
        for definition in properties.values()
    )

    has_categorical = any(
        isinstance(definition, dict) and definition.get("type") == "string"
        for definition in properties.values()
    )

    if not has_numerical and not has_categorical:
        raise ReferenceValidationError(
            "No supported numerical or categorical features found."
        )

    numerical_features: dict[str, list[float]] = {}
    categorical_features: dict[str, list[str]] = {}

    if has_numerical:
        numerical_features = validate_numerical_reference(
            samples=samples,
            feature_schema=feature_schema,
        )

    if has_categorical:
        categorical_features = validate_categorical_reference(
            samples=samples,
            feature_schema=feature_schema,
        )

    return numerical_features, categorical_features
