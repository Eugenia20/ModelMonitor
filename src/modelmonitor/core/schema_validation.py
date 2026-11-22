from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

SUPPORTED_DRAFT = "https://json-schema.org/draft/2020-12/schema"


class InvalidSchemaError(ValueError):
    """Raised when a model data contract is invalid."""


def reject_external_references(value: Any) -> None:
    """Reject external references in model data schemas."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"$ref", "$dynamicRef"}:
                if not isinstance(item, str) or not item.startswith("#"):
                    raise InvalidSchemaError(
                        "External schema references are not supported."
                    )

            reject_external_references(item)

    elif isinstance(value, list):
        for item in value:
            reject_external_references(item)


def validate_object_schema(
    schema: dict[str, Any],
    schema_name: str,
) -> None:
    """Validate a supported JSON Schema object contract."""

    declared_draft = schema.get("$schema")

    if declared_draft is not None and declared_draft != SUPPORTED_DRAFT:
        raise InvalidSchemaError(f"{schema_name} must use JSON Schema Draft 2020-12.")

    reject_external_references(schema)

    try:
        Draft202012Validator.check_schema(schema)

    except SchemaError as exc:
        raise InvalidSchemaError(f"Invalid {schema_name}: {exc.message}") from exc

    if schema.get("type") != "object":
        raise InvalidSchemaError(f"{schema_name} must define an object.")

    properties = schema.get("properties")

    if not isinstance(properties, dict) or not properties:
        raise InvalidSchemaError(f"{schema_name} must define at least one property.")

    required = schema.get("required", [])

    unknown_required = set(required) - set(properties)

    if unknown_required:
        raise InvalidSchemaError(
            f"{schema_name} contains undefined required properties: "
            f"{', '.join(sorted(unknown_required))}."
        )
