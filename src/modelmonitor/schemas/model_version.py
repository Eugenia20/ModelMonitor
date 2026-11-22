import uuid
from datetime import datetime
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from modelmonitor.core.schema_validation import (
    validate_object_schema,
)


class ModelVersionCreate(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    version: str = Field(
        min_length=5,
        max_length=100,
        pattern=r"^(0|[1-9][0-9]*)\."
        r"(0|[1-9][0-9]*)\."
        r"(0|[1-9][0-9]*)$",
        description="Model version in MAJOR.MINOR.PATCH format.",
        examples=["1.0.0"],
    )

    feature_schema: dict[str, Any] = Field(
        description="JSON Schema defining the model input features.",
    )

    prediction_schema: dict[str, Any] = Field(
        description="JSON Schema defining the model output.",
    )

    @field_validator("feature_schema", "prediction_schema")
    @classmethod
    def validate_schema(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        validate_object_schema(
            schema=value,
            schema_name="model data schema",
        )

        return value


class ModelVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    version: str
    feature_schema: dict[str, Any]
    prediction_schema: dict[str, Any]
    created_at: datetime
