from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PredictionEventCreate(BaseModel):
    """Data required to record an ML prediction."""

    request_id: str = Field(
        min_length=1,
        max_length=255,
    )

    features: dict[str, Any]

    prediction: dict[str, Any]

    predicted_at: datetime


class PredictionEventRead(BaseModel):
    """Prediction event returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_version_id: UUID
    request_id: str
    features: dict[str, Any]
    prediction: dict[str, Any]
    predicted_at: datetime
    created_at: datetime
