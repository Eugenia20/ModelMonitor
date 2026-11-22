"""Pydantic schemas for reference dataset registration and retrieval."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ReferenceDatasetCreate(BaseModel):
    """Request schema for registering a numerical reference baseline."""

    samples: list[dict[str, Any]] = Field(
        min_length=1,
        description="Reference feature observations.",
    )
    bin_count: int = Field(
        default=10,
        ge=2,
        le=100,
        description="Number of histogram bins per numerical feature.",
    )


class ReferenceDatasetResponse(BaseModel):
    """Response schema for a stored reference dataset."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_version_id: uuid.UUID
    revision: int
    sample_count: int
    feature_statistics: dict[str, Any]
    created_at: datetime
