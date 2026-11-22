"""Versioned reference dataset metadata for model monitoring."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from modelmonitor.infrastructure.base import Base


class ReferenceDataset(Base):
    """Immutable reference statistics associated with a model version."""

    __tablename__ = "reference_datasets"

    __table_args__ = (
        UniqueConstraint(
            "model_version_id",
            "revision",
            name="uq_reference_datasets_model_version_revision",
        ),
        CheckConstraint(
            "revision > 0",
            name="positive_revision",
        ),
        CheckConstraint(
            "sample_count > 0",
            name="positive_sample_count",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    model_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    revision: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    feature_statistics: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    sample_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
