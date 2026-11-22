import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from modelmonitor.infrastructure.base import Base


class PredictionEvent(Base):
    """A prediction produced by a registered model version."""

    __tablename__ = "prediction_events"

    __table_args__ = (
        UniqueConstraint(
            "model_version_id",
            "request_id",
            name="uq_prediction_events_version_request",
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

    request_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    features: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    prediction: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
