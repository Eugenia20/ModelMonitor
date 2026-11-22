"""Database operations for ML prediction events."""

import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.schemas.prediction_event import PredictionEventCreate


class PredictionEventRepository:
    """Database operations for ML prediction events."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        model_version_id: uuid.UUID,
        data: PredictionEventCreate,
    ) -> PredictionEvent:
        """Create a prediction event in the current transaction."""

        event = PredictionEvent(
            model_version_id=model_version_id,
            request_id=data.request_id,
            features=data.features,
            prediction=data.prediction,
            predicted_at=data.predicted_at,
        )

        self.session.add(event)
        await self.session.flush()

        return event

    async def list_by_model_version(
        self,
        model_version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[PredictionEvent]:
        """Retrieve prediction events with optional UTC time filtering.

        The interval is [start_time, end_time):
        start inclusive, end exclusive.
        """

        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")

        if offset < 0:
            raise ValueError("offset must be non-negative")

        for value in (start_time, end_time):
            if value is not None and (
                value.tzinfo is None or value.utcoffset() is None
            ):
                raise ValueError("Monitoring timestamps must include a timezone.")

        if start_time is not None and end_time is not None and start_time >= end_time:
            raise ValueError("start_time must be earlier than end_time.")

        statement = select(PredictionEvent).where(
            PredictionEvent.model_version_id == model_version_id
        )

        if start_time is not None:
            statement = statement.where(
                PredictionEvent.predicted_at >= start_time.astimezone(UTC)
            )

        if end_time is not None:
            statement = statement.where(
                PredictionEvent.predicted_at < end_time.astimezone(UTC)
            )

        statement = (
            statement.order_by(
                PredictionEvent.predicted_at.desc(),
                PredictionEvent.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())
