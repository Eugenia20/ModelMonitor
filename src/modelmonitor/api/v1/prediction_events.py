import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_db
from modelmonitor.schemas.prediction_event import (
    PredictionEventCreate,
    PredictionEventRead,
)
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import ModelVersionNotFoundError
from modelmonitor.services.prediction_event import (
    DuplicatePredictionEventError,
    InvalidPredictionEventError,
    PredictionEventService,
)

router = APIRouter(
    prefix=(
        "/organizations/{organization_id}"
        "/models/{model_id}"
        "/versions/{version_id}"
        "/predictions"
    ),
    tags=["Prediction Events"],
)


@router.post(
    "",
    response_model=PredictionEventRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_prediction_event(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    payload: PredictionEventCreate,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> PredictionEventRead:
    """Validate and store a prediction for a registered model version."""

    service = PredictionEventService(session)

    try:
        event = await service.create_event(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            data=payload,
        )

    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except InvalidPredictionEventError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except DuplicatePredictionEventError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return PredictionEventRead.model_validate(event)
