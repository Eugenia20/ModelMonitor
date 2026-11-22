import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_db
from modelmonitor.schemas.model_version import (
    ModelVersionCreate,
    ModelVersionResponse,
)
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import (
    ModelVersionAlreadyExistsError,
    ModelVersionService,
)

router = APIRouter(
    prefix="/organizations/{organization_id}/models/{model_id}/versions",
    tags=["Model Versions"],
)


@router.post(
    "",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_model_version(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    payload: ModelVersionCreate,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ModelVersionResponse:
    service = ModelVersionService(session)

    try:
        model_version = await service.create_version(
            organization_id=organization_id,
            model_id=model_id,
            data=payload,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ModelVersionAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return ModelVersionResponse.model_validate(model_version)
