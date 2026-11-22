import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_db
from modelmonitor.schemas.model import ModelCreate, ModelResponse
from modelmonitor.services.model import (
    ModelAlreadyExistsError,
    ModelNotFoundError,
    ModelService,
    OrganizationNotFoundError,
)

router = APIRouter(
    prefix="/organizations/{organization_id}/models",
    tags=["Models"],
)

DatabaseSession = Annotated[AsyncSession, Depends(get_db)]


@router.post(
    "",
    response_model=ModelResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a model",
    responses={
        404: {"description": "Organization not found"},
        409: {"description": "Model already exists"},
    },
)
async def create_model(
    organization_id: uuid.UUID,
    data: ModelCreate,
    session: DatabaseSession,
) -> ModelResponse:
    service = ModelService(session)

    try:
        model = await service.create_model(
            organization_id=organization_id,
            data=data,
        )

    except OrganizationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ModelAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return ModelResponse.model_validate(model)


@router.get(
    "",
    response_model=list[ModelResponse],
    summary="List organization models",
    responses={
        404: {"description": "Organization not found"},
    },
)
async def list_models(
    organization_id: uuid.UUID,
    session: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ModelResponse]:
    service = ModelService(session)

    try:
        models = await service.list_models(
            organization_id=organization_id,
            limit=limit,
            offset=offset,
        )

    except OrganizationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return [ModelResponse.model_validate(model) for model in models]


@router.get(
    "/{model_id}",
    response_model=ModelResponse,
    summary="Retrieve a model",
    responses={
        404: {"description": "Model not found"},
    },
)
async def get_model(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    session: DatabaseSession,
) -> ModelResponse:
    service = ModelService(session)

    try:
        model = await service.get_model(
            organization_id=organization_id,
            model_id=model_id,
        )

    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return ModelResponse.model_validate(model)
