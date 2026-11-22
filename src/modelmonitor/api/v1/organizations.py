from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_db
from modelmonitor.schemas.organization import (
    OrganizationCreate,
    OrganizationResponse,
)
from modelmonitor.services.organization import (
    OrganizationAlreadyExistsError,
    OrganizationService,
)

router = APIRouter(
    prefix="/organizations",
    tags=["Organizations"],
)


@router.post(
    "",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an organization",
    responses={
        409: {
            "description": "Organization slug already exists",
            "content": {
                "application/json": {
                    "example": {"detail": "Organization slug already exists."}
                }
            },
        },
    },
)
async def create_organization(
    data: OrganizationCreate,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> OrganizationResponse:
    service = OrganizationService(session)

    try:
        organization = await service.create_organization(data)

    except OrganizationAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return OrganizationResponse.model_validate(organization)
