"""API endpoints for model reference datasets."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_db
from modelmonitor.schemas.reference_dataset import (
    ReferenceDatasetCreate,
    ReferenceDatasetResponse,
)
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import ModelVersionNotFoundError
from modelmonitor.services.reference_dataset import (
    ReferenceDatasetNotFoundError,
    ReferenceDatasetService,
)
from modelmonitor.services.reference_statistics import (
    ReferenceStatisticsError,
)
from modelmonitor.services.reference_validation import (
    ReferenceValidationError,
)

router = APIRouter(
    prefix=(
        "/organizations/{organization_id}"
        "/models/{model_id}"
        "/versions/{version_id}"
        "/reference-datasets"
    ),
    tags=["Reference Datasets"],
)


@router.post(
    "",
    response_model=ReferenceDatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_reference_dataset(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    payload: ReferenceDatasetCreate,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ReferenceDatasetResponse:
    """Register a numerical reference baseline for a model version."""

    service = ReferenceDatasetService(session)

    try:
        reference_dataset = await service.register_numerical_reference(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            samples=payload.samples,
            bin_count=payload.bin_count,
        )

    except ReferenceDatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except (
        ReferenceValidationError,
        ReferenceStatisticsError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return ReferenceDatasetResponse.model_validate(reference_dataset)


@router.get(
    "",
    response_model=list[ReferenceDatasetResponse],
    status_code=status.HTTP_200_OK,
)
async def list_reference_datasets(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> list[ReferenceDatasetResponse]:
    """List reference dataset revisions for a model version."""

    service = ReferenceDatasetService(session)

    try:
        references = await service.list_reference_datasets(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return [
        ReferenceDatasetResponse.model_validate(reference) for reference in references
    ]


@router.get(
    "/latest",
    response_model=ReferenceDatasetResponse,
    status_code=status.HTTP_200_OK,
)
async def get_latest_reference_dataset(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ReferenceDatasetResponse:
    """Retrieve the latest registered reference baseline."""

    service = ReferenceDatasetService(session)

    try:
        reference = await service.get_latest_reference_dataset(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    if reference is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No reference dataset registered for this model version.",
        )

    return ReferenceDatasetResponse.model_validate(reference)


@router.get(
    "/{reference_dataset_id}",
    response_model=ReferenceDatasetResponse,
    status_code=status.HTTP_200_OK,
)
async def get_reference_dataset(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    reference_dataset_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db)],
) -> ReferenceDatasetResponse:
    """Retrieve a specific reference dataset revision."""

    service = ReferenceDatasetService(session)

    try:
        reference = await service.get_reference_dataset(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            reference_dataset_id=reference_dataset_id,
        )
    except (
        ModelNotFoundError,
        ModelVersionNotFoundError,
        ReferenceDatasetNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return ReferenceDatasetResponse.model_validate(reference)
