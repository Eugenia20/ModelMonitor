"""API endpoints for model-agnostic monitoring reports."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.infrastructure.database import get_monitoring_db
from modelmonitor.services.model import ModelNotFoundError
from modelmonitor.services.model_version import ModelVersionNotFoundError
from modelmonitor.services.monitoring import MonitoringService

router = APIRouter(
    prefix=(
        "/organizations/{organization_id}"
        "/models/{model_id}"
        "/versions/{version_id}"
        "/monitoring"
    ),
    tags=["Monitoring"],
)


@router.get("/data-quality")
async def get_data_quality_report(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_monitoring_db)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Return the data-quality report for a model version."""

    service = MonitoringService(session)

    try:
        return await service.get_data_quality_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            limit=limit,
            offset=offset,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get("/numerical-drift")
async def get_numerical_drift_report(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_monitoring_db)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> dict[str, Any]:
    """Return numerical drift for an optional monitoring window."""

    for timestamp in (start_time, end_time):
        if timestamp is not None and (
            timestamp.tzinfo is None or timestamp.utcoffset() is None
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Monitoring timestamps must include a timezone.",
            )

    if start_time is not None and end_time is not None and start_time >= end_time:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_time must be earlier than end_time.",
        )

    service = MonitoringService(session)

    try:
        return await service.get_numerical_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        if str(exc) == ("No reference dataset is registered for this model version."):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        raise


@router.get("/categorical-drift")
async def get_categorical_drift_report(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_monitoring_db)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> dict[str, Any]:
    """Return categorical drift for an optional monitoring window."""

    for timestamp in (start_time, end_time):
        if timestamp is not None and (
            timestamp.tzinfo is None or timestamp.utcoffset() is None
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Monitoring timestamps must include a timezone.",
            )

    if start_time is not None and end_time is not None and start_time >= end_time:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_time must be earlier than end_time.",
        )

    service = MonitoringService(session)

    try:
        return await service.get_categorical_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        if str(exc) == ("No reference dataset is registered for this model version."):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        raise


@router.get("/drift")
async def get_unified_drift_report(
    organization_id: uuid.UUID,
    model_id: uuid.UUID,
    version_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_monitoring_db)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> dict[str, Any]:
    """Return numerical and categorical drift in one monitoring report."""

    for timestamp in (start_time, end_time):
        if timestamp is not None and (
            timestamp.tzinfo is None or timestamp.utcoffset() is None
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Monitoring timestamps must include a timezone.",
            )

    if start_time is not None and end_time is not None and start_time >= end_time:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_time must be earlier than end_time.",
        )

    service = MonitoringService(session)

    try:
        return await service.get_unified_drift_report(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )
    except (ModelNotFoundError, ModelVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        if str(exc) == ("No reference dataset is registered for this model version."):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        raise
