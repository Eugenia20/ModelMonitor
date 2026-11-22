"""Services for model-agnostic ML monitoring reports."""

import math
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.repositories.prediction_event import PredictionEventRepository
from modelmonitor.repositories.reference_dataset import ReferenceDatasetRepository
from modelmonitor.services.categorical_drift import calculate_categorical_psi
from modelmonitor.services.data_drift import calculate_psi_from_histogram
from modelmonitor.services.data_quality import analyze_data_quality
from modelmonitor.services.model_version import ModelVersionService


class MonitoringService:
    """Generate monitoring reports for registered model versions."""

    def __init__(self, session: AsyncSession) -> None:
        self.model_versions = ModelVersionService(session)
        self.predictions = PredictionEventRepository(session)
        self.references = ReferenceDatasetRepository(session)

    async def get_data_quality_report(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Generate a data-quality report for prediction events."""

        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        events = await self.predictions.list_by_model_version(
            model_version_id=model_version.id,
            limit=limit,
            offset=offset,
        )

        report = analyze_data_quality(
            events=[{"features": event.features} for event in events],
            feature_schema=model_version.feature_schema,
        )

        return {
            "organization_id": str(organization_id),
            "model_id": str(model_id),
            "version_id": str(version_id),
            "limit": limit,
            "offset": offset,
            **report,
        }

    async def get_numerical_drift_report(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, Any]:
        """Calculate numerical drift against the latest reference dataset.

        When provided, timestamps define a start-inclusive,
        end-exclusive monitoring window.
        """

        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        reference = await self.references.get_latest(
            model_version_id=model_version.id,
        )

        if reference is None:
            raise ValueError(
                "No reference dataset is registered for this model version."
            )

        events = await self.predictions.list_by_model_version(
            model_version_id=model_version.id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )

        feature_results: dict[str, Any] = {}

        for feature_name, statistics in reference.feature_statistics.items():
            if statistics.get("type") != "numerical":
                continue

            histogram = statistics["histogram"]

            current_values: list[float] = []
            invalid_count = 0
            below_count = 0
            above_count = 0

            for event in events:
                value = event.features.get(feature_name)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    invalid_count += 1
                    continue

                numeric_value = float(value)
                current_values.append(numeric_value)

                if numeric_value < statistics["min"]:
                    below_count += 1

                if numeric_value > statistics["max"]:
                    above_count += 1

            if current_values:
                psi = calculate_psi_from_histogram(
                    histogram["bin_edges"],
                    histogram["counts"],
                    current_values,
                )
            else:
                psi = None

            valid_count = len(current_values)
            total_count = len(events)

            feature_results[feature_name] = {
                "psi": psi,
                "reference_sample_count": statistics["sample_count"],
                "current_sample_count": valid_count,
                "invalid_count": invalid_count,
                "missing_rate": (invalid_count / total_count if total_count else None),
                "below_reference_count": below_count,
                "above_reference_count": above_count,
                "out_of_range_rate": (
                    (below_count + above_count) / valid_count if valid_count else None
                ),
            }

        return {
            "organization_id": str(organization_id),
            "model_id": str(model_id),
            "version_id": str(version_id),
            "reference_dataset_id": str(reference.id),
            "reference_revision": reference.revision,
            "event_count": len(events),
            "limit": limit,
            "offset": offset,
            "start_time": (
                start_time.astimezone(UTC).isoformat()
                if start_time is not None
                else None
            ),
            "end_time": (
                end_time.astimezone(UTC).isoformat() if end_time is not None else None
            ),
            "features": feature_results,
        }

    async def get_categorical_drift_report(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, Any]:
        """Calculate categorical drift against the latest reference dataset.

        The monitoring window is start-inclusive and end-exclusive.
        Only valid string observations contribute to categorical PSI.
        """

        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )

        reference = await self.references.get_latest(
            model_version_id=model_version.id,
        )

        if reference is None:
            raise ValueError(
                "No reference dataset is registered for this model version."
            )

        events = await self.predictions.list_by_model_version(
            model_version_id=model_version.id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )

        feature_results: dict[str, Any] = {}

        for feature_name, statistics in reference.feature_statistics.items():
            if statistics.get("type") != "categorical":
                continue

            reference_counts = statistics["category_counts"]

            current_values: list[str] = []
            invalid_count = 0

            for event in events:
                value = event.features.get(feature_name)

                if not isinstance(value, str) or not value:
                    invalid_count += 1
                    continue

                current_values.append(value)

            if current_values:
                drift = calculate_categorical_psi(
                    reference_counts=reference_counts,
                    current_values=current_values,
                )
            else:
                drift = {
                    "psi": None,
                    "reference_sample_count": statistics["sample_count"],
                    "current_sample_count": 0,
                    "reference_counts": dict(reference_counts),
                    "current_counts": {},
                    "unseen_categories": [],
                    "unseen_category_count": 0,
                }

            total_count = len(events)

            feature_results[feature_name] = {
                **drift,
                "invalid_count": invalid_count,
                "missing_rate": (invalid_count / total_count if total_count else None),
                "unseen_category_rate": (
                    drift["unseen_category_count"] / len(current_values)
                    if current_values
                    else None
                ),
            }

        return {
            "organization_id": str(organization_id),
            "model_id": str(model_id),
            "version_id": str(version_id),
            "reference_dataset_id": str(reference.id),
            "reference_revision": reference.revision,
            "event_count": len(events),
            "limit": limit,
            "offset": offset,
            "start_time": (
                start_time.astimezone(UTC).isoformat()
                if start_time is not None
                else None
            ),
            "end_time": (
                end_time.astimezone(UTC).isoformat() if end_time is not None else None
            ),
            "features": feature_results,
        }

    async def get_unified_drift_report(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        limit: int = 100,
        offset: int = 0,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, Any]:
        """Calculate unified drift from one reference and event selection."""

        model_version = await self.model_versions.get_version(
            organization_id=organization_id,
            model_id=model_id,
            version_id=version_id,
        )
        reference = await self.references.get_latest(
            model_version_id=model_version.id,
        )
        if reference is None:
            raise ValueError(
                "No reference dataset is registered for this model version."
            )

        events = await self.predictions.list_by_model_version(
            model_version_id=model_version.id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
        )
        feature_results: dict[str, Any] = {}
        total_count = len(events)

        for feature_name, statistics in reference.feature_statistics.items():
            feature_type = statistics.get("type")

            if feature_type == "numerical":
                histogram = statistics["histogram"]
                current_values: list[float] = []
                invalid_count = 0
                below_count = 0
                above_count = 0

                for event in events:
                    value = event.features.get(feature_name)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        invalid_count += 1
                        continue

                    numeric_value = float(value)
                    current_values.append(numeric_value)
                    if numeric_value < statistics["min"]:
                        below_count += 1
                    if numeric_value > statistics["max"]:
                        above_count += 1

                psi = (
                    calculate_psi_from_histogram(
                        histogram["bin_edges"],
                        histogram["counts"],
                        current_values,
                    )
                    if current_values
                    else None
                )
                valid_count = len(current_values)
                feature_results[feature_name] = {
                    "type": "numerical",
                    "psi": psi,
                    "reference_sample_count": statistics["sample_count"],
                    "current_sample_count": valid_count,
                    "invalid_count": invalid_count,
                    "missing_rate": (
                        invalid_count / total_count if total_count else None
                    ),
                    "below_reference_count": below_count,
                    "above_reference_count": above_count,
                    "out_of_range_rate": (
                        (below_count + above_count) / valid_count
                        if valid_count
                        else None
                    ),
                }

            elif feature_type == "categorical":
                reference_counts = statistics["category_counts"]
                categorical_values: list[str] = []
                invalid_count = 0

                for event in events:
                    value = event.features.get(feature_name)
                    if not isinstance(value, str) or not value:
                        invalid_count += 1
                        continue
                    categorical_values.append(value)

                if categorical_values:
                    drift = calculate_categorical_psi(
                        reference_counts=reference_counts,
                        current_values=categorical_values,
                    )
                else:
                    drift = {
                        "psi": None,
                        "reference_sample_count": statistics["sample_count"],
                        "current_sample_count": 0,
                        "reference_counts": dict(reference_counts),
                        "current_counts": {},
                        "unseen_categories": [],
                        "unseen_category_count": 0,
                    }

                feature_results[feature_name] = {
                    "type": "categorical",
                    **drift,
                    "invalid_count": invalid_count,
                    "missing_rate": (
                        invalid_count / total_count if total_count else None
                    ),
                    "unseen_category_rate": (
                        drift["unseen_category_count"] / len(categorical_values)
                        if categorical_values
                        else None
                    ),
                }

        return {
            "organization_id": str(organization_id),
            "model_id": str(model_id),
            "version_id": str(version_id),
            "reference_dataset_id": str(reference.id),
            "reference_revision": reference.revision,
            "event_count": total_count,
            "limit": limit,
            "offset": offset,
            "start_time": (
                start_time.astimezone(UTC).isoformat()
                if start_time is not None
                else None
            ),
            "end_time": (
                end_time.astimezone(UTC).isoformat() if end_time is not None else None
            ),
            "features": feature_results,
        }
