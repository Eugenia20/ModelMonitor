import uuid

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from modelmonitor.models.prediction_event import PredictionEvent
from modelmonitor.repositories.prediction_event import PredictionEventRepository
from modelmonitor.schemas.prediction_event import PredictionEventCreate
from modelmonitor.services.model_version import ModelVersionService


class InvalidPredictionEventError(ValueError):
    """Raised when prediction data violates a registered schema."""


class DuplicatePredictionEventError(ValueError):
    """Raised when a prediction request ID already exists."""


class PredictionEventService:
    """Business logic for recording ML predictions."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repository = PredictionEventRepository(session)
        self.version_service = ModelVersionService(session)

    async def create_event(
        self,
        organization_id: uuid.UUID,
        model_id: uuid.UUID,
        version_id: uuid.UUID,
        data: PredictionEventCreate,
    ) -> PredictionEvent:
        """Validate and record a prediction for a model version."""

        try:
            async with self.session.begin():
                model_version = await self.version_service.get_version(
                    organization_id=organization_id,
                    model_id=model_id,
                    version_id=version_id,
                )

                try:
                    Draft202012Validator(model_version.feature_schema).validate(
                        data.features
                    )

                except ValidationError as exc:
                    raise InvalidPredictionEventError(
                        f"Invalid prediction features: {exc.message}"
                    ) from exc

                try:
                    Draft202012Validator(model_version.prediction_schema).validate(
                        data.prediction
                    )

                except ValidationError as exc:
                    raise InvalidPredictionEventError(
                        f"Invalid prediction output: {exc.message}"
                    ) from exc

                event = await self.repository.create(
                    model_version_id=version_id,
                    data=data,
                )

            return event

        except IntegrityError as exc:
            sqlstate = getattr(exc.orig, "sqlstate", None)

            if sqlstate == "23505":
                constraint_name = getattr(
                    exc.orig,
                    "constraint_name",
                    None,
                )

                if constraint_name is None:
                    diagnostic = getattr(exc.orig, "diag", None)

                    constraint_name = getattr(
                        diagnostic,
                        "constraint_name",
                        None,
                    )

                if constraint_name is None:
                    constraint_name = str(exc.orig)

                if "uq_prediction_events_version_request" in constraint_name:
                    raise DuplicatePredictionEventError(
                        "A prediction with this request ID already exists "
                        "for this model version."
                    ) from exc

            raise
