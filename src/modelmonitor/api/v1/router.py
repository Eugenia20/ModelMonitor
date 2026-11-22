from fastapi import APIRouter

from modelmonitor.api.v1.health import router as health_router
from modelmonitor.api.v1.model_versions import (
    router as model_versions_router,
)
from modelmonitor.api.v1.models import router as models_router
from modelmonitor.api.v1.monitoring import router as monitoring_router
from modelmonitor.api.v1.organizations import (
    router as organizations_router,
)
from modelmonitor.api.v1.prediction_events import (
    router as prediction_events_router,
)
from modelmonitor.api.v1.reference_datasets import (
    router as reference_datasets_router,
)

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(organizations_router)
api_router.include_router(models_router)
api_router.include_router(model_versions_router)
api_router.include_router(prediction_events_router)
api_router.include_router(monitoring_router)
api_router.include_router(reference_datasets_router)
