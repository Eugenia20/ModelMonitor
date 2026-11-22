"""Register the AI4I example model through ModelMonitor's API."""

import asyncio
import json
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "experiments" / "ai4i" / "registration.json"

BASE_URL = "http://127.0.0.1:8000/api/v1"

ORGANIZATION = {
    "name": "ModelMonitor Experiments",
    "slug": "modelmonitor-experiments",
}

MODEL = {
    "name": "AI4I Random Forest Baseline",
    "description": "Example classification model for testing ModelMonitor.",
    "task_type": "classification",
}

MODEL_VERSION = {
    "version": "1.0.0",
    "feature_schema": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "Type": {
                "type": "string",
                "enum": ["L", "M", "H"],
            },
            "Air temperature [K]": {"type": "number"},
            "Process temperature [K]": {"type": "number"},
            "Rotational speed [rpm]": {"type": "number"},
            "Torque [Nm]": {"type": "number"},
            "Tool wear [min]": {"type": "number"},
        },
        "required": [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ],
        "additionalProperties": False,
    },
    "prediction_schema": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "predicted_class": {
                "type": "integer",
                "enum": [0, 1],
            },
            "failure_probability": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
        },
        "required": [
            "predicted_class",
            "failure_probability",
        ],
        "additionalProperties": False,
    },
}


async def create_or_get_organization(
    client: httpx.AsyncClient,
) -> dict:
    """Create the experiment organization or reuse its existing ID."""

    response = await client.post(
        "/organizations",
        json=ORGANIZATION,
    )

    if response.status_code == 201:
        return response.json()

    if response.status_code == 409 and OUTPUT_PATH.exists():
        saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        organization_id = saved["organization_id"]
        print("Reusing saved organization ID.")
        return {"id": organization_id}

    response.raise_for_status()
    raise RuntimeError(
        "Organization already exists, but its ID is not saved. "
        "Stop here rather than creating a duplicate."
    )


async def create_or_get_model(
    client: httpx.AsyncClient,
    organization_id: str,
) -> dict:
    """Create the model or find it in the organization's model list."""

    url = f"/organizations/{organization_id}/models"

    response = await client.post(url, json=MODEL)

    if response.status_code == 201:
        return response.json()

    if response.status_code == 409:
        response = await client.get(url, params={"limit": 100})
        response.raise_for_status()

        matches = [item for item in response.json() if item["name"] == MODEL["name"]]

        if len(matches) == 1:
            print("Reusing existing model.")
            return matches[0]

        raise RuntimeError("Could not uniquely identify the existing experiment model.")

    response.raise_for_status()
    raise RuntimeError("Model registration failed.")


async def create_or_get_version(
    client: httpx.AsyncClient,
    organization_id: str,
    model_id: str,
) -> dict:
    """Create a model version or reuse the saved version ID."""

    url = f"/organizations/{organization_id}/models/{model_id}/versions"

    response = await client.post(url, json=MODEL_VERSION)

    if response.status_code == 201:
        return response.json()

    if response.status_code == 409 and OUTPUT_PATH.exists():
        saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        version_id = saved["version_id"]

        check = await client.get(f"{url}/{version_id}")
        check.raise_for_status()

        existing = check.json()

        if existing["version"] != MODEL_VERSION["version"]:
            raise RuntimeError("Saved version does not match.")

        if (
            existing["feature_schema"] != MODEL_VERSION["feature_schema"]
            or existing["prediction_schema"] != MODEL_VERSION["prediction_schema"]
        ):
            raise RuntimeError("Existing version schemas do not match.")

        print("Reusing existing model version.")
        return existing

    response.raise_for_status()
    raise RuntimeError("Model version already exists, but its ID is not saved.")


async def main() -> None:
    """Register the example model and save its registry identifiers."""

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=30.0,
    ) as client:
        organization = await create_or_get_organization(client)
        organization_id = str(organization["id"])

        model = await create_or_get_model(client, organization_id)
        model_id = str(model["id"])

        version = await create_or_get_version(
            client,
            organization_id,
            model_id,
        )
        version_id = str(version["id"])

    registration = {
        "organization_id": organization_id,
        "model_id": model_id,
        "version_id": version_id,
    }

    OUTPUT_PATH.write_text(
        json.dumps(registration, indent=2),
        encoding="utf-8",
    )

    print("Registration successful!")
    print(json.dumps(registration, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
