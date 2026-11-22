"""Send AI4I example predictions to ModelMonitor."""

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "ai4i"

REGISTRATION_PATH = EXPERIMENT_DIR / "registration.json"
MODEL_PATH = EXPERIMENT_DIR / "artifacts" / "random_forest.joblib"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ai4i" / "test.csv"

BASE_URL = "http://127.0.0.1:8000/api/v1"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


async def main() -> None:
    """Generate and submit five real predictions."""

    registration = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))

    pipeline = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_DATA_PATH)

    features = test_data[FEATURE_COLUMNS].head(5)

    predicted_classes = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features)[:, 1]

    endpoint = (
        f"/organizations/{registration['organization_id']}"
        f"/models/{registration['model_id']}"
        f"/versions/{registration['version_id']}"
        "/predictions"
    )

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=30.0,
    ) as client:
        for index, (_, row) in enumerate(features.iterrows(), start=1):
            feature_values = {
                column: (str(row[column]) if column == "Type" else float(row[column]))
                for column in FEATURE_COLUMNS
            }

            payload = {
                "request_id": str(uuid.uuid4()),
                "features": feature_values,
                "prediction": {
                    "predicted_class": int(predicted_classes[index - 1]),
                    "failure_probability": float(probabilities[index - 1]),
                },
                "predicted_at": datetime.now(UTC).isoformat(),
            }

            response = await client.post(endpoint, json=payload)

            print(f"Prediction {index}: HTTP {response.status_code}")

            if response.status_code != 201:
                print(response.text)
                response.raise_for_status()

            print(f"  Class: {payload['prediction']['predicted_class']}")
            print(
                "  Failure probability: "
                f"{payload['prediction']['failure_probability']:.4f}"
            )

    print("Successfully submitted 5 predictions!")


if __name__ == "__main__":
    asyncio.run(main())
