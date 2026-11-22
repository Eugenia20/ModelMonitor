"""Prepare the AI4I dataset for a reproducible ML experiment."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ai4i"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET_COLUMN = "Machine failure"

RANDOM_STATE = 42


def main() -> None:
    """Load, validate, and split the AI4I dataset."""

    print("Loading AI4I dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[required_columns].isna().any().any():
        raise ValueError("Dataset contains missing feature or target values.")

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print(f"Total records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Training failures: {int(y_train.sum())}")
    print(f"Testing failures: {int(y_test.sum())}")
    print(f"Feature columns: {FEATURE_COLUMNS}")
    print(f"Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
