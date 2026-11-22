"""Reference statistics for model-agnostic monitoring."""

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


class ReferenceStatisticsError(ValueError):
    """Raised when reference statistics cannot be calculated."""


def calculate_numerical_reference_statistics(
    validated_features: Mapping[str, Sequence[float]],
    bin_count: int = 10,
) -> dict[str, dict[str, Any]]:
    """Calculate numerical statistics and reference histograms."""

    if isinstance(bin_count, bool) or not isinstance(bin_count, int):
        raise ReferenceStatisticsError("Bin count must be an integer.")

    if bin_count < 2:
        raise ReferenceStatisticsError("Bin count must be at least 2.")

    if not validated_features:
        raise ReferenceStatisticsError("At least one numerical feature is required.")

    result: dict[str, dict[str, Any]] = {}

    for feature_name, values in validated_features.items():
        if not values:
            raise ReferenceStatisticsError(
                f"Feature '{feature_name}' has no observations."
            )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ReferenceStatisticsError(
                f"Feature '{feature_name}' contains invalid values."
            )

        numeric_values = [float(value) for value in values]

        minimum = min(numeric_values)
        maximum = max(numeric_values)
        mean = statistics.mean(numeric_values)

        standard_deviation = (
            statistics.pstdev(numeric_values) if len(numeric_values) > 1 else 0.0
        )

        if minimum == maximum:
            edges = [minimum, maximum]
            counts = [len(numeric_values)]
        else:
            width = (maximum - minimum) / bin_count

            edges = [minimum + index * width for index in range(bin_count + 1)]
            edges[-1] = maximum

            counts = [0] * bin_count

            for value in numeric_values:
                index = min(
                    int((value - minimum) / width),
                    bin_count - 1,
                )
                counts[index] += 1

        result[feature_name] = {
            "type": "numerical",
            "sample_count": len(numeric_values),
            "mean": mean,
            "std": standard_deviation,
            "min": minimum,
            "max": maximum,
            "histogram": {
                "bin_edges": edges,
                "counts": counts,
            },
        }

    return result


def calculate_categorical_reference_statistics(
    validated_features: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """Calculate categorical reference counts and proportions."""

    if not validated_features:
        raise ReferenceStatisticsError("At least one categorical feature is required.")

    result: dict[str, dict[str, Any]] = {}

    for feature_name, values in validated_features.items():
        if not values:
            raise ReferenceStatisticsError(
                f"Feature '{feature_name}' has no observations."
            )

        if any(not isinstance(value, str) or not value for value in values):
            raise ReferenceStatisticsError(
                f"Feature '{feature_name}' contains invalid categories."
            )

        counts = Counter(values)
        sample_count = len(values)

        category_counts = {category: counts[category] for category in sorted(counts)}

        category_proportions = {
            category: count / sample_count
            for category, count in category_counts.items()
        }

        result[feature_name] = {
            "type": "categorical",
            "sample_count": sample_count,
            "category_counts": category_counts,
            "category_proportions": category_proportions,
            "unique_category_count": len(category_counts),
        }

    return result
