"""Model-agnostic categorical feature drift calculations."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


def calculate_categorical_psi(
    reference_counts: Mapping[str, int],
    current_values: Sequence[str],
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Calculate categorical PSI against stored reference counts.

    Categories absent from either distribution are smoothed using
    epsilon. Previously unseen categories are reported separately.
    """

    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")

    if not reference_counts:
        raise ValueError("Reference category counts are required.")

    if any(
        not isinstance(category, str)
        or not category
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
        for category, count in reference_counts.items()
    ):
        raise ValueError("Invalid reference category counts.")

    reference_total = sum(reference_counts.values())

    if reference_total == 0:
        raise ValueError("Reference distribution cannot be empty.")

    if any(not isinstance(value, str) for value in current_values):
        raise ValueError("Current categories must be strings.")

    if not current_values:
        raise ValueError("Current observations are required.")

    current_counts = Counter(current_values)
    current_total = len(current_values)

    categories = sorted(set(reference_counts) | set(current_counts))
    unseen_categories = sorted(set(current_counts) - set(reference_counts))

    psi = 0.0

    for category in categories:
        reference_proportion = max(
            reference_counts.get(category, 0) / reference_total,
            epsilon,
        )
        current_proportion = max(
            current_counts.get(category, 0) / current_total,
            epsilon,
        )

        psi += (current_proportion - reference_proportion) * math.log(
            current_proportion / reference_proportion
        )

    return {
        "psi": psi,
        "reference_sample_count": reference_total,
        "current_sample_count": current_total,
        "reference_counts": dict(reference_counts),
        "current_counts": dict(current_counts),
        "unseen_categories": unseen_categories,
        "unseen_category_count": sum(
            current_counts[category] for category in unseen_categories
        ),
    }
