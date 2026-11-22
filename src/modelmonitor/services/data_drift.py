"""Model-agnostic numerical feature drift analysis."""

import math
from bisect import bisect_right
from collections.abc import Sequence


def calculate_psi(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using reference-derived numerical bins."""

    if bins < 2:
        raise ValueError("bins must be at least 2.")

    if not reference or not current:
        raise ValueError("Both reference and current data are required.")

    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in reference
    ):
        raise ValueError("Reference data must contain finite numbers.")

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in current
    ):
        raise ValueError("Current data must contain finite numbers.")

    minimum = min(reference)
    maximum = max(reference)

    if minimum == maximum:
        # Separate observations below, equal to, and above
        # a constant reference value.
        def bin_index(value: float) -> int:
            if value < minimum:
                return 0
            if value == minimum:
                return 1
            return 2

        number_of_bins = 3

    else:
        width = (maximum - minimum) / bins
        edges = [minimum + index * width for index in range(1, bins)]

        def bin_index(value: float) -> int:
            return bisect_right(edges, value)

        number_of_bins = bins

    def count_bins(values: Sequence[float]) -> list[int]:
        counts = [0] * number_of_bins

        for value in values:
            counts[bin_index(value)] += 1

        return counts

    reference_counts = count_bins(reference)
    current_counts = count_bins(current)

    psi = 0.0

    for reference_count, current_count in zip(
        reference_counts,
        current_counts,
        strict=True,
    ):
        reference_proportion = max(
            reference_count / len(reference),
            epsilon,
        )

        current_proportion = max(
            current_count / len(current),
            epsilon,
        )

        psi += (current_proportion - reference_proportion) * math.log(
            current_proportion / reference_proportion
        )

    return psi


def calculate_psi_from_histogram(
    reference_edges: Sequence[float],
    reference_counts: Sequence[int],
    current: Sequence[float],
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI from a stored reference histogram.

    Values outside the reference range are assigned to the
    first or last reference bin.

    For a constant reference distribution, three comparison
    bins are used: below, equal, and above.
    """

    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")

    if not current:
        raise ValueError("Current observations are required.")

    if not reference_counts:
        raise ValueError("Reference histogram counts are required.")

    if len(reference_edges) != len(reference_counts) + 1:
        raise ValueError("Reference histogram edges and counts are inconsistent.")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in reference_edges
    ):
        raise ValueError("Reference edges must be finite numbers.")

    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in reference_counts
    ):
        raise ValueError("Reference counts must be non-negative integers.")

    if sum(reference_counts) == 0:
        raise ValueError("Reference histogram cannot be empty.")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in current
    ):
        raise ValueError("Current data must contain finite numbers.")

    edges = list(reference_edges)
    counts = list(reference_counts)

    if len(counts) == 1 and edges[0] == edges[1]:
        constant_value = edges[0]

        reference_bins = [0, counts[0], 0]
        current_bins = [0, 0, 0]

        for value in current:
            if value < constant_value:
                current_bins[0] += 1
            elif value > constant_value:
                current_bins[2] += 1
            else:
                current_bins[1] += 1

    else:
        if any(left >= right for left, right in zip(edges, edges[1:], strict=False)):
            raise ValueError("Reference histogram edges must be increasing.")

        reference_bins = counts
        current_bins = [0] * len(counts)

        for value in current:
            index = bisect_right(edges[1:-1], value)
            current_bins[index] += 1

    reference_total = sum(reference_bins)
    current_total = sum(current_bins)

    psi = 0.0

    for reference_count, current_count in zip(
        reference_bins,
        current_bins,
        strict=True,
    ):
        reference_proportion = max(
            reference_count / reference_total,
            epsilon,
        )

        current_proportion = max(
            current_count / current_total,
            epsilon,
        )

        psi += (current_proportion - reference_proportion) * math.log(
            current_proportion / reference_proportion
        )

    return psi
