"""Unit tests for numerical reference statistics."""

import math

import pytest

from modelmonitor.services.reference_statistics import (
    ReferenceStatisticsError,
    calculate_numerical_reference_statistics,
)


def test_numerical_statistics():
    """Calculate accurate numerical summary statistics."""

    result = calculate_numerical_reference_statistics(
        {"temperature": [10.0, 20.0, 30.0, 40.0]},
        bin_count=2,
    )

    stats = result["temperature"]

    assert stats["type"] == "numerical"
    assert stats["sample_count"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["std"] == pytest.approx(math.sqrt(125.0))
    assert stats["min"] == 10.0
    assert stats["max"] == 40.0


def test_histogram_counts():
    """Histogram counts must match the reference observations."""

    result = calculate_numerical_reference_statistics(
        {"feature": [0.0, 1.0, 2.0, 3.0, 4.0]},
        bin_count=2,
    )

    histogram = result["feature"]["histogram"]

    assert histogram["bin_edges"] == [0.0, 2.0, 4.0]
    assert histogram["counts"] == [2, 3]
    assert sum(histogram["counts"]) == 5


def test_constant_feature():
    """Constant numerical features use a single histogram bin."""

    result = calculate_numerical_reference_statistics(
        {"feature": [5.0, 5.0, 5.0]},
    )

    stats = result["feature"]

    assert stats["mean"] == 5.0
    assert stats["std"] == 0.0
    assert stats["min"] == 5.0
    assert stats["max"] == 5.0
    assert stats["histogram"]["bin_edges"] == [5.0, 5.0]
    assert stats["histogram"]["counts"] == [3]


def test_single_observation():
    """A single observation produces zero population deviation."""

    result = calculate_numerical_reference_statistics(
        {"feature": [42.0]},
    )

    stats = result["feature"]

    assert stats["sample_count"] == 1
    assert stats["mean"] == 42.0
    assert stats["std"] == 0.0
    assert stats["histogram"]["counts"] == [1]


def test_multiple_features():
    """Multiple numerical features are calculated independently."""

    result = calculate_numerical_reference_statistics(
        {
            "temperature": [10.0, 20.0],
            "pressure": [100.0, 200.0],
        },
        bin_count=2,
    )

    assert set(result) == {"temperature", "pressure"}
    assert result["temperature"]["mean"] == 15.0
    assert result["pressure"]["mean"] == 150.0


def test_empty_features_rejected():
    """At least one feature must be supplied."""

    with pytest.raises(
        ReferenceStatisticsError,
        match="At least one numerical feature",
    ):
        calculate_numerical_reference_statistics({})


def test_empty_feature_values_rejected():
    """Features without observations must be rejected."""

    with pytest.raises(
        ReferenceStatisticsError,
        match="has no observations",
    ):
        calculate_numerical_reference_statistics({"feature": []})


@pytest.mark.parametrize(
    "invalid_value",
    [
        math.nan,
        math.inf,
        -math.inf,
        None,
        True,
        "invalid",
    ],
)
def test_invalid_values_rejected(invalid_value):
    """Invalid numerical observations must be rejected."""

    with pytest.raises(ReferenceStatisticsError):
        calculate_numerical_reference_statistics({"feature": [1.0, invalid_value]})


@pytest.mark.parametrize(
    "invalid_bin_count",
    [
        0,
        1,
        -1,
        2.5,
        True,
    ],
)
def test_invalid_bin_count_rejected(invalid_bin_count):
    """Histogram bin count must be an integer of at least two."""

    with pytest.raises(ReferenceStatisticsError):
        calculate_numerical_reference_statistics(
            {"feature": [1.0, 2.0]},
            bin_count=invalid_bin_count,
        )
