"""Tests for PSI calculations using stored reference histograms."""

import math

import pytest

from modelmonitor.services.data_drift import (
    calculate_psi_from_histogram,
)


def test_identical_histogram_distributions_have_zero_psi():
    """Matching reference and current proportions have zero drift."""

    result = calculate_psi_from_histogram(
        reference_edges=[0.0, 10.0, 20.0],
        reference_counts=[50, 50],
        current=[2.0, 5.0, 12.0, 18.0],
    )

    assert result == pytest.approx(0.0)


def test_shifted_distribution_has_positive_psi():
    """A changed distribution produces positive PSI."""

    result = calculate_psi_from_histogram(
        reference_edges=[0.0, 10.0, 20.0],
        reference_counts=[50, 50],
        current=[1.0, 12.0, 14.0, 16.0, 18.0],
    )

    assert result > 0.0
    assert math.isfinite(result)


def test_out_of_range_values_are_counted():
    """Observations outside the baseline range are retained."""

    result = calculate_psi_from_histogram(
        reference_edges=[0.0, 10.0, 20.0],
        reference_counts=[50, 50],
        current=[-100.0, -50.0, 100.0, 200.0],
    )

    assert result == pytest.approx(0.0)


def test_constant_reference_with_matching_values():
    """Constant reference and matching current values have zero PSI."""

    result = calculate_psi_from_histogram(
        reference_edges=[5.0, 5.0],
        reference_counts=[100],
        current=[5.0, 5.0, 5.0],
    )

    assert result == pytest.approx(0.0)


def test_constant_reference_detects_changes():
    """Constant reference detects values below or above its baseline."""

    result = calculate_psi_from_histogram(
        reference_edges=[5.0, 5.0],
        reference_counts=[100],
        current=[4.0, 5.0, 6.0],
    )

    assert result > 0.0
    assert math.isfinite(result)


@pytest.mark.parametrize(
    ("edges", "counts"),
    [
        ([0.0, 10.0], []),
        ([0.0, 10.0, 20.0], [10]),
        ([0.0, 10.0, 20.0], [0, 0]),
        ([0.0, 10.0, 5.0], [5, 5]),
    ],
)
def test_invalid_reference_histograms_are_rejected(edges, counts):
    """Malformed histograms must raise ValueError."""

    with pytest.raises(ValueError):
        calculate_psi_from_histogram(
            reference_edges=edges,
            reference_counts=counts,
            current=[5.0],
        )


@pytest.mark.parametrize(
    "current",
    [
        [],
        [float("nan")],
        [float("inf")],
        [True],
        ["invalid"],
    ],
)
def test_invalid_current_observations_are_rejected(current):
    """Invalid current observations must raise ValueError."""

    with pytest.raises(ValueError):
        calculate_psi_from_histogram(
            reference_edges=[0.0, 10.0, 20.0],
            reference_counts=[50, 50],
            current=current,
        )


def test_invalid_epsilon_is_rejected():
    """PSI smoothing must use a valid epsilon."""

    with pytest.raises(ValueError):
        calculate_psi_from_histogram(
            reference_edges=[0.0, 10.0, 20.0],
            reference_counts=[50, 50],
            current=[5.0],
            epsilon=0.0,
        )
