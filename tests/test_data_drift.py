"""Tests for model-agnostic numerical data drift detection."""

import math

import pytest

from modelmonitor.services.data_drift import calculate_psi


def test_identical_distributions_have_zero_psi():
    """Identical samples should have no measured drift."""

    reference = [float(value) for value in range(100)]
    current = reference.copy()

    psi = calculate_psi(reference, current)

    assert psi == pytest.approx(0.0)


def test_shifted_distributions_have_positive_psi():
    """A shifted distribution should produce a positive PSI."""

    reference = [float(value) for value in range(100)]
    current = [float(value) for value in range(50, 150)]

    psi = calculate_psi(reference, current)

    assert psi > 0.0


def test_empty_datasets_are_rejected():
    """PSI cannot be calculated without both samples."""

    with pytest.raises(ValueError):
        calculate_psi([], [1.0, 2.0])

    with pytest.raises(ValueError):
        calculate_psi([1.0, 2.0], [])


def test_non_finite_values_are_rejected():
    """NaN and infinity must not produce misleading PSI scores."""

    with pytest.raises(ValueError):
        calculate_psi([1.0, math.nan], [1.0, 2.0])

    with pytest.raises(ValueError):
        calculate_psi([1.0, 2.0], [1.0, math.inf])


def test_constant_reference_detects_changed_values():
    """A constant baseline should detect a changed distribution."""

    reference = [10.0] * 100
    current = [10.0] * 50 + [20.0] * 50

    psi = calculate_psi(reference, current)

    assert psi > 0.0


def test_invalid_configuration_is_rejected():
    """PSI configuration must use valid bins and smoothing."""

    with pytest.raises(ValueError):
        calculate_psi([1.0, 2.0], [1.0, 2.0], bins=1)

    with pytest.raises(ValueError):
        calculate_psi(
            [1.0, 2.0],
            [1.0, 2.0],
            epsilon=0.0,
        )


def test_current_values_outside_reference_range():
    """Values outside the reference range should be included in PSI."""

    reference = [float(value) for value in range(100)]
    current = [float(value) for value in range(200, 300)]

    psi = calculate_psi(reference, current)

    assert math.isfinite(psi)
    assert psi > 0.0


def test_identical_constant_distributions_have_zero_psi():
    """Identical constant samples should not produce drift."""

    reference = [10.0] * 100
    current = [10.0] * 50

    psi = calculate_psi(reference, current)

    assert psi == pytest.approx(0.0)


def test_boolean_values_are_rejected():
    """Boolean values should not be treated as numerical observations."""

    with pytest.raises(ValueError):
        calculate_psi([True, 1.0], [1.0, 2.0])

    with pytest.raises(ValueError):
        calculate_psi([1.0, 2.0], [False, 2.0])
