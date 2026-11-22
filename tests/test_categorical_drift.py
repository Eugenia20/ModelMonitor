"""Unit tests for categorical drift calculations."""

import pytest

from modelmonitor.services.categorical_drift import calculate_categorical_psi


def test_matching_categorical_distributions_have_zero_psi() -> None:
    """Identical category proportions should produce zero drift."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 50, "desktop": 50},
        current_values=["mobile", "desktop"] * 10,
    )

    assert result["psi"] == pytest.approx(0.0)
    assert result["reference_sample_count"] == 100
    assert result["current_sample_count"] == 20
    assert result["unseen_categories"] == []


def test_shifted_categorical_distribution_has_positive_psi() -> None:
    """Changing category proportions should produce positive PSI."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 50, "desktop": 50},
        current_values=["mobile"] * 90 + ["desktop"] * 10,
    )

    assert result["psi"] > 0.0
    assert result["current_counts"]["mobile"] == 90
    assert result["current_counts"]["desktop"] == 10


def test_unseen_categories_are_detected() -> None:
    """New categories should be identified and counted."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 50, "desktop": 50},
        current_values=[
            "mobile",
            "desktop",
            "tablet",
            "tablet",
        ],
    )

    assert result["unseen_categories"] == ["tablet"]
    assert result["unseen_category_count"] == 2
    assert result["current_counts"]["tablet"] == 2
    assert result["psi"] > 0.0


def test_missing_reference_category_is_handled() -> None:
    """A reference category absent from current data must be supported."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 50, "desktop": 50},
        current_values=["mobile"] * 10,
    )

    assert result["psi"] > 0.0
    assert result["current_counts"] == {"mobile": 10}
    assert result["unseen_categories"] == []


def test_multiple_unseen_categories_are_sorted() -> None:
    """Unseen categories should have deterministic ordering."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 10},
        current_values=["tablet", "watch", "tablet", "mobile"],
    )

    assert result["unseen_categories"] == ["tablet", "watch"]
    assert result["unseen_category_count"] == 3


@pytest.mark.parametrize(
    ("reference_counts", "current_values"),
    [
        ({}, ["mobile"]),
        ({"mobile": 0}, ["mobile"]),
        ({"mobile": -1}, ["mobile"]),
        ({"mobile": True}, ["mobile"]),
        ({1: 10}, ["mobile"]),
        ({"": 10}, ["mobile"]),
        ({"mobile": 10}, []),
        ({"mobile": 10}, [123]),
        ({"mobile": 10}, [None]),
    ],
)
def test_invalid_categorical_inputs_are_rejected(
    reference_counts,
    current_values,
) -> None:
    """Invalid distributions must raise ValueError."""

    with pytest.raises(ValueError):
        calculate_categorical_psi(
            reference_counts=reference_counts,
            current_values=current_values,
        )


@pytest.mark.parametrize("epsilon", [0, 1, -0.1, 1.1])
def test_invalid_epsilon_is_rejected(epsilon: float) -> None:
    """PSI smoothing must use an epsilon strictly between zero and one."""

    with pytest.raises(ValueError, match="epsilon"):
        calculate_categorical_psi(
            reference_counts={"mobile": 10},
            current_values=["mobile"],
            epsilon=epsilon,
        )


def test_custom_epsilon_is_supported() -> None:
    """Valid smoothing values should produce finite PSI."""

    result = calculate_categorical_psi(
        reference_counts={"mobile": 10, "desktop": 10},
        current_values=["mobile"] * 10,
        epsilon=1e-4,
    )

    assert result["psi"] > 0.0
