"""Tests for model-agnostic data quality analysis."""

from modelmonitor.services.data_quality import analyze_data_quality


def test_data_quality_with_complete_features():
    schema = {
        "properties": {
            "temperature": {"type": "number"},
            "pressure": {"type": "number"},
        }
    }

    events = [
        {"features": {"temperature": 20.0, "pressure": 100.0}},
        {"features": {"temperature": 21.0, "pressure": 101.0}},
    ]

    result = analyze_data_quality(events, schema)

    assert result["total_events"] == 2
    assert result["events_with_missing_values"] == 0
    assert result["missing_counts"] == {
        "temperature": 0,
        "pressure": 0,
    }


def test_data_quality_with_missing_features():
    schema = {
        "properties": {
            "temperature": {"type": "number"},
            "pressure": {"type": "number"},
        }
    }

    events = [
        {"features": {"temperature": 20.0, "pressure": 100.0}},
        {"features": {"temperature": None, "pressure": 101.0}},
        {"features": {"temperature": 22.0}},
    ]

    result = analyze_data_quality(events, schema)

    assert result["total_events"] == 3
    assert result["events_with_missing_values"] == 2
    assert result["missing_counts"] == {
        "temperature": 1,
        "pressure": 1,
    }
    assert result["missing_rates"]["temperature"] == 1 / 3
    assert result["missing_rates"]["pressure"] == 1 / 3


def test_data_quality_with_no_events():
    schema = {
        "properties": {
            "temperature": {"type": "number"},
        }
    }

    result = analyze_data_quality([], schema)

    assert result["total_events"] == 0
    assert result["events_with_missing_values"] == 0
    assert result["missing_counts"]["temperature"] == 0
    assert result["missing_rates"]["temperature"] == 0.0


def test_data_quality_with_different_feature_types():
    schema = {
        "properties": {
            "category": {"type": "string"},
            "score": {"type": "number"},
            "enabled": {"type": "boolean"},
        }
    }

    events = [
        {
            "features": {
                "category": "A",
                "score": 0.8,
                "enabled": False,
            }
        }
    ]

    result = analyze_data_quality(events, schema)

    assert result["total_events"] == 1
    assert result["events_with_missing_values"] == 0
