"""Model-agnostic prediction feature data quality analysis."""

from collections.abc import Mapping, Sequence
from typing import Any


def analyze_data_quality(
    events: Sequence[Mapping[str, Any]],
    feature_schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Calculate missing-value metrics for prediction features."""

    properties = feature_schema.get("properties", {})
    expected_features = list(properties)

    total_events = len(events)

    missing_counts = {feature: 0 for feature in expected_features}

    events_with_missing_values = 0

    for event in events:
        features = event.get("features", {})
        event_has_missing = False

        for feature in expected_features:
            if feature not in features or features[feature] is None:
                missing_counts[feature] += 1
                event_has_missing = True

        if event_has_missing:
            events_with_missing_values += 1

    missing_rates = {
        feature: (count / total_events if total_events else 0.0)
        for feature, count in missing_counts.items()
    }

    return {
        "total_events": total_events,
        "events_with_missing_values": events_with_missing_values,
        "missing_counts": missing_counts,
        "missing_rates": missing_rates,
    }
