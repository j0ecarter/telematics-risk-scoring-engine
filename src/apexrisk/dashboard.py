"""Descriptive measures for the ApexRisk dashboard, independent of Streamlit."""

import pandas as pd

EVENTS = {
    "Hard braking": "hard_brake_count",
    "Hard acceleration": "hard_acceleration_count",
    "Harsh cornering": "harsh_cornering_count",
}

TRIP_COLUMNS = [
    "trip_id",
    "driver_id",
    "start_timestamp_utc",
    "year_month",
    "road_type",
    "distance_km",
    "duration_seconds",
    "is_night_trip",
    "speeding_duration_seconds",
    *EVENTS.values(),
]


def summarise(trips: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Pool seconds and kilometres before calculating shares and event rates."""
    values = trips.assign(night_seconds=trips.duration_seconds * trips.is_night_trip)
    groups = values.groupby(group if group is not None else pd.Series("all", index=values.index))
    totals = groups[
        [
            "distance_km",
            "duration_seconds",
            "speeding_duration_seconds",
            "night_seconds",
            *EVENTS.values(),
        ]
    ].sum()
    result = pd.DataFrame(
        {
            "Trips": groups.size(),
            "Distance (km)": totals.distance_km,
            "Hours": totals.duration_seconds / 3600,
            "Time speeding": 100 * totals.speeding_duration_seconds / totals.duration_seconds,
            "Night driving": 100 * totals.night_seconds / totals.duration_seconds,
        }
    )
    for label, column in EVENTS.items():
        result[label] = 100 * totals[column] / totals.distance_km
    return result


def trip_log(trips: pd.DataFrame) -> pd.DataFrame:
    """Present individual journeys with event counts instead of per-distance rates."""
    ordered = trips.sort_values("start_timestamp_utc", ascending=False)
    return pd.DataFrame(
        {
            "Start (UTC)": ordered.start_timestamp_utc.dt.strftime("%Y-%m-%d %H:%M"),
            "Road": ordered.road_type.str.title(),
            "Distance (km)": ordered.distance_km,
            "Minutes": ordered.duration_seconds / 60,
            "Time speeding": 100 * ordered.speeding_duration_seconds / ordered.duration_seconds,
            **{label: ordered[field] for label, field in EVENTS.items()},
            "Trip ID": ordered.trip_id,
        }
    )
