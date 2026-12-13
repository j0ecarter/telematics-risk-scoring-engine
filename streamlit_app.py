"""Launch the local ApexRisk explorer with `make dashboard`."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import pandas as pd
import streamlit as st

from apexrisk.config import ClaimsConfig, FeatureConfig, SimulationConfig
from apexrisk.dashboard import EVENTS, TRIP_COLUMNS, summarise, trip_log
from apexrisk.pipeline import run_synthetic_pipeline

ROOT = Path(__file__).resolve().parent
TRIPS = ROOT / "data/generated/trip_features.parquet"
TEAL = "#007c73"
RATE_LABELS = {label: f"{label} / 100 km" for label in EVENTS}


@st.cache_data(show_spinner="Preparing sample trips…")
def sample_trips() -> pd.DataFrame:
    """Allow a first run without replacing any local pipeline outputs."""
    with TemporaryDirectory() as folder:
        run_synthetic_pipeline(
            SimulationConfig.from_yaml(ROOT / "configs/simulation.yaml"),
            FeatureConfig.from_yaml(ROOT / "configs/features.yaml"),
            folder,
            ClaimsConfig.from_yaml(ROOT / "configs/claims.yaml"),
        )
        return pd.read_parquet(Path(folder) / TRIPS.name, columns=TRIP_COLUMNS)


def load_trips() -> pd.DataFrame:
    try:
        trips = pd.read_parquet(TRIPS, columns=TRIP_COLUMNS) if TRIPS.exists() else sample_trips()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the trip data. Check the pipeline output. {error}")
        st.stop()
    if trips.empty:
        st.info("No journeys found. Run `make pipeline` and refresh this page.")
        st.stop()
    trips["day"] = pd.to_datetime(trips.start_timestamp_utc, utc=True).dt.floor("D")
    return trips


def header() -> None:
    st.html("""
        <style>
            .stMainBlockContainer {max-width: 1340px; padding-top: 3.7rem;}
            .apex {display:flex; align-items:center; gap:10px; padding-bottom:16px;
                   border-bottom:1px solid #dae4e7; margin-bottom:8px;}
            .apex strong {font-size:21px; letter-spacing:-0.8px;}
            .apex span {margin-left:auto; font-size:13px; font-weight:600;
                        background:#e2f5ef; color:#00695d; padding:5px 12px; border-radius:16px;}
        </style>
        <div class="apex">
            <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
              <rect width="34" height="34" rx="9" fill="#007c73"/>
              <path fill="white" d="M5 26 15 8H18L11 26ZM19 8H20L29 26H23Z"/>
              <path d="M17 26V21M17.5 18V15M18 13V11" stroke="white" stroke-width="1.6"/>
            </svg>
            <strong>ApexRisk</strong>
            <span>Synthetic data</span>
        </div>
    """)


def trend(trips: pd.DataFrame, fleet: pd.Series) -> None:
    heading, control = st.columns([1, 1.2], vertical_alignment="center")
    heading.subheader("Daily trend", anchor=False)
    metric = control.selectbox(
        "Trend metric",
        ["Time speeding", "Night driving", *EVENTS],
        format_func=lambda name: RATE_LABELS.get(name, name),
        label_visibility="collapsed",
    )
    daily = summarise(trips, "day").reset_index()
    unit = "%" if metric not in EVENTS else " per 100 km"
    st.caption(f"Dashed line · Fleet average for this period is {fleet[metric]:.2f}{unit}")
    x = alt.X(
        "day:T",
        title=None,
        scale=alt.Scale(type="utc"),
        axis=alt.Axis(format="%d %b", tickCount=6, grid=False, labelOverlap=True),
    )
    y = alt.Y(
        f"{metric}:Q",
        title=None,
        scale=alt.Scale(zero=True),
        axis=alt.Axis(labelExpr="datum.label + '%'" if unit == "%" else "datum.label"),
    )
    chart = alt.Chart(daily).encode(
        x=x,
        y=y,
        tooltip=[
            alt.Tooltip("day:T", title="Date", format="%d %b %Y"),
            alt.Tooltip(
                f"{metric}:Q", title=metric + (" (%)" if unit == "%" else " / 100 km"), format=".2f"
            ),
            alt.Tooltip("Trips:Q", format=","),
        ],
    )
    area = chart.mark_area(
        color=alt.Gradient(
            gradient="linear",
            x1=0,
            x2=0,
            y1=0,
            y2=1,
            stops=[
                alt.GradientStop(offset=0, color="#a8e5da"),
                alt.GradientStop(offset=1, color="#ffffff"),
            ],
        )
    )
    line = chart.mark_line(color=TEAL, strokeWidth=2.5, point=len(daily) <= 31)
    benchmark = (
        alt.Chart(pd.DataFrame({"mean": [fleet[metric]]}))
        .mark_rule(strokeDash=[5, 5], color="#627989")
        .encode(y="mean:Q")
    )
    plot = (
        (area + benchmark + line)
        .properties(height=210)
        .configure_view(stroke=None)
        .configure_axis(
            domain=False,
            tickSize=0,
            labelPadding=8,
            labelColor="#506778",
            gridColor="#e6eef0",
            labelFontSize=12,
        )
    )
    st.altair_chart(plot, theme=None, width="stretch")


def event_panel(trips: pd.DataFrame, totals: pd.Series, fleet: pd.Series, individual: bool) -> None:
    st.subheader("Driving events", anchor=False)
    st.caption("Events per 100 km" + (" · Marker shows fleet rate" if individual else ""))
    maximum = max(totals[list(EVENTS)].max(), fleet[list(EVENTS)].max(), 0.01) * 1.05
    for label, column in EVENTS.items():
        width = 100 * totals[label] / maximum
        position = 100 * fleet[label] / maximum
        marker = (
            f'<div style="position:absolute;left:{position}%;top:-3px;width:2px;'
            'height:15px;background:#142f40"></div>'
            if individual
            else ""
        )
        st.html(f"""
            <div style="padding:5px 0">
              <div style="display:flex;align-items:baseline;gap:8px;font-size:15px">
                {label} <strong style="margin-left:auto;font-size:19px">{totals[label]:.2f}</strong>
              </div>
              <div style="margin:7px 0;background:#e7eff1;position:relative;border-radius:6px">
                <div style="width:{width}%;height:9px;border-radius:6px;background:{TEAL}"></div>
                {marker}
              </div>
              <div style="color:#506778;font-size:13px">
                {trips[column].sum():,} events
                {f" · Fleet {fleet[label]:.2f} per 100 km" if individual else ""}
              </div>
            </div>
        """)


def details(trips: pd.DataFrame, driver: str, month: str) -> None:
    if driver != "All drivers":
        title, name = "Trip log", driver
        rows = trip_log(trips)
    else:
        title, name = "Driver breakdown", "drivers"
        rows = summarise(trips, "driver_id").rename_axis("Driver").reset_index()
        rows.rename(columns=RATE_LABELS, inplace=True)
    export = rows.rename(
        columns={"Time speeding": "Time speeding (%)", "Night driving": "Night driving (%)"}
    )
    period = "all" if month == "All months" else month
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.subheader(title, anchor=False, width="content")
        st.download_button(
            "Export CSV",
            export.to_csv(index=False, float_format="%.3f"),
            f"apexrisk_{name}_{period}.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
    formats = {
        "Distance (km)": "%.1f",
        "Minutes": "%.1f",
        "Hours": "%.1f",
        "Time speeding": "%.1f%%",
        "Night driving": "%.1f%%",
        **dict.fromkeys(RATE_LABELS.values(), "%.2f"),
    }
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=320,
        column_config={
            key: st.column_config.NumberColumn(format=fmt)
            for key, fmt in formats.items()
            if key in rows
        },
    )


def main() -> None:
    st.set_page_config(page_title="ApexRisk · Telematics", layout="wide")
    header()
    trips = load_trips()
    heading, driver_box, period_box = st.columns([2, 1, 1], vertical_alignment="center")
    driver = driver_box.selectbox("Driver", ["All drivers", *sorted(trips.driver_id.unique())])
    months = {
        m: datetime.strptime(m, "%Y-%m").strftime("%B %Y")
        for m in sorted(trips.year_month.unique())
    }
    month = period_box.selectbox(
        "Period", ["All months", *months], format_func=lambda m: months.get(m, m)
    )
    period = trips if month == "All months" else trips[trips.year_month == month]
    individual = driver != "All drivers"
    selected = period[period.driver_id == driver] if individual else period
    heading.title("Driver overview" if individual else "Fleet overview", anchor=False)
    if selected.empty:
        st.info("This driver has no trips in this month. Choose another driver or period.")
        return
    totals = summarise(selected).iloc[0]
    fleet = summarise(period).iloc[0] if individual else totals
    who = driver if individual else f"{selected.driver_id.nunique():,} active drivers"
    heading.caption(f"{who} · {totals['Hours']:,.1f} hours on the road")
    for col, (label, fmt, icon) in zip(
        st.columns(4),
        [
            ("Trips", ",.0f", "route"),
            ("Distance (km)", ",.1f", "add_road"),
            ("Time speeding", ".1f", "speed"),
            ("Night driving", ".1f", "dark_mode"),
        ],
        strict=True,
    ):
        suffix = "%" if label in ("Time speeding", "Night driving") else ""
        col.metric(f":material/{icon}: {label}", f"{totals[label]:{fmt}}{suffix}", border=True)
    left, right = st.columns([1.85, 1])
    with left.container(border=True):
        trend(selected, fleet)
    with right.container(border=True):
        event_panel(selected, totals, fleet, individual)
    details(selected, driver, month)
    st.caption(
        "Synthetic trips only. Time shares use driving duration. Night trips start "
        "between 22:00 and 06:00 UTC. Trends show active days only."
    )


if __name__ == "__main__":
    main()
