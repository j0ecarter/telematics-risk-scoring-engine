from io import StringIO
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import pandas as pd
import pytest

from apexrisk.dashboard import summarise
from apexrisk.features import build_trip_features


@pytest.fixture
def trips():
    return build_trip_features(
        pd.DataFrame(
            {
                "trip_id": ["T1", "T2", "T3"],
                "driver_id": ["A", "A", "B"],
                "start_timestamp_utc": pd.to_datetime(
                    ["2025-01-02 23:00", "2025-01-03 10:00", "2025-02-03 10:00"], utc=True
                ),
                "road_type": ["urban", "motorway", "rural"],
                "distance_km": [5, 95, 40],
                "duration_seconds": [900, 3600, 1800],
                "is_night_trip": [True, False, False],
                "speeding_duration_seconds": [450, 0, 0],
                "mean_speeding_excess_pct": [10, 0, 0],
                "hard_brake_count": [2, 1, 0],
                "hard_acceleration_count": [0, 2, 0],
                "harsh_cornering_count": [0, 1, 0],
            }
        )
    )


def test_dashboard_pools_time_and_distance_before_calculating_rates(trips):
    drivers = summarise(trips, "driver_id")
    assert drivers.loc["A", "Time speeding"] == 10
    assert drivers.loc["A", "Night driving"] == 20
    assert drivers.loc["A", "Hard braking"] == 3
    assert drivers.loc["B", "Hard braking"] == 0
    assert summarise(trips).iloc[0]["Hard braking"] == pytest.approx(300 / 140)


def test_dashboard_filters_and_exports_the_selected_trips(tmp_path, trips):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = tmp_path / "streamlit_app.py"
    copyfile(Path(__file__).resolve().parents[1] / app.name, app)
    folder = tmp_path / "data/generated"
    folder.mkdir(parents=True)
    trips.to_parquet(folder / "trip_features.parquet", index=False)
    view = AppTest.from_file(str(app), default_timeout=20).run()
    assert not view.exception
    assert view.dataframe[0].value["Driver"].tolist() == ["A", "B"]

    with patch.object(st, "download_button", wraps=st.download_button) as download:
        view.selectbox[0].select("A")
        view.selectbox[1].select("2025-01")
        view.selectbox[2].select("Hard braking").run()
        assert not view.exception
        assert [m.value for m in view.metric] == ["2", "100.0", "10.0%", "20.0%"]
        assert view.dataframe[0].value["Trip ID"].tolist() == ["T2", "T1"]
        exported = pd.read_csv(StringIO(download.call_args.args[1]))
        assert exported["Trip ID"].tolist() == ["T2", "T1"]
        assert exported["Time speeding (%)"].tolist() == [0, 50]

    view.selectbox[1].select("2025-02").run()
    assert not view.exception
    assert view.info and not view.dataframe
