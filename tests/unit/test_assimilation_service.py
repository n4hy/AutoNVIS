"""
The assimilation service without a message queue

Skipped when the autonvis_srukf module is not built.
"""

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[2] / "src" / "assimilation" / "python"))
pytest.importorskip("autonvis_srukf")

from src.assimilation.service import AssimilationService, create_app  # noqa: E402
from src.common.config import AssimilationConfig, AutoNVISConfig  # noqa: E402
from src.common.message_queue import Message, Topics  # noqa: E402

TRIGGER = {"cycle_id": "cycle_0007", "request_id": "abc"}


def tec_message(satellite=1, age_sec=10, **changes):
    time = datetime.now(timezone.utc) - timedelta(seconds=age_sec)
    data = {
        "receiver_lat": 37.207294,
        "receiver_lon": -80.592056,
        "azimuth": 60.0 * satellite,
        "elevation": 55.0,
        "tec_value": 40.0,
        "tec_error": 1.5,
        "receiver_bias_error": 2.0,
        "timestamp": time.isoformat(),
        "satellite_id": satellite,
        "gnss_type": "GPS",
        **changes,
    }
    return Message(Topics.OBS_GNSS_TEC, time.isoformat(), "test", data)


@pytest.fixture(scope="module")
def shared_service():
    config = AutoNVISConfig(
        assimilation=AssimilationConfig(
            resolution_km=300.0, alt_step_km=60.0, outlier_sigma=50.0
        )
    )
    config.propagation.tx_lat, config.propagation.tx_lon = 37.207294, -80.592056
    return AssimilationService(config, connect=lambda: None)


@pytest.fixture
def service(shared_service, caplog):
    shared_service.filter.reset(datetime.now(timezone.utc))
    shared_service.tec.take(datetime.now(timezone.utc))
    caplog.set_level(logging.INFO, logger="assimilation")
    return shared_service


def test_grid_reports_the_tec_it_used(service, caplog):
    for satellite in range(1, 6):
        service.on_tec(tec_message(satellite))

    grid = service.run_cycle(TRIGGER)

    assert grid["observations_used"] == 5
    assert grid["grid_quality"] == "good"
    assert (grid["cycle_id"], grid["request_id"]) == ("cycle_0007", "abc")
    assert "Cycle cycle_0007: used 5 TEC observations (5 messages" in caplog.text
    size = np.prod(grid["grid_shape"])
    assert len(grid["ne_grid_flat"]) == len(grid["ne_sigma_flat"]) == size
    assert min(grid["ne_sigma_flat"]) > 0
    assert grid["site_peak"] != grid["site_peak_forecast"]


def test_grid_message_is_accepted_by_its_subscribers(service):
    from src.output.dashboard.backend.subscribers import GridDataSubscriber
    from src.supervisor.grid_subscriber import GridSubscriber

    grid = service.run_cycle(TRIGGER)
    message = Message(Topics.PROC_GRID_READY, grid["grid_timestamp_utc"], "test", grid)

    supervisor = GridSubscriber(connect=lambda: None)
    supervisor._on_grid_message(message)
    assert supervisor.latest_grid["request_id"] == "abc"
    assert (
        supervisor.latest_grid["ne_sigma"].shape
        == supervisor.latest_grid["ne_grid"].shape
    )

    dashboard = GridDataSubscriber("", 0, "", "", "", state=None)
    assert dashboard._validate_grid_message(grid)
    assert dashboard._reconstruct_grid(grid)["ne_sigma"].shape == tuple(
        grid["grid_shape"]
    )


def test_missing_tec_is_said_out_loud(service, caplog):
    grid = service.run_cycle(TRIGGER)
    assert grid["observations_used"] == 0
    assert grid["grid_quality"] == "poor"
    assert "used 0 TEC observations" in caplog.text
    assert "toward the background model because no TEC arrived" in caplog.text


def test_stale_and_invalid_tec_is_left_out_and_counted(service, caplog):
    service.on_tec(tec_message(1, age_sec=3600))
    service.on_tec(tec_message(2, tec_value=float("nan")))
    service.on_tec(Message(Topics.OBS_GNSS_TEC, "", "broken source", "not a dict"))
    grid = service.run_cycle(TRIGGER)
    assert grid["observations_used"] == 0
    assert grid["tec_rejected"] == {"stale": 1, "invalid": 2}
    assert "Ignoring invalid TEC observation from broken source" in caplog.text
    assert "because no TEC was usable" in caplog.text


def test_flood_of_invalid_tec_does_not_flood_the_log(service, caplog):
    for _ in range(100):
        service.on_tec(tec_message(1, tec_value=None))
    assert caplog.text.count("Ignoring invalid") <= 5
    assert service.run_cycle(TRIGGER)["tec_rejected"] == {"invalid": 100}


def test_filter_failure_restarts_from_the_background(service, caplog, monkeypatch):
    service.on_tec(tec_message(1))
    original = service.filter._update

    def explode(observations):
        raise RuntimeError("Filter divergence detected")

    monkeypatch.setattr(service.filter, "_update", explode)
    grid = service.run_cycle(TRIGGER)
    assert grid["observations_used"] == 0
    assert grid["filter_converged"] is False
    assert grid["tec_rejected"] == {"filter failure": 1}
    assert np.isfinite(grid["ne_grid_flat"]).all()
    assert "restarts from the background model" in caplog.text

    monkeypatch.setattr(service.filter, "_update", original)
    service.on_tec(tec_message(1))
    assert service.run_cycle(TRIGGER)["observations_used"] == 1


def test_xray_flux_is_passed_on(service):
    service.on_xray(Message(Topics.WX_XRAY, "", "test", {"flux_long": 3e-5}))
    service.on_xray(Message(Topics.WX_XRAY, "", "test", {"flux_long": "?"}))
    assert service.run_cycle(TRIGGER)["xray_flux_wm2"] == 3e-5


def test_http_endpoints(service):
    client = TestClient(create_app(service))
    service.run_cycle(TRIGGER)
    assert client.get("/health").status_code == 503  # not connected to a queue
    last = client.get("/status").json()["last_cycle"]
    assert last["cycle_id"] == "cycle_0007"
    assert "ne_grid_flat" not in last
