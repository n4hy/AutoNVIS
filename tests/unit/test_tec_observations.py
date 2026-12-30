"""Checks on incoming TEC messages"""

from datetime import datetime, timedelta, timezone

import pytest

from src.assimilation.tec_observations import (
    DEFAULT_RECEIVER_BIAS_ERROR,
    TECBuffer,
    parse_tec_message,
)

NOW = datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)


def message(**changes):
    data = {
        "receiver_lat": 37.207294,
        "receiver_lon": -80.592056,
        "receiver_alt": 80.0,
        "azimuth": 120.0,
        "elevation": 55.0,
        "tec_value": 21.5,
        "tec_error": 1.5,
        "receiver_bias_error": 3.0,
        "timestamp": "2026-12-30T17:59:30Z",
        "station_id": "A:1",
        "satellite_id": 12,
        "gnss_type": "GPS",
    }
    data.update(changes)
    return {k: v for k, v in data.items() if v is not ...}


def test_valid_message():
    observation = parse_tec_message(message())
    assert observation.satellite == "GPS12"
    assert observation.time == NOW - timedelta(seconds=30)
    assert (observation.tec, observation.error, observation.bias_error) == (
        21.5,
        1.5,
        3.0,
    )


def test_unknown_calibration_is_not_taken_for_perfect():
    observation = parse_tec_message(message(receiver_bias_error=..., station_id=...))
    assert observation.bias_error == DEFAULT_RECEIVER_BIAS_ERROR
    assert observation.station_id == "37.207,-80.592"


@pytest.mark.parametrize(
    "changes",
    [
        {"tec_value": ...},
        {"tec_value": None},
        {"tec_value": "plenty"},
        {"tec_value": float("nan")},
        {"tec_value": float("inf")},
        {"tec_value": -4.0},
        {"tec_value": 2.15e17},  # electrons/m² instead of TECU
        {"tec_error": 0.0},
        {"tec_error": float("nan")},
        {"receiver_bias_error": -1.0},
        {"receiver_bias_error": float("nan")},
        {"elevation": 95.0},
        {"elevation": float("nan")},
        {"azimuth": float("nan")},
        {"receiver_lat": 133.0},
        {"satellite_id": "G12x"},
        {"timestamp": "yesterday"},
        {"timestamp": None},
        {"gnss_type": ...},
    ],
)
def test_malformed_values_are_rejected(changes):
    with pytest.raises(ValueError):
        parse_tec_message(message(**changes))


@pytest.mark.parametrize("payload", [None, [], "text", 7, {}])
def test_payload_that_is_not_an_observation(payload):
    with pytest.raises(ValueError):
        parse_tec_message(payload)


def test_buffer_counts_what_it_drops():
    buffer = TECBuffer(max_age_sec=300)
    buffer.add(message(satellite_id=1))
    buffer.add(
        message(satellite_id=1, timestamp="2026-12-30T17:59:59Z", tec_value=30.0)
    )
    buffer.add(
        message(satellite_id=1, timestamp="2026-12-30T17:58:00Z", tec_value=10.0)
    )
    buffer.add(message(satellite_id=2, timestamp="2026-12-30T17:50:00Z"))
    buffer.add(message(satellite_id=3, timestamp="2026-12-30T19:00:00Z"))
    with pytest.raises(ValueError):
        buffer.add(message(satellite_id=4, tec_value=float("nan")))

    fresh, received, rejected = buffer.take(NOW)

    assert [(o.satellite, o.tec) for o in fresh] == [("GPS1", 30.0)]
    assert received == 6
    assert rejected == {"stale": 1, "dated in the future": 1, "invalid": 1}
    assert buffer.take(NOW) == ([], 0, {})
