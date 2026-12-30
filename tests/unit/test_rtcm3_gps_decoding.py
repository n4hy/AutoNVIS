"""Decoding of the RTCM3 messages that GPS TEC needs"""

import pytest

from src.ingestion.gnss.gps_orbits import GPSEphemeris
from src.ingestion.gnss.rtcm3_encoder import (
    _BitWriter,
    encode_gps_ephemeris,
    encode_gps_observables,
    encode_station_position,
    frame,
)
from src.ingestion.gnss.rtcm3_parser import RANGE_PER_MS, RTCM3Parser


def observable(satellite_id, **changes):
    values = {
        "satellite_id": satellite_id,
        "l1_code": "1C",
        "l2_code": "2W",
        "l1_pseudorange": 22_123_456.78,
        "l2_pseudorange": 22_123_460.12,
        "l1_phase_range": 22_123_450.1235,
        "l2_phase_range": 22_123_440.4565,
        "l1_lock_time": 100,
        "l2_lock_time": 90,
        "l1_snr": 45.25,
        "l2_snr": 38.5,
    }
    return {**values, **changes}


EPHEMERIS = GPSEphemeris(
    satellite_id=13, week=403, toe=165600.0, sqrt_a=5153.678, eccentricity=0.0175,
    i0=0.96, idot=-4.1e-10, omega0=-2.4156, omega_dot=-7.8378e-09, omega=-0.6419,
    m0=2.7296, delta_n=4.3748e-09, cuc=3.986e-07, cus=1.0123e-05, crc=180.875,
    crs=3.03125, cic=1.3e-08, cis=3.2e-07, tgd=-1.7695e-08, health=0,
)  # fmt: skip


def test_1004_keeps_satellite_numbers_and_ranges():
    satellites = [5, 13, 24, 30]
    data = encode_gps_observables(7, 259_200_000, [observable(s) for s in satellites])

    (message,) = RTCM3Parser().add_data(data)

    assert message["type"] == "gps_observables"
    assert message["station_id"] == 7
    assert message["epoch_time_ms"] == 259_200_000
    assert [o["satellite_id"] for o in message["observables"]] == satellites
    for decoded in message["observables"]:
        expected = observable(decoded["satellite_id"])
        for key, tolerance in (
            ("l1_pseudorange", 0.011),
            ("l2_pseudorange", 0.021),
            ("l1_phase_range", 0.0003),
            ("l2_phase_range", 0.0003),
            ("l1_snr", 0.13),
            ("l2_snr", 0.13),
        ):
            assert decoded[key] == pytest.approx(expected[key], abs=tolerance), key
        assert (decoded["l1_code"], decoded["l2_code"]) == ("1C", "2W")
        assert (decoded["l1_lock_time"], decoded["l2_lock_time"]) == (100, 90)


def test_1004_reports_missing_l2_as_missing():
    data = encode_gps_observables(
        1, 0, [observable(3, l2_pseudorange=None, l2_phase_range=None)]
    )
    (message,) = RTCM3Parser().add_data(data)
    decoded = message["observables"][0]
    assert decoded["l2_pseudorange"] is None
    assert decoded["l2_phase_range"] is None


def msm7(satellites, signals, cells):
    """RTCM 1077 with (rough ms, fine range, fine phase) for each cell"""
    bits = _BitWriter()
    bits.add(1077, 12)
    bits.add(9, 12)
    bits.add(123_000, 30)
    bits.add(0, 1 + 3 + 7 + 2 + 2 + 1 + 3)
    for i in range(1, 65):
        bits.add(i in satellites, 1)
    for i in range(1, 33):
        bits.add(i in signals, 1)
    present = [(s, g) for s in satellites for g in signals if (s, g) in cells]
    for s in satellites:
        for g in signals:
            bits.add((s, g) in cells, 1)
    rough = [next(v for (k, _), v in cells.items() if k == s)[0] for s in satellites]
    for value in rough:
        bits.add(int(value), 8)
    for _ in satellites:
        bits.add(0, 4)
    for value in rough:
        bits.add((value % 1) * 1024, 10)
    for _ in satellites:
        bits.add(0, 14)
    for key in present:
        bits.add(cells[key][1] * 2**29, 20, signed=True)
    for key in present:
        bits.add(cells[key][2] * 2**31, 24, signed=True)
    for _ in present:
        bits.add(500, 10)
    for _ in present:
        bits.add(0, 1)
    for _ in present:
        bits.add(40 * 16, 10)
    for _ in present:
        bits.add(0, 15)
    return frame(bits.to_bytes())


def test_msm7_prefers_the_p_code_and_handles_missing_signals():
    c1, p1, p2, l2c = 2, 4, 10, 16
    cells = {
        (6, c1): (75.25, 1e-4, 2e-4),
        (6, p1): (75.25, 2e-4, 3e-4),
        (6, p2): (75.25, 3e-4, 1e-4),
        (6, l2c): (75.25, 4e-4, 1e-4),
        (29, c1): (68.5, -1e-4, -2e-4),
    }
    (message,) = RTCM3Parser().add_data(msm7([6, 29], [c1, p1, p2, l2c], cells))

    first, second = message["observables"]
    assert (first["satellite_id"], first["l1_code"], first["l2_code"]) == (
        6,
        "1W",
        "2W",
    )
    assert first["l1_pseudorange"] == pytest.approx(75.2502 * RANGE_PER_MS, abs=0.001)
    assert first["l2_pseudorange"] == pytest.approx(75.2503 * RANGE_PER_MS, abs=0.001)
    assert first["l2_phase_range"] == pytest.approx(75.2501 * RANGE_PER_MS, abs=0.001)
    assert first["l1_snr"] == 40.0
    assert second["satellite_id"] == 29
    assert second["l1_code"] == "1C"
    assert second["l2_pseudorange"] is None


def test_1019_ephemeris_survives_encoding():
    (message,) = RTCM3Parser().add_data(encode_gps_ephemeris(EPHEMERIS))
    decoded = message["ephemeris"]
    for name, expected in vars(EPHEMERIS).items():
        assert getattr(decoded, name) == pytest.approx(
            expected, rel=2e-2, abs=1e-9
        ), name
    assert decoded.omega0 == pytest.approx(EPHEMERIS.omega0, abs=1e-8)
    assert decoded.tgd == pytest.approx(EPHEMERIS.tgd, abs=2.4e-10)


def test_1005_station_position():
    position = (232978.509, -5339308.517, 3469621.339)
    (message,) = RTCM3Parser().add_data(encode_station_position(1, *position))
    assert (message["x"], message["y"], message["z"]) == pytest.approx(
        position, abs=1e-4
    )


def test_unknown_messages_do_not_hold_up_later_ones():
    unknown = frame((1033 << 4).to_bytes(2, "big") + bytes(10))
    wanted = encode_station_position(1, 1e6, 2e6, 3e6)
    assert len(RTCM3Parser().add_data((unknown + wanted) * 3)) == 3


def test_recovers_after_corruption_and_split_chunks():
    good = encode_gps_observables(1, 1000, [observable(8)])
    corrupt = bytearray(good)
    corrupt[10] ^= 0xFF
    # A lone preamble that claims a long message swallows what follows, unless
    # the search resumes right behind it
    stream = b"\xd3\x00\x20junk" + bytes(corrupt) + good + good

    parser, messages = RTCM3Parser(), []
    for i in range(0, len(stream), 7):
        messages += parser.add_data(stream[i : i + 7])

    assert [m["observables"][0]["satellite_id"] for m in messages] == [8, 8]
    assert parser.statistics["parse_errors"] >= 2


def test_message_shorter_than_it_says_is_skipped():
    payload = encode_gps_observables(1, 0, [observable(1), observable(2)])[3:-3]
    parser = RTCM3Parser()
    messages = parser.add_data(
        frame(payload[:20]) + encode_station_position(1, 1e6, 2e6, 3e6)
    )
    assert [m["type"] for m in messages] == ["station_position"]
    assert parser.statistics["parse_errors"] == 1
