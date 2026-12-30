"""
GPS observations to calibrated slant TEC, on a simulated sky

The simulation knows the true TEC, satellite biases and receiver bias, so the
published values can be checked against them.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.common.constants import SPEED_OF_LIGHT
from src.ingestion.gnss.carrier_leveling import CarrierLeveler
from src.ingestion.gnss.gnss_tec_client import GNSSTECClient, read_p1c1_biases
from src.ingestion.gnss.gps_orbits import (
    EARTH_ROTATION_RATE,
    EphemerisStore,
    GPSEphemeris,
    position_at_reception,
    resolve_time_of_week,
    satellite_ecef,
    to_gps_seconds,
)
from src.ingestion.gnss.receiver_bias import mapping_function
from src.ingestion.gnss.rtcm3_encoder import (
    encode_gps_ephemeris,
    encode_gps_observables,
    encode_station_position,
)
from src.ingestion.gnss.tec_calculator import GPS_L1_FREQ, GPS_L2_FREQ, TECCalculator

UTC = timezone.utc
STATION = (37.207294, -80.592056, 611.8)
VERTICAL_TEC = 20.0
RECEIVER_BIAS = -12.0  # TECU
METERS_PER_TECU = 40.3e16 * (1 / GPS_L2_FREQ**2 - 1 / GPS_L1_FREQ**2)
GAMMA = (GPS_L1_FREQ / GPS_L2_FREQ) ** 2


class Recorder:
    """Stands in for the message queue"""

    def __init__(self):
        self.published = []

    def publish(self, topic, data, source):
        assert topic == "obs.gnss_tec"
        self.published.append(data)


def constellation(time):
    """
    24 satellites in six planes, with a different group delay each. Their
    positions over the Earth at the given time do not depend on that time.
    """
    toe = to_gps_seconds(time) // 16 * 16
    rotation = EARTH_ROTATION_RATE * (toe % 604800)
    return [
        GPSEphemeris(
            satellite_id=6 * k + plane + 1, week=int(toe // 604800) % 1024,
            toe=toe % 604800, sqrt_a=5153.6, eccentricity=0.005, i0=math.radians(55),
            idot=0.0, omega0=math.radians(60 * plane) + rotation, omega_dot=-8e-9,
            omega=0.0, m0=math.remainder(math.radians(90 * k + 25 * plane), 2 * math.pi),
            delta_n=4e-9, cuc=0.0, cus=0.0, crc=0.0, crs=0.0, cic=0.0, cis=0.0,
            tgd=(plane - 3) * 5e-9, health=0,
        )
        for plane in range(6)
        for k in range(4)
    ]  # fmt: skip


class Sky:
    """Produces the RTCM messages a station would send"""

    def __init__(self, now):
        self.ephemerides = constellation(now)
        self.calculator = TECCalculator()
        self.station = np.array(self.calculator.geodetic_to_ecef(*STATION))
        self.noise = np.random.default_rng(1)

    def setup(self):
        return encode_station_position(1, *self.station) + b"".join(
            encode_gps_ephemeris(e) for e in self.ephemerides
        )

    def epoch(self, time, lock=100):
        observables = []
        for eph in self.ephemerides:
            distance = 2.2e7
            for _ in range(3):
                position = position_at_reception(eph, time, distance)
                distance = float(np.linalg.norm(np.array(position) - self.station))
            _, elevation = self.calculator.calculate_azimuth_elevation(
                *STATION, *self.calculator.ecef_to_geodetic(*position)
            )
            if elevation < 5:
                continue
            tec = VERTICAL_TEC * mapping_function(elevation) + RECEIVER_BIAS
            delay = tec * METERS_PER_TECU
            satellite = -(1 - GAMMA) * SPEED_OF_LIGHT * eph.tgd
            code_noise = self.noise.normal(0, 0.2, 2) / math.sin(
                math.radians(elevation)
            )
            observables.append(
                {
                    "satellite_id": eph.satellite_id,
                    "l1_code": "1W",
                    "l2_code": "2W",
                    "l1_pseudorange": distance + code_noise[0],
                    "l2_pseudorange": distance + delay + satellite + code_noise[1],
                    "l1_phase_range": distance + 11.0,
                    "l2_phase_range": distance - delay - 7.0,
                    "l1_lock_time": lock,
                    "l2_lock_time": lock,
                    "l1_snr": 45.0,
                    "l2_snr": 40.0,
                }
            )
        milliseconds = round(to_gps_seconds(time) * 1000) % 604_800_000
        return encode_gps_observables(1, milliseconds, observables)


@pytest.fixture
def now():
    return datetime.now(UTC).replace(microsecond=0)


@pytest.fixture
def client():
    return GNSSTECClient(mq_client=Recorder())


def feed(client, sky, now, minutes, step=60):
    for seconds in range(-60 * minutes, 1, step):
        client.process_rtcm_data(sky.epoch(now + timedelta(seconds=seconds)))


def test_published_tec_is_free_of_satellite_and_receiver_bias(client, now):
    sky = Sky(now)
    client.process_rtcm_data(sky.setup())
    feed(client, sky, now, minutes=120)

    bias = client.bias_estimator.bias
    assert bias.value == pytest.approx(RECEIVER_BIAS, abs=2.0)
    assert 2.5 <= bias.error < client.max_bias_error

    current = [
        o
        for o in client.mq_client.published
        if o["timestamp"] == now.isoformat().replace("+00:00", "Z")
    ]
    assert len(current) >= 4
    for o in current:
        expected = VERTICAL_TEC * mapping_function(o["elevation"])
        assert o["tec_value"] == pytest.approx(expected, abs=4.0)
        assert 0 < o["tec_error"] <= 5.0
        assert o["receiver_bias_error"] == client.bias_estimator.bias.error
        assert o["receiver_lat"] == pytest.approx(STATION[0], abs=1e-6)
    assert len({o["satellite_id"] for o in current}) == len(current)


def test_tec_from_other_signals_is_given_a_larger_error(client, now):
    client.publish_interval = timedelta(0)
    sky = Sky(now)
    client.process_rtcm_data(sky.setup())
    feed(client, sky, now - timedelta(minutes=1), minutes=120)
    message = client.rtcm_parser.add_data(sky.epoch(now))[0]
    for observable in message["observables"]:
        client._last_published.clear()
        observable["l2_code"] = "2W"
        arc = client.leveler._arcs.get(observable["satellite_id"])
        if (
            arc is None
            or client._process_observable(observable, now, now, message) != "published"
        ):
            continue
        reference = client.mq_client.published[-1]["tec_error"]
        arc.codes = ("1W", "2L")
        observable["l2_code"] = "2L"
        later = now + timedelta(seconds=1)
        assert (
            client._process_observable(observable, later, later, message) == "published"
        )
        assert client.mq_client.published[-1]["tec_error"] > reference + 0.5
        return
    pytest.fail("no satellite was published")


def test_old_observations_calibrate_but_are_not_published(client, now):
    sky = Sky(now)
    client.process_rtcm_data(sky.setup())
    feed(client, sky, now - timedelta(minutes=10), minutes=90)
    assert client.bias_estimator.bias is not None
    assert client.mq_client.published == []


def test_nothing_is_published_before_the_receiver_bias_settles(client, now):
    client.max_bias_error = 3.0
    sky = Sky(now)
    client.process_rtcm_data(sky.setup())
    feed(client, sky, now, minutes=5)
    assert client.mq_client.published == []
    assert client._outcomes["receiver bias not settled"] > 0


def test_missing_ephemeris_or_position_is_survived(client, now):
    sky = Sky(now)
    client.process_rtcm_data(sky.epoch(now - timedelta(seconds=60)))
    assert client._outcomes["no station position yet"] > 0
    client.process_rtcm_data(encode_station_position(1, *sky.station))
    client.process_rtcm_data(sky.epoch(now))
    assert client._outcomes["no usable ephemeris"] > 0
    assert client.mq_client.published == []


def test_ephemeris_expires_and_unhealthy_satellites_are_dropped(now):
    store = EphemerisStore()
    ephemeris = constellation(now)[0]
    store.add(ephemeris)
    assert store.get(1, now) is ephemeris
    assert store.get(1, now + timedelta(hours=6)) is None
    assert store.get(1, now + timedelta(days=7)) is None
    store.add(GPSEphemeris(**{**vars(ephemeris), "health": 1}))
    assert store.get(1, now) is None


def test_satellite_position_moves_with_the_orbit(now):
    ephemeris = constellation(now)[0]
    start = to_gps_seconds(now)
    a, b = satellite_ecef(ephemeris, start), satellite_ecef(ephemeris, start + 1)
    assert np.linalg.norm(a) == pytest.approx(5153.6**2, rel=0.006)
    assert 2000 < np.linalg.norm(b - a) < 4500  # m/s over the rotating Earth


def test_time_of_week_resolves_across_the_week_boundary():
    saturday_night = datetime(2026, 12, 26, 23, 59, 50, tzinfo=UTC)
    assert resolve_time_of_week(18.0, saturday_night) == datetime(
        2026, 12, 27, tzinfo=UTC
    )
    just_after = datetime(2026, 12, 27, 0, 0, 5, tzinfo=UTC)
    assert resolve_time_of_week(604_800 - 2.0, just_after) == datetime(
        2026, 12, 26, 23, 59, 40, tzinfo=UTC
    )


class TestCarrierLeveler:
    CODES = ("1W", "2W")

    def run(self, leveler, start, values, lock=(100, 100), codes=CODES):
        result = None
        for i, (code, phase) in enumerate(values):
            result = leveler.update(
                1, start + timedelta(seconds=30 * i), code, phase, 60.0, codes, lock
            )
        return result

    def test_phase_takes_the_level_of_the_code(self, now):
        noise = np.random.default_rng(0).normal(0, 3, 200)
        values = [(20 + n, 500 + 0.01 * i) for i, n in enumerate(noise)]
        first = self.run(CarrierLeveler(), now, values[:1])
        last = self.run(CarrierLeveler(), now, values)
        assert last.tec == pytest.approx(21.0, abs=1.0)
        assert last.error < first.error / 2

    def test_error_covers_a_station_whose_code_wanders(self, now):
        """Multipath of 8 TECU that swings over minutes, as at real stations"""
        normalized, stated = [], {}
        for seed in range(40):
            phase = np.random.default_rng(seed).uniform(0, 2 * np.pi)
            for minutes in (5, 20):
                n = minutes * 2
                swing = 8 * np.sqrt(2) * np.sin(2 * np.pi * np.arange(n) / 13 + phase)
                last = self.run(CarrierLeveler(), now, [(20 + s, 500.0) for s in swing])
                normalized.append((last.tec - 20) / last.error)
                stated[minutes] = last.error
        assert np.sqrt(np.mean(np.square(normalized))) < 1.3
        assert stated[20] < stated[5]

    def test_quiet_station_earns_a_smaller_error(self, now):
        quiet = self.run(CarrierLeveler(), now, [(20.0, 500.0)] * 40)
        noise = np.random.default_rng(0).normal(0, 8, 40)
        noisy = self.run(CarrierLeveler(), now, [(20 + n, 500.0) for n in noise])
        assert quiet.error < 0.7 * noisy.error

    def test_cycle_slip_starts_a_new_arc(self, now):
        leveler = CarrierLeveler()
        before = self.run(leveler, now, [(20.0, 500.0)] * 20)
        after = self.run(leveler, now + timedelta(seconds=600), [(20.0, 501.8)])
        assert leveler.slips_detected == 1
        assert after.arc_id != before.arc_id
        assert after.tec == pytest.approx(20.0)

    def test_lost_lock_starts_a_new_arc(self, now):
        leveler = CarrierLeveler()
        self.run(leveler, now, [(20.0, 500.0)] * 5)
        self.run(leveler, now + timedelta(seconds=150), [(20.0, 500.0)], lock=(0, 100))
        assert leveler.slips_detected == 1

    def test_brief_signal_change_is_skipped(self, now):
        leveler = CarrierLeveler()
        arc = self.run(leveler, now, [(20.0, 500.0)] * 5).arc_id
        assert (
            self.run(
                leveler,
                now + timedelta(seconds=150),
                [(25.0, 500.0)],
                codes=("1C", "2W"),
            )
            is None
        )
        again = self.run(leveler, now + timedelta(seconds=180), [(20.0, 500.0)])
        assert again.arc_id == arc


def test_p1c1_file(tmp_path):
    path = tmp_path / "P1C1.DCB"
    path.write_text(
        "DIFFERENTIAL (P1-C1) CODE BIASES FOR SATELLITES AND RECEIVERS:\n"
        "G01                           0.952       0.004\n"
        "G02                          -1.911       0.003\n"
    )
    assert read_p1c1_biases(str(path)) == {1: 0.952, 2: -1.911}
    path.write_text("DIFFERENTIAL (P1-P2) CODE BIASES\nG01  1.0  0.1\n")
    with pytest.raises(ValueError):
        read_p1c1_biases(str(path))
