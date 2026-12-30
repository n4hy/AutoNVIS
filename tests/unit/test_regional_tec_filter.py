"""
The live regional filter, with the compiled SR-UKF

Skipped when the autonvis_srukf module is not built.
"""

import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src" / "assimilation" / "python"))
srukf = pytest.importorskip("autonvis_srukf")

from autonvis_filter import AutoNVISFilter  # noqa: E402
from src.assimilation.regional_filter import (  # noqa: E402
    PLASMASPHERE_KM,
    RegionalTECFilter,
    RegionGrid,
    _single_shell_factor,
)
from src.assimilation.tec_observations import TECObservation  # noqa: E402
from src.common.config import AssimilationConfig, AutoNVISConfig  # noqa: E402

NOON = datetime(2026, 12, 29, 18, 0, tzinfo=timezone.utc)
CYCLE = timedelta(minutes=15)
DIRECTIONS = [(0, 80), (40, 55), (120, 45), (200, 60), (300, 40), (250, 50)]


def small_config(**changes):
    settings = {"resolution_km": 300.0, "alt_step_km": 60.0, **changes}
    config = AutoNVISConfig(assimilation=AssimilationConfig(**settings))
    config.propagation.tx_lat, config.propagation.tx_lon = 37.207294, -80.592056
    return config


def observe(tec, satellite=1, azimuth=0.0, elevation=80.0, station="A", bias_error=2.0):
    return TECObservation(
        station, f"GPS{satellite}", NOON, 37.207294, -80.592056, azimuth, elevation, tec, 1.0,
        bias_error,
    )  # fmt: skip


def observations_of(tec_filter, factor):
    """What satellites would see if the density were a multiple of the estimate"""
    paths = [observe(1.0, i, az, el) for i, (az, el) in enumerate(DIRECTIONS)]
    state = tec_filter.filter.filter.get_state()
    tec = factor * tec_filter._model(paths).forward(state)
    above = tec_filter.settings.plasmasphere_tec
    return [
        observe(t + above * _single_shell_factor(el, PLASMASPHERE_KM), i, az, el)
        for i, (t, (az, el)) in enumerate(zip(tec, DIRECTIONS))
    ]


@pytest.fixture(scope="module")
def shared_filter():
    return RegionalTECFilter(small_config(), NOON)


@pytest.fixture
def tec_filter(shared_filter):
    shared_filter.reset(NOON)
    return shared_filter


class TestFilterCore:
    """The SR-UKF against results that are known exactly"""

    LAT, LON = np.linspace(32, 42, 3), np.linspace(-86, -74, 3)
    ALT = np.linspace(60, 600, 7)
    N = 3 * 3 * 7 + 1

    def model(self, directions, topside=0.0):
        paths = []
        for azimuth, elevation in directions:
            path = srukf.TECMeasurement()
            path.latitude, path.longitude, path.altitude = 37.0, -80.0, 0.0
            path.azimuth, path.elevation = azimuth, elevation
            path.tec_value, path.tec_error = 0.0, 1.0
            paths.append(path)
        return srukf.TECObservationModel(
            paths, self.LAT.tolist(), self.LON.tolist(), self.ALT.tolist(), topside
        )

    def state(self, values):
        state = srukf.StateVector(3, 3, 7)
        state.from_numpy(values)
        return state

    def make_filter(self, background, factor):
        result = AutoNVISFilter(3, 3, 7, localization_radius_km=None)
        result.initialize(self.LAT, self.LON, self.ALT, background, factor, 3600.0)
        return result

    def test_slant_tec_of_a_uniform_layer_is_density_times_path_length(self):
        density = 1e11
        state = self.state(np.append(np.full(self.N - 1, density), 75.0))
        for elevation in (90.0, 45.0, 25.0):
            s = [
                -6371 * math.sin(math.radians(elevation))
                + math.sqrt(
                    (6371 + h) ** 2 - (6371 * math.cos(math.radians(elevation))) ** 2
                )
                for h in (60, 600)
            ]
            expected = density * (s[1] - s[0]) * 1e3 / 1e16  # TECU
            predicted = self.model([(130.0, elevation)]).forward(state)[0]
            assert predicted == pytest.approx(expected, rel=0.01)

    def test_electrons_above_the_grid_are_counted_when_asked(self):
        state = self.state(np.append(np.full(self.N - 1, 1e11), 75.0))
        without = self.model([(0.0, 90.0)]).forward(state)[0]
        with_topside = self.model([(0.0, 90.0)], topside=100.0).forward(state)[0]
        assert with_topside - without == pytest.approx(1e11 * 100e3 / 1e16)

    def test_update_with_several_observations_matches_the_kalman_equations(self):
        rng = np.random.default_rng(3)
        x = np.append(rng.uniform(2e11, 8e11, self.N - 1), 75.0)
        sigma = 0.2 * x
        index = np.arange(self.N)
        correlation = np.exp(-np.abs(index[:, None] - index) / 8.0)
        factor = np.linalg.cholesky(correlation * np.outer(sigma, sigma))
        model = self.model([(0, 80), (0, 40), (200, 55), (90, 35)])

        H = np.zeros((4, self.N))
        base = np.append(np.full(self.N - 1, 1e11), 75.0)
        for j in range(self.N - 1):
            step = base.copy()
            step[j] += 1e11
            H[:, j] = (
                model.forward(self.state(step)) - model.forward(self.state(base))
            ) / 1e11
        P = factor @ factor.T
        # Very different errors, and one that all observations share
        R = np.diag([1.0, 100.0, 9.0, 25.0]) + 4.0
        observed = H @ x + np.array([4.0, 0.0, 2.0, -3.0])
        gain = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)

        ukf = self.make_filter(x, factor)
        ukf.update(observed, np.linalg.cholesky(R), model)

        updated = ukf.filter.get_state().to_numpy()
        assert (updated - (x + gain @ (observed - H @ x))) / sigma == pytest.approx(
            0, abs=1e-6
        )
        covariance = ukf.filter.get_covariance()
        expected = P - gain @ H @ P
        assert np.diag(covariance) == pytest.approx(np.diag(expected), rel=1e-6)

    def test_without_data_the_state_follows_the_background(self):
        background = np.append(np.full(self.N - 1, 4e11), 75.0)
        factor = np.diag(0.3 * background)
        ukf = self.make_filter(background, factor)
        start = background.copy()
        start[:-1] *= 2.0
        ukf.filter.initialize(self.state(start), 0.1 * factor)

        evening = background.copy()
        evening[:-1] *= 0.5
        ukf.predict(3600.0, evening, 0.5 * factor)
        ratio = ukf.filter.get_state().to_numpy()[:-1] / evening[:-1]
        assert ratio == pytest.approx(1 + math.exp(-1), rel=1e-6)

        for _ in range(40):
            ukf.predict(900.0)
        assert ukf.filter.get_state().to_numpy() == pytest.approx(evening, rel=1e-3)
        sigma = np.sqrt(np.diag(ukf.filter.get_covariance()))
        assert sigma[:-1] == pytest.approx(0.3 * evening[:-1], rel=0.02)


class TestRegion:
    def test_default_region_surrounds_the_configured_site(self):
        config = AutoNVISConfig()
        config.propagation.tx_lat, config.propagation.tx_lon = 37.207294, -80.592056
        grid = RegionGrid.from_config(config)
        assert grid.shape == (9, 9, 28)
        assert (grid.lat[4], grid.lon[4]) == pytest.approx((37.207294, -80.592056))
        assert (grid.alt[0], grid.alt[-1]) == (60.0, 600.0)
        assert not grid.contains(47.0, -2.0)

    def test_center_size_and_resolution_are_configurable(self):
        grid = RegionGrid.from_config(
            small_config(
                center_lat=-20.0, center_lon=30.0, size_km=800, resolution_km=100
            )
        )
        assert grid.shape[:2] == (9, 9)
        assert (grid.lat.mean(), grid.lon.mean()) == pytest.approx((-20.0, 30.0))
        assert np.ptp(grid.lat) == pytest.approx(7.2, abs=0.05)

    def test_region_may_cross_the_date_line(self):
        config = small_config(center_lat=-17.0, center_lon=179.0, outlier_sigma=50.0)
        grid = RegionGrid.from_config(config)
        assert grid.contains(-17.0, -179.0) and grid.contains(-17.0, 178.0)
        tec_filter = RegionalTECFilter(config, NOON)
        path = TECObservation(
            "F", "GPS1", NOON, -17.0, 179.9, 90.0, 50.0, 40.0, 1.0, 2.0
        )
        assert tec_filter.run_cycle(NOON, [path]).used == 1

    @pytest.mark.parametrize(
        "changes",
        [
            {"resolution_km": 0.0},
            {"resolution_km": 2000.0},
            {"center_lat": 84.0},
            {"alt_step_km": 500.0},
        ],
    )
    def test_impossible_regions_are_refused(self, changes):
        with pytest.raises(ValueError):
            RegionGrid.from_config(small_config(**changes))


class TestCycle:
    def test_higher_tec_raises_the_density_and_lowers_the_uncertainty(self, tec_filter):
        observations = observations_of(tec_filter, 1.8)
        without = tec_filter.run_cycle(NOON, [])
        tec_filter.reset(NOON)
        result = tec_filter.run_cycle(NOON, observations)
        assert result.used == len(DIRECTIONS)
        assert result.site_peak > 1.3 * result.site_peak_forecast
        middle = tuple(n // 2 for n in result.ne.shape)
        assert result.ne_sigma[middle] / result.ne[middle] < 0.7 * (
            without.ne_sigma[middle] / without.ne[middle]
        )

    def test_lower_tec_lowers_the_density(self, tec_filter):
        result = tec_filter.run_cycle(NOON, observations_of(tec_filter, 0.6))
        assert result.site_peak < 0.9 * result.site_peak_forecast

    def test_poorly_calibrated_receiver_counts_for_less(self, tec_filter):
        good = observations_of(tec_filter, 1.8)
        gains = []
        for bias_error in (1.0, 15.0):
            tec_filter.reset(NOON)
            result = tec_filter.run_cycle(
                NOON,
                [TECObservation(**{**vars(o), "bias_error": bias_error}) for o in good],
            )
            gains.append(result.site_peak / result.site_peak_forecast - 1)
        assert gains[1] < 0.75 * gains[0]

    def test_no_observations_keeps_the_background(self, tec_filter):
        result = tec_filter.run_cycle(NOON + CYCLE, [])
        assert result.used == 0
        background = tec_filter._background(NOON + CYCLE)[:-1]
        assert result.ne.ravel() == pytest.approx(background, rel=1e-3)

    def test_cells_at_the_density_floor_stay_there(self, tec_filter):
        tec_filter.run_cycle(NOON, observations_of(tec_filter, 0.3))
        result = tec_filter.run_cycle(NOON + CYCLE, [])
        background = tec_filter._background(NOON + CYCLE)[:-1].reshape(result.ne.shape)
        assert result.ne[..., 0].max() < 2 * background[..., 0].max()

    def test_unsuitable_paths_are_left_out_with_a_reason(self, tec_filter):
        far = TECObservation("B", "GPS1", NOON, 47.0, 2.0, 0.0, 80.0, 20.0, 1.0, 2.0)
        result = tec_filter.run_cycle(
            NOON, [far, observe(20.0, 2, 0.0, 12.0), *observations_of(tec_filter, 1.0)]
        )
        assert result.used == len(DIRECTIONS)
        assert result.rejected == {"outside the region": 1, "low elevation": 1}

    def test_one_wild_value_is_rejected(self, tec_filter):
        observations = observations_of(tec_filter, 1.2)
        observations[2] = TECObservation(**{**vars(observations[2]), "tec": 250.0})
        result = tec_filter.run_cycle(NOON, observations)
        assert result.used == len(DIRECTIONS) - 1
        assert result.rejected == {"far from the forecast": 1}

    def test_storm_level_tec_is_not_mistaken_for_bad_data(self, tec_filter):
        result = tec_filter.run_cycle(NOON, observations_of(tec_filter, 4.0))
        assert result.used == len(DIRECTIONS)
        assert result.site_peak > 2 * result.site_peak_forecast
