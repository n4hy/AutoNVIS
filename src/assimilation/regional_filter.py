"""
Regional TEC assimilation

Holds the electron density estimate for a region around one site: a Chapman
background that follows the time of day, corrected by slant TEC through the
square-root unscented Kalman filter.

TEC measures the total number of electrons along a path. It corrects the amount
of ionization well, but says little about the height of the peak.
"""

import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.assimilation.models.chapman_layer import ChapmanLayerModel
from src.assimilation.tec_observations import TECObservation
from src.common.config import AutoNVISConfig
from src.common.constants import EARTH_RADIUS_KM
from src.common.geodesy import ionospheric_pierce_point
from src.common.logging_config import ServiceLogger

sys.path.insert(0, str(Path(__file__).parent / "python"))

KM_PER_DEGREE = math.radians(1.0) * EARTH_RADIUS_KM
F_REGION_KM = 350.0  # where a path must cross the region to count as inside it
PLASMASPHERE_KM = 1500.0  # effective height of the electrons far above the grid

MIN_FOR_SCALING = 4  # paths needed to tell a storm from a bad path
SCALING_LIMITS = (0.2, 5.0)


@dataclass
class RegionGrid:
    """Evenly spaced grid around a site"""

    lat: np.ndarray  # degrees
    lon: np.ndarray  # degrees, increasing, may run past ±180
    alt: np.ndarray  # km

    @property
    def shape(self) -> Tuple[int, int, int]:
        return len(self.lat), len(self.lon), len(self.alt)

    @classmethod
    def from_config(cls, config: AutoNVISConfig) -> "RegionGrid":
        """
        Build the region the configuration describes

        Raises:
            ValueError: If the region or its spacing makes no sense
        """
        region, site = config.assimilation, config.propagation
        center_lat = site.tx_lat if region.center_lat is None else region.center_lat
        center_lon = site.tx_lon if region.center_lon is None else region.center_lon
        if not 0 < region.resolution_km <= region.size_km / 2:
            raise ValueError(
                "assimilation.resolution_km must be positive and at most half of size_km"
            )
        if not 0 < region.alt_step_km <= (region.alt_max_km - region.alt_min_km) / 2:
            raise ValueError("assimilation altitude range needs at least three levels")

        half_lat = region.size_km / 2 / KM_PER_DEGREE
        if abs(center_lat) + half_lat > 85.0:
            raise ValueError(
                "The assimilation region must stay within 85 degrees latitude"
            )
        half_lon = half_lat / math.cos(math.radians(center_lat))
        n = round(region.size_km / region.resolution_km) + 1
        n_alt = round((region.alt_max_km - region.alt_min_km) / region.alt_step_km) + 1
        return cls(
            lat=np.linspace(center_lat - half_lat, center_lat + half_lat, n),
            lon=np.linspace(center_lon - half_lon, center_lon + half_lon, n),
            alt=np.linspace(region.alt_min_km, region.alt_max_km, n_alt),
        )

    def contains(self, lat: float, lon: float) -> bool:
        """Whether a point lies over the region, whichever way its longitude is written"""
        middle = (self.lon[0] + self.lon[-1]) / 2
        lon -= 360.0 * round((lon - middle) / 360.0)
        return bool(
            self.lat[0] <= lat <= self.lat[-1] and self.lon[0] <= lon <= self.lon[-1]
        )


@dataclass
class AssimilationResult:
    """Outcome of one cycle"""

    time: datetime
    ne: np.ndarray  # electrons/m³, (lat, lon, alt)
    ne_sigma: np.ndarray  # electrons/m³, 1 sigma
    site_peak_forecast: float  # peak density at the region center before the update
    site_peak: float  # the same, after it
    used: int = 0
    rejected: Counter = field(default_factory=Counter)
    normalized_misfit: Optional[float] = None  # about 1 when errors are realistic


def _single_shell_factor(elevation: float, shell_km: float) -> float:
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + shell_km)
    return 1.0 / math.sqrt(1.0 - (ratio * math.cos(math.radians(elevation))) ** 2)


class RegionalTECFilter:
    """Electron density of one region, updated with slant TEC"""

    def __init__(self, config: AutoNVISConfig, time: datetime):
        """
        Start from the background model

        Args:
            config: System configuration
            time: Current UTC time
        """
        # Imported here because it needs the compiled autonvis_srukf module
        import autonvis_srukf
        from autonvis_filter import AutoNVISFilter

        self._srukf = autonvis_srukf
        self._filter_class = AutoNVISFilter
        self.config = config
        self.settings = config.assimilation
        self.logger = ServiceLogger("assimilation", "regional_filter")
        self.grid = RegionGrid.from_config(config)
        self.background_model = ChapmanLayerModel()
        self._correlation_factor = self._background_correlation_factor()
        self.reset(time)

    def reset(self, time: datetime):
        """Discard all past observations and return to the background model"""
        background = self._background(time)
        self.filter = self._filter_class(
            *self.grid.shape,
            uncertainty_threshold=math.inf,  # the live cycle runs no smoother
            localization_radius_km=None,
        )
        self.filter.initialize(
            self.grid.lat,
            self.grid.lon,
            self.grid.alt,
            initial_state=background,
            initial_sqrt_cov=self._background_factor(background),
            correlation_time=self.settings.correlation_time_sec,
        )
        self.time = time

    def _background(self, time: datetime) -> np.ndarray:
        """State vector of the background model: density, then sunspot number"""
        ne = self.background_model.compute_3d_grid(
            self.grid.lat,
            self.grid.lon,
            self.grid.alt,
            time,
            self.settings.background_ssn,
        )
        return np.append(ne.ravel(), max(self.settings.background_ssn, 1.0))

    def _background_correlation_factor(self) -> np.ndarray:
        """Cholesky factor of the correlation between background errors"""
        lat, lon = np.radians(np.meshgrid(self.grid.lat, self.grid.lon, indexing="ij"))
        columns = EARTH_RADIUS_KM * np.stack(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
        ).reshape(-1, 3)
        distance = np.linalg.norm(columns[:, None] - columns[None], axis=-1)
        horizontal = np.exp(-distance / self.settings.horizontal_correlation_km)
        height = np.abs(self.grid.alt[:, None] - self.grid.alt[None])
        vertical = np.exp(-height / self.settings.vertical_correlation_km)

        n = len(columns) * len(self.grid.alt)
        factor = np.eye(n + 1)  # the sunspot number stays uncorrelated
        factor[:n, :n] = np.kron(
            np.linalg.cholesky(horizontal), np.linalg.cholesky(vertical)
        )
        return factor

    def _background_factor(self, background: np.ndarray) -> np.ndarray:
        """Square-root covariance of the background error"""
        sigma = self.settings.background_sigma * background
        return sigma[:, None] * self._correlation_factor

    def _site_peak(self) -> float:
        n_lat, n_lon, _ = self.grid.shape
        return float(self.filter.get_state_grid()[n_lat // 2, n_lon // 2].max())

    def run_cycle(
        self, time: datetime, observations: List[TECObservation]
    ) -> AssimilationResult:
        """
        Advance to a time and assimilate the TEC observed since the last cycle

        Without usable observations the estimate relaxes toward the background
        and its uncertainty grows.

        Args:
            time: Current UTC time
            observations: Fresh TEC observations

        Returns:
            Updated electron density with its uncertainty
        """
        dt = max((time - self.time).total_seconds(), 0.0)
        background = self._background(time)
        self.filter.predict(dt, background, self._background_factor(background))
        self.time = time
        forecast_peak = self._site_peak()

        usable, rejected = self._select(observations)
        misfit = None
        if usable:
            usable, outliers, misfit = self._update(usable)
            rejected["far from the forecast"] += outliers

        ne, sigma = self.filter.get_state_grid(), self.filter.get_sigma_grid()
        if not (np.isfinite(ne).all() and np.isfinite(sigma).all()):
            raise RuntimeError("the filter produced values that are not finite")
        return AssimilationResult(
            time=time,
            ne=ne,
            ne_sigma=sigma,
            site_peak_forecast=forecast_peak,
            site_peak=self._site_peak(),
            used=len(usable),
            rejected=+rejected,
            normalized_misfit=misfit,
        )

    def _select(
        self, observations: List[TECObservation]
    ) -> Tuple[List[TECObservation], Counter]:
        """Keep observations whose path crosses the region steeply enough"""
        usable, rejected = [], Counter()
        for obs in observations:
            if obs.elevation < self.settings.min_elevation_deg:
                rejected["low elevation"] += 1
            elif not self.grid.contains(
                *ionospheric_pierce_point(
                    obs.latitude,
                    obs.longitude,
                    obs.azimuth,
                    obs.elevation,
                    F_REGION_KM,
                )
            ):
                rejected["outside the region"] += 1
            else:
                usable.append(obs)
        return usable, rejected

    def _model(self, observations: List[TECObservation]):
        measurements = []
        for obs in observations:
            measurement = self._srukf.TECMeasurement()
            measurement.latitude = obs.latitude
            measurement.longitude = obs.longitude
            measurement.altitude = 0.0
            measurement.azimuth = obs.azimuth
            measurement.elevation = obs.elevation
            measurement.tec_value = obs.tec
            measurement.tec_error = obs.error
            measurements.append(measurement)
        return self._srukf.TECObservationModel(
            measurements,
            self.grid.lat.tolist(),
            self.grid.lon.tolist(),
            self.grid.alt.tolist(),
            self.settings.topside_scale_height_km,
        )

    def _values_and_covariance(
        self, observations: List[TECObservation]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """TEC without the plasmasphere, and the covariance of its errors"""
        above = np.array(
            [_single_shell_factor(o.elevation, PLASMASPHERE_KM) for o in observations]
        )
        values = np.array([o.tec for o in observations])
        values = values - self.settings.plasmasphere_tec * above

        independent = np.array([o.error for o in observations]) ** 2
        independent += self.config.sr_ukf.obs_noise_tec**2
        covariance = np.diag(independent)
        # Errors that all paths share, or all paths of one receiver, would
        # otherwise pass for confirmation of each other
        covariance += self.settings.plasmasphere_tec_error**2 * np.outer(above, above)
        by_station: Dict[str, List[int]] = defaultdict(list)
        for i, obs in enumerate(observations):
            by_station[obs.station_id].append(i)
        for indices in by_station.values():
            bias_error = max(observations[i].bias_error for i in indices)
            covariance[np.ix_(indices, indices)] += bias_error**2
        return values, covariance

    def _update(
        self, observations: List[TECObservation]
    ) -> Tuple[List[TECObservation], int, Optional[float]]:
        """Returns the observations used, the number of outliers and the misfit"""
        values, covariance = self._values_and_covariance(observations)
        predicted, spread = self.filter.filter.predict_observation_stats(
            self._model(observations)
        )
        # In a storm every path can hold several times the forecast. Judging each
        # by the forecast scaled to the typical path keeps those and still finds
        # the odd one out.
        scale = 1.0
        if len(observations) >= MIN_FOR_SCALING:
            scale = float(np.clip(np.median(values / predicted), *SCALING_LIMITS))
        allowed = self.settings.outlier_sigma * np.sqrt(
            (max(scale, 1.0) * spread) ** 2 + covariance.diagonal()
        )
        kept = [
            o
            for o, value, forecast, limit in zip(
                observations, values, predicted, allowed
            )
            if abs(value - scale * forecast) <= limit
        ]
        outliers = len(observations) - len(kept)
        if not kept:
            return [], outliers, None

        values, covariance = self._values_and_covariance(kept)
        self.filter.update(values, np.linalg.cholesky(covariance), self._model(kept))
        misfit = self.filter.filter.get_statistics().last_nis / len(kept)
        return kept, outliers, float(misfit)
