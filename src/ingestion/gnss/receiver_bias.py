"""
Receiver bias estimation for slant TEC

A GNSS receiver delays L1 and L2 differently, which adds the same constant to
the slant TEC of every satellite. That constant can exceed the TEC itself. It
is found by asking that all satellites, seen at different slants, agree on one
smooth vertical TEC field around the station:

    slant TEC(i) = M(elevation_i) * V(t_i, lat_i, lon_i) + receiver bias + arc error

V is linear in time between hourly nodes and quadratic in position. The fit
needs satellites at different elevations over time: right after a start the bias
is uncertain by several TECU, and it settles over hours. The uncertainty is
reported with it.
"""

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from src.common.constants import EARTH_RADIUS_KM
from src.common.geodesy import ionospheric_pierce_point

WINDOW = timedelta(hours=24)
SAMPLE_INTERVAL_SEC = 120.0
MIN_ELEVATION = 20.0  # degrees; the single-shell mapping is poor below this
MIN_SATELLITES = 4

# IGS modified single-layer mapping function
MAPPING_SHELL_KM = 506.7
MAPPING_ALPHA = 0.9782
PIERCE_SHELL_KM = 450.0

# Prior knowledge, 1 sigma
MEAN_VTEC, MEAN_VTEC_SIGMA = 25.0, 30.0  # TECU
GRADIENT_SIGMA = 1.5  # TECU per degree
CURVATURE_SIGMA = 0.2  # TECU per degree squared
VTEC_CHANGE_SIGMA = 6.0  # TECU per hour, between nodes
GRADIENT_CHANGE_SIGMA = 0.7  # TECU per degree per hour
BIAS_SIGMA = 200.0  # TECU
MODEL_SIGMA = 1.0  # TECU at zenith, the field's departure from smoothness

# What the fit cannot see in itself. At seven US stations with published biases
# a daily fit of this form was off by -1.9 to +5.0 TECU.
SYSTEMATIC_FLOOR = 2.5  # TECU


def mapping_function(elevation: float) -> float:
    """Ratio of slant to vertical TEC"""
    zenith = math.radians(90.0 - elevation) * MAPPING_ALPHA
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + MAPPING_SHELL_KM) * math.sin(zenith)
    return 1.0 / math.sqrt(1.0 - ratio**2)


@dataclass(frozen=True)
class _Sample:
    time: datetime
    satellite_id: int
    arc_id: int
    elevation: float
    north: float
    east: float
    phase_tec: float


@dataclass(frozen=True)
class ReceiverBias:
    """Receiver bias in TECU of slant TEC"""

    value: float
    error: float  # 1 sigma


class ReceiverBiasEstimator:
    """Estimates one station's receiver bias from its own observations"""

    def __init__(self, solve_interval_sec: float = 300.0):
        """
        Args:
            solve_interval_sec: Shortest time between fits, in observation time
        """
        self.solve_interval_sec = solve_interval_sec
        self.bias: Optional[ReceiverBias] = None
        self._samples: Deque[_Sample] = deque()
        # Latest level of each arc and its error. Levels improve as a pass goes
        # on, so earlier samples of the pass are used with the latest one.
        self._levels: Dict[int, Tuple[float, float]] = {}
        self._last_sampled = {}
        self._last_solved: Optional[datetime] = None

    def add(
        self,
        time: datetime,
        satellite_id: int,
        arc_id: int,
        latitude: float,
        azimuth: float,
        elevation: float,
        tec: float,
        level: float,
        error: float,
    ):
        """
        Add a slant TEC value that still contains the receiver bias

        Args:
            time: Epoch
            satellite_id: Satellite number
            arc_id: Leveling arc the value belongs to
            latitude: Station latitude (degrees)
            azimuth: Satellite azimuth (degrees)
            elevation: Satellite elevation (degrees)
            tec: Slant TEC (TECU)
            level: The part of it that is the arc's leveling constant (TECU)
            error: Uncertainty that the whole arc shares (TECU)
        """
        self._levels[arc_id] = (level, error)
        if elevation < MIN_ELEVATION:
            return
        last = self._last_sampled.get(satellite_id)
        if last is not None and (time - last).total_seconds() < SAMPLE_INTERVAL_SEC:
            return
        self._last_sampled[satellite_id] = time
        ipp_lat, lon_offset = ionospheric_pierce_point(
            latitude, 0.0, azimuth, elevation, PIERCE_SHELL_KM
        )
        north = ipp_lat - latitude
        east = lon_offset * math.cos(math.radians(latitude))
        self._samples.append(
            _Sample(time, satellite_id, arc_id, elevation, north, east, tec - level)
        )
        while self._samples and time - self._samples[0].time > WINDOW:
            self._samples.popleft()

    def update(self, time: datetime) -> Optional[ReceiverBias]:
        """
        Refit if the last fit is old enough

        Args:
            time: Current epoch

        Returns:
            Latest bias, or None while there are too few satellites
        """
        due = (
            self._last_solved is None
            or (time - self._last_solved).total_seconds() >= self.solve_interval_sec
        )
        if due and len({s.satellite_id for s in self._samples}) >= MIN_SATELLITES:
            self._last_solved = time
            self.bias = self._solve()
        return self.bias

    def _solve(self) -> ReceiverBias:
        samples = list(self._samples)
        start = min(s.time for s in samples)
        hours = np.array([(s.time - start).total_seconds() / 3600 for s in samples])
        n_nodes = int(hours.max()) + 2
        arcs = {a: i for i, a in enumerate(sorted({s.arc_id for s in samples}))}
        self._levels = {a: v for a, v in self._levels.items() if a in arcs}
        i_bias = 5 * n_nodes
        n_unknowns = i_bias + 1 + len(arcs)

        # Observation rows
        mapping = np.array([mapping_function(s.elevation) for s in samples])
        north = np.array([s.north for s in samples])
        east = np.array([s.east for s in samples])
        node = hours.astype(int)
        fraction = hours - node
        rows = np.arange(len(samples))
        design = np.zeros((len(samples), n_unknowns))
        basis = (np.ones_like(north), north, east, north**2, east**2)
        for k, shape in enumerate(basis):
            design[rows, k * n_nodes + node] = mapping * shape * (1 - fraction)
            design[rows, k * n_nodes + node + 1] = mapping * shape * fraction
        design[:, i_bias] = 1.0
        design[rows, i_bias + 1 + np.array([arcs[s.arc_id] for s in samples])] = 1.0
        observed = np.array([s.phase_tec + self._levels[s.arc_id][0] for s in samples])
        sigma = np.array(
            [MODEL_SIGMA / math.sin(math.radians(s.elevation)) for s in samples]
        )

        # Prior rows
        prior_rows, prior_values = [], []

        def prior(entries, value, spread):
            row = np.zeros(n_unknowns)
            for index, factor in entries:
                row[index] = factor / spread
            prior_rows.append(row)
            prior_values.append(value / spread)

        spreads = (
            MEAN_VTEC_SIGMA,
            GRADIENT_SIGMA,
            GRADIENT_SIGMA,
            CURVATURE_SIGMA,
            CURVATURE_SIGMA,
        )
        changes = (
            VTEC_CHANGE_SIGMA,
            GRADIENT_CHANGE_SIGMA,
            GRADIENT_CHANGE_SIGMA,
            CURVATURE_SIGMA,
            CURVATURE_SIGMA,
        )
        for k in range(5):
            for i in range(n_nodes):
                index = k * n_nodes + i
                prior([(index, 1.0)], MEAN_VTEC if k == 0 else 0.0, spreads[k])
                if i > 0:
                    prior([(index, 1.0), (index - 1, -1.0)], 0.0, changes[k])
        prior([(i_bias, 1.0)], 0.0, BIAS_SIGMA)
        for arc_id, i in arcs.items():
            prior([(i_bias + 1 + i, 1.0)], 0.0, self._levels[arc_id][1])
        prior_design = np.array(prior_rows)
        prior_normal = prior_design.T @ prior_design
        prior_right = prior_design.T @ np.array(prior_values)

        # Two passes, the second with outliers weighted down
        weight = 1.0 / sigma
        for _ in range(2):
            weighted = design * weight[:, None]
            covariance = np.linalg.inv(weighted.T @ weighted + prior_normal)
            solution = covariance @ (weighted.T @ (observed * weight) + prior_right)
            normalized = np.abs(observed - design @ solution) / sigma
            weight = 1.0 / (sigma * np.sqrt(np.maximum(1.0, normalized / 2.0)))

        return ReceiverBias(
            value=float(solution[i_bias]),
            error=math.hypot(math.sqrt(covariance[i_bias, i_bias]), SYSTEMATIC_FLOOR),
        )
