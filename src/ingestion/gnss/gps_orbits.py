"""
GPS satellite positions and time from broadcast ephemerides

Implements the user algorithm of IS-GPS-200, table 20-IV.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

import numpy as np

from src.common.constants import SPEED_OF_LIGHT

EARTH_MU = 3.986005e14  # m³/s²
EARTH_ROTATION_RATE = 7.2921151467e-5  # rad/s

GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
GPS_UTC_LEAP_SECONDS = 18  # unchanged since January 2017
SECONDS_PER_WEEK = 604800

# A broadcast ephemeris is fitted over the two hours either side of its
# reference time. The margin covers streams that repeat it slowly.
MAX_EPHEMERIS_AGE_SEC = 2.5 * 3600


@dataclass(frozen=True)
class GPSEphemeris:
    """GPS broadcast ephemeris, in SI units and radians"""

    satellite_id: int
    week: int  # GPS week modulo 1024
    toe: float  # reference time, seconds of week
    sqrt_a: float
    eccentricity: float
    i0: float
    idot: float
    omega0: float
    omega_dot: float
    omega: float
    m0: float
    delta_n: float
    cuc: float
    cus: float
    crc: float
    crs: float
    cic: float
    cis: float
    tgd: float  # L1/L2 group delay differential (seconds)
    health: int  # 0 = healthy


def to_gps_seconds(time: datetime) -> float:
    """Seconds since the GPS epoch for a UTC time"""
    return (time - GPS_EPOCH).total_seconds() + GPS_UTC_LEAP_SECONDS


def resolve_time_of_week(time_of_week: float, near: datetime) -> datetime:
    """
    UTC time for a GPS time of week

    RTCM observations carry no week number, so the week that brings them
    closest to a known time is used.

    Args:
        time_of_week: Seconds of the GPS week
        near: UTC time within half a week of the answer

    Returns:
        UTC time
    """
    offset = (time_of_week - to_gps_seconds(near)) % SECONDS_PER_WEEK
    if offset > SECONDS_PER_WEEK / 2:
        offset -= SECONDS_PER_WEEK
    return near + timedelta(seconds=offset)


def seconds_from_toe(ephemeris: GPSEphemeris, gps_seconds: float) -> float:
    """Time since the ephemeris reference time, resolving the 1024-week rollover"""
    span = 1024 * SECONDS_PER_WEEK
    offset = (gps_seconds - ephemeris.week * SECONDS_PER_WEEK - ephemeris.toe) % span
    return offset - span if offset > span / 2 else offset


def satellite_ecef(ephemeris: GPSEphemeris, gps_seconds: float) -> np.ndarray:
    """
    Satellite position in the Earth-fixed frame of the same instant

    Args:
        ephemeris: Broadcast ephemeris
        gps_seconds: Seconds since the GPS epoch

    Returns:
        ECEF position (meters)
    """
    eph = ephemeris
    tk = seconds_from_toe(eph, gps_seconds)
    a = eph.sqrt_a**2
    mean_anomaly = eph.m0 + (math.sqrt(EARTH_MU / a**3) + eph.delta_n) * tk

    eccentric = mean_anomaly
    for _ in range(10):
        eccentric = mean_anomaly + eph.eccentricity * math.sin(eccentric)

    true_anomaly = math.atan2(
        math.sqrt(1 - eph.eccentricity**2) * math.sin(eccentric),
        math.cos(eccentric) - eph.eccentricity,
    )
    phi = true_anomaly + eph.omega
    sin2, cos2 = math.sin(2 * phi), math.cos(2 * phi)
    u = phi + eph.cus * sin2 + eph.cuc * cos2
    r = a * (1 - eph.eccentricity * math.cos(eccentric))
    r += eph.crs * sin2 + eph.crc * cos2
    inclination = eph.i0 + eph.idot * tk + eph.cis * sin2 + eph.cic * cos2
    node = (
        eph.omega0
        + (eph.omega_dot - EARTH_ROTATION_RATE) * tk
        - EARTH_ROTATION_RATE * eph.toe
    )

    x, y = r * math.cos(u), r * math.sin(u)
    return np.array(
        [
            x * math.cos(node) - y * math.cos(inclination) * math.sin(node),
            x * math.sin(node) + y * math.cos(inclination) * math.cos(node),
            y * math.sin(inclination),
        ]
    )


class EphemerisStore:
    """Latest broadcast ephemeris of each GPS satellite"""

    def __init__(self):
        self._ephemerides: Dict[int, GPSEphemeris] = {}

    def __len__(self) -> int:
        return len(self._ephemerides)

    def add(self, ephemeris: GPSEphemeris):
        """Store an ephemeris, replacing the satellite's previous one"""
        self._ephemerides[ephemeris.satellite_id] = ephemeris

    def get(self, satellite_id: int, time: datetime) -> Optional[GPSEphemeris]:
        """
        Ephemeris usable at a time

        Returns:
            Ephemeris, or None if there is none, it is too old, or the
            satellite is flagged unhealthy
        """
        ephemeris = self._ephemerides.get(satellite_id)
        if ephemeris is None or ephemeris.health != 0:
            return None
        if (
            abs(seconds_from_toe(ephemeris, to_gps_seconds(time)))
            > MAX_EPHEMERIS_AGE_SEC
        ):
            return None
        return ephemeris


def position_at_reception(
    ephemeris: GPSEphemeris, reception_time: datetime, pseudorange: float
) -> Tuple[float, float, float]:
    """
    Satellite position when it sent a signal, in the Earth-fixed frame of the
    moment the signal arrived

    Args:
        ephemeris: Broadcast ephemeris
        reception_time: UTC time the signal was received
        pseudorange: Measured pseudorange (meters)

    Returns:
        (x, y, z) ECEF position (meters)
    """
    travel_time = pseudorange / SPEED_OF_LIGHT
    x, y, z = satellite_ecef(ephemeris, to_gps_seconds(reception_time) - travel_time)
    angle = EARTH_ROTATION_RATE * travel_time
    return (
        x * math.cos(angle) + y * math.sin(angle),
        -x * math.sin(angle) + y * math.cos(angle),
        z,
    )
