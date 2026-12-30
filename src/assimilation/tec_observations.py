"""
TEC observations for the live filter

Checks incoming obs.gnss_tec messages and keeps the newest one per
receiver-satellite pair until the next cycle asks for them.
"""

import math
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

from src.ingestion.common.data_validator import DataValidator

# Assumed when a source does not say how well its receiver is calibrated
DEFAULT_RECEIVER_BIAS_ERROR = 5.0  # TECU

MAX_CLOCK_LEAD = timedelta(seconds=60)


@dataclass(frozen=True)
class TECObservation:
    """Calibrated slant TEC along one receiver-satellite path"""

    station_id: str
    satellite: str
    time: datetime
    latitude: float  # receiver, degrees
    longitude: float  # receiver, degrees
    azimuth: float  # degrees
    elevation: float  # degrees
    tec: float  # TECU
    error: float  # TECU, independent between observations
    bias_error: float  # TECU, shared by all observations of the station


def parse_tec_message(data: Dict[str, Any]) -> TECObservation:
    """
    Check the payload of an obs.gnss_tec message

    Args:
        data: Message payload

    Returns:
        Observation

    Raises:
        ValueError: If a value is missing, has the wrong type or is impossible
    """
    try:
        numbers = {
            key: float(data[key])
            for key in (
                "receiver_lat",
                "receiver_lon",
                "azimuth",
                "elevation",
                "tec_value",
                "tec_error",
            )
        }
        bias_error = float(data.get("receiver_bias_error", DEFAULT_RECEIVER_BIAS_ERROR))
        satellite = f"{data['gnss_type']}{int(data['satellite_id'])}"
        time = datetime.fromisoformat(str(data["timestamp"]).replace("Z", "+00:00"))
    except KeyError as e:
        raise ValueError(f"missing field {e}") from e
    except (TypeError, AttributeError) as e:
        raise ValueError(str(e)) from e

    for key, value in {**numbers, "receiver_bias_error": bias_error}.items():
        if not math.isfinite(value):
            raise ValueError(f"{key} is {value}")
    if bias_error < 0:
        raise ValueError(f"receiver_bias_error is {bias_error}")
    if numbers["tec_error"] == 0:
        raise ValueError("tec_error is 0")

    validator = DataValidator()
    for is_valid, reason in (
        validator.validate_tec(numbers["tec_value"], numbers["tec_error"]),
        validator.validate_elevation_angle(numbers["elevation"]),
        validator.validate_geographic_coords(
            numbers["receiver_lat"], numbers["receiver_lon"]
        ),
    ):
        if not is_valid:
            raise ValueError(reason)

    if time.tzinfo is None:
        time = time.replace(tzinfo=timezone.utc)
    station_id = data.get("station_id") or (
        f"{numbers['receiver_lat']:.3f},{numbers['receiver_lon']:.3f}"
    )
    return TECObservation(
        station_id=str(station_id),
        satellite=satellite,
        time=time,
        latitude=numbers["receiver_lat"],
        longitude=numbers["receiver_lon"],
        azimuth=numbers["azimuth"] % 360.0,
        elevation=numbers["elevation"],
        tec=numbers["tec_value"],
        error=numbers["tec_error"],
        bias_error=bias_error,
    )


class TECBuffer:
    """Thread-safe store of the newest observation per receiver-satellite pair"""

    def __init__(self, max_age_sec: float):
        """
        Args:
            max_age_sec: Observations older than this are stale
        """
        self.max_age = timedelta(seconds=max_age_sec)
        self._lock = threading.Lock()
        self._newest: Dict[Tuple[str, str], TECObservation] = {}
        self._received = 0
        self._invalid = 0

    def add(self, data: Dict[str, Any]):
        """
        Add a message payload

        Raises:
            ValueError: If the payload is malformed. It is counted either way.
        """
        with self._lock:
            self._received += 1
            try:
                observation = parse_tec_message(data)
            except ValueError:
                self._invalid += 1
                raise
            key = (observation.station_id, observation.satellite)
            known = self._newest.get(key)
            if known is None or observation.time > known.time:
                self._newest[key] = observation

    def take(self, now: datetime) -> Tuple[List[TECObservation], int, Counter]:
        """
        Remove and return everything collected since the last call

        Args:
            now: Current UTC time

        Returns:
            (fresh observations, messages received, number rejected by reason)
        """
        with self._lock:
            newest, received = list(self._newest.values()), self._received
            rejected = Counter({"invalid": self._invalid})
            self._newest = {}
            self._received = self._invalid = 0

        fresh = []
        for observation in newest:
            if now - observation.time > self.max_age:
                rejected["stale"] += 1
            elif observation.time - now > MAX_CLOCK_LEAD:
                rejected["dated in the future"] += 1
            else:
                fresh.append(observation)
        return fresh, received, +rejected
