"""
RTCM3 message encoder

Writes the GPS messages that RTCM3Parser reads, so that recorded or simulated
observations can be fed through the live ingestion path.
"""

import math
from typing import Any, Dict, List, Optional

from .gps_orbits import GPSEphemeris
from .rtcm3_parser import RANGE_PER_MS, RTCM3_PREAMBLE, crc24q

SEMICIRCLE = 3.1415926535898


class _BitWriter:
    """Builds a payload from big-endian bit fields"""

    def __init__(self):
        self._value = 0
        self._length = 0

    def add(self, value: float, n_bits: int, signed: bool = False):
        number = round(value)
        low, high = (
            (-(1 << (n_bits - 1)), 1 << (n_bits - 1)) if signed else (0, 1 << n_bits)
        )
        if not low <= number < high:
            raise ValueError(f"{value} does not fit in {n_bits} bits")
        self._value = (self._value << n_bits) | (number & ((1 << n_bits) - 1))
        self._length += n_bits

    def to_bytes(self) -> bytes:
        padding = -self._length % 8
        return (self._value << padding).to_bytes((self._length + padding) // 8, "big")


def frame(payload: bytes) -> bytes:
    """Wrap a payload in the RTCM3 header and checksum"""
    data = bytes([RTCM3_PREAMBLE]) + len(payload).to_bytes(2, "big") + payload
    return data + crc24q(data).to_bytes(3, "big")


def encode_station_position(station_id: int, x: float, y: float, z: float) -> bytes:
    """
    Encode a station position (Type 1005)

    Args:
        station_id: Reference station number
        x, y, z: ECEF position (meters)

    Returns:
        Complete RTCM3 frame
    """
    bits = _BitWriter()
    bits.add(1005, 12)
    bits.add(station_id, 12)
    bits.add(0, 6)  # ITRF year
    bits.add(0b1000, 4)  # GPS only, real station
    bits.add(x * 1e4, 38, signed=True)
    bits.add(0, 2)
    bits.add(y * 1e4, 38, signed=True)
    bits.add(0, 2)
    bits.add(z * 1e4, 38, signed=True)
    return frame(bits.to_bytes())


def encode_gps_ephemeris(ephemeris: GPSEphemeris) -> bytes:
    """
    Encode a GPS broadcast ephemeris (Type 1019). Clock terms are left at zero.

    Args:
        ephemeris: Broadcast ephemeris

    Returns:
        Complete RTCM3 frame
    """
    eph = ephemeris

    def angle(value: float) -> float:
        """Semicircles in the range -1 to 1"""
        return math.remainder(value, 2 * SEMICIRCLE) / SEMICIRCLE

    bits = _BitWriter()
    bits.add(1019, 12)
    bits.add(eph.satellite_id, 6)
    bits.add(eph.week % 1024, 10)
    bits.add(0, 6)
    bits.add(eph.idot / SEMICIRCLE * 2**43, 14, signed=True)
    bits.add(0, 8)
    bits.add(eph.toe / 16, 16)
    bits.add(0, 8 + 16 + 22 + 10)
    bits.add(eph.crs * 2**5, 16, signed=True)
    bits.add(eph.delta_n / SEMICIRCLE * 2**43, 16, signed=True)
    bits.add(min(angle(eph.m0) * 2**31, 2**31 - 1), 32, signed=True)
    bits.add(eph.cuc * 2**29, 16, signed=True)
    bits.add(eph.eccentricity * 2**33, 32)
    bits.add(eph.cus * 2**29, 16, signed=True)
    bits.add(eph.sqrt_a * 2**19, 32)
    bits.add(eph.toe / 16, 16)
    bits.add(eph.cic * 2**29, 16, signed=True)
    bits.add(min(angle(eph.omega0) * 2**31, 2**31 - 1), 32, signed=True)
    bits.add(eph.cis * 2**29, 16, signed=True)
    bits.add(min(angle(eph.i0) * 2**31, 2**31 - 1), 32, signed=True)
    bits.add(eph.crc * 2**5, 16, signed=True)
    bits.add(min(angle(eph.omega) * 2**31, 2**31 - 1), 32, signed=True)
    bits.add(eph.omega_dot / SEMICIRCLE * 2**43, 24, signed=True)
    bits.add(eph.tgd * 2**31, 8, signed=True)
    bits.add(eph.health, 6)
    bits.add(0, 2)
    return frame(bits.to_bytes())


def encode_gps_observables(
    station_id: int, epoch_time_ms: int, observables: List[Dict[str, Any]]
) -> bytes:
    """
    Encode GPS L1/L2 observables (Type 1004)

    Args:
        station_id: Reference station number
        epoch_time_ms: GPS time of week (milliseconds)
        observables: Entries as RTCM3Parser returns them. Phase ranges must lie
            within 262 m of the L1 pseudorange. At most 31.

    Returns:
        Complete RTCM3 frame
    """
    bits = _BitWriter()
    bits.add(1004, 12)
    bits.add(station_id, 12)
    bits.add(epoch_time_ms, 30)
    bits.add(0, 1)
    bits.add(len(observables), 5)
    bits.add(0, 4)

    for obs in observables:
        milliseconds = int(obs["l1_pseudorange"] // RANGE_PER_MS)
        remainder = round((obs["l1_pseudorange"] - milliseconds * RANGE_PER_MS) / 0.02)
        l1_range = milliseconds * RANGE_PER_MS + remainder * 0.02

        def difference(value: Optional[float], unit: float, n_bits: int):
            missing = -(1 << (n_bits - 1))
            bits.add(
                missing if value is None else (value - l1_range) / unit,
                n_bits,
                signed=True,
            )

        bits.add(obs["satellite_id"], 6)
        bits.add(obs["l1_code"] != "1C", 1)
        bits.add(remainder, 24)
        difference(obs["l1_phase_range"], 0.0005, 20)
        bits.add(obs["l1_lock_time"], 7)
        bits.add(milliseconds, 8)
        bits.add((obs["l1_snr"] or 0) * 4, 8)
        bits.add(0 if obs["l2_code"] == "2C" else 2, 2)
        difference(obs["l2_pseudorange"], 0.02, 14)
        difference(obs["l2_phase_range"], 0.0005, 20)
        bits.add(obs["l2_lock_time"], 7)
        bits.add((obs["l2_snr"] or 0) * 4, 8)
    return frame(bits.to_bytes())
