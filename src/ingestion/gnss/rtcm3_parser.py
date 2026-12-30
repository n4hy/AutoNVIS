"""
RTCM3 Message Parser

Parses RTCM3 binary messages to extract what the TEC calculation needs: GPS
dual-frequency pseudorange and carrier phase (1004 and MSM4 to MSM7, types 1074
to 1077), GPS broadcast ephemerides (1019) and the station position (1005, 1006).
GLONASS messages are recognized but not decoded.

RTCM3 Message Format:
    - Preamble: 0xD3 (1 byte)
    - Reserved + Length: 2 bytes
    - Message: variable length
    - CRC24Q: 3 bytes

Reference: RTCM Standard 10403.3
"""

import struct
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.common.constants import SPEED_OF_LIGHT
from src.common.logging_config import ServiceLogger
from src.ingestion.gnss.gps_orbits import GPSEphemeris


# RTCM3 Constants
RTCM3_PREAMBLE = 0xD3
RTCM3_HEADER_SIZE = 3  # Preamble + length
RTCM3_CRC_SIZE = 3

# Message types of interest
MSG_TYPE_GPS_L1_L2 = 1004  # GPS L1/L2 observables (extended)
MSG_TYPE_GLONASS_L1_L2 = 1012  # GLONASS L1/L2 observables (extended)
MSG_TYPE_ANTENNA = 1005  # Stationary RTK reference station ARP
MSG_TYPE_ANTENNA_HEIGHT = 1006  # Same, plus antenna height
MSG_TYPE_GPS_EPHEMERIS = 1019  # GPS ephemeris
MSG_TYPE_GLONASS_EPHEMERIS = 1020  # GLONASS ephemeris
MSG_TYPES_GPS_MSM = (1074, 1075, 1076, 1077)  # GPS MSM4 to MSM7

RANGE_PER_MS = SPEED_OF_LIGHT * 1e-3  # meters of range in one light millisecond

# RINEX-style signal codes by MSM signal number, in order of preference. The
# broadcast group delay refers to the P(Y) code (W), so it comes first.
MSM_GPS_L1 = {4: '1W', 3: '1P', 2: '1C'}
MSM_GPS_L2 = {10: '2W', 9: '2P', 16: '2L', 15: '2S', 17: '2X', 8: '2C'}


def crc24q(data: bytes) -> int:
    """24-bit checksum that ends every RTCM3 frame"""
    crc = 0
    for byte in data:
        crc ^= byte << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
    return crc & 0xFFFFFF


class _BitReader:
    """Reads big-endian bit fields from a message payload"""

    def __init__(self, payload: bytes, start: int = 0):
        self._value = int.from_bytes(payload, 'big')
        self._length = len(payload) * 8
        self._pos = start

    def unsigned(self, n_bits: int) -> int:
        end = self._pos + n_bits
        if end > self._length:
            raise ValueError("message is shorter than its contents say")
        self._pos = end
        return (self._value >> (self._length - end)) & ((1 << n_bits) - 1)

    def signed(self, n_bits: int) -> int:
        value = self.unsigned(n_bits)
        return value - (1 << n_bits) if value >> (n_bits - 1) else value

    def signed_or_none(self, n_bits: int) -> Optional[int]:
        """Signed field whose most negative value stands for missing data"""
        value = self.signed(n_bits)
        return None if value == -(1 << (n_bits - 1)) else value


@dataclass
class StationInfo:
    """GNSS station information"""
    station_id: int
    x: float  # ECEF X coordinate (meters)
    y: float  # ECEF Y coordinate (meters)
    z: float  # ECEF Z coordinate (meters)


class RTCM3Parser:
    """
    Parser for RTCM3 binary messages

    Extracts GNSS observables from RTCM3 stream for TEC calculation.
    """

    def __init__(self):
        """Initialize RTCM3 parser"""
        self.logger = ServiceLogger("ingestion", "rtcm3_parser")

        # Buffer for incomplete messages
        self._buffer = bytearray()

        # Statistics
        self._messages_parsed = 0
        self._parse_errors = 0

        # Reference station info
        self._station_info: Optional[StationInfo] = None

    def add_data(self, data: bytes) -> List[Dict[str, Any]]:
        """
        Add data to parser and extract complete messages

        Args:
            data: Binary data from NTRIP stream

        Returns:
            List of parsed message dictionaries
        """
        self._buffer.extend(data)
        messages = []

        while True:
            frame = self._extract_frame()
            if frame is None:
                break

            payload = frame[RTCM3_HEADER_SIZE:-RTCM3_CRC_SIZE]
            try:
                message = self._parse_message(payload)
            except Exception as e:
                self.logger.warning(f"Skipping malformed RTCM3 message: {e}")
                self._parse_errors += 1
                continue

            if message is not None:
                self._messages_parsed += 1
                messages.append(message)

        return messages

    def _extract_frame(self) -> Optional[bytes]:
        """
        Extract the next frame with a valid checksum from the buffer

        Returns:
            Complete frame, or None if the buffer holds no complete frame yet
        """
        while True:
            preamble_idx = self._find_preamble()
            if preamble_idx == -1:
                self._buffer.clear()
                return None
            if preamble_idx > 0:
                del self._buffer[:preamble_idx]

            if len(self._buffer) < RTCM3_HEADER_SIZE:
                return None

            # Format: 0xD3 | 00 (6 bits reserved) + Length (10 bits)
            message_length = struct.unpack('>H', self._buffer[1:3])[0] & 0x3FF
            frame_size = RTCM3_HEADER_SIZE + message_length + RTCM3_CRC_SIZE
            if len(self._buffer) < frame_size:
                return None

            frame = bytes(self._buffer[:frame_size])
            if self._verify_crc(frame):
                del self._buffer[:frame_size]
                return frame

            # The preamble byte also occurs inside messages, so look for the
            # next one instead of dropping everything this one claimed
            self.logger.warning("RTCM3 CRC check failed")
            self._parse_errors += 1
            del self._buffer[:1]

    def _find_preamble(self) -> int:
        """
        Find RTCM3 preamble (0xD3) in buffer

        Returns:
            Index of preamble, or -1 if not found
        """
        try:
            return self._buffer.index(RTCM3_PREAMBLE)
        except ValueError:
            return -1

    def _verify_crc(self, frame: bytes) -> bool:
        """
        Verify RTCM3 CRC24Q checksum

        Args:
            frame: Complete RTCM3 frame including CRC

        Returns:
            True if CRC valid
        """
        # Extract CRC from frame
        crc_received = struct.unpack('>I', b'\x00' + frame[-3:])[0]

        # Compute CRC for data (excluding CRC bytes)
        data = frame[:-3]
        crc_computed = self._compute_crc24q(data)

        return crc_received == crc_computed

    def _compute_crc24q(self, data: bytes) -> int:
        """
        Compute RTCM3 CRC24Q checksum

        Args:
            data: Data to compute CRC over

        Returns:
            24-bit CRC value
        """
        return crc24q(data)

    def _parse_message(self, payload: bytes) -> Optional[Dict[str, Any]]:
        """
        Parse RTCM3 message payload

        Args:
            payload: Message payload (without header/CRC)

        Returns:
            Parsed message dictionary, or None if message type not handled
        """
        if len(payload) < 2:
            return None

        # Extract message type (first 12 bits)
        msg_type = struct.unpack('>H', payload[0:2])[0] >> 4

        # Dispatch to appropriate parser
        if msg_type == MSG_TYPE_GPS_L1_L2:
            return self._parse_gps_observables(payload)
        elif msg_type in MSG_TYPES_GPS_MSM:
            return self._parse_gps_msm(payload, msg_type)
        elif msg_type == MSG_TYPE_GLONASS_L1_L2:
            return {'type': 'glonass_observables', 'msg_type': msg_type}
        elif msg_type in (MSG_TYPE_ANTENNA, MSG_TYPE_ANTENNA_HEIGHT):
            return self._parse_station_position(payload, msg_type)
        elif msg_type == MSG_TYPE_GPS_EPHEMERIS:
            return self._parse_gps_ephemeris(payload)
        elif msg_type == MSG_TYPE_GLONASS_EPHEMERIS:
            return {'type': 'glonass_ephemeris', 'msg_type': msg_type}
        else:
            # Unknown or unhandled message type
            return None

    def _parse_gps_observables(self, payload: bytes) -> Dict[str, Any]:
        """
        Parse GPS L1/L2 observable message (Type 1004)

        Args:
            payload: Message payload

        Returns:
            Dictionary with GPS observables
        """
        bits = _BitReader(payload, start=12)
        station_id = bits.unsigned(12)
        epoch_time_ms = bits.unsigned(30)
        bits.unsigned(1)  # synchronous GNSS flag
        num_sats = bits.unsigned(5)
        bits.unsigned(4)  # smoothing indicator and interval

        observables = []
        for _ in range(num_sats):
            sat_id = bits.unsigned(6)
            l1_is_p_code = bits.unsigned(1)
            l1_range = bits.unsigned(24) * 0.02
            l1_phase_diff = bits.signed_or_none(20)
            l1_lock = bits.unsigned(7)
            l1_range += bits.unsigned(8) * RANGE_PER_MS
            l1_snr = bits.unsigned(8) * 0.25
            l2_code_indicator = bits.unsigned(2)
            l2_range_diff = bits.signed_or_none(14)
            l2_phase_diff = bits.signed_or_none(20)
            l2_lock = bits.unsigned(7)
            l2_snr = bits.unsigned(8) * 0.25

            if sat_id > 32:  # 40 to 58 are SBAS satellites
                continue

            observables.append({
                'satellite_id': sat_id,
                'gnss_type': 'GPS',
                'l1_code': '1W' if l1_is_p_code else '1C',
                'l2_code': '2W' if l2_code_indicator else '2C',
                'l1_pseudorange': l1_range,
                'l2_pseudorange': (
                    None if l2_range_diff is None else l1_range + l2_range_diff * 0.02
                ),
                'l1_phase_range': (
                    None if l1_phase_diff is None else l1_range + l1_phase_diff * 0.0005
                ),
                'l2_phase_range': (
                    None if l2_phase_diff is None else l1_range + l2_phase_diff * 0.0005
                ),
                'l1_lock_time': l1_lock,
                'l2_lock_time': l2_lock,
                'l1_snr': l1_snr or None,
                'l2_snr': l2_snr or None,
            })

        return self._gps_observables(
            MSG_TYPE_GPS_L1_L2, station_id, epoch_time_ms, observables
        )

    @staticmethod
    def _gps_observables(
        msg_type: int, station_id: int, epoch_time_ms: int, observables: list
    ) -> Dict[str, Any]:
        return {
            'type': 'gps_observables',
            'msg_type': msg_type,
            'station_id': station_id,
            'epoch_time_ms': epoch_time_ms,
            'num_satellites': len(observables),
            'observables': observables,
        }

    def _parse_gps_msm(self, payload: bytes, msg_type: int) -> Dict[str, Any]:
        """
        Parse GPS multiple signal message (MSM4 to MSM7, Types 1074 to 1077)

        Args:
            payload: Message payload
            msg_type: Message type

        Returns:
            Dictionary with GPS observables, one L1 and one L2 signal each
        """
        has_rates = msg_type in (1075, 1077)
        high_resolution = msg_type in (1076, 1077)

        bits = _BitReader(payload, start=12)
        station_id = bits.unsigned(12)
        epoch_time_ms = bits.unsigned(30)
        bits.unsigned(19)  # message flags, clock and smoothing indicators
        satellites = [i for i in range(1, 65) if bits.unsigned(1)]
        signals = [i for i in range(1, 33) if bits.unsigned(1)]
        cells = [
            (sat, signal) for sat in satellites for signal in signals if bits.unsigned(1)
        ]

        rough_ms = [bits.unsigned(8) for _ in satellites]
        if has_rates:
            bits.unsigned(4 * len(satellites))  # extended satellite information
        rough_fraction = [bits.unsigned(10) / 1024.0 for _ in satellites]
        if has_rates:
            bits.unsigned(14 * len(satellites))  # rough phase range rates
        rough = {
            sat: None if ms == 255 else ms + fraction
            for sat, ms, fraction in zip(satellites, rough_ms, rough_fraction)
        }

        range_bits, range_scale = (20, 2.0**-29) if high_resolution else (15, 2.0**-24)
        phase_bits, phase_scale = (24, 2.0**-31) if high_resolution else (22, 2.0**-29)
        lock_bits = 10 if high_resolution else 4
        snr_bits, snr_scale = (10, 2.0**-4) if high_resolution else (6, 1.0)

        fine_range = [bits.signed_or_none(range_bits) for _ in cells]
        fine_phase = [bits.signed_or_none(phase_bits) for _ in cells]
        lock = [bits.unsigned(lock_bits) for _ in cells]
        bits.unsigned(len(cells))  # half-cycle ambiguity indicators
        snr = [bits.unsigned(snr_bits) * snr_scale for _ in cells]

        by_cell = {}
        for i, (sat, signal) in enumerate(cells):
            if rough[sat] is None or fine_range[i] is None:
                continue
            by_cell[sat, signal] = {
                'pseudorange': (rough[sat] + fine_range[i] * range_scale) * RANGE_PER_MS,
                'phase_range': (
                    None if fine_phase[i] is None
                    else (rough[sat] + fine_phase[i] * phase_scale) * RANGE_PER_MS
                ),
                'lock_time': lock[i],
                'snr': snr[i] or None,
            }

        observables = []
        for sat in satellites:
            observable = {'satellite_id': sat, 'gnss_type': 'GPS'}
            for band, preference in (('l1', MSM_GPS_L1), ('l2', MSM_GPS_L2)):
                signal = next((i for i in preference if (sat, i) in by_cell), None)
                values = by_cell.get((sat, signal), {})
                observable[f'{band}_code'] = preference.get(signal)
                for field in ('pseudorange', 'phase_range', 'lock_time', 'snr'):
                    observable[f'{band}_{field}'] = values.get(field)
            observables.append(observable)

        return self._gps_observables(msg_type, station_id, epoch_time_ms, observables)

    def _parse_gps_ephemeris(self, payload: bytes) -> Dict[str, Any]:
        """
        Parse GPS broadcast ephemeris (Type 1019)

        Args:
            payload: Message payload

        Returns:
            Dictionary with a GPSEphemeris, angles in radians
        """
        bits = _BitReader(payload, start=12)
        semicircle = 3.1415926535898  # the value of pi that IS-GPS-200 fixes

        sat_id = bits.unsigned(6)
        week = bits.unsigned(10)
        bits.unsigned(6)  # accuracy index, L2 code type
        idot = bits.signed(14) * 2.0**-43 * semicircle
        bits.unsigned(8 + 16 + 8 + 16 + 22 + 10)  # IODE, clock terms, IODC
        crs = bits.signed(16) * 2.0**-5
        delta_n = bits.signed(16) * 2.0**-43 * semicircle
        m0 = bits.signed(32) * 2.0**-31 * semicircle
        cuc = bits.signed(16) * 2.0**-29
        eccentricity = bits.unsigned(32) * 2.0**-33
        cus = bits.signed(16) * 2.0**-29
        sqrt_a = bits.unsigned(32) * 2.0**-19
        toe = bits.unsigned(16) * 16.0
        cic = bits.signed(16) * 2.0**-29
        omega0 = bits.signed(32) * 2.0**-31 * semicircle
        cis = bits.signed(16) * 2.0**-29
        i0 = bits.signed(32) * 2.0**-31 * semicircle
        crc = bits.signed(16) * 2.0**-5
        omega = bits.signed(32) * 2.0**-31 * semicircle
        omega_dot = bits.signed(24) * 2.0**-43 * semicircle
        tgd = bits.signed(8) * 2.0**-31
        health = bits.unsigned(6)

        return {
            'type': 'gps_ephemeris',
            'msg_type': MSG_TYPE_GPS_EPHEMERIS,
            'ephemeris': GPSEphemeris(
                satellite_id=sat_id, week=week, toe=toe, sqrt_a=sqrt_a,
                eccentricity=eccentricity, i0=i0, idot=idot, omega0=omega0,
                omega_dot=omega_dot, omega=omega, m0=m0, delta_n=delta_n,
                cuc=cuc, cus=cus, crc=crc, crs=crs, cic=cic, cis=cis,
                tgd=tgd, health=health
            ),
        }

    def _parse_station_position(self, payload: bytes, msg_type: int) -> Dict[str, Any]:
        """
        Parse station position message (Types 1005 and 1006)

        Args:
            payload: Message payload
            msg_type: Message type

        Returns:
            Dictionary with station position
        """
        bits = _BitReader(payload, start=12)
        station_id = bits.unsigned(12)
        bits.unsigned(6 + 4)  # ITRF year; GPS, GLONASS, Galileo, station type flags

        # ECEF coordinates (38 bits, signed, 0.0001 m resolution)
        x = bits.signed(38) * 0.0001
        bits.unsigned(2)  # oscillator indicator, reserved
        y = bits.signed(38) * 0.0001
        bits.unsigned(2)  # quarter cycle indicator
        z = bits.signed(38) * 0.0001

        self._station_info = StationInfo(station_id=station_id, x=x, y=y, z=z)

        return {
            'type': 'station_position',
            'msg_type': msg_type,
            'station_id': station_id,
            'x': x,
            'y': y,
            'z': z
        }

    @property
    def station_info(self) -> Optional[StationInfo]:
        """Get current station information"""
        return self._station_info

    @property
    def statistics(self) -> Dict[str, int]:
        """Get parser statistics"""
        return {
            'messages_parsed': self._messages_parsed,
            'parse_errors': self._parse_errors
        }
