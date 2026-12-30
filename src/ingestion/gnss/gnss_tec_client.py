"""
GNSS-TEC Data Client

High-level client for real-time GNSS-TEC data ingestion.
Connects to NTRIP streams, processes RTCM3 messages, calculates calibrated
slant TEC from GPS L1/L2, and publishes measurements to message queue.
"""

import asyncio
import os
import re
from collections import Counter
from typing import Dict, Any, Optional
from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import numpy as np

from src.common.config import get_config
from src.common.logging_config import ServiceLogger
from src.common.constants import SPEED_OF_LIGHT
from src.common.message_queue import MessageQueueClient, Topics, create_mq_client
from src.ingestion.common.data_validator import DataValidator
from .carrier_leveling import CarrierLeveler
from .gps_orbits import EphemerisStore, position_at_reception, resolve_time_of_week
from .ntrip_client import NTRIPClient
from .receiver_bias import ReceiverBiasEstimator
from .rtcm3_parser import RTCM3Parser
from .tec_calculator import (
    GPS_L1_FREQ,
    GPS_L2_FREQ,
    MIN_ELEVATION_ANGLE,
    MIN_SNR,
    ReceiverPosition,
    TECCalculator,
)

# Observations older than this still help to calibrate the receiver, but are
# not published as current TEC
MAX_PUBLISH_AGE = timedelta(seconds=120)
MAX_CLOCK_LEAD = timedelta(seconds=60)
# A satellite pass starts with noisy TEC that averages down within minutes
MAX_TEC_ERROR = 5.0  # TECU
STATUS_INTERVAL = timedelta(seconds=60)

# Remaining satellite bias errors (TECU, 1 sigma)
P_CODE_BIAS_ERROR = 0.5  # broadcast group delay against CODE's values
OTHER_CODE_BIAS_ERROR = 2.5  # each band that is not P(Y) code and not corrected


def read_p1c1_biases(path: str) -> Dict[int, float]:
    """
    Read GPS satellite P1-C1 biases from a CODE .DCB file

    Args:
        path: File path

    Returns:
        Bias in nanoseconds by satellite number
    """
    text = Path(path).read_text(errors='replace')
    if '(P1-C1)' not in text:
        raise ValueError(f"{path} is not a P1-C1 bias file")
    return {
        int(match[1]): float(match[2])
        for match in re.finditer(r'^G(\d\d)\s+(-?\d+\.\d+)\s', text, re.MULTILINE)
    }


class GNSSTECClient:
    """
    GNSS-TEC data ingestion client

    Complete pipeline for real-time TEC data:
    1. Connect to NTRIP stream
    2. Parse RTCM3 messages
    3. Locate each satellite from its broadcast ephemeris
    4. Calculate slant TEC, smoothed with the carrier phase
    5. Remove the satellite bias (broadcast) and receiver bias (estimated)
    6. Validate and publish to message queue
    """

    def __init__(
        self,
        ntrip_host: str = None,
        ntrip_port: int = None,
        ntrip_mountpoint: str = None,
        ntrip_username: str = None,
        ntrip_password: str = None,
        receiver_lat: float = None,
        receiver_lon: float = None,
        receiver_alt: float = None,
        mq_client: MessageQueueClient = None
    ):
        """
        Initialize GNSS-TEC client

        Args:
            ntrip_host: NTRIP caster hostname
            ntrip_port: NTRIP caster port
            ntrip_mountpoint: NTRIP mountpoint
            ntrip_username: NTRIP username (optional)
            ntrip_password: NTRIP password (optional)
            receiver_lat: Receiver latitude (degrees, optional)
            receiver_lon: Receiver longitude (degrees, optional)
            receiver_alt: Receiver altitude (meters, optional)
            mq_client: Message queue client (optional, will create if None)
        """
        config = get_config()

        # NTRIP configuration
        self.ntrip_host = ntrip_host or config.data_sources.ntrip_host
        self.ntrip_port = ntrip_port or config.data_sources.ntrip_port
        self.ntrip_mountpoint = ntrip_mountpoint or config.data_sources.ntrip_mountpoint
        self.ntrip_username = (
            ntrip_username or config.data_sources.ntrip_username or os.getenv("NTRIP_USER")
        )
        self.ntrip_password = (
            ntrip_password or config.data_sources.ntrip_password or os.getenv("NTRIP_PASS")
        )

        # Receiver position (if static)
        self.receiver_position = None
        if receiver_lat is not None and receiver_lon is not None:
            self.receiver_position = ReceiverPosition(
                latitude=receiver_lat,
                longitude=receiver_lon,
                altitude=receiver_alt or 0.0
            )

        self.logger = ServiceLogger("ingestion", "gnss_tec")
        self.mq_client = mq_client
        self.validator = DataValidator()

        # Components
        self.ntrip_client = NTRIPClient(
            host=self.ntrip_host,
            port=self.ntrip_port,
            mountpoint=self.ntrip_mountpoint,
            username=self.ntrip_username,
            password=self.ntrip_password
        )
        self.rtcm_parser = RTCM3Parser()
        self.tec_calculator = TECCalculator(receiver_position=self.receiver_position)

        # A station whose own stream has no ephemerides needs a second stream
        self.ephemeris_client = None
        self._ephemeris_parser = RTCM3Parser()
        if config.data_sources.ntrip_ephemeris_mountpoint:
            self.ephemeris_client = NTRIPClient(
                host=self.ntrip_host,
                port=self.ntrip_port,
                mountpoint=config.data_sources.ntrip_ephemeris_mountpoint,
                username=self.ntrip_username,
                password=self.ntrip_password
            )

        self.ephemerides = EphemerisStore()
        self.leveler = CarrierLeveler()
        self.bias_estimator = ReceiverBiasEstimator()
        self.publish_interval = timedelta(
            seconds=config.data_sources.gnss_tec_interval
        )
        self.max_bias_error = config.data_sources.gnss_max_receiver_bias_error
        self.p1c1_biases = self._load_p1c1_biases(
            config.data_sources.gps_p1c1_bias_file
        )

        self._last_published: Dict[int, datetime] = {}
        self._last_msm_epoch: Optional[datetime] = None
        self._last_status: Optional[datetime] = None
        self._outcomes = Counter()

        # Statistics
        self._tec_measurements_published = 0
        self._messages_processed = 0

    def _load_p1c1_biases(self, path: Optional[str]) -> Dict[int, float]:
        if not path:
            return {}
        try:
            return read_p1c1_biases(path)
        except (OSError, ValueError) as e:
            self.logger.warning(
                f"Cannot read P1-C1 bias file, TEC from C/A code will be less "
                f"accurate: {e}"
            )
            return {}

    def process_ephemeris_data(self, data: bytes):
        """
        Process a data chunk from the separate ephemeris stream

        Args:
            data: Binary RTCM3 data from NTRIP stream
        """
        for message in self._ephemeris_parser.add_data(data):
            if message['type'] == 'gps_ephemeris':
                self.process_message(message)

    def process_rtcm_data(self, data: bytes):
        """
        Process RTCM3 data chunk

        Args:
            data: Binary RTCM3 data from NTRIP stream
        """
        try:
            # Parse RTCM3 messages
            messages = self.rtcm_parser.add_data(data)

            for message in messages:
                self._messages_processed += 1
                self.process_message(message)

        except Exception as e:
            self.logger.error(f"Error processing RTCM data: {e}", exc_info=True)

    def process_message(self, message: Dict[str, Any]):
        """
        Process parsed RTCM3 message

        Args:
            message: Parsed message dictionary
        """
        msg_type = message.get('type')

        if msg_type == 'station_position':
            # Update receiver position from station antenna position
            self.update_receiver_position(message)

        elif msg_type == 'gps_observables':
            # Process GPS observables
            self.process_observables(message)

        elif msg_type == 'gps_ephemeris':
            self.ephemerides.add(message['ephemeris'])

    def update_receiver_position(self, message: Dict[str, Any]):
        """
        Update receiver position from station position message

        Args:
            message: Station position message
        """
        try:
            # Convert ECEF to geodetic
            x = message.get('x')
            y = message.get('y')
            z = message.get('z')

            if x is not None and y is not None and z is not None:
                lat, lon, alt = self.tec_calculator.ecef_to_geodetic(x, y, z)
                position = ReceiverPosition(
                    latitude=lat,
                    longitude=lon,
                    altitude=alt
                )

                # Stations repeat this message every few seconds
                if position == self.receiver_position:
                    return

                self.receiver_position = position
                self.tec_calculator.receiver_position = self.receiver_position

                self.logger.info(
                    f"Updated receiver position: {lat:.6f}°, {lon:.6f}°, {alt:.1f}m",
                    extra={
                        'latitude': lat,
                        'longitude': lon,
                        'altitude': alt
                    }
                )

        except Exception as e:
            self.logger.error(f"Error updating receiver position: {e}", exc_info=True)

    def process_observables(self, message: Dict[str, Any]):
        """
        Process one epoch of GPS observables to calculate and publish TEC

        Args:
            message: Observable message
        """
        now = datetime.now(timezone.utc)
        epoch = resolve_time_of_week(message['epoch_time_ms'] / 1000.0, now)
        if epoch - now > MAX_CLOCK_LEAD:
            self._outcomes['epoch in the future'] += len(message['observables'])
            self._log_status(now)
            return

        # Some stations send the same epoch in both formats. MSM names the
        # signals it carries, so once it is there the older message is ignored.
        if message['msg_type'] != 1004:
            self._last_msm_epoch = epoch
        elif (
            self._last_msm_epoch is not None
            and abs(epoch - self._last_msm_epoch) < STATUS_INTERVAL
        ):
            return

        for observable in message['observables']:
            self._outcomes[self._process_observable(observable, epoch, now, message)] += 1
        self._log_status(now)

    def _process_observable(
        self,
        observable: Dict[str, Any],
        epoch: datetime,
        now: datetime,
        message: Dict[str, Any]
    ) -> str:
        """Process one satellite and return what became of it, for the status log"""
        if self.receiver_position is None:
            return 'no station position yet'

        satellite_id = observable['satellite_id']
        p1, p2 = observable['l1_pseudorange'], observable['l2_pseudorange']
        l1, l2 = observable['l1_phase_range'], observable['l2_phase_range']
        if None in (p1, p2, l1, l2):
            return 'incomplete L1/L2 data'

        snr = min(observable['l1_snr'] or MIN_SNR, observable['l2_snr'] or MIN_SNR)
        if snr < MIN_SNR:
            return 'weak signal'

        ephemeris = self.ephemerides.get(satellite_id, epoch)
        if ephemeris is None:
            return 'no usable ephemeris'

        receiver = self.receiver_position
        satellite = self.tec_calculator.ecef_to_geodetic(
            *position_at_reception(ephemeris, epoch, p1)
        )
        azimuth, elevation = self.tec_calculator.calculate_azimuth_elevation(
            receiver.latitude, receiver.longitude, receiver.altitude, *satellite
        )
        if elevation < MIN_ELEVATION_ANGLE:
            return 'low elevation'

        # P1 - P2 bias of the satellite, as IS-GPS-200 defines the group delay
        gamma = (GPS_L1_FREQ / GPS_L2_FREQ) ** 2
        p2 += (1.0 - gamma) * SPEED_OF_LIGHT * ephemeris.tgd
        satellite_error = P_CODE_BIAS_ERROR
        if observable['l1_code'] == '1C':
            if satellite_id in self.p1c1_biases:
                p1 += SPEED_OF_LIGHT * self.p1c1_biases[satellite_id] * 1e-9
            else:
                satellite_error = OTHER_CODE_BIAS_ERROR
        if observable['l2_code'] not in ('2W', '2P'):
            satellite_error = np.hypot(satellite_error, OTHER_CODE_BIAS_ERROR)

        leveled = self.leveler.update(
            satellite_id,
            epoch,
            self.tec_calculator.calculate_tec_from_pseudorange(
                p1, p2, GPS_L1_FREQ, GPS_L2_FREQ
            ),
            self.tec_calculator.calculate_tec_from_phase(
                l1, l2, GPS_L1_FREQ, GPS_L2_FREQ
            ),
            elevation,
            (observable['l1_code'], observable['l2_code']),
            (observable['l1_lock_time'], observable['l2_lock_time'])
        )
        if leveled is None:
            return 'signal change'

        error = float(np.hypot(leveled.error, satellite_error))
        self.bias_estimator.add(
            epoch, satellite_id, leveled.arc_id, receiver.latitude,
            azimuth, elevation, leveled.tec, leveled.level, error
        )
        bias = self.bias_estimator.update(epoch)

        if error > MAX_TEC_ERROR:
            return 'pass just started'
        if now - epoch > MAX_PUBLISH_AGE:
            return 'too old to publish'
        if bias is None or bias.error > self.max_bias_error:
            return 'receiver bias not settled'

        last = self._last_published.get(satellite_id)
        if last is not None and epoch - last < self.publish_interval:
            return 'between publish times'

        tec = leveled.tec - bias.value
        is_valid, reason = self.tec_calculator.validate_measurement(tec, elevation, snr)
        if not is_valid:
            self.logger.debug(f"G{satellite_id:02d} rejected: {reason}")
            return 'failed validation'

        published = self.publish_tec_measurement({
            'receiver_lat': float(receiver.latitude),
            'receiver_lon': float(receiver.longitude),
            'receiver_alt': float(receiver.altitude),
            'satellite_lat': float(satellite[0]),
            'satellite_lon': float(satellite[1]),
            'satellite_alt': float(satellite[2]),
            'azimuth': float(azimuth),
            'elevation': float(elevation),
            'tec_value': float(tec),
            'tec_error': error,
            'receiver_bias': bias.value,
            'receiver_bias_error': bias.error,
            'timestamp': epoch.isoformat().replace('+00:00', 'Z'),
            'station_id': f"{self.ntrip_mountpoint}:{message['station_id']}",
            'satellite_id': satellite_id,
            'gnss_type': 'GPS'
        })
        if not published:
            return 'failed validation'
        self._last_published[satellite_id] = epoch
        return 'published'

    def _log_status(self, now: datetime):
        """Say once a minute what became of the satellites observed"""
        if self._last_status is None:
            self._last_status = now
        if now - self._last_status < STATUS_INTERVAL:
            return

        published = self._outcomes.pop('published', 0)
        self._outcomes.pop('between publish times', None)
        others = ', '.join(f"{n} {why}" for why, n in self._outcomes.most_common())
        bias = self.bias_estimator.bias
        bias_text = f"{bias.value:.1f} ± {bias.error:.1f} TECU" if bias else "not known yet"
        report = self.logger.info if published else self.logger.warning
        report(
            f"GNSS-TEC from {self.ntrip_mountpoint}: {published} measurements "
            f"published in the last minute; receiver bias {bias_text}"
            + (f"; not used: {others}" if others else "")
        )
        self._outcomes.clear()
        self._last_status = now

    def publish_tec_measurement(self, measurement: Dict[str, Any]) -> bool:
        """
        Publish TEC measurement to message queue

        Args:
            measurement: TEC measurement dictionary

        Returns:
            True if the measurement was published
        """
        if self.mq_client is None:
            self.logger.warning("No message queue client configured")
            return False

        try:
            # Validate measurement
            is_valid, error_msg = self.validator.validate_tec(
                measurement['tec_value'],
                measurement['tec_error']
            )

            if not is_valid:
                self.logger.warning(f"TEC validation failed: {error_msg}")
                return False

            # Validate elevation angle
            is_valid, error_msg = self.validator.validate_elevation_angle(
                measurement['elevation']
            )

            if not is_valid:
                self.logger.warning(f"Elevation validation failed: {error_msg}")
                return False

            # Publish to queue
            self.mq_client.publish(
                topic=Topics.OBS_GNSS_TEC,
                data=measurement,
                source="gnss_tec_client"
            )

            self._tec_measurements_published += 1

            self.logger.debug(
                f"Published TEC measurement: {measurement['tec_value']:.2f} TECU",
                extra={
                    'tec': measurement['tec_value'],
                    'elevation': measurement['elevation'],
                    'satellite_id': measurement.get('satellite_id')
                }
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to publish TEC measurement: {e}", exc_info=True)
            return False

    async def run_monitoring_loop(self):
        """
        Main monitoring loop - continuously read NTRIP stream
        """
        self.logger.info(
            f"Starting GNSS-TEC monitoring: {self.ntrip_host}:{self.ntrip_port}/{self.ntrip_mountpoint}"
        )

        streams = [self.ntrip_client.read_stream(self.process_rtcm_data)]
        if self.ephemeris_client is not None:
            streams.append(self.ephemeris_client.read_stream(self.process_ephemeris_data))
        await asyncio.gather(*streams)

    async def run(self):
        """Start the GNSS-TEC monitoring service"""
        self.logger.info("GNSS-TEC client starting")

        # Initialize message queue if not provided
        if self.mq_client is None:
            self.mq_client = create_mq_client()

        # Run monitoring loop
        try:
            await self.run_monitoring_loop()
        except KeyboardInterrupt:
            self.logger.info("GNSS-TEC client stopped by user")
        except Exception as e:
            self.logger.error(f"GNSS-TEC client error: {e}", exc_info=True)
        finally:
            # Cleanup
            await self.ntrip_client.disconnect()
            if self.ephemeris_client is not None:
                await self.ephemeris_client.disconnect()

            # Log statistics
            self.logger.info(
                "GNSS-TEC client statistics",
                extra={
                    'rtcm_messages': self._messages_processed,
                    'tec_published': self._tec_measurements_published,
                    'parser_stats': self.rtcm_parser.statistics,
                    'calculator_stats': self.tec_calculator.statistics
                }
            )

    @property
    def statistics(self) -> Dict[str, Any]:
        """Get client statistics"""
        return {
            'rtcm_messages_processed': self._messages_processed,
            'tec_measurements_published': self._tec_measurements_published,
            'rtcm_parser': self.rtcm_parser.statistics,
            'tec_calculator': self.tec_calculator.statistics
        }


async def main():
    """Standalone entry point for GNSS-TEC client"""
    client = GNSSTECClient()
    await client.run()


if __name__ == "__main__":
    asyncio.run(main())
