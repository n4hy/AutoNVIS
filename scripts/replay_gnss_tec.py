#!/usr/bin/env python3
"""
Replay recorded GPS observations as if they came from a live NTRIP caster

Serves a RINEX 2.11 observation file (for example from a NOAA CORS station) with
its broadcast navigation file over NTRIP, as RTCM 1004, 1005 and 1019 messages at
the pace they were recorded. The ingestion service reads it like any caster:

    python3 scripts/replay_gnss_tec.py observations.26o navigation.26n
    # data_sources: ntrip_host: localhost, ntrip_port: 2101, ntrip_mountpoint: REPLAY

The recording is re-dated by whole days, so that observations made yesterday at
this time of day arrive now. The satellites keep their positions over the Earth.
"""

import argparse
import asyncio
import math
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.constants import SPEED_OF_LIGHT
from src.ingestion.gnss.gps_orbits import (
    EARTH_ROTATION_RATE,
    GPS_UTC_LEAP_SECONDS,
    MAX_EPHEMERIS_AGE_SEC,
    SECONDS_PER_WEEK,
    GPSEphemeris,
    seconds_from_toe,
    to_gps_seconds,
)
from src.ingestion.gnss.rtcm3_encoder import (
    encode_gps_ephemeris,
    encode_gps_observables,
    encode_station_position,
)
from src.ingestion.gnss.tec_calculator import GPS_L1_FREQ, GPS_L2_FREQ

L1_WAVELENGTH = SPEED_OF_LIGHT / GPS_L1_FREQ
L2_WAVELENGTH = SPEED_OF_LIGHT / GPS_L2_FREQ
STATION_ID = 1
HISTORY_STEP_SEC = 30
REPEAT_SEC = 60  # station position and ephemerides
MAX_PHASE_OFFSET = 250.0  # meters; RTCM 1004 cannot express more than 262
LOCK_TIME_CODES = (
    (24, 1, 0),
    (72, 2, 24),
    (168, 4, 120),
    (360, 8, 408),
    (744, 16, 1176),
)


class Epoch(NamedTuple):
    """GPS observations of one instant"""

    time: datetime  # UTC
    satellites: Dict[int, Dict[str, Tuple[Optional[float], bool]]]  # value, slip flag


def read_rinex_header(path: Path) -> Tuple[List[str], Tuple[float, float, float]]:
    """Observation types and approximate station position"""
    types: List[str] = []
    position = None
    with open(path, errors="replace") as f:
        for line in f:
            label = line[60:].strip()
            if label == "RINEX VERSION / TYPE" and not line.startswith("     2"):
                raise ValueError("Only RINEX 2 observation files are supported")
            if label == "# / TYPES OF OBSERV":
                types += line[6:60].split()
            elif label == "APPROX POSITION XYZ":
                position = tuple(float(v) for v in line[:60].split())
            elif label == "END OF HEADER":
                break
    if position is None or not types:
        raise ValueError(f"{path} is not a RINEX observation file")
    return types, position


def read_rinex_epochs(
    path: Path, types: List[str], start: datetime, step_sec: int = 1
) -> Iterator[Epoch]:
    """GPS epochs from a RINEX 2 file, from a UTC time on"""
    lines_per_satellite = (len(types) + 4) // 5
    with open(path, errors="replace") as f:
        for line in f:
            if line[60:].strip() == "END OF HEADER":
                break
        for line in f:
            flag, count = int(line[28].strip() or 0), int(line[29:32])
            if flag > 1:
                for _ in range(count):
                    next(f)
                continue
            names = line[32:68].rstrip("\n").ljust(36)
            for _ in range((count - 1) // 12):
                names += next(f)[32:68].rstrip("\n").ljust(36)

            year, month, day, hour, minute = (
                int(line[i : i + 3]) for i in range(0, 15, 3)
            )
            seconds = float(line[15:26]) - GPS_UTC_LEAP_SECONDS
            time = datetime(2000 + year, month, day, hour, minute, tzinfo=timezone.utc)
            time += timedelta(seconds=seconds)
            wanted = (
                time >= start and round(seconds + GPS_UTC_LEAP_SECONDS) % step_sec == 0
            )

            satellites = {}
            for i in range(count):
                record = [next(f) for _ in range(lines_per_satellite)]
                name = names[3 * i : 3 * i + 3]
                if not wanted or name[0] not in "G ":
                    continue
                values = {}
                for k, observation_type in enumerate(types):
                    text = record[k // 5][16 * (k % 5) : 16 * (k % 5) + 16].rstrip("\n")
                    value = float(text[:14]) if text[:14].strip() else 0.0
                    slip = len(text) > 14 and text[14] in "1357"
                    values[observation_type] = (value or None, slip)
                satellites[int(name[1:])] = values
            if wanted:
                yield Epoch(time, satellites)


def read_navigation(path: Path) -> List[GPSEphemeris]:
    """Ephemerides from a RINEX 2 GPS navigation file"""
    text = path.read_text(errors="replace").split("END OF HEADER", 1)[1]
    lines = text.splitlines()[1:]
    result = []
    for i in range(0, len(lines) - 7, 8):
        rows = [
            [
                float(line[k : k + 19].replace("D", "E") or 0)
                for k in range(3, 79, 19)
                if line[k : k + 19].strip()
            ]
            for line in lines[i + 1 : i + 8]
        ]
        (_, crs, delta_n, m0), (cuc, ecc, cus, sqrt_a) = rows[0], rows[1]
        (toe, cic, omega0, cis), (i0, crc, omega, omega_dot) = rows[2], rows[3]
        result.append(
            GPSEphemeris(
                satellite_id=int(lines[i][:2]), week=int(rows[4][2]) % 1024, toe=toe,
                sqrt_a=sqrt_a, eccentricity=ecc, i0=i0, idot=rows[4][0],
                omega0=omega0, omega_dot=omega_dot, omega=omega, m0=m0,
                delta_n=delta_n, cuc=cuc, cus=cus, crc=crc, crs=crs, cic=cic,
                cis=cis, tgd=rows[5][2], health=int(rows[5][1]),
            )  # fmt: skip
        )
    return result


def redate(ephemeris: GPSEphemeris, days: int) -> GPSEphemeris:
    """Move an ephemeris by whole days, keeping the satellite's path over the Earth"""
    total = ephemeris.toe + days * 86400
    toe = total % SECONDS_PER_WEEK
    week = (ephemeris.week + int(total // SECONDS_PER_WEEK)) % 1024
    omega0 = ephemeris.omega0 + EARTH_ROTATION_RATE * (toe - ephemeris.toe)
    return replace(ephemeris, toe=toe, week=week, omega0=omega0)


def lock_time_code(seconds: float) -> int:
    """RTCM lock time indicator (DF013)"""
    for limit, factor, offset in LOCK_TIME_CODES:
        if seconds < limit:
            return int((seconds + offset) // factor) if factor > 1 else int(seconds)
    return 127


class Encoder:
    """Turns RINEX epochs into RTCM 1004, keeping track of carrier-phase arcs"""

    def __init__(self, shift: timedelta):
        self.shift = shift
        self._cycles: Dict[Tuple[int, str], int] = {}
        self._locked_since: Dict[Tuple[int, str], datetime] = {}
        self._last_seen: Dict[int, datetime] = defaultdict(
            lambda: datetime.min.replace(tzinfo=timezone.utc)
        )

    def _phase(
        self,
        satellite: int,
        band: str,
        wavelength: float,
        reading,
        l1_range: float,
        time: datetime,
        gap: bool,
    ) -> Tuple[Optional[float], int]:
        """Phase range near the pseudorange, and its lock time code"""
        cycles, slip = reading
        if cycles is None:
            return None, 0
        key = (satellite, band)
        offset = self._cycles.get(key)
        if (
            offset is None
            or gap
            or slip
            or abs((cycles - offset) * wavelength - l1_range) > MAX_PHASE_OFFSET
        ):
            offset = self._cycles[key] = round(cycles - l1_range / wavelength)
            self._locked_since[key] = time
        locked = (time - self._locked_since[key]).total_seconds()
        return (cycles - offset) * wavelength, lock_time_code(locked)

    def encode(self, epoch: Epoch) -> bytes:
        observables = []
        for satellite, values in sorted(epoch.satellites.items()):
            p_code = values.get("P1", (None, False))[0]
            l1_range = p_code or values.get("C1", (None, False))[0]
            l2_range = values.get("P2", (None, False))[0]
            if l1_range is None or l2_range is None:
                continue
            gap = epoch.time - self._last_seen[satellite] > timedelta(seconds=60)
            self._last_seen[satellite] = epoch.time
            l1, l1_lock = self._phase(
                satellite, "L1", L1_WAVELENGTH, values["L1"], l1_range, epoch.time, gap
            )
            l2, l2_lock = self._phase(
                satellite, "L2", L2_WAVELENGTH, values["L2"], l1_range, epoch.time, gap
            )
            observables.append(
                {
                    "satellite_id": satellite,
                    "l1_code": "1W" if p_code else "1C",
                    "l2_code": "2W",
                    "l1_pseudorange": l1_range,
                    "l2_pseudorange": l2_range,
                    "l1_phase_range": l1,
                    "l2_phase_range": l2,
                    "l1_lock_time": l1_lock,
                    "l2_lock_time": l2_lock,
                    "l1_snr": values.get("S1", (None, False))[0],
                    "l2_snr": values.get("S2", (None, False))[0],
                }
            )
        milliseconds = round(to_gps_seconds(epoch.time + self.shift) * 1000)
        return encode_gps_observables(
            STATION_ID, milliseconds % (SECONDS_PER_WEEK * 1000), observables[:31]
        )


class ReplayCaster:
    """NTRIP caster with one mountpoint that serves the recording"""

    def __init__(self, observations: Path, navigation: Path, history_hours: float):
        self.observations = observations
        self.types, self.position = read_rinex_header(observations)
        self.ephemerides = read_navigation(navigation)
        self.history = timedelta(hours=history_hours)

        first = next(
            read_rinex_epochs(
                observations, self.types, datetime.min.replace(tzinfo=timezone.utc)
            )
        )
        now = datetime.now(timezone.utc)
        self.shift = timedelta(days=(now - first.time).days)
        print(
            f"Recorded real observations from {observations.name}, "
            f"re-dated by {self.shift.days} days",
            flush=True,
        )

    def _setup_messages(self, time: datetime) -> bytes:
        """Station position and the ephemerides valid at a (re-dated) time"""
        gps_seconds = to_gps_seconds(time)
        best: Dict[int, GPSEphemeris] = {}
        for original in self.ephemerides:
            ephemeris = redate(original, self.shift.days)
            age = abs(seconds_from_toe(ephemeris, gps_seconds))
            known = best.get(ephemeris.satellite_id)
            if age < MAX_EPHEMERIS_AGE_SEC and (
                known is None or age < abs(seconds_from_toe(known, gps_seconds))
            ):
                best[ephemeris.satellite_id] = ephemeris
        return encode_station_position(STATION_ID, *self.position) + b"".join(
            encode_gps_ephemeris(e) for e in best.values()
        )

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Answer one client"""
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 200 OK\r\nNtrip-Version: Ntrip/2.0\r\n"
                b"Content-Type: gnss/data\r\nConnection: close\r\n\r\n"
            )
            await self._stream(writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            print("Client disconnected", flush=True)
        finally:
            writer.close()

    async def _stream(self, writer: asyncio.StreamWriter):
        encoder = Encoder(self.shift)
        started = datetime.now(timezone.utc)
        print(f"Client connected; sending {self.history} of history first", flush=True)
        # Reading the file up to the current time takes a while, so the history
        # runs until it has caught up with the clock
        history_start = started - self.shift - self.history
        last_setup = None
        live = False
        for epoch in read_rinex_epochs(self.observations, self.types, history_start):
            time = epoch.time + self.shift
            wait = (time - datetime.now(timezone.utc)).total_seconds()
            if wait > 0:
                if not live:
                    live = True
                    print(f"Caught up at {time:%H:%M:%S} UTC, now live", flush=True)
                await writer.drain()
                await asyncio.sleep(wait)
            elif not live and math.floor(time.timestamp()) % HISTORY_STEP_SEC:
                continue
            if last_setup is None or (time - last_setup).total_seconds() >= REPEAT_SEC:
                writer.write(self._setup_messages(time))
                last_setup = time
            writer.write(encoder.encode(epoch))
            await writer.drain()
        print("End of the recording", flush=True)


async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("observations", type=Path, help="RINEX 2 observation file")
    parser.add_argument("navigation", type=Path, help="RINEX 2 GPS navigation file")
    parser.add_argument("--port", type=int, default=2101)
    parser.add_argument(
        "--history-hours", type=float, default=6.0,
        help="Send this much earlier data first, so the receiver bias can settle",
    )  # fmt: skip
    args = parser.parse_args()

    caster = ReplayCaster(args.observations, args.navigation, args.history_hours)
    server = await asyncio.start_server(caster.serve, "127.0.0.1", args.port)
    print(f"Serving on http://127.0.0.1:{args.port}/REPLAY", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
