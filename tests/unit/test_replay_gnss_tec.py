"""Replaying a recorded RINEX file over NTRIP into the ingestion client's parser"""

import asyncio
import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.ingestion.gnss.gps_orbits import (
    resolve_time_of_week,
    satellite_ecef,
    to_gps_seconds,
)
from src.ingestion.gnss.ntrip_client import NTRIPClient
from src.ingestion.gnss.rtcm3_parser import RTCM3Parser

SCRIPT = Path(__file__).parents[2] / "scripts" / "replay_gnss_tec.py"
spec = importlib.util.spec_from_file_location("replay_gnss_tec", SCRIPT)
replay = importlib.util.module_from_spec(spec)
sys.modules["replay_gnss_tec"] = replay
spec.loader.exec_module(replay)

OBSERVATION_HEADER = """\
     2.11           OBSERVATION DATA    G (GPS)             RINEX VERSION / TYPE
   846445.7240 -5015401.2350  3836465.7980                  APPROX POSITION XYZ
     6    L1    L2    C1    P2    S1    S2                  # / TYPES OF OBSERV
                                                            END OF HEADER
"""


def write_recording(folder, start, epochs, step=30):
    """Two satellites, every step seconds of GPS time, starting at a GPS time"""
    lines = []
    for i in range(epochs):
        t = start + timedelta(seconds=i * step)
        lines.append(
            f" {t:%y} {t.month:2d} {t.day:2d} {t.hour:2d} {t.minute:2d} "
            f"{t.second:2d}.0000000  0  2G05G24\n"
        )
        for satellite in (5, 24):
            distance = 2.2e7 + 1000 * satellite + 10 * i
            values = (
                distance / 0.1902936728,
                distance / 0.2442102134,
                distance,
                distance + 3,
            )
            lines.append("".join(f"{v:14.3f}  " for v in values) + f"{45.0:14.3f}  \n")
            lines.append(f"{40.0:14.3f}\n")
    observations = folder / "obs.26o"
    observations.write_text(OBSERVATION_HEADER + "".join(lines))

    seconds = (start - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds()
    week, toe = divmod(seconds // 7200 * 7200, 604800)

    def row(*values):
        return "   " + "".join(f"{v:19.12E}" for v in values).replace("E", "D") + "\n"

    navigation = folder / "nav.26n"
    navigation.write_text(
        "     2.11           N: GPS NAV DATA                         RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
        + " 5 26  1  1  0  0  0.0" + "".join(f"{0:19.12E}" for _ in range(3)) + "\n"
        + row(1, 3.0, 4.4e-9, 2.7)
        + row(4e-7, 0.0175, 1e-5, 5153.6)
        + row(toe, 1.3e-8, -2.4, 3.2e-7)
        + row(0.96, 180.9, -0.64, -7.8e-9)
        + row(-4.1e-10, 1, week, 0)
        + row(2, 0, -1.77e-8, 1)
        + row(toe, 4, 0, 0)
    )  # fmt: skip
    return observations, navigation


def test_recording_arrives_as_if_observed_today(tmp_path):
    now = datetime.now(timezone.utc)
    # Aligned to GPS time like real files, which UTC seconds are not
    start = (now - timedelta(days=3, minutes=20)).replace(second=0, microsecond=0)
    caster = replay.ReplayCaster(*write_recording(tmp_path, start, 38), history_hours=1)
    assert caster.shift == timedelta(days=3)
    parser, messages = RTCM3Parser(), []

    async def scenario():
        server = await asyncio.start_server(caster.serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        client = NTRIPClient("127.0.0.1", port, "REPLAY")
        assert await client.connect()
        while (chunk := await client.read_data()) is not None:
            messages.extend(parser.add_data(chunk))
        await client.disconnect()
        server.close()

    asyncio.run(asyncio.wait_for(scenario(), 30))

    epochs = [m for m in messages if m["type"] == "gps_observables"]
    assert len(epochs) == 38  # the whole history, not just the live part
    times = [resolve_time_of_week(m["epoch_time_ms"] / 1000, now) for m in epochs]
    assert timedelta(minutes=19) < now - times[0] < timedelta(minutes=22)
    first, last = epochs[0]["observables"], epochs[-1]["observables"]
    assert [o["satellite_id"] for o in first] == [5, 24]
    assert first[0]["l2_pseudorange"] - first[0]["l1_pseudorange"] == pytest.approx(
        3, abs=0.03
    )
    assert last[0]["l1_lock_time"] > first[0]["l1_lock_time"]

    # The satellite keeps its place over the Earth at the same time of day
    ephemeris = next(m["ephemeris"] for m in messages if m["type"] == "gps_ephemeris")
    original = caster.ephemerides[0]
    then = to_gps_seconds(now - caster.shift)
    assert satellite_ecef(ephemeris, to_gps_seconds(now)) == pytest.approx(
        satellite_ecef(original, then), abs=1.0
    )
