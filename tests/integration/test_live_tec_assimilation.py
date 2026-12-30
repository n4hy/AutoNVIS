"""
TEC through RabbitMQ into the running assimilation service and back

Needs a RabbitMQ server and the compiled autonvis_srukf module.
"""

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src" / "assimilation" / "python"))
pytest.importorskip("autonvis_srukf")

from src.assimilation.service import AssimilationService  # noqa: E402
from src.common.config import AssimilationConfig, AutoNVISConfig  # noqa: E402
from src.common.message_queue import MessageQueueClient, Topics  # noqa: E402
from src.supervisor.grid_subscriber import GridSubscriber  # noqa: E402
from src.supervisor.system_orchestrator import SystemOrchestrator  # noqa: E402

pytestmark = pytest.mark.requires_rabbitmq


def connect():
    # Its own exchange and queues keep the test apart from a running AutoNVIS
    return MessageQueueClient(exchange="autonvis_test_live_tec")


@pytest.fixture
def service():
    config = AutoNVISConfig(
        assimilation=AssimilationConfig(resolution_km=300.0, alt_step_km=60.0)
    )
    config.propagation.tx_lat, config.propagation.tx_lon = 37.207294, -80.592056
    service = AssimilationService(config, connect=connect)
    service.start()
    assert service._consumer.connected.wait(10)
    yield service
    service.stop()


@pytest.fixture
def orchestrator(monkeypatch):
    monkeypatch.setattr(
        "src.supervisor.system_orchestrator.GridSubscriber",
        lambda: GridSubscriber(connect=connect, queue_name=None),
    )
    client = connect()
    orchestrator = SystemOrchestrator(mq_client=client)
    orchestrator.assimilation_timeout = 60
    assert orchestrator.grid_subscriber.consumer.connected.wait(10)
    yield orchestrator
    orchestrator.grid_subscriber.stop()
    client.close()


def publish_tec(client, tec):
    now = datetime.now(timezone.utc).isoformat()
    for satellite in range(1, 6):
        client.publish(
            Topics.OBS_GNSS_TEC,
            {
                "receiver_lat": 37.207294,
                "receiver_lon": -80.592056,
                "azimuth": 70.0 * satellite,
                "elevation": 60.0,
                "tec_value": tec,
                "tec_error": 1.0,
                "receiver_bias_error": 1.0,
                "timestamp": now,
                "satellite_id": satellite,
                "gnss_type": "GPS",
            },
            source="test",
        )


def test_tec_changes_the_grid_the_supervisor_receives(service, orchestrator):
    grids = []
    for tec in (None, 12.0, 30.0):
        service.filter.reset(datetime.now(timezone.utc))
        if tec is not None:
            publish_tec(orchestrator.mq_client, tec)
            # The trigger travels in another queue and could overtake the TEC
            deadline = time.monotonic() + 10
            while service.tec._received < 5 and time.monotonic() < deadline:
                time.sleep(0.05)
        assert asyncio.run(orchestrator.invoke_assimilation())
        grids.append(orchestrator.grid_subscriber.latest_grid)

    background, low, high = grids
    assert [g["observations_used"] for g in grids] == [0, 5, 5]
    middle = tuple(n // 2 for n in background["ne_grid"].shape)
    assert high["ne_grid"][middle] > 1.2 * low["ne_grid"][middle]
    assert low["ne_grid"][middle] != background["ne_grid"][middle]
    assert (high["ne_sigma"] > 0).all()


def test_supervisor_reports_an_assimilation_service_that_is_down(orchestrator, caplog):
    orchestrator.assimilation_timeout = 1
    assert not asyncio.run(orchestrator.invoke_assimilation())
    assert "did not answer" in caplog.text
