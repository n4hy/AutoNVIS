"""Message queue, configuration and reconnect behavior the live path depends on"""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pika
import pytest
import yaml

from src.common import message_queue
from src.common.config import AutoNVISConfig, get_config
from src.common.message_queue import (
    MessageQueueClient,
    QueueConsumer,
    Subscription,
    create_mq_client,
)
from src.ingestion.gnss.ntrip_client import NTRIPClient


@pytest.fixture
def connected_client():
    """A real client on a mocked pika connection"""
    with patch.object(message_queue.pika, "BlockingConnection"):
        yield MessageQueueClient()


class TestConfiguration:
    def test_site_and_region_are_read_from_yaml(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            yaml.dump(
                {
                    "propagation": {"tx_lat": 37.207294, "tx_lon": -80.592056},
                    "assimilation": {"size_km": 900.0, "resolution_km": 100.0},
                }
            )
        )
        config = get_config(str(path))
        assert (config.propagation.tx_lat, config.propagation.tx_lon) == (
            37.207294,
            -80.592056,
        )
        assert config.assimilation.size_km == 900.0

    def test_clients_use_the_configured_virtual_host(self):
        config = AutoNVISConfig()
        config.services.rabbitmq_vhost = "somewhere"
        with patch.object(message_queue, "MessageQueueClient") as client:
            create_mq_client(config)
        assert client.call_args.kwargs["vhost"] == "somewhere"

    def test_supervisor_and_ingestion_meet_on_the_same_virtual_host(self):
        from src.supervisor.main import SupervisorService

        service = SupervisorService()
        service.config.services.rabbitmq_vhost = "somewhere"
        with patch.object(message_queue, "MessageQueueClient") as client, patch(
            "src.supervisor.system_orchestrator.GridSubscriber"
        ):
            asyncio.run(service.initialize())
        assert {c.kwargs["vhost"] for c in client.call_args_list} == {"somewhere"}


class TestMessageQueueClient:
    def test_publish_survives_a_connection_closed_while_idle(self, connected_client):
        attempts = connected_client.channel.basic_publish
        attempts.side_effect = [pika.exceptions.StreamLostError("idle"), None]
        connected_client.publish("proc.grid_ready", {"a": 1}, "test")
        assert attempts.call_count == 2
        assert json.loads(attempts.call_args.kwargs["body"])["data"] == {"a": 1}

    def test_unreadable_message_is_dropped_not_requeued(self, connected_client):
        callback = MagicMock()
        connected_client.subscribe("obs.gnss_tec", callback, "q")
        handler = connected_client.channel.basic_consume.call_args.kwargs[
            "on_message_callback"
        ]
        for body in (b"not json", b"\xff\xfe", b"[1, 2]", b'{"topic": "x"}'):
            channel = MagicMock()
            handler(
                channel, SimpleNamespace(delivery_tag=1, routing_key="t"), None, body
            )
            channel.basic_nack.assert_called_once_with(delivery_tag=1, requeue=False)
        callback.assert_not_called()

    def test_consumer_reconnects_and_subscribes_again(self):
        clients = []

        def connect():
            client = MagicMock()
            if not clients:
                client.start_consuming.side_effect = pika.exceptions.StreamLostError()
            else:
                client.start_consuming.side_effect = lambda: time.sleep(0.2)
            clients.append(client)
            return client

        consumer = QueueConsumer("test", [Subscription("a.b", print, "q")], connect)
        consumer.RETRY_DELAY_SEC = 0.01
        consumer.start()
        deadline = time.monotonic() + 5
        while len(clients) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert consumer.connected.wait(5)
        consumer.stop()
        assert len(clients) >= 2
        for client in clients[:2]:
            client.subscribe.assert_called_once_with("a.b", print, "q")


def test_ntrip_client_keeps_trying_until_the_caster_is_back():
    client = NTRIPClient("host", 2101, "MOUNT")
    delays, received = [], []

    async def connect():
        client._connected = len(delays) >= 8
        return client._connected

    async def read_data(chunk_size):
        if received:
            raise asyncio.CancelledError
        return b"data"

    async def scenario():
        with patch.object(client, "connect", connect), patch.object(
            client, "read_data", read_data
        ), patch.object(client, "disconnect", AsyncMock()), patch(
            "src.ingestion.gnss.ntrip_client.asyncio.sleep",
            AsyncMock(side_effect=delays.append),
        ):
            await client.read_stream(received.append)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario())
    assert received == [b"data"]
    assert delays[:4] == [5, 10, 20, 40]
    assert max(delays) == 60
