"""
Message Queue Abstraction Layer for Auto-NVIS

This module provides a unified interface for publishing and subscribing
to messages via RabbitMQ, abstracting the underlying implementation details.
"""

import json
import pika
import threading
import time
from typing import Callable, Dict, Any, List, NamedTuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from .config import AutoNVISConfig, get_config
from .logging_config import ServiceLogger


@dataclass
class Message:
    """Standard message format for Auto-NVIS"""
    topic: str
    timestamp: str
    source: str
    data: Dict[str, Any]

    def to_json(self) -> str:
        """Serialize message to JSON"""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, json_str: str) -> 'Message':
        """Deserialize message from JSON"""
        data = json.loads(json_str)
        return cls(**data)


class MessageQueueClient:
    """
    RabbitMQ client for publishing and subscribing to messages
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5672,
        username: str = "guest",
        password: str = "guest",
        vhost: str = "/",
        exchange: str = "autonvis",
        exchange_type: str = "topic"
    ):
        """
        Initialize message queue client

        Args:
            host: RabbitMQ host
            port: RabbitMQ port
            username: RabbitMQ username
            password: RabbitMQ password
            vhost: RabbitMQ virtual host
            exchange: Exchange name
            exchange_type: Exchange type (topic, direct, fanout)
        """
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.vhost = vhost
        self.exchange = exchange
        self.exchange_type = exchange_type

        self.connection = None
        self.channel = None
        self.logger = ServiceLogger("message_queue")

        self._connect()

    def _connect(self, retry_count: int = 5, retry_delay: int = 5):
        """
        Establish connection to RabbitMQ with retry logic

        Args:
            retry_count: Number of connection attempts
            retry_delay: Delay between retries (seconds)
        """
        for attempt in range(retry_count):
            try:
                credentials = pika.PlainCredentials(self.username, self.password)
                parameters = pika.ConnectionParameters(
                    host=self.host,
                    port=self.port,
                    virtual_host=self.vhost,
                    credentials=credentials,
                    heartbeat=600,
                    blocked_connection_timeout=300
                )

                self.connection = pika.BlockingConnection(parameters)
                self.channel = self.connection.channel()

                # Declare exchange
                self.channel.exchange_declare(
                    exchange=self.exchange,
                    exchange_type=self.exchange_type,
                    durable=True
                )

                self.logger.info(f"Connected to RabbitMQ at {self.host}:{self.port}")
                return

            except pika.exceptions.AMQPConnectionError as e:
                self.logger.warning(
                    f"Connection attempt {attempt + 1}/{retry_count} failed: {e}"
                )
                if attempt < retry_count - 1:
                    time.sleep(retry_delay)
                else:
                    self.logger.error("Failed to connect to RabbitMQ", exc_info=True)
                    raise

    def publish(self, topic: str, data: Dict[str, Any], source: str = "unknown"):
        """
        Publish a message to a topic

        Args:
            topic: Topic routing key (e.g., 'obs.gnss_tec', 'wx.xray')
            data: Message payload
            source: Source identifier
        """
        message = Message(
            topic=topic,
            timestamp=datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
            source=source,
            data=data
        )

        body = message.to_json()

        try:
            self._send(topic, body)
        except pika.exceptions.AMQPError as e:
            # RabbitMQ closes a connection that has been quiet for longer than
            # the heartbeat, which a 15-minute cycle always is
            self.logger.warning(f"Reconnecting to publish to {topic}: {e!r}")
            self._connect()
            self._send(topic, body)

        self.logger.debug(f"Published message to {topic}", extra={'topic': topic})

    def _send(self, topic: str, body: str):
        self.channel.basic_publish(
            exchange=self.exchange,
            routing_key=topic,
            body=body,
            properties=pika.BasicProperties(
                delivery_mode=2,  # Persistent
                content_type='application/json'
            )
        )

    def subscribe(
        self,
        topic_pattern: str,
        callback: Callable[[Message], None],
        queue_name: Optional[str] = None
    ):
        """
        Subscribe to messages matching a topic pattern

        Args:
            topic_pattern: Topic pattern (e.g., 'wx.*', 'obs.#')
            callback: Callback function to handle messages
            queue_name: Optional queue name (auto-generated if None)
        """
        # Declare queue
        if queue_name is None:
            result = self.channel.queue_declare(queue='', exclusive=True)
            queue_name = result.method.queue
        else:
            self.channel.queue_declare(queue=queue_name, durable=True)

        # Bind queue to exchange with topic pattern
        self.channel.queue_bind(
            exchange=self.exchange,
            queue=queue_name,
            routing_key=topic_pattern
        )

        self.logger.info(f"Subscribed to {topic_pattern} on queue {queue_name}")

        # Define message handler
        def on_message(ch, method, properties, body):
            try:
                message = Message.from_json(body.decode('utf-8'))
            except (ValueError, TypeError) as e:
                # It will never parse, so requeueing would repeat it forever
                self.logger.warning(
                    f"Dropping unreadable message on {method.routing_key}: {e}"
                )
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
                return

            try:
                callback(message)
                ch.basic_ack(delivery_tag=method.delivery_tag)

            except Exception as e:
                self.logger.error(f"Error processing message: {e}", exc_info=True)
                # Negative acknowledgment (requeue message)
                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

        # Start consuming
        self.channel.basic_consume(
            queue=queue_name,
            on_message_callback=on_message
        )

    def start_consuming(self):
        """Start consuming messages (blocking)"""
        self.logger.info("Starting message consumption")
        try:
            self.channel.start_consuming()
        except KeyboardInterrupt:
            self.logger.info("Stopping message consumption")
            self.stop_consuming()

    def stop_consuming(self):
        """Stop consuming messages"""
        if self.channel:
            self.channel.stop_consuming()

    def close(self):
        """Close connection to RabbitMQ"""
        if self.connection and not self.connection.is_closed:
            self.connection.close()
            self.logger.info("Closed RabbitMQ connection")


def create_mq_client(config: Optional[AutoNVISConfig] = None) -> MessageQueueClient:
    """
    Connect to the message queue the configuration names

    A client must only be used from one thread at a time, so every thread that
    publishes or consumes needs its own.

    Args:
        config: System configuration (default: get_config())

    Returns:
        Connected client
    """
    services = (config or get_config()).services
    return MessageQueueClient(
        host=services.rabbitmq_host,
        port=services.rabbitmq_port,
        username=services.rabbitmq_user,
        password=services.rabbitmq_password,
        vhost=services.rabbitmq_vhost
    )


class Subscription(NamedTuple):
    """One topic a QueueConsumer listens to"""
    topic_pattern: str
    callback: Callable[[Message], None]
    # Without a name the queue only exists while connected, so nothing piles up
    # in it while the consumer is down
    queue_name: Optional[str] = None


class QueueConsumer:
    """
    Consumes topics in a background thread, on a connection of its own

    Reconnects and subscribes again whenever the connection is lost.
    """

    RETRY_DELAY_SEC = 5.0

    def __init__(
        self,
        name: str,
        subscriptions: List[Subscription],
        connect: Callable[[], MessageQueueClient] = create_mq_client
    ):
        """
        Initialize queue consumer

        Args:
            name: Thread name, for the logs
            subscriptions: Topics to consume
            connect: Creates the client this consumer uses
        """
        self.name = name
        self.subscriptions = subscriptions
        self.connect = connect
        self.logger = ServiceLogger("message_queue", name)
        self.connected = threading.Event()
        self._client: Optional[MessageQueueClient] = None
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Start consuming"""
        self._thread = threading.Thread(target=self._run, daemon=True, name=self.name)
        self._thread.start()

    def stop(self, timeout: float = 5.0):
        """
        Stop consuming

        Args:
            timeout: Longest time to wait for the thread (seconds)
        """
        self._stopping.set()
        client = self._client
        if client is not None and client.connection is not None:
            try:
                client.connection.add_callback_threadsafe(client.stop_consuming)
            except pika.exceptions.AMQPError:
                pass  # already disconnected
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self):
        while not self._stopping.is_set():
            try:
                self._client = self.connect()
                for subscription in self.subscriptions:
                    self._client.subscribe(*subscription)
                self.connected.set()
                self._client.start_consuming()
            except Exception as e:
                self.logger.error(f"{self.name} lost the message queue: {e!r}")
            finally:
                self.connected.clear()
                self._close()
            self._stopping.wait(self.RETRY_DELAY_SEC)

    def _close(self):
        try:
            if self._client is not None:
                self._client.close()
        except Exception as e:
            self.logger.debug(f"Error closing connection: {e!r}")
        self._client = None


# Topic naming conventions
class Topics:
    """Standard topic routing keys for Auto-NVIS"""

    # Space weather topics
    WX_XRAY = "wx.xray"
    WX_SOLAR_WIND = "wx.solar_wind"
    WX_GEOMAG = "wx.geomag"

    # Observation topics
    OBS_GNSS_TEC = "obs.gnss_tec"
    OBS_GLOTEC_MAP = "obs.glotec_map"
    OBS_IONOSONDE = "obs.ionosonde"
    OBS_NVIS_SOUNDER = "obs.nvis_sounder"
    OBS_NVIS_QUALITY = "obs.nvis_quality"

    # Processing topics
    PROC_STATE_UPDATE = "proc.state_update"
    PROC_GRID_READY = "proc.grid_ready"

    # Control topics
    CTRL_MODE_CHANGE = "ctrl.mode_change"
    CTRL_CYCLE_TRIGGER = "ctrl.cycle_trigger"

    # Output topics
    OUT_FREQUENCY_PLAN = "out.frequency_plan"
    OUT_COVERAGE_MAP = "out.coverage_map"
    OUT_LUF_MUF = "out.luf_muf"
    OUT_PROPAGATION = "out.propagation"
    OUT_ALERT = "out.alert"

    # Analysis topics
    ANALYSIS_INFO_GAIN = "analysis.info_gain"

    # Health monitoring
    HEALTH_STATUS = "health.status"
