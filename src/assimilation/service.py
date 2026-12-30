"""
Live Assimilation Service

Collects TEC observations from the message queue and, whenever the supervisor
triggers a cycle, updates the regional electron density estimate and publishes
it on proc.grid_ready with its uncertainty.

Run with: python3 -m src.assimilation.service
"""

import argparse
import queue
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.assimilation.regional_filter import AssimilationResult, RegionalTECFilter
from src.assimilation.tec_observations import TECBuffer
from src.common.config import AutoNVISConfig, get_config
from src.common.logging_config import ServiceLogger, setup_logging
from src.common.message_queue import (
    Message,
    MessageQueueClient,
    QueueConsumer,
    Subscription,
    Topics,
    create_mq_client,
)

NOMINAL_XRAY_FLUX = 1e-6  # W/m², quiet Sun, used when no current value is known
MAX_XRAY_AGE = timedelta(minutes=10)
MAX_WARNINGS_PER_CYCLE = 5  # one bad source can send hundreds of messages

# The filter's own divergence limit, as a multiple of the expected misfit
MAX_NORMALIZED_MISFIT = 3.0


def _iso(time: datetime) -> str:
    return time.isoformat().replace("+00:00", "Z")


def _rounded(values) -> list:
    """Flatten for JSON. Six digits are well beyond the accuracy of the estimate."""
    return [float(f"{v:.6g}") for v in values.ravel()]


class AssimilationService:
    """Runs assimilation cycles on request and publishes the result"""

    def __init__(
        self,
        config: AutoNVISConfig,
        connect: Optional[Callable[[], MessageQueueClient]] = None,
    ):
        """
        Initialize the filter from the background model

        Args:
            config: System configuration
            connect: Creates message queue clients (default: from the configuration)
        """
        self.config = config
        self.connect = connect or (lambda: create_mq_client(config))
        self.logger = ServiceLogger("assimilation", "service")
        self.tec = TECBuffer(config.assimilation.max_tec_age_sec)
        self.filter = RegionalTECFilter(config, datetime.now(timezone.utc))
        self.last_cycle: Optional[Dict[str, Any]] = None

        self._triggers: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._publisher: Optional[MessageQueueClient] = None
        self._xray_flux = NOMINAL_XRAY_FLUX
        self._xray_time: Optional[datetime] = None
        self._warnings = 0
        self._worker = threading.Thread(target=self._work, daemon=True, name="cycles")
        self._consumer = QueueConsumer(
            "assimilation_input",
            [
                Subscription(Topics.OBS_GNSS_TEC, self.on_tec),
                Subscription(Topics.WX_XRAY, self.on_xray),
                Subscription(Topics.CTRL_CYCLE_TRIGGER, self.on_trigger),
            ],
            self.connect,
        )

        lat, lon, alt = self.filter.grid.lat, self.filter.grid.lon, self.filter.grid.alt
        self.logger.info(
            f"Regional grid {len(lat)}x{len(lon)}x{len(alt)}: "
            f"latitude {lat[0]:.2f} to {lat[-1]:.2f}, "
            f"longitude {lon[0]:.2f} to {lon[-1]:.2f}, "
            f"altitude {alt[0]:.0f} to {alt[-1]:.0f} km"
        )

    def start(self):
        """Start listening and working"""
        self._worker.start()
        self._consumer.start()

    def stop(self):
        """Stop listening"""
        self._consumer.stop()

    # Message handlers, called from the consumer thread. They must not raise:
    # that would put the message back in the queue.

    def on_tec(self, message: Message):
        """Store a TEC observation"""
        try:
            self.tec.add(message.data)
        except ValueError as e:
            self._warnings += 1
            if self._warnings <= MAX_WARNINGS_PER_CYCLE:
                self.logger.warning(
                    f"Ignoring invalid TEC observation from {message.source}: {e}"
                )

    def on_xray(self, message: Message):
        """Remember the X-ray flux, which the ray tracer needs for absorption"""
        if isinstance(message.data, dict) and "flux_long" not in message.data:
            return  # the history the GOES client sends at its start
        try:
            flux = float(message.data["flux_long"])
            if 0 < flux < 1:
                self._xray_flux = flux
                self._xray_time = datetime.now(timezone.utc)
        except (KeyError, TypeError, ValueError) as e:
            self.logger.warning(f"Ignoring invalid X-ray flux: {e!r}")

    def on_trigger(self, message: Message):
        """Queue a cycle"""
        self._triggers.put(message.data if isinstance(message.data, dict) else {})

    def _work(self):
        while True:
            trigger = self._triggers.get()
            # A cycle always uses the newest data, so requests that piled up
            # while the last one ran are answered by one cycle
            while not self._triggers.empty():
                trigger = self._triggers.get()
            try:
                self.publish(self.run_cycle(trigger))
            except Exception as e:
                self.logger.error(f"Assimilation cycle failed: {e}", exc_info=True)

    def run_cycle(self, trigger: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run one assimilation cycle

        Args:
            trigger: Payload of the cycle trigger

        Returns:
            proc.grid_ready payload
        """
        started = time.monotonic()
        now = datetime.now(timezone.utc)
        cycle_id = trigger.get("cycle_id", "unknown")
        observations, received, rejected = self.tec.take(now)
        self._warnings = 0

        failed = False
        try:
            result = self.filter.run_cycle(now, observations)
        except Exception as e:
            failed = True
            self.logger.error(
                f"Cycle {cycle_id}: the filter failed and restarts from the background "
                f"model, without TEC: {e}",
                exc_info=True,
            )
            rejected["filter failure"] += len(observations)
            self.filter.reset(now)
            result = self.filter.run_cycle(now, [])
        rejected = rejected + result.rejected

        duration = time.monotonic() - started
        self._report(cycle_id, result, received, rejected, duration)
        payload = self._payload(trigger, result, received, rejected, failed)
        self.last_cycle = {
            key: value for key, value in payload.items() if not key.endswith("_flat")
        }
        self.last_cycle["duration_sec"] = round(duration, 2)
        return payload

    def _report(
        self,
        cycle_id: str,
        result: AssimilationResult,
        received: int,
        rejected: Counter,
        duration: float,
    ):
        reasons = ", ".join(f"{n} {reason}" for reason, n in rejected.most_common())
        peak = (
            f"peak density at the site {result.site_peak_forecast:.3e} -> "
            f"{result.site_peak:.3e} el/m³"
        )
        text = (
            f"Cycle {cycle_id}: used {result.used} TEC observations "
            f"({received} messages received"
            + (f"; rejected: {reasons}" if reasons else "")
            + f"); {peak}; took {duration:.1f} s"
        )
        if result.used:
            self.logger.info(text)
        else:
            why = "no TEC arrived" if not received else "no TEC was usable"
            self.logger.warning(
                f"{text}. Continuing toward the background model because {why}"
            )

    def _payload(
        self,
        trigger: Dict[str, Any],
        result: AssimilationResult,
        received: int,
        rejected: Counter,
        failed: bool,
    ) -> Dict[str, Any]:
        lat, lon, alt = self.filter.grid.lat, self.filter.grid.lon, self.filter.grid.alt
        xray_is_current = (
            self._xray_time is not None and result.time - self._xray_time < MAX_XRAY_AGE
        )
        if result.used == 0:
            quality = "poor"
        else:
            quality = "good" if result.used >= 4 else "fair"
        return {
            "cycle_id": trigger.get("cycle_id", "unknown"),
            "request_id": trigger.get("request_id"),
            "grid_timestamp_utc": _iso(result.time),
            "grid_shape": list(self.filter.grid.shape),
            "lat_min": float(lat[0]),
            "lat_max": float(lat[-1]),
            "lat_step": float(lat[1] - lat[0]),
            "lon_min": float(lon[0]),
            "lon_max": float(lon[-1]),
            "lon_step": float(lon[1] - lon[0]),
            "alt_min_km": float(alt[0]),
            "alt_max_km": float(alt[-1]),
            "alt_step_km": float(alt[1] - alt[0]),
            "ne_grid_flat": _rounded(result.ne),
            "ne_sigma_flat": _rounded(result.ne_sigma),
            "ne_grid_units": "el/m^3",
            "ne_grid_encoding": "row_major",
            "effective_ssn": self.config.assimilation.background_ssn,
            "state_uncertainty": float((result.ne_sigma**2).sum()),
            "observations_used": result.used,
            "tec_messages_received": received,
            "tec_rejected": dict(rejected),
            "site_peak_forecast": result.site_peak_forecast,
            "site_peak": result.site_peak,
            "xray_flux_wm2": self._xray_flux if xray_is_current else NOMINAL_XRAY_FLUX,
            "grid_quality": quality,
            "filter_converged": not failed
            and (
                result.normalized_misfit is None
                or result.normalized_misfit <= MAX_NORMALIZED_MISFIT
            ),
        }

    def publish(self, payload: Dict[str, Any]):
        """Publish a grid. Only the worker thread calls this."""
        if self._publisher is None:
            self._publisher = self.connect()
        self._publisher.publish(Topics.PROC_GRID_READY, payload, source="assimilation")

    @property
    def is_healthy(self) -> bool:
        """Whether cycles can run and be requested"""
        return self._worker.is_alive() and self._consumer.connected.is_set()


def create_app(service: AssimilationService) -> FastAPI:
    """HTTP endpoints for health checks and the last cycle's summary"""
    app = FastAPI(title="Auto-NVIS Assimilation")

    @app.get("/health")
    def health():
        healthy = service.is_healthy
        return JSONResponse(
            {
                "status": "healthy" if healthy else "unhealthy",
                "service": "assimilation",
            },
            status_code=200 if healthy else 503,
        )

    @app.get("/status")
    def status():
        return {"last_cycle": service.last_cycle}

    return app


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Auto-NVIS Assimilation Service")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging("assimilation", log_level=args.log_level)
    setup_logging("message_queue", log_level=args.log_level)
    config = get_config(args.config)
    service = AssimilationService(config)
    service.start()
    try:
        uvicorn.run(
            create_app(service),
            host="0.0.0.0",
            port=config.services.assimilation_port,
            log_level="warning",
        )
    finally:
        service.stop()


if __name__ == "__main__":
    main()
