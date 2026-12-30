"""
Carrier-phase leveling of slant TEC

TEC from pseudorange is absolute but noisy (several TECU). TEC from carrier
phase is precise but carries an unknown constant. Over an unbroken pass, the
average difference between the two is that constant, so shifting the phase by
it gives TEC that is both absolute and smooth.
"""

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

MAX_GAP_SEC = 120.0  # a longer gap starts a new arc
SLIP_THRESHOLD_TECU = 1.0  # one cycle on L1 alone is 1.8 TECU
CODE_SWITCH_SEC = 60.0  # ignore briefer changes of tracked signal

CODE_NOISE_TECU = 3.0  # one pseudorange pair at zenith
CODE_CORRELATION_SEC = 60.0  # multipath makes closer samples repeat each other
LEVELING_FLOOR_TECU = 1.0  # multipath that does not average out over a pass


@dataclass
class _Arc:
    arc_id: int
    codes: Tuple[Optional[str], Optional[str]]
    start: datetime
    last: datetime
    last_phase: float
    lock_times: Tuple[int, int]
    rate: float = 0.0  # TECU/s, for predicting the next phase value
    weight: float = 0.0
    offset: float = 0.0  # weighted mean of code TEC minus phase TEC


@dataclass(frozen=True)
class LeveledTEC:
    """Slant TEC after leveling, satellite and receiver bias as they came in"""

    tec: float  # TECU
    error: float  # TECU, 1 sigma
    arc_id: int


class CarrierLeveler:
    """Tracks one leveling arc per satellite"""

    def __init__(self):
        self._arcs: Dict[int, _Arc] = {}
        self._next_arc_id = 0
        self.slips_detected = 0

    def update(
        self,
        satellite_id: int,
        time: datetime,
        code_tec: float,
        phase_tec: float,
        elevation: float,
        codes: Tuple[Optional[str], Optional[str]],
        lock_times: Tuple[int, int],
    ) -> Optional[LeveledTEC]:
        """
        Add one epoch and return the leveled TEC

        Args:
            satellite_id: Satellite number
            time: Epoch
            code_tec: Slant TEC from pseudorange (TECU)
            phase_tec: Slant TEC from carrier phase, any constant offset (TECU)
            elevation: Elevation angle (degrees)
            codes: L1 and L2 signal codes the values came from
            lock_times: L1 and L2 lock time indicators

        Returns:
            Leveled TEC, or None if this epoch cannot be used
        """
        arc = self._arcs.get(satellite_id)
        if arc is not None:
            gap = (time - arc.last).total_seconds()
            if gap <= 0:
                return None
            # Different signals have different biases, so values from another
            # signal must not enter the same average
            if codes != arc.codes and gap < CODE_SWITCH_SEC:
                return None
            if gap > MAX_GAP_SEC or codes != arc.codes:
                arc = None
            elif self._slipped(arc, gap, phase_tec, lock_times):
                self.slips_detected += 1
                arc = None

        if arc is None:
            arc = _Arc(self._next_arc_id, codes, time, time, phase_tec, lock_times)
            self._next_arc_id += 1
            self._arcs[satellite_id] = arc
        else:
            gap = (time - arc.last).total_seconds()
            arc.rate = (phase_tec - arc.last_phase) / gap
            arc.last, arc.last_phase, arc.lock_times = time, phase_tec, lock_times

        sin_elevation = math.sin(math.radians(elevation))
        weight = sin_elevation**2
        arc.weight += weight
        arc.offset += (code_tec - phase_tec - arc.offset) * weight / arc.weight

        duration = (arc.last - arc.start).total_seconds()
        independent = 1.0 + duration / CODE_CORRELATION_SEC
        noise = CODE_NOISE_TECU / sin_elevation / math.sqrt(independent)
        return LeveledTEC(
            tec=phase_tec + arc.offset,
            error=math.hypot(noise, LEVELING_FLOOR_TECU),
            arc_id=arc.arc_id,
        )

    @staticmethod
    def _slipped(
        arc: _Arc, gap: float, phase_tec: float, lock_times: Tuple[int, int]
    ) -> bool:
        if any(now < before for now, before in zip(lock_times, arc.lock_times)):
            return True
        # Extrapolating a rate over a long gap adds more error than it removes
        predicted = arc.last_phase + (arc.rate * gap if gap <= 35.0 else 0.0)
        allowed = SLIP_THRESHOLD_TECU + (0.02 * gap if gap > 35.0 else 0.0)
        return abs(phase_tec - predicted) > allowed
