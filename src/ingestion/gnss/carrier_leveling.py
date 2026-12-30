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

# Multipath makes the code wander over minutes, by 1 TECU at some stations and
# 7 at others. Averaging a pass over a time T leaves about
# noise * sqrt(tau / (T + tau)), checked against four recorded stations.
CODE_CORRELATION_SEC = 180.0  # tau
TYPICAL_CODE_NOISE_TECU = 6.0  # assumed until the pass has shown its own
TYPICAL_NOISE_WEIGHT = 2.0  # in independent samples
LEVELING_FLOOR_TECU = 1.0  # what does not average out over a pass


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
    scatter: float = 0.0  # weighted sum of squared deviations from it


@dataclass(frozen=True)
class LeveledTEC:
    """Slant TEC after leveling, satellite and receiver bias as they came in"""

    tec: float  # TECU
    error: float  # TECU, 1 sigma. Shared by the whole arc: it is the level's
    level: float  # TECU, what was added to the phase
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

        weight = math.sin(math.radians(elevation)) ** 2
        arc.weight += weight
        deviation = code_tec - phase_tec - arc.offset
        arc.offset += deviation * weight / arc.weight
        arc.scatter += weight * deviation * (code_tec - phase_tec - arc.offset)

        duration = (arc.last - arc.start).total_seconds()
        samples = duration / CODE_CORRELATION_SEC
        variance = (
            TYPICAL_NOISE_WEIGHT * TYPICAL_CODE_NOISE_TECU**2
            + samples * arc.scatter / arc.weight
        ) / (TYPICAL_NOISE_WEIGHT + samples)
        return LeveledTEC(
            tec=phase_tec + arc.offset,
            error=math.hypot(
                math.sqrt(variance / (1.0 + samples)), LEVELING_FLOOR_TECU
            ),
            level=arc.offset,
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
