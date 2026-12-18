"""Gesture normalisation, temporal smoothing and gesture -> MotionCommand mapping.

Nothing here knows about servos, IK or the simulator: the output is a MotionCommand.
"""
from __future__ import annotations


from config.emg_config import EMG_CONFIDENCE_THRESHOLD, EMG_SPEED_M_S, FIST_CLOSE_TOGGLES, GESTURES, GESTURE_ALIASES, GESTURE_TO_COMMAND, SMOOTHING_MIN_AGREEMENT, SMOOTHING_WINDOW
from control.motion_command import CARTESIAN, GRIPPER, HOLD, MotionCommand


def normalize_gesture(name: str) -> str:
    g = str(name).strip().lower().replace("-", "_")
    g = GESTURE_ALIASES.get(g, g)
    if g not in GESTURES:
        raise ValueError(f"unknown gesture '{name}' (expected one of {GESTURES})")
    return g


class GestureSmoother:
    """Confidence gate + quick-start / instant-stop debounce.

    * prediction with confidence < threshold  -> REST
    * a motion gesture is output only after ``window`` consecutive identical confident predictions
      (so one stray prediction can never start a motion when window >= 2)
    * anything else - REST, low confidence, or a DIFFERENT gesture - returns REST immediately,
      so the arm stops on the very next prediction instead of waiting for a vote to swing.
    ``min_agreement`` is accepted for backwards compatibility and ignored.
    """

    def __init__(self, window: int = SMOOTHING_WINDOW, min_agreement: float = SMOOTHING_MIN_AGREEMENT,
                 confidence_threshold: float = EMG_CONFIDENCE_THRESHOLD):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.min_agreement = min_agreement
        self.threshold = confidence_threshold
        self.needed = window
        self._candidate = "rest"
        self._count = 0

    def update(self, gesture: str, confidence: float = 1.0) -> str:
        g = normalize_gesture(gesture)
        if confidence is None or confidence < self.threshold:
            g = "rest"
        if g == "rest":                                    # instant stop
            self._candidate, self._count = "rest", 0
            return "rest"
        if g != self._candidate:                           # new gesture: stop now, start counting
            self._candidate, self._count = g, 1
        else:
            self._count += 1
        return g if self._count >= self.needed else "rest"

    def reset(self) -> None:
        self._candidate, self._count = "rest", 0


class GestureMapper:
    """smoothed gesture -> MotionCommand (continuous Cartesian jog / gripper / hold)."""

    def __init__(self, speed: float = EMG_SPEED_M_S, mapping: dict | None = None,
                 fist_toggles: bool = FIST_CLOSE_TOGGLES):
        self.speed = speed
        self.mapping = dict(mapping or GESTURE_TO_COMMAND)
        self.fist_toggles = fist_toggles
        self._last = "rest"

    def map(self, gesture: str, confidence: float | None = None, source: str = "emg") -> MotionCommand:
        g = normalize_gesture(gesture)
        ctype, direction = self.mapping[g]
        prev, self._last = self._last, g
        kw = dict(source=source, gesture=g, confidence=confidence)
        if ctype == CARTESIAN:
            return MotionCommand(CARTESIAN, direction, magnitude=None, speed=self.speed, **kw)
        if ctype == GRIPPER:
            if self.fist_toggles:
                if prev != g:
                    return MotionCommand(GRIPPER, "TOGGLE", **kw)
                return MotionCommand(HOLD, "NONE", **kw)
            return MotionCommand(GRIPPER, direction, **kw)
        return MotionCommand(HOLD, "NONE", **kw)
