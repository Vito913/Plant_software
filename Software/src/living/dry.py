"""The dry mode: a simulated plant and room instead of the board, faster than real time.

Nothing is paid or connected, unless the owner turned the language model on: then it answers people here too, and chooses what
the plant does in its own time, both from the calls of the real plant.
"""

from collections.abc import Callable
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import threading
from typing import Final

from src.inner_life.ports import LanguageModel, ServiceError
from src.inner_life.types import ModelReply
from src.lab.simulator import Hands, Scenario, Simulator
from src.utils.logging_config import get_component_logger

from .outside import KEPT_FOR_TALKS
from .recorder import Recorder

SCENARIOS: Final = Path("configs/scenarios")
STEP_SECONDS: Final = 60.0  # between two simulated messages; the real board sends every 10 seconds
TALK_REST: Final = 180.0  # real seconds without a word or a key, after which time runs fast again; the plant may speak first
LONGEST_NAP: Final = 0.5  # seconds between two looks at the clock, because its speed changes


class FastClock:
    """Runs faster than the real clock, from the start of a scenario, and stands still at its end.

    While somebody talks it runs at real speed, because ten seconds of typing would otherwise be hours for the plant.
    """

    def __init__(self, start: datetime, end: datetime, speed: float, *, real: Callable[[], datetime]) -> None:
        """Start to run.

        Args:
            start: The first time
            end: The last time
            speed: Seconds that pass here in one real second when nobody talks
            real: The real clock
        """
        self.usual_speed = speed
        self.is_answering = False
        self._end = end
        self._real = real
        self._lock = threading.Lock()
        self._known = start  # the time here at the real time `_known_at`
        self._known_at = self._slow_until = real()

    def __call__(self) -> datetime:
        """Return the time in the scenario."""
        with self._lock:
            return self._time_at(self._real())

    def _time_at(self, real: datetime) -> datetime:
        passed = max(timedelta(0), real - self._known_at)
        slow = min(passed, max(timedelta(0), self._slow_until - self._known_at))
        return min(self._end, self._known + slow + (passed - slow) * self.usual_speed)

    def slow_down(self, seconds: float = TALK_REST) -> None:
        """Run at real speed for so many real seconds from now, or longer when that was already decided."""
        with self._lock:
            now = self._real()
            self._known, self._known_at = self._time_at(now), now
            self._slow_until = max(self._slow_until, now + timedelta(seconds=seconds))

    @property
    def seconds_slow(self) -> float:
        """Real seconds until it runs fast again; 0 when it does."""
        with self._lock:
            return max(0.0, (self._slow_until - self._real()) / timedelta(seconds=1))

    @property
    def speed(self) -> float:
        """Seconds that pass here in one real second at present."""
        return 1.0 if self.seconds_slow else self.usual_speed


class SimulatedBoard:
    """Sends what the real board would send, through the same recorder. Scripted chat is left out: the visitor talks."""

    def __init__(self, scenario: Scenario, seed: int, *, clock: FastClock, recorder: Recorder, hands: Hands | None = None) -> None:
        self.state = "not started"
        self._simulator = Simulator(scenario, seed, hands=hands)
        self._clock = clock
        self._recorder = recorder
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._send, name="simulator", daemon=True)
        self._logger = get_component_logger(component="living", name="simulator", level=logging.INFO)

    def start(self) -> None:
        """Begin to send."""
        self.state = "connected"
        self._thread.start()

    def stop(self) -> None:
        """Stop sending."""
        self._stopping.set()
        self._thread.join(5)
        self.state = "stopped"

    def _send(self) -> None:
        for step in self._simulator.run():
            while (left := (step.time - self._clock()) / timedelta(seconds=1)) > 0:
                if self._stopping.wait(min(LONGEST_NAP, left / self._clock.speed)):
                    return
            if self._stopping.is_set():
                return
            for _ in range(step.shocks):
                self._recorder.on_shock()
            if step.message is not None:
                self._recorder.on_message(json.dumps(step.message).encode())
        self.state = "the scenario is over, so time stands still; start again for another run"
        self._logger.info("%s", self.state)


class KeptForTalks:
    """Lets the paid model write for people only. A simulated week would otherwise use up the calls of the day by itself.

    What the plant does in its own time is chosen by another model, which this does not hold back.
    """

    def __init__(self, model: LanguageModel, clock: FastClock) -> None:
        self.name = model.name
        self._model = model
        self._clock = clock

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        """Answer one prompt in a moment in which a person spoke.

        Raises:
            ServiceError: Nobody spoke, or the model cannot answer
        """
        if not self._clock.is_answering:
            raise ServiceError(KEPT_FOR_TALKS)
        return self._model.write(system, prompt, max_tokens=max_tokens)


def load_scenario(name: str, step_seconds: float = STEP_SECONDS) -> Scenario:
    """Read a scenario by the name of its file.

    Raises:
        ValueError: There is no such scenario
    """
    known = sorted(path.stem for path in SCENARIOS.glob("*.yaml"))
    if name not in known:
        msg = f"no scenario {name!r}; there are {', '.join(known)}"
        raise ValueError(msg)
    return Scenario.load(SCENARIOS / f"{name}.yaml").model_copy(update={"step_minutes": step_seconds / 60})
