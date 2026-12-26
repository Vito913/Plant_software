"""The living plant wakes by itself to come back to what a talk left open, and only with a mind for its own time."""

from dataclasses import replace
from pathlib import Path

from src.inner_life.config import Switches
from src.inner_life.later import MAY_COME_BACK
from tests.inner_life.fakes import FakeMind, FakeModel
from tests.inner_life.people_test import Script
from tests.living.parts import HandClock, make_service, message

NEWS = {"about_plant": False, "interest": 0.6, "facts": [{"text": "they started painting the kitchen"}]}


def test_it_wakes_for_what_was_left_open_and_says_one_line(tmp_path: Path) -> None:
    clock = HandClock()
    service = make_service(tmp_path, clock, model=FakeModel("Bold."), name="Ian")
    service.life.switches = Switches(judge="rules", talking=True, impulses=True)
    service.life._listener = Script(i=NEWS)
    service.life._dice = lambda key: 0.0 if key.startswith(("come back", "write first")) else 0.5
    said = []
    service.on_said = lambda text, to: said.append((text, to))
    asleep = FakeMind({"action": "sleep", "minutes": 700})
    service.outside = replace(service.outside, mind=asleep)
    service.recorder.on_message(message())
    service.talk("I started painting the kitchen", "Anna")

    def passes(**span: float) -> None:
        clock.pass_(**span)
        service.recorder.on_message(message())
        assert service.look()

    passes(minutes=3)
    service._own_after = 0
    assert service.is_own_time()
    assert service.take_own_turn()
    passes(minutes=22)
    service._own_after = 0
    assert not service.is_own_time()
    passes(minutes=16)
    assert service.is_own_time()
    say = {"action": "say", "to": "Anna", "text": "Which wall did you begin with?"}
    mind = FakeMind(say, {"action": "sleep", "minutes": 300})
    service.outside = replace(service.outside, mind=mind)
    assert service.take_own_turn()
    assert MAY_COME_BACK in mind.prompts[0][1]
    assert said == [("Which wall did you begin with?", "Anna")]
    passes(minutes=5)
    service._own_after = 0
    assert not service.is_own_time()
    service.stop()
