"""The living plant tires of talking, says so honestly to the page, and comes back to it in its own time."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from src.inner_life.config import Switches
from src.living.service import Service
from src.living.web import make_app
from tests.inner_life.fakes import FakeMind, FakeModel
from tests.inner_life.talking_test import NEVER, Ears
from tests.living.parts import HandClock, make_service, message

SAYS_IT = "The light is good. I would like to be left alone for a while."


def talkative(folder: Path, clock: HandClock, model: FakeModel) -> Service:
    service = make_service(folder, clock, model=model, name="Ian")
    service.life.switches, service.life._listener, service.life._dice = Switches(judge="rules", talking=True), Ears(), NEVER
    service.recorder.on_message(message())
    return service


def test_the_page_is_told_that_it_wants_quiet_and_it_answers_later(tmp_path: Path) -> None:
    clock, model = HandClock(), FakeModel(SAYS_IT)
    service = talkative(tmp_path, clock, model)
    client = make_app(service, None).test_client()

    def say(words: str) -> dict:
        clock.pass_(seconds=20)
        answer = client.post("/api/talk", json={"message": words, "name": "Anna"})
        assert answer.status_code == 200
        return answer.json

    assert "It feels like talking" in client.get("/api/own-time").json["talking"]["words"] or say("Hello")["said"]
    for _ in range(60):
        told = say("The bus was late again.")
        if told["silent"]:
            break
    asked = len(model.prompts)
    told = say("Would you like a bigger pot in spring?")
    assert (told["said"], told["silent"], told["no_voice"]) == (None, "wants_quiet", None)
    assert told["note"] == "Ian heard you and wants quiet now. It may answer later."
    assert len(model.prompts) == asked
    assert not [one for one in service.health()["problems"] if one.startswith("model")]
    assert "wants some quiet, until" in client.get("/api/own-time").json["talking"]["words"]
    assert say("Are you all right?")["said"]

    service.outside = replace(service.outside, mind=FakeMind({"action": "sleep", "minutes": 700}))
    assert service.take_own_turn()  # it wanted to sleep on, but something is still to be answered
    until = service.life.state.talked.quiet.end
    assert service.life.state.wakes_at == until
    service.stop()

    service = talkative(tmp_path, clock, model)  # a restart keeps all of it
    clock.pass_(seconds=(until - clock()).total_seconds() + 1)
    later = {"action": "say", "to": "Anna", "text": "A bigger pot sounds good to me."}
    service.outside = replace(service.outside, mind=FakeMind(later, later, {"action": "sleep", "minutes": 30}))
    assert service.is_own_time()
    turn = service.take_own_turn()
    assert [act.is_done for act in turn.acts] == [True, False, True]
    clock.pass_(hours=1)
    assert clock() - until > timedelta(hours=1)
    assert "It feels like talking" in service.life.feels_like_talking(service.now())["words"]
    service.stop()
