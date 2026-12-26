"""The page's script, run by Node on a stand-in for a browser against a real server on fakes."""

from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import shutil
import subprocess  # noqa: S404
from types import SimpleNamespace

import pytest

from src.inner_life.config import Switches
from src.inner_life.talking import Manner
from src.inner_life.types import Known, Look, Opinion, Regret, RoomGuess, RoomTold
from src.living.service import Service
from src.living.web import Website, make_app
from tests.inner_life.fakes import FakeMind, FakeModel

from .parts import make_service, message
from .seeing_test import SHOWN, FakeEyes

NODE = shutil.which("node")
TALKS = {"words": "It has talked a lot and wants some quiet, until about this evening."}
FACT = "They have an exam <b>on Friday</b>."
LEAFY = "The plant has three shoots and <b>is green</b>."
UNASKED = "Ik heb je niet gezien, en het is hier stil."


def be_quiet(service: Service) -> bool:
    """From now on it wants quiet, whatever is said."""
    service.life.switches = Switches(judge="rules", talking=True)
    service.life._manner = lambda *_: Manner("quiet", may_ask=False)
    return True


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_page_does_what_it_offers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0915 - one visit
    service = make_service(tmp_path, model=FakeModel("I am well."), name="Ivy", http={"message_limit": 4000})
    mind = FakeMind({"action": "say", "text": UNASKED}, {"action": "sleep", "minutes": 9, "text": "later"})
    service.outside = replace(service.outside, eyes=FakeEyes(), mind=mind)
    given: list[bool] = []
    service.water = SimpleNamespace(give=lambda: given.append(True))
    service.recorder.on_message(message())
    service.look()
    now = service.now()
    anna = Opinion(
        name="Anna",
        kind="person",
        first=now,
        last=now,
        known=(Known(text=FACT, learned=now, due=now + timedelta(days=3)),),
        regrets=(Regret(time=now, what="called her loud", size=0.4, left=0.4, said_sorry=True),),
    )
    lamp = RoomGuess(topic="late lamp", text="a lamp goes on around six", sureness=0.7, reasons=("it was <i>so</i>",), first=now, last=now)
    told = RoomTold(text="the window faces east", by="Anna", weight=0.8, time=now)
    room = service.life.state.room.model_copy(update={"guesses": (lamp,), "told": (told,)})
    looks = (Look(time=now, text=LEAFY, by="Anna"),)
    service.life.state = service.life.state.model_copy(update={"opinions": (anna,), "room": room, "looks": looks})
    monkeypatch.setattr(service.life, "feels_like_talking", lambda _: TALKS)
    app = make_app(service, None)
    app.post("/test/be-quiet", endpoint="be-quiet")(lambda: {"done": be_quiet(service)})
    app.post("/test/speak-first")(lambda: {"done": service.take_own_turn() is not None})
    site = Website(app, "127.0.0.1", 0)
    site.start()
    try:
        url = f"http://127.0.0.1:{site.port}"
        done = subprocess.run([NODE, "tests/living/page_run.mjs", url], capture_output=True, text=True, timeout=60, check=False)  # noqa: S603
    finally:
        site.stop()
        service.stop()
    assert done.returncode == 0, done.stderr
    told = json.loads(done.stdout)
    assert told["first"]["title"] == "Ivy"
    can, counts, prompts, is_hidden = told["overview"]
    assert "✓ Talk on this page" in can
    assert "✗ Talk with other plants. Not now: no other plant is set up." in can
    assert "messages heard" in counts
    assert "You are body and reasoning together." in prompts
    assert not is_hidden
    assert told["longest"] == 4000
    assert FACT in told["first"]["opinions"]
    assert "called her loud. It said sorry." in told["first"]["opinions"]
    assert f"shown by Anna: {LEAFY}" in told["first"]["looks"]
    assert told["first"]["talking"] == TALKS["words"]
    assert "Ivy heard you and wants quiet now. It may answer later." in told["quiet"]
    assert "No answer in words" not in told["quiet"]
    assert "A lamp goes on around six. / Sensed. It thinks so. / What it rests on / it was <i>so</i>" in told["first"]["room"]
    assert "Anna said: The window faces east. / Told on" in told["first"]["room"]
    assert told["offered"] == ["speak-line", "notify-line", "dictate"]
    assert told["off"] == ["speak", "notify"]
    assert told["learned"] == ["Cleo", "Cleo"]
    assert told["stays"] == "Cleo"  # what somebody filled in is theirs
    assert told["dictated"] == ["are you well", 0]  # and nothing is sent by itself
    assert "Anna: are you well / Ivy: I am well." in told["lines"]
    assert "only a JPEG" in told["gif"]
    assert f"The photo showed: {SHOWN}" in told["shown"][0]
    assert told["drawn"] == [[1280, 960]]
    assert told["empty"].startswith("Say something")
    assert told["watered"].startswith("You gave it a little water.")
    assert given == [True]
    assert "Anna watered you." in told["happened"]
    assert not next(one for one in service.life.state.opinions if one.name == "Anna").known
    assert told["spoken"][0] == ["I am well.", "en-GB", True]  # a voice on the device, in the language of the words
    assert told["spoken"][-1][1] == "nl-NL"
    assert told["notes"] == [["Ivy", UNASKED]]
    assert (told["away"], told["back"]) == ("(1) Ivy said something", "Ivy")
    assert told["stored"]["name"] == "Anna"
