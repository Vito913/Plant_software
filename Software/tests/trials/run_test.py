"""The command that lets made-up friends talk with the plant."""

from collections.abc import Callable
from pathlib import Path

import pytest

from src.inner_life.ports import ServiceError
from src.inner_life.store import SqliteStore
from src.inner_life.types import EventKind, ModelReply
from src.lab.stand_ins import StandInModel
from src.trials import run
from src.trials.record import DayDone, Did, Finished, Said, TrialError, read_trial
from src.trials.run import Count, Script, main, read_script, run_trial
from tests.inner_life.fakes import FakeMind, FakeModel
from tests.inner_life.people_test import Script as Listens

TALKS = "M=Mila T=Tom\nM hey, do you like slow films?\nT pizza is art: right?\n--\nT hello again\n"
FILMS = {
    "do": "keep", "name": "slow films", "kind": "thing", "text": "I like slow films, because they give me time to notice things.",
    "words": ["film"], "links": [], "why": "Staying in one place, watching closely is what comes easily to me.",
}


@pytest.fixture
def script(tmp_path: Path) -> Script:
    path = tmp_path / "talks.txt"
    path.write_text(TALKS, encoding="utf-8")
    return read_script(path)


class Speaks(StandInModel):
    """Speaks as a stand-in, and does something else before that."""

    def __init__(self, before: Callable[[str], None]) -> None:
        self.before = before

    def write(self, system: str, prompt: str, *, max_tokens: int = 300) -> ModelReply:
        self.before(prompt)
        return super().write(system, prompt, max_tokens=max_tokens)


def said(folder: Path, name: str = "one") -> list[str]:
    return [event.text for event in read_trial(folder, name)["events"] if isinstance(event, Said)]


def test_a_script_gives_days_of_lines_by_name(script: Script) -> None:
    assert [[(line.who, line.text) for line in day] for day in script.days] == [
        [("Mila", "hey, do you like slow films?"), ("Tom", "pizza is art: right?")], [("Tom", "hello again")],
    ]


@pytest.mark.parametrize("text", ["", "M=Mila\nX who is this", "M=Mila\nM", "M hey\nM you"])
def test_a_script_that_makes_no_sense_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "talks.txt").write_text(text, encoding="utf-8")
    with pytest.raises(TrialError):
        read_script(tmp_path / "talks.txt")


def test_a_trial_without_paying_is_whole(tmp_path: Path, script: Script) -> None:
    run_trial(tmp_path / "one", script, title="First", model=StandInModel(), mind=None, count=Count(5))
    trial = read_trial(tmp_path, "one")
    assert (trial["state"], trial["title"], trial["days"], trial["plant"]) == ("finished", "First", 2, "Ian")
    assert said(tmp_path) == ["hey, do you like slow films?", "pizza is art: right?", "hello again"]
    assert [event.day for event in trial["events"] if isinstance(event, DayDone)] == [1, 2]
    first = trial["events"][0]
    assert first.who == "Mila"
    assert first.answer or first.silent


def test_going_on_repeats_nothing(tmp_path: Path, script: Script) -> None:
    def stop(prompt: str) -> None:
        if "hello again" in prompt:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_trial(tmp_path / "one", script, title="First", model=Speaks(stop), mind=None, count=Count(5))
    assert read_trial(tmp_path, "one")["state"] == "stopped"
    run_trial(tmp_path / "one", script, title="First", model=StandInModel(), mind=None, count=Count(5))
    assert read_trial(tmp_path, "one")["state"] == "finished"
    assert said(tmp_path) == ["hey, do you like slow films?", "pizza is art: right?", "hello again"]


def test_the_limit_ends_the_trial_as_stopped_and_a_higher_one_goes_on(tmp_path: Path, script: Script) -> None:
    count = Count(1)
    with pytest.raises(TrialError, match="limit"):
        run_trial(tmp_path / "one", script, title="First", model=Speaks(lambda _: count.one_more()), mind=None, count=count)
    trial = read_trial(tmp_path, "one")
    assert (trial["state"], trial["calls"]) == ("stopped", 1)
    more = Count(20)
    run_trial(tmp_path / "one", script, title="First", model=Speaks(lambda _: more.one_more()), mind=None, count=more)
    trial = read_trial(tmp_path, "one")
    assert (trial["state"], trial["most_calls"]) == ("finished", 20)
    assert trial["calls"] == more.used > 1  # those before the stop count too


def test_the_count_stops_a_request_before_it_is_sent() -> None:
    count = Count(1)
    count.one_more()
    with pytest.raises(ServiceError):
        count.one_more()
    assert (count.used, count.is_over) == (1, True)


def test_without_paid_claude_is_never_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        pytest.fail("a paid model was made")

    monkeypatch.setattr(run, "ClaudeModel", refuse)
    (tmp_path / "talks.txt").write_text(TALKS, encoding="utf-8")
    assert main(["free", "--folder", str(tmp_path), "--script", str(tmp_path / "talks.txt")]) == 0
    trial = read_trial(tmp_path, "free")
    assert (trial["state"], trial["calls"]) == ("finished", 0)
    assert trial["model"].startswith("stand-in")
    assert main(["free", "--folder", str(tmp_path), "--script", str(tmp_path / "talks.txt")]) == 1  # it is finished


def test_paying_without_a_key_does_not_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "load_claude_key", lambda: None)
    assert main(["paid", "--paid", "--folder", str(tmp_path)]) == 1
    assert not (tmp_path / "paid").exists()


@pytest.mark.parametrize("name", ["../life", "Big", ""])
def test_a_name_that_is_no_trial_is_refused(tmp_path: Path, name: str) -> None:
    assert main([name, "--folder", str(tmp_path / "trials")]) == 1
    assert not (tmp_path / "trials").exists()


def test_what_it_did_at_night_is_written(tmp_path: Path, script: Script) -> None:
    mind = FakeMind({"changes": [FILMS]}, {"action": "sleep"}, {"changes": []}, {"action": "sleep"})
    run_trial(tmp_path / "one", script, title="First", model=StandInModel(), mind=mind, count=Count(5))
    events = read_trial(tmp_path, "one")["events"]
    formed = next(event for event in events if isinstance(event, Did) and event.action == "change_mind")
    assert (formed.to, formed.why, formed.is_done) == ("slow films", FILMS["why"], True)
    end = events[-1]
    assert isinstance(end, Finished)
    assert [note.name for note in end.mind.notes] == ["slow films"]


def test_an_own_turn_that_fails_is_told_and_the_days_go_on(tmp_path: Path, script: Script) -> None:
    class Fails(FakeMind):
        def fill(self, *_: object, **__: object) -> dict[str, object]:  # noqa: PLR6301
            msg = "no answer"
            raise ServiceError(msg)

    run_trial(tmp_path / "one", script, title="First", model=StandInModel(), mind=Fails(), count=Count(5))
    trial = read_trial(tmp_path, "one")
    assert trial["state"] == "finished"
    assert any(isinstance(event, Did) and not event.is_done for event in trial["events"])


def test_the_three_weeks_can_be_read() -> None:
    script = read_script(Path("configs/trials/three_weeks.txt"))
    assert len(script.days) == 21
    assert {line.who for day in script.days for line in day} == {"Mila", "Tom", "Sam"}


def test_it_keeps_which_earlier_answers_came_back(tmp_path: Path) -> None:
    (tmp_path / "talks.txt").write_text("M=Mila T=Tom\nM pizza with pineapple?\n--\nT pineapple pizza, yes or no?\n", encoding="utf-8")
    run_trial(
        tmp_path / "one", read_script(tmp_path / "talks.txt"), title="First", model=FakeModel("Pineapple on pizza is a crime."), mind=None,
        count=Count(9), listener=Listens(pizza={"interest": 0.5}, pineapple={"interest": 0.5}),
    )
    talks = [event for event in read_trial(tmp_path, "one")["events"] if isinstance(event, Said)]
    assert [one.earlier for one in talks] == [(), ("Pineapple on pizza is a crime.",)]


def test_mornings_let_something_happen_to_it_and_make_it_another_trial(tmp_path: Path) -> None:
    path = tmp_path / "long.txt"
    path.write_text("M=Mila\n" + "\n--\n".join(["M hello"] * 6), encoding="utf-8")
    run_trial(tmp_path / "one", read_script(path), title="x", model=StandInModel(), mind=None, count=Count(5), has_mornings=True)
    with SqliteStore(tmp_path / "one" / "life.db", "trial-one") as store:
        kinds = {moment.situation.event.kind for moment in store.moments(None, run.time_of(7, 0))}
    assert {EventKind.WATERED, EventKind.TOUCHED, EventKind.NEED_UNMET} <= kinds
    assert read_trial(tmp_path, "one")["script"].endswith("-mornings")
