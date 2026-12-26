"""Trials are written as they happen, and read back whole."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.inner_life.types import OwnMind
from src.trials.record import About, DayDone, Did, Finished, Said, TrialError, Writer, read_trial, trials_in

START = datetime(2027, 1, 4, 17, 0, tzinfo=UTC)


def make_about(name: str = "one", *, days: int = 2, started: datetime = START, script: str = "abc") -> About:
    return About(name=name, title=f"Trial {name}", plant="Ian", started=started, days=days, script=script, model="stand-in", most_calls=5)


def make_said(day: int = 1, text: str = "hello", answer: str | None = "hi", **changes: object) -> Said:
    return Said(day=day, time=START + timedelta(days=day - 1), who="Tom", text=text, answer=answer, **changes)


def make_did(day: int = 1, **changes: object) -> Did:
    given = {"action": "change_mind", "to": "films", "text": "I like slow films.", "why": "I am slow too.", "result": "It is a note now."}
    return Did(day=day, time=START + timedelta(days=day - 1, hours=4), **{**given, **changes})


def test_a_trial_reads_back_as_it_was_written(tmp_path: Path) -> None:
    events = [make_said(impulses=("play along",)), make_did(is_done=False)]
    with Writer(tmp_path / "one", make_about()) as writer:
        for event in events:
            writer.add(event)
        while_running = read_trial(tmp_path, "one")
    assert while_running["state"] == "running"
    assert while_running["day"] == 1
    assert while_running["events"] == events
    assert trials_in(tmp_path)[0]["state"] == "stopped"
    with Writer(tmp_path / "one", make_about()) as writer:
        writer.add(DayDone(day=1, calls=3))
        writer.add(Finished(calls=4, mind=OwnMind()))
    after = trials_in(tmp_path)[0]
    assert (after["state"], after["calls"], after["title"]) == ("finished", 4, "Trial one")


def test_the_newest_trial_comes_first(tmp_path: Path) -> None:
    for name, hours in (("old", 0), ("new", 2), ("middle", 1)):
        with Writer(tmp_path / name, make_about(name, started=START + timedelta(hours=hours))):
            pass
    assert [one["name"] for one in trials_in(tmp_path)] == ["new", "middle", "old"]


def test_no_folder_is_no_trials(tmp_path: Path) -> None:
    assert trials_in(tmp_path / "nothing") == []


def test_a_half_line_at_the_end_is_left_out(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()) as writer:
        writer.add(make_said())
    with (tmp_path / "one" / "events.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"kind": "sa')
    trial = read_trial(tmp_path, "one")
    assert (trial["state"], trial["events"]) == ("stopped", [make_said()])


def test_a_broken_trial_hides_no_other(tmp_path: Path) -> None:
    with Writer(tmp_path / "good", make_about("good")):
        pass
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "trial.json").write_text("{", encoding="utf-8")
    (tmp_path / "other").mkdir()
    assert {one["name"]: one["state"] for one in trials_in(tmp_path)} == {"good": "stopped", "bad": "broken"}
    assert read_trial(tmp_path, "bad")["events"] == []


def test_a_whole_line_that_is_wrong_breaks_the_trial(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()) as writer:
        writer.add(make_said())
    path = tmp_path / "one" / "events.jsonl"
    path.write_text('{"kind": "unknown"}\n' + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert read_trial(tmp_path, "one")["state"] == "broken"


def test_going_on_drops_the_day_that_was_not_done(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()) as writer:
        for event in (make_said(1), DayDone(day=1, calls=3), make_said(2)):
            writer.add(event)
    with Writer(tmp_path / "one", make_about()) as writer:
        assert (writer.done_days, writer.calls) == (1, 3)
        writer.add(make_said(2, "again"))
    assert [one.text for one in read_trial(tmp_path, "one")["events"] if isinstance(one, Said)] == ["hello", "again"]


def test_a_trial_is_written_by_one_process_and_only_until_it_is_finished(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()) as writer:
        with pytest.raises(TrialError, match="running"), Writer(tmp_path / "one", make_about()):
            pass
        writer.add(Finished(calls=0, mind=OwnMind()))
    with pytest.raises(TrialError, match="finished"), Writer(tmp_path / "one", make_about()):
        pass


def test_another_script_cannot_go_on_with_a_trial(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()):
        pass
    with pytest.raises(TrialError, match="script"), Writer(tmp_path / "one", make_about(script="other")):
        pass


@pytest.mark.parametrize("name", ["../other", "", ".", "..", "one/../../other", "One"])
def test_only_names_of_trials_are_read(tmp_path: Path, name: str) -> None:
    with Writer(tmp_path / "other", make_about("other")):
        pass
    (tmp_path / "trials").mkdir()
    assert read_trial(tmp_path / "trials", name) is None
    assert read_trial(tmp_path / "trials", str(tmp_path / "other")) is None


def test_calls_count_on_after_a_stop_in_the_middle_of_a_day(tmp_path: Path) -> None:
    with Writer(tmp_path / "one", make_about()) as writer:
        writer.add(DayDone(day=1, calls=3))
        writer.note_calls(5)
    assert trials_in(tmp_path)[0]["calls"] == 5
    with Writer(tmp_path / "one", make_about()) as writer:
        assert writer.calls == 5
