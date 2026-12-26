"""Runs from before the recorded form are read from their text."""

from pathlib import Path

import pytest

from src.inner_life.types import Note, OwnMind
from src.trials.bring_in import bring_in
from src.trials.record import DayDone, Did, Said, TrialError, read_trial
from src.trials.run import Script, read_script

from .record_test import START, make_about

OLD = """
=== day 1
Mila: do you like films?
    -> slow ones [really], yes.   [play along+say your view notes=['films', 'art'] PRIVATE facts]
Tom: hm
    -> (no words: trial cap)   [ problem=trial cap]
  ** change_mind [films] I like slow films. | why: I am slow | and still. | It is among your notes now.

=== day 2
Tom: bye
    -> bye.   [let it go]
  ** change_mind []  | why:  | Not kept: it held a number.
  ** own turn failed: no answer

=== EXAM, own notes True
Mila: say something
    -> no   [dig in]

=== NOTES 1
- films (thing) I like slow films.

DONE calls 12
"""


@pytest.fixture
def script(tmp_path: Path) -> Script:
    (tmp_path / "talks.txt").write_text("M=Mila T=Tom\nM do you like films?\nT hm\n--\nT bye\n", encoding="utf-8")
    return read_script(tmp_path / "talks.txt")


def write_old(tmp_path: Path, text: str = OLD) -> tuple[Path, Path]:
    films = Note(name="films", kind="thing", text="I like slow films.", why="I am slow.", first=START, changed=START)
    (tmp_path / "out.txt").write_text(text, encoding="utf-8")
    (tmp_path / "mind.json").write_text(OwnMind(notes=(films,)).model_dump_json(), encoding="utf-8")
    return tmp_path / "out.txt", tmp_path / "mind.json"


def test_an_old_run_reads_as_a_trial(tmp_path: Path, script: Script) -> None:
    text, mind = write_old(tmp_path)
    bring_in(text, mind, tmp_path / "trials" / "one", make_about(), script)
    trial = read_trial(tmp_path / "trials", "one")
    assert (trial["state"], trial["calls"], trial["script"]) == ("finished", 12, script.digest)
    said = [event for event in trial["events"] if isinstance(event, Said)]
    assert [(one.day, one.who, one.text, one.answer) for one in said] == [
        (1, "Mila", "do you like films?", "slow ones [really], yes."), (1, "Tom", "hm", None), (2, "Tom", "bye", "bye."),
    ]
    assert (said[0].impulses, said[0].notes, said[0].marks) == (("play along", "say your view"), ("films", "art"), ("private", "facts"))
    assert (said[1].silent, said[1].impulses, said[1].marks) == ("no words: trial cap", (), ("problem: trial cap",))
    did = [event for event in trial["events"] if isinstance(event, Did)]
    assert (did[0].to, did[0].text, did[0].why, did[0].is_done) == ("films", "I like slow films.", "I am slow | and still.", True)
    assert (did[1].result, did[1].is_done) == ("Not kept: it held a number.", False)
    assert (did[2].action, did[2].is_done) == ("own_turn", False)
    assert [event.day for event in trial["events"] if isinstance(event, DayDone)] == [1, 2]
    assert trial["events"][-1].mind.notes[0].name == "films"


@pytest.mark.parametrize(
    ("old", "new"), [("Tom: hm", "Tom: something else"), ("Tom: bye\n", ""), ("-> bye.   [let it go]", "bye"), ("DONE calls 12", "")],
)
def test_what_it_does_not_understand_leaves_no_trial(tmp_path: Path, script: Script, old: str, new: str) -> None:
    text, mind = write_old(tmp_path, OLD.replace(old, new))
    with pytest.raises(TrialError):
        bring_in(text, mind, tmp_path / "trials" / "one", make_about(), script)
    assert not (tmp_path / "trials").exists()
