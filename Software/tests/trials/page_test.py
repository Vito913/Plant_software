"""The trials on the page, run by Node on a stand-in for a browser against a real server."""

from datetime import timedelta
import json
from pathlib import Path
import shutil
import subprocess  # noqa: S404

import pytest

from src.inner_life.types import Note, OwnMind
from src.living.web import Website, make_trials_app
from src.trials.record import DayDone, Finished, Writer

from .record_test import START, make_about, make_did, make_said

NODE = shutil.which("node")
REFUSED = "Not kept: it names somebody."


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_trials_tab_shows_runs(tmp_path: Path) -> None:
    films = Note(name="slow films", kind="thing", text="I like them.", why="I am slow too.", first=START, changed=START)
    with Writer(tmp_path / "old", make_about("old")) as old:
        for event in (make_said(answer="I disagree"), DayDone(day=1, calls=2), make_said(2, "bye", None, silent="it wants quiet")):
            old.add(event)
        old.add(Finished(calls=4, mind=OwnMind(notes=(films,))))
    with Writer(tmp_path / "new", make_about("new", started=START + timedelta(days=1))) as new:
        new.add(make_said(0, "before", "yes"))
        new.add(make_said(answer="<b>hi</b>", impulses=("play along", "say your view"), notes=("films",),
                           earlier=("Slow ones.", "Only slow ones."), marks=("private",)))
        new.add(make_did())
        new.add(make_did(is_done=False, to="", text="", why="", result=REFUSED))
        app = make_trials_app(tmp_path)
        app.post("/test/add", endpoint="test-add")(lambda: {"done": new.add(make_said(2, "still there?", "yes"))})
        site = Website(app, "127.0.0.1", 0)
        site.start()
        try:
            command = [NODE, "tests/trials/page_run.mjs", f"http://127.0.0.1:{site.port}"]
            done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)  # noqa: S603
        finally:
            site.stop()
    assert done.returncode == 0, done.stderr
    told = json.loads(done.stdout)
    assert told["tabs"] == [["talk"], ["trials"], ["trials"]]
    assert told["links"] == ["#trials/new", "#trials/old"]
    assert "Trial new / running, day 1 of 2" in told["list"]
    assert "Trial old / finished, 2 days, 4 calls" in told["list"]
    assert "Compare with  / Trial old" in told["head"]
    assert "Jan" in told["head"]  # a weekday alone says nothing a week later
    drive = "What drove it: play along, say your view. Its own note on films came to mind. "
    drive += "It looked up what it said before: “Slow ones.” “Only slow ones.” It took this as private."
    assert f"Tom: hello / Ian: <b>hi</b> / {drive}" in told["trial"]
    assert "Wrote in its own notes about films: “I like slow films.” / Why: I am slow too." in told["trial"]
    assert REFUSED in told["trial"]
    assert "still there?" not in told["trial"]
    assert "Day 2 / Tom: still there? / Ian: yes" in told["after"]
    assert told["kept"]
    assert "Tom: hello / Trial new / <b>hi</b>" in told["both"]
    assert "Trial old / I disagree" in told["both"]
    assert "No answer: it wants quiet." in told["end"]
    assert "In the end it thinks / slow films / I like them. / Why: I am slow too." in told["end"]
    assert (told["open"], told["newest"]) == ([True, False, True], [False, True])  # one that is over is read from its start
    assert not told["gone"]  # not what was open before
    assert told["lives"] == 0  # without a plant nothing asks for one
    assert (told["mind"], told["quiet"], told["nonsense"]) == (["mind"], 0, ["talk"])
