"""An update of the plant on the Pi takes its life along, and goes back by itself when the new version does not wake up."""

from collections.abc import Iterator
import os
from pathlib import Path
import signal
import subprocess  # noqa: S404

import pytest

SWITCH = Path("_tools/pi/switch.sh").absolute()
LIST = "dockerfiles/living.requirements.txt"

# The service is a real process in the folder of its version, because the script looks there which version is awake
SYSTEMCTL = """#!/bin/sh
pid=$(cat "$HOME/pid" 2> /dev/null || echo 0)
is_up() { [ "$pid" != 0 ] && kill -0 "$pid" 2> /dev/null; }
case $1 in
  show) if is_up; then echo "$pid"; else echo 0; fi ;;
  is-active) is_up ;;
  stop) echo stop >> "$HOME/did"; if is_up; then kill "$pid"; fi; echo 0 > "$HOME/pid" ;;
  start)
    echo start >> "$HOME/did"
    if is_up; then exit 0; fi
    cd -P "$HOME/plant/Software"
    [ ! -e writes ] || cat writes > "$HOME/plant-life/plant.db"
    sleep 60 > /dev/null 2>&1 &
    echo $! > "$HOME/pid" ;;
esac
"""
SUDO = """#!/bin/sh
[ ! -e "$HOME/no-sudo" ] || exit 1
shift
exec "$@"
"""
CURL = """#!/bin/sh
[ ! -e "/proc/$(cat "$HOME/pid")/cwd/broken" ]
"""
PIP = """#!/bin/sh
echo "pip $1" >> "$HOME/did"
[ "$1" != download ] || [ ! -e "$HOME/offline" ]
"""


class Pi:
    """A home folder with two versions, of which the old one is awake."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.path = f"{home / 'bin'}:{os.environ['PATH']}"
        for name, text in (("bin/systemctl", SYSTEMCTL), ("bin/sudo", SUDO), ("bin/curl", CURL), ("plant/venv/bin/pip", PIP)):
            self.write(name, text).chmod(0o755)
        for release in ("20260101-old", "20260102-new"):
            for name, text in (("src/living/a.py", ""), ("_tools/pi/plant.service", "unit"), (LIST, "one==1")):
                self.write(f"plant/releases/{release}/{name}", text)
        (home / "plant/Software").symlink_to("releases/20260101-old")
        self.write("plant-life/plant.db", "the life")
        subprocess.run(["systemctl", "start", "plant"], check=True, env=self.env)  # noqa: S607
        (home / "did").unlink()

    @property
    def env(self) -> dict[str, str]:
        return {"HOME": str(self.home), "PATH": self.path, "WAKES_IN": "2", "STEADY": "0"}

    def write(self, name: str, text: str) -> Path:
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
        return path

    def new(self, name: str, text: str = "") -> None:
        self.write(f"plant/releases/20260102-new/{name}", text)

    def switch(self, release: str = "20260102-new") -> tuple[int, str]:
        command = ["/bin/sh", str(SWITCH), release]
        done = subprocess.run(command, capture_output=True, text=True, check=False, env=self.env, timeout=60)  # noqa: S603
        return done.returncode, (done.stdout.splitlines() or [""])[-1]

    @property
    def awake(self) -> str:
        return Path(f"/proc/{(self.home / 'pid').read_text('utf-8').strip()}/cwd").resolve().name

    @property
    def linked(self) -> str:
        return (self.home / "plant/Software").resolve().name

    @property
    def life(self) -> str:
        return (self.home / "plant-life/plant.db").read_text("utf-8")

    @property
    def did(self) -> list[str]:
        path = self.home / "did"
        return path.read_text("utf-8").splitlines() if path.exists() else []


@pytest.fixture
def pi(tmp_path: Path) -> Iterator[Pi]:
    one = Pi(tmp_path)
    yield one
    if number := int((tmp_path / "pid").read_text("utf-8")):
        os.kill(number, signal.SIGTERM)


def test_the_new_version_wakes_up_with_the_same_life_and_a_copy_is_kept(pi: Pi) -> None:
    code, last = pi.switch()
    assert (code, last) == (0, "ok: 20260102-new is awake")
    assert (pi.awake, pi.linked, pi.life) == ("20260102-new", "20260102-new", "the life")
    (copy,) = (pi.home / "plant-life-copies").iterdir()
    assert (copy / "plant.db").read_text("utf-8") == "the life"
    assert not any("pip" in one for one in pi.did)


def test_a_version_that_does_not_wake_up_is_undone_with_what_it_wrote(pi: Pi) -> None:
    pi.new("broken")
    pi.new("writes", "changed")
    code, last = pi.switch()
    assert code == 1
    assert last.startswith("back:")
    assert (pi.awake, pi.linked, pi.life) == ("20260101-old", "20260101-old", "the life")
    (failed,) = (pi.home / "plant-life-copies").glob("failed-*")
    assert (failed / "plant.db").read_text("utf-8") == "changed"


@pytest.mark.parametrize("problem", ["no-sudo", "offline", "unit", "unknown"])
def test_what_cannot_work_is_found_before_the_plant_is_stopped(pi: Pi, problem: str) -> None:
    pi.write(problem, "")
    if problem == "offline":
        pi.new(LIST, "one==2")
    if problem == "unit":
        pi.new("_tools/pi/plant.service", "another unit")
    code, last = pi.switch("20260103-none" if problem == "unknown" else "20260102-new")
    assert code == 1
    assert last.startswith("failed:")
    assert "stop" not in pi.did
    assert (pi.awake, pi.linked) == ("20260101-old", "20260101-old")


def test_other_packages_are_fetched_before_the_stop_and_put_in_after_it(pi: Pi) -> None:
    pi.new(LIST, "one==2")
    assert pi.switch()[0] == 0
    assert pi.did == ["start", "pip download", "pip download", "stop", "pip install", "start"]


def test_the_version_that_is_awake_is_not_restarted(pi: Pi) -> None:
    assert pi.switch("20260101-old") == (0, "ok: 20260101-old is awake already")
    assert pi.did == []


def test_only_the_last_five_copies_stay(pi: Pi) -> None:
    for day in range(1, 8):
        pi.write(f"plant-life-copies/2026010{day}-x/plant.db", "")
    assert pi.switch()[0] == 0
    kept = sorted(one.name for one in (pi.home / "plant-life-copies").iterdir())
    assert kept[:4] == [f"2026010{day}-x" for day in range(4, 8)]
    assert len(kept) == 5
