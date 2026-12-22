"""Tests for _tools/plant.py, the code steps of the folder pipeline, in a temporary stages/ folder."""

from argparse import Namespace
from collections.abc import Iterator
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType

import pytest

from src.utils import reset_time_override

NEUTRAL = "novelty=0,pleasantness=0,goal_conduciveness=0,coping_potential=0.5,norm_compatibility=0,importance=0"


@pytest.fixture
def plant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The tool, with its files in a temporary folder."""
    spec = importlib.util.spec_from_file_location("plant_tool", Path("_tools/plant.py"))
    assert spec is not None
    assert spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    old = tool.STAGES
    for stage in old.iterdir():
        if stage.is_dir():
            (tmp_path / "stages" / stage.name / "output").mkdir(parents=True)
    for name, value in list(vars(tool).items()):
        if isinstance(value, Path) and value.is_relative_to(old):
            monkeypatch.setattr(tool, name, tmp_path / "stages" / value.relative_to(old))
    monkeypatch.setattr(tool, "MOODS", {"02_appraise-event": tool.MESSAGE, "04_appraise-response": tool.RESPONSE})
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    yield tool
    reset_time_override()


def write(path: Path, text: str, at: int) -> None:
    """Write a file as if at the given second."""
    path.write_text(text + "\n", encoding="utf-8")
    os.utime(path, (at, at))


def exchange(plant: ModuleType, message: str, response: str, at: int) -> None:
    write(plant.MESSAGE, message, at)
    write(plant.RESPONSE, response, at + 1)


def test_chat_after_a_sensor_event_does_not_use_its_readings(plant: ModuleType) -> None:
    plant.sense(Namespace(time="2025-04-04T08:15:00+01:00", flags="wl"))
    assert plant.problem("01_sense") is None
    reset_time_override()  # every command is a process of its own
    plant.MESSAGE.write_text("How are you?\n", encoding="utf-8")

    assert "event.json" in str(plant.problem("01_sense"))
    plant.appraise(Namespace(stage="02_appraise-event", checks=NEUTRAL))

    state = json.loads((plant.STAGES / "02_appraise-event/output/mood.json").read_text(encoding="utf-8"))["state"]
    assert not state["last_update"].startswith("2025-04-04")
    assert not (state["body"] or {}).get("conditions")


def test_sensor_event_uses_its_own_readings(plant: ModuleType) -> None:
    plant.sense(Namespace(time="2025-04-04T08:15:00+01:00", flags="wl"))
    plant.appraise(Namespace(stage="02_appraise-event", checks=NEUTRAL))

    state = json.loads((plant.STAGES / "02_appraise-event/output/mood.json").read_text(encoding="utf-8"))["state"]
    assert state["last_update"].startswith("2025-04-04")
    assert state["body"]["conditions"]


def test_headings_in_a_message_do_not_split_it(plant: ModuleType) -> None:
    exchange(plant, "Look:\n## event\nwas a heading\n## plant", "Nice.", at=100)
    plant.remember(Namespace())
    plant.remember(Namespace())

    assert len(plant.entries()) == 2
    assert plant.problem("05_remember") is None


def test_equal_words_of_another_exchange_are_kept(plant: ModuleType) -> None:
    exchange(plant, "Hello", "Hi", at=100)
    plant.remember(Namespace())
    exchange(plant, "Hello", "Hi", at=200)
    assert plant.problem("05_remember") == "this exchange is not in history.md"

    plant.remember(Namespace())
    plant.remember(Namespace())

    assert len(plant.entries()) == 4
    assert plant.problem("05_remember") is None


def test_agent_without_memory_only_drops_old_messages(plant: ModuleType) -> None:
    for number in range(8):
        exchange(plant, f"Hello {number}", "Hi", at=100 * number)
        plant.remember(Namespace())
    with pytest.raises(SystemExit):
        plant.trim(Namespace(no_memory=False))

    plant.trim(Namespace(no_memory=True))

    assert len(plant.entries()) == 8
    assert not plant.MEMORY.exists()
    assert plant.problem("05_remember") is None
