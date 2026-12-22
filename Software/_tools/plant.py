"""The parts of the pipeline that are code. Reuses src/, calls no model and needs no secrets.

Usage, from Software/ (each stage's CONTEXT.md gives its exact command):
    .venv/bin/python _tools/plant.py sense --time ISO --flags wl,th
    .venv/bin/python _tools/plant.py appraise STAGE --checks novelty=0.3,pleasantness=-0.5,...
    .venv/bin/python _tools/plant.py remember | trim [--no-memory] | check STAGE
"""

import argparse
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "_tools")]
STAGES = ROOT / "stages"
EVENT, MESSAGE = STAGES / "01_sense/output/event.json", STAGES / "01_sense/output/message.md"
RESPONSE = STAGES / "03_respond/output/response.md"
HISTORY, MEMORY = STAGES / "05_remember/output/history.md", STAGES / "05_remember/output/memory.md"
STORED = STAGES / "05_remember/output/stored.json"  # which files the last entries of the history came from
MOODS = {"02_appraise-event": MESSAGE, "04_appraise-response": RESPONSE}
# Lowest value of each check; the highest is 1
CHECKS = {
    "novelty": 0,
    "pleasantness": -1,
    "goal_conduciveness": -1,
    "coping_potential": 0,
    "norm_compatibility": -1,
    "importance": 0,
}
MAX_HISTORY, KEEP_HISTORY = 16, 8  # defaults of PlantMonitoringSystem


def read(path: Path) -> str:
    """Return a file's text, or stop if it is missing or empty."""
    text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    if not text:
        sys.exit(f"missing or empty input: {path.relative_to(ROOT)}")
    return text


def save_json(path: Path, data: dict) -> None:
    """Write readable JSON."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def event_of_message() -> dict | None:
    """Return the sensor event that message.md tells, or None for a chat message."""
    event = json.loads(read(EVENT)) if EVENT.exists() else {}
    return event if event.get("message") == read(MESSAGE) else None


def sense(args: argparse.Namespace) -> None:
    """Describe an event: the neutral message, time of day and simulated sensors."""
    from sync_shared import flag_messages

    from src.helpers import get_conditions, process_flags
    from src.used_types import FlagList
    from src.utils import get_time_of_day, set_current_time

    flags, messages = args.flags.split(","), flag_messages()
    if unknown := [flag for flag in flags if flag not in messages]:
        sys.exit(f"unknown flags: {unknown}")
    when = datetime.fromisoformat(args.time)
    if when.tzinfo is None:
        sys.exit("--time needs a timezone, e.g. +01:00")
    set_current_time(when)
    sensors = get_conditions(flags, simulation=True)
    message = process_flags(FlagList(flags), llm=None, logger=logging.getLogger("plant"), conditions=sensors)
    text = str(message.content).strip()
    event = {"time": args.time, "time_of_day": get_time_of_day(), "flags": flags, "sensors": sensors, "message": text}
    save_json(EVENT, event)
    MESSAGE.write_text(f"{text}\n", encoding="utf-8")
    print(json.dumps(event, indent=2, ensure_ascii=False))


def appraise(args: argparse.Namespace) -> None:
    """Apply one appraisal to the latest mood with the maths in src/emotionality."""
    from src.emotionality import Appraisal, BodilyFeeling, EmotionalResponse
    from src.emotionality.appraiser import checks_to_intensity, checks_to_pad
    from src.helpers import pad_to_text
    from src.used_types import EmotionalEpisode, EmotionalEvent
    from src.utils import get_time, set_current_time

    text = read(MOODS[args.stage])
    checks = {name: float(value) for name, value in (pair.split("=") for pair in args.checks.split(","))}
    if set(checks) != set(CHECKS) or any(not CHECKS[name] <= value <= 1 for name, value in checks.items()):
        sys.exit("--checks needs " + ", ".join(f"{name} ({low} to 1)" for name, low in CHECKS.items()))

    conditions = {}
    if event := event_of_message():
        set_current_time(datetime.fromisoformat(event["time"]))
        conditions = event["sensors"]

    class Given:
        """Passes on the judgement from the command line."""

        def appraise(self, *_: object) -> Appraisal:
            numbers = {"intensity": checks_to_intensity(**{k: v for k, v in checks.items() if k != "coping_potential"})}
            return Appraisal(**checks, **numbers, pad=checks_to_pad(**checks), source="folder")

    model = EmotionalResponse(llm=None, classifier=None, verbose=False, appraiser=Given())
    model.logger.setLevel(logging.WARNING)
    moods = [p for p in (STAGES / stage / "output/mood.json" for stage in MOODS) if p.exists()]
    if moods:
        state = json.loads(max(moods, key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8"))["state"]

        def to_event(raw: dict) -> EmotionalEvent:
            return EmotionalEvent(**{**raw, "timestamp": datetime.fromisoformat(raw["timestamp"])})

        model.current_pad = state["current_pad"]
        model.last_update = datetime.fromisoformat(state["last_update"])
        if body := state["body"]:
            model._last_conditions = body["conditions"]
            model._last_conditions_time = datetime.fromisoformat(body["time"])
            model.last_feeling = BodilyFeeling(model.current_pad, 0.0, 0.0, "", body["unmet_hours"])
        model.emotional_events = [to_event(raw) for raw in state["events"]]
        model.emotional_episodes = [
            EmotionalEpisode(
                event=to_event(raw["event"]),
                start_time=datetime.fromisoformat(raw["start_time"]),
                end_time=datetime.fromisoformat(raw["end_time"]),
                duration=timedelta(seconds=raw["duration"]),
                severity=raw["severity"],
            )
            for raw in state["episodes"]
        ]
        if get_time() < model.last_update - timedelta(minutes=5):
            sys.exit("this event is earlier than the saved mood; clear stages/*/output/ for a fresh plant")

    # As in src/: an event is felt through the body too, the plant's own reply is only judged
    is_event = args.stage == "02_appraise-event"
    model.appraise(text, recent_occurrence=None, conditions=conditions if is_event else None)

    def from_event(event: EmotionalEvent) -> dict:
        return {
            "stimulus": event.stimulus,
            "pad_values": event.pad_values,
            "timestamp": event.timestamp.isoformat(),
            "intensity": event.intensity,
            "importance": event.importance,
        }

    mood = {
        "pad": {name: round(value, 4) for name, value in model.get_pad().items()},
        "text": pad_to_text(model.current_pad),
        "episode": model.get_most_severe_episode_description(),
        "state": {
            "current_pad": model.current_pad,
            "last_update": model.last_update.isoformat(),
            "body": {
                "conditions": model._last_conditions,
                "time": model._last_conditions_time.isoformat(),
                "unmet_hours": model.last_feeling.unmet_hours,
            }
            if model.last_feeling and model._last_conditions_time
            else None,
            "events": [from_event(event) for event in model.emotional_events],
            "episodes": [
                {
                    "event": from_event(ep.event),
                    "start_time": ep.start_time.isoformat(),
                    "end_time": ep.end_time.isoformat(),
                    "duration": ep.duration.total_seconds(),
                    "severity": ep.severity,
                }
                for ep in model.emotional_episodes
            ],
        },
    }
    save_json(STAGES / args.stage / "output/mood.json", mood)
    print(json.dumps({key: mood[key] for key in ("pad", "text", "episode")}, indent=2, ensure_ascii=False))


def entries() -> list[str]:
    """Split the history into messages."""
    text = HISTORY.read_text(encoding="utf-8") if HISTORY.exists() else ""
    return [part.strip() for part in re.split(r"(?m)^(?=## (?:event|plant)$)", text) if part.strip()]


def this_exchange() -> list[str]:
    """Return the current message and reply as history entries."""

    def entry(heading: str, path: Path) -> str:
        # A line that looks like one of the headings would split the entry
        text = re.sub(r"(?m)^(?=## (?:event|plant)$)", r"\\", read(path))
        return f"## {heading}\n{text}"

    return [entry("event", MESSAGE), entry("plant", RESPONSE)]


def written() -> dict[str, int]:
    """Return when the message and the reply were written, which tells equal words of two exchanges apart."""
    return {path.name: path.stat().st_mtime_ns for path in (MESSAGE, RESPONSE)}


def is_stored() -> bool:
    """Whether the history ends with this very exchange."""
    ends_with_it = entries()[-2:] == this_exchange()
    return ends_with_it and STORED.exists() and json.loads(read(STORED)) == written()


def remember(_: argparse.Namespace) -> None:
    """Append this exchange once and say whether a summary is due."""
    history = entries()
    if not is_stored():
        history += this_exchange()
        HISTORY.write_text("\n\n".join(history) + "\n", encoding="utf-8")
        save_json(STORED, written())
    due = len(history) >= MAX_HISTORY
    print(f"{len(history)} messages; summary {'due' if due else 'not due'}")


def trim(args: argparse.Namespace) -> None:
    """Keep the newest messages, for an agent with memory only once the summary is newer than the history."""
    if not args.no_memory:
        read(MEMORY)
        if MEMORY.stat().st_mtime < HISTORY.stat().st_mtime:
            sys.exit("memory.md is older than history.md; write the summary first")
    HISTORY.write_text("\n\n".join(entries()[-KEEP_HISTORY:]) + "\n", encoding="utf-8")
    print(f"kept the last {KEEP_HISTORY} messages")


def problem(stage: str) -> str | None:
    """Return why a stage's output is not usable, or None."""
    if stage == "01_sense":
        read(MESSAGE)
        if EVENT.exists() and event_of_message() is None:
            return "event.json belongs to another message; delete it for a chat message"
    elif stage in MOODS:
        path = STAGES / stage / "output/mood.json"
        mood = json.loads(read(path))
        if any(abs(value) > 1 for value in mood["pad"].values()):
            return "PAD value outside -1 to 1"
        if path.stat().st_mtime < MOODS[stage].stat().st_mtime:
            return "mood.json is older than the text it appraises"
    elif stage == "03_respond":
        if re.search(r"\d|```", read(RESPONSE)):
            return "the reply contains numbers or code"
        if RESPONSE.stat().st_mtime < MESSAGE.stat().st_mtime:
            return "the reply is older than the message"
    elif len(entries()) >= MAX_HISTORY:
        return "history needs a summary and trim"
    elif not is_stored():
        return "this exchange is not in history.md"
    return None


def check(args: argparse.Namespace) -> None:
    """Write the stage's verdict to check.md."""
    try:
        reason = problem(args.stage)
    except SystemExit as error:
        reason = str(error)
    verdict = f"fail: {reason}" if reason else "pass"
    (STAGES / args.stage / "output/check.md").write_text(verdict + "\n", encoding="utf-8")
    print(verdict)
    sys.exit(bool(reason))


def main() -> None:
    """Parse the command and run it."""
    parser = argparse.ArgumentParser(description="Code steps of the plant pipeline.")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("sense")
    command.add_argument("--time", required=True)
    command.add_argument("--flags", required=True)
    command.set_defaults(run=sense)
    command = commands.add_parser("appraise")
    command.add_argument("stage", choices=list(MOODS))
    command.add_argument("--checks", required=True)
    command.set_defaults(run=appraise)
    commands.add_parser("remember").set_defaults(run=remember)
    command = commands.add_parser("trim")
    command.add_argument("--no-memory", action="store_true", help="for agent types without memory, which make no summary")
    command.set_defaults(run=trim)
    command = commands.add_parser("check")
    command.add_argument("stage", choices=sorted(p.name for p in STAGES.iterdir() if p.is_dir()))
    command.set_defaults(run=check)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
