"""Simulated runs: the right environment, the right event and separate results."""

from datetime import datetime, timedelta
from itertools import combinations, permutations
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from src.agent.tools import ToolManager, pin_simulated_flags
from src.errors import InitializationError
from src.helpers.flagger_helper import (
    add_readings,
    check_compound_conditions,
    check_draft,
    check_humidity,
    check_humidity_spike,
    check_light_levels,
    check_soil_moisture,
    check_temperature,
)
from src.helpers.tool_helper import FLAG_READINGS, combine_flags, generate_flag_based_sensor_data
from src.init import command_router, main_initialization
from src.init.plant_runner import PlantRunner, default_run_name
from src.utils import get_time, reset_time_override, set_current_time

logger = logging.getLogger(__name__)

GOOD = Path("configs/finalized_flags.json")
BAD = Path("configs/finalized_flags_bad.json")
NOON = "2025-04-04T12:00:00+01:00"
LATER = "2025-04-04T12:00:15+01:00"


@pytest.fixture(autouse=True)
def reset_clock():
    yield
    reset_time_override()


def write_flags(path, entries):
    path.write_text(json.dumps([{"flag_time": time, "flags": flags} for time, flags in entries]), encoding="utf-8")
    return path


def make_tool_manager(flags_path, *, simulation_mode=True):
    profile = MagicMock(memory_enabled=False, chroma=None, emotional_model=None, plant_id=1)
    with patch.object(ToolManager, "_initialize_api_keys"):
        manager = ToolManager(profile=profile, database=MagicMock(), verbose=False, simulation_mode=simulation_mode, flags_path=flags_path)
    manager.api_key = manager.api_secret = ""
    return manager


def sensor_tool(tools):
    return next(tool for tool in tools if tool.name == "sense_environment")


@pytest.mark.parametrize("path", [GOOD, BAD])
def test_senses_the_chosen_file(path):
    expected = sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda entry: datetime.fromisoformat(entry["flag_time"]))
    timeline = sensor_tool(make_tool_manager(path).get_tools()).flag_timeline
    assert [entry["flags"] for entry in timeline] == [entry["flags"] for entry in expected]


def test_simulation_needs_a_file():
    with pytest.raises(InitializationError):
        make_tool_manager(None)


@pytest.mark.parametrize("text", [None, "not json", "[]", '[{"flags": ["wl"]}]'])
def test_unusable_file_raises(tmp_path, text):
    path = tmp_path / "flags.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(InitializationError):
        make_tool_manager(path)


def test_live_needs_no_file():
    assert sensor_tool(make_tool_manager(None, simulation_mode=False).get_tools())


def test_slow_agent_keeps_its_own_event(tmp_path):
    path = write_flags(tmp_path / "flags.json", [(NOON, ["wl"]), (LATER, ["wh"])])
    tools = make_tool_manager(path).get_tools()
    pin_simulated_flags(tools, flag_time=datetime.fromisoformat(NOON), flags=["wl"])
    set_current_time(datetime.fromisoformat("2025-04-04T12:05:00+01:00"))
    assert sensor_tool(tools)._run()["soil_moisture"] == "7.0%"


def test_timeline_that_goes_back_in_time():
    # finalized_flags.json has an entry a day too late; the tool then drops the entries it still needs
    tools = make_tool_manager(GOOD).get_tools()
    events = [("2025-04-06T23:07:45+01:00", ["sleep"], "5.0 lux"), ("2025-04-06T01:22:17+01:00", ["nlh"], "200.0 lux")]
    for time, flags, light in events:
        when = datetime.fromisoformat(time)
        set_current_time(when)
        pin_simulated_flags(tools, flag_time=when, flags=flags)
        assert sensor_tool(tools)._run()["light"] == light


def test_live_tools_are_left_alone():
    tools = make_tool_manager(None, simulation_mode=False).get_tools()
    pin_simulated_flags(tools, flag_time=datetime.fromisoformat(NOON), flags=["wl"])
    assert not hasattr(sensor_tool(tools), "flag_timeline")


@pytest.mark.parametrize(
    ("path", "name"),
    [(GOOD, "good"), (BAD, "bad"), (Path("x/my flags.v2.json"), "my_flags_v2")],
)
def test_default_run_name(path, name):
    assert default_run_name(path) == name


class FakeSystem:
    """Stands in for PlantMonitoringSystem and records what it was given."""

    created: ClassVar[list["FakeSystem"]] = []

    def __init__(self, agent, **kwargs):
        self.agent = agent
        self.running = False
        self.seen = []
        self.shared_queue = MagicMock()
        self.shared_queue.put.side_effect = self._put
        FakeSystem.created.append(self)

    def _put(self, flags):
        self.flags = flags

    def process_messages(self, *, return_message, save_to_file, run_id):
        assert self.running
        self.seen.append((list(self.flags.flags), get_time().replace(microsecond=0), run_id))
        return "ok"


@pytest.fixture
def world(tmp_path):
    """Run the real runner with fake agents. Yields the config path, a flags path and the mocks."""
    FakeSystem.created = []
    config_path = tmp_path / "agents.json"
    config_path.write_text(
        json.dumps({"agent_config": [{"agent_id": 1, "agent_type": "complex"}, {"agent_id": 2, "agent_type": "basic_agent"}]}),
        encoding="utf-8",
    )
    flags_path = write_flags(tmp_path / "finalized_flags_bad.json", [(NOON, ["wl"]), (LATER, ["th"])])
    clocks = []

    def make_agent(config, **_kwargs):
        clocks.append(get_time().replace(microsecond=0))
        return SimpleNamespace(profile=SimpleNamespace(agent_type=config["agent_type"], agent_id=config["agent_id"], tools=[]))

    with (
        patch("src.init.plant_runner.initialize_main", return_value=(MagicMock(), MagicMock(), None, [], 1)) as init_main,
        patch("src.init.plant_runner.initialize_agent_from_config", side_effect=make_agent) as init_agent,
        patch("src.init.plant_runner.PlantMonitoringSystem", FakeSystem),
    ):
        yield SimpleNamespace(config=config_path, flags=flags_path, init_main=init_main, init_agent=init_agent, clocks=clocks)


@pytest.mark.parametrize("mode", ["sequential", "flags-concurrent"])
def test_repeats_are_fresh_and_separate(world, mode):
    PlantRunner(dry_run=True).run_simulation(config_path=world.config, flags_path=world.flags, mode=mode, repeat=2)

    # Two agents, built again for each repeat; the slow shared parts are loaded once
    assert len(FakeSystem.created) == 4
    assert world.init_main.call_count == 1
    labels = {call.kwargs["run_label"] for call in world.init_agent.call_args_list}
    assert len(labels) == 2
    assert all(label.startswith("bad_") for label in labels)
    assert all(call.kwargs["flags_path"] == world.flags for call in world.init_agent.call_args_list)

    run_ids = set()
    for system in FakeSystem.created:
        assert [seen[0] for seen in system.seen] == [["wl"], ["th"]]
        assert [seen[1] for seen in system.seen] == [datetime.fromisoformat(NOON), datetime.fromisoformat(LATER)]
        ids = {seen[2] for seen in system.seen}
        assert len(ids) == 1
        assert ids.pop().endswith(f"_{system.agent.profile.agent_type}")
        run_ids.add(system.seen[0][2])
    assert len(run_ids) == 4


def test_same_run_name_later_gets_new_memory(world):
    for _ in range(2):
        PlantRunner(dry_run=True).run_simulation(config_path=world.config, flags_path=world.flags, agent_id=1, run_name="drought", repeat=2)
    names = [main_initialization.get_agent_collection_name(1, call.kwargs["run_label"]) for call in world.init_agent.call_args_list]
    assert len(set(names)) == 4


def test_live_agent_has_no_run_label():
    # Without a label the collection name is the same after every restart
    config = {"agent_id": 1, "agent_type": "complex"}
    with (
        patch("src.init.plant_runner.initialize_main", return_value=(MagicMock(), MagicMock(), None, [config], 1)),
        patch("src.init.plant_runner.initialize_agent_from_config") as init_agent,
        patch("src.init.plant_runner.PlantMonitoringSystem"),
        patch("src.init.plant_runner.initialize_app_and_services", side_effect=RuntimeError("stop here")),
        pytest.raises(SystemExit),
    ):
        PlantRunner().run_live_system()
    assert init_agent.call_args.kwargs.get("run_label") is None


def test_mood_starts_at_the_first_event(world):
    PlantRunner(dry_run=True).run_simulation(config_path=world.config, flags_path=world.flags, mode="sequential")
    assert set(world.clocks) == {datetime.fromisoformat(NOON)}


def test_clock_is_reset_after_the_run(world):
    PlantRunner(dry_run=True).run_simulation(config_path=world.config, flags_path=world.flags, mode="flags-concurrent")
    assert get_time().year != 2025


def test_single_agent_and_run_name(world):
    PlantRunner(dry_run=True).run_simulation(
        config_path=world.config,
        flags_path=world.flags,
        agent_id=2,
        mode="flags-concurrent",
        run_name="drought",
    )
    assert [system.agent.profile.agent_id for system in FakeSystem.created] == [2]
    assert FakeSystem.created[0].seen[0][2].startswith("drought_")


def test_missing_flags_file_does_not_use_another(tmp_path):
    write_flags(tmp_path / "flags.json", [(NOON, ["wl"])])
    with pytest.raises(FileNotFoundError):
        PlantRunner(dry_run=True).load_flags(tmp_path / "finalized_flags.json")


@pytest.mark.parametrize("name", ["../good_data/x", "a b", "", "_x"])
def test_run_name_cannot_leave_the_output_folder(world, name):
    with pytest.raises(ValueError, match="run name"):
        PlantRunner(dry_run=True).run_simulation(config_path=world.config, flags_path=world.flags, run_name=name)


def test_collections_are_separate_and_valid():
    live = main_initialization.get_agent_collection_name(3, None)
    first = main_initialization.get_agent_collection_name(3, "bad_20261221-153000_r1")
    second = main_initialization.get_agent_collection_name(3, "bad_20261221-153000_r2")
    assert live == f"{main_initialization.get_collection_name()}3"
    assert len({live, first, second}) == 3
    # Chroma accepts at most 63 characters, and ChromaManager adds a second collection with this, its longest, ending
    assert len(f"{first}_memories_v2") <= 63


def test_initialize_agent_passes_the_flags_file():
    config = {"agent_id": 1, "agent_type": "complex", "model_name": "m", "temperature": 0, "plant_type": "fern"}
    with (
        patch.object(main_initialization, "ChatOpenAI"),
        patch.object(main_initialization, "EmotionalResponse"),
        patch.object(main_initialization, "ChromaManager") as chroma,
        patch.object(main_initialization, "PlantAgent"),
        patch.object(main_initialization, "ToolManager") as tool_manager,
    ):
        main_initialization.initialize_agent_from_config(
            config=config,
            db=MagicMock(),
            emotion_pipeline=MagicMock(),
            plant_id=1,
            logger=logger,
            simulation_mode=True,
            flags_path=BAD,
            run_label="bad_x_r1",
        )
    assert tool_manager.call_args.kwargs["flags_path"] == BAD
    assert chroma.call_args.kwargs["collection_name"] == main_initialization.get_agent_collection_name(1, "bad_x_r1")


def run_command_line(*args):
    with (
        patch("sys.argv", ["plant", "simulate", *args]),
        patch.object(command_router, "PlantRunner") as runner,
        pytest.raises(SystemExit) as exit_info,
    ):
        command_router.main()
    return runner.return_value.run_simulation, exit_info.value.code


def test_new_options():
    run, code = run_command_line("--flags", str(BAD), "--run-name", "drought", "--repeat", "3", "--dry-run")
    assert code == 0
    assert run.call_args.kwargs["run_name"] == "drought"
    assert run.call_args.kwargs["repeat"] == 3
    assert run.call_args.kwargs["flags_path"] == BAD


def test_old_options_still_work():
    run, code = run_command_line("-c", "c.json", "-f", "f.json", "-a", "4", "-m", "concurrent", "-t", "9", "-sm", "-v")
    assert code == 0
    assert run.call_args.kwargs == {
        "config_path": Path("c.json"),
        "flags_path": Path("f.json"),
        "agent_id": 4,
        "duration": 9,
        "mode": "concurrent",
        "run_name": None,
        "repeat": 1,
    }


@pytest.mark.parametrize(
    "args",
    [("--repeat", "0"), ("--mode", "concurrent", "--repeat", "2"), ("--mode", "concurrent", "--run-name", "x")],
)
def test_bad_combinations_are_refused(args):
    run, code = run_command_line(*args)
    assert code == 2
    assert not run.called


# Simulated readings against the real rules

LIMITS = json.loads(Path("configs/plant.json").read_text(encoding="utf-8"))
DAY = datetime.fromisoformat("2025-04-04T12:00:00+01:00")
NIGHT = datetime.fromisoformat("2025-04-04T23:00:00+01:00")
RULED_FLAGS = ("th", "tl", "hh", "hl", "hs", "hd", "wl", "wh", "wat", "nwat", "dr", "fr", "lvpd", "hvpd", "or", "ll", "lmh", "vhl", "nlh")
# Pairs of flags that no single set of readings can satisfy: the first one is kept
EXCLUDING = [("hh", "hl"), ("hh", "hvpd"), ("hh", "hd"), ("th", "tl"), ("tl", "fr"), ("wat", "wl"), ("wl", "wh"), ("ll", "vhl")]


def daily_average():
    """Average readings of an uneventful day, which the live rules compare with."""
    days = []
    for hour in range(24):
        set_current_time(DAY.replace(hour=hour))
        days.append(generate_flag_based_sensor_data([]))
    return {name: sum(day[name] for day in days) / 24 for name in ("temperature", "humidity")}


def raised_flags(readings, *, time, dry_before=False):
    """Run the real checks on readings, either after dry soil or shortly after a watering."""
    average = daily_average()
    previous_soil = generate_flag_based_sensor_data(["wl"])["soil_moisture"] if dry_before else 50.0
    last_watered = time - timedelta(hours=12 if dry_before else 1)
    set_current_time(time)
    temperature, humidity, soil = readings["temperature"], readings["humidity"], readings["soil_moisture"]
    results = [
        check_temperature(temperature, LIMITS, logger),
        check_humidity(humidity, LIMITS, logger),
        check_humidity_spike(average["humidity"], humidity, logger),
        check_draft(temperature, average["temperature"], humidity, average["humidity"], logger, draft_active=False),
        check_soil_moisture(soil, previous_soil, LIMITS, last_watered, logger),
        check_light_levels(readings["light_level"]),
        check_compound_conditions(temperature, humidity, soil, logger),
    ]
    return {flag for result in results for flag in result.flags}


@pytest.mark.parametrize("flag", RULED_FLAGS)
def test_readings_raise_their_own_flag(flag):
    time = NIGHT if flag in {"nlh", "nwat"} else DAY
    set_current_time(time)
    readings = generate_flag_based_sensor_data([flag])
    # Watering is a rise, here from the dry soil it answers to; the night check names it differently
    raised = raised_flags(readings, time=time, dry_before=flag in {"wat", "nwat"})
    assert {"nwat": "wat"}.get(flag, flag) in raised


@pytest.mark.parametrize("hour", range(24))
def test_uneventful_readings_are_within_the_limits(hour):
    time = DAY.replace(hour=hour)
    set_current_time(time)
    assert not raised_flags(generate_flag_based_sensor_data(["huh"]), time=time) & {"th", "tl", "hh", "hl", "wl", "wh", "hs", "hd", "nlh"}


@pytest.mark.parametrize("path", [GOOD, BAD])
def test_every_entry_satisfies_the_flags_it_keeps(path):
    """All flags hold together, unless they exclude each other or belong to another time of day."""
    for entry in json.loads(path.read_text(encoding="utf-8")):
        flags = entry["flags"]
        time = datetime.fromisoformat(entry["flag_time"])
        set_current_time(time)
        readings = generate_flag_based_sensor_data(flags)
        _, kept = combine_flags(flags)
        raised = raised_flags(readings, time=DAY) | raised_flags(readings, time=NIGHT)
        # Watering depends on the reading before it, see test_readings_raise_their_own_flag
        assert set(kept) & (set(RULED_FLAGS) - {"wat", "nwat"}) <= raised, entry
        lost = set(flags) & set(FLAG_READINGS) - set(kept)
        assert lost <= {second for first, second in EXCLUDING if first in flags}, entry


@pytest.mark.parametrize(("first", "second"), EXCLUDING)
def test_excluding_flags_have_a_fixed_winner(first, second):
    assert combine_flags([first, second])[1] == [first]
    assert combine_flags([second, first])[1] == [first]


def test_readings_do_not_depend_on_the_order_of_the_flags():
    entries = [entry["flags"] for path in (GOOD, BAD) for entry in json.loads(path.read_text(encoding="utf-8"))]
    pairs = [list(pair) for pair in combinations(FLAG_READINGS, 2)]
    for flags in [*entries, *pairs]:
        assert len({str(combine_flags(list(order))) for order in permutations(flags)}) == 1


def test_the_shown_value_never_contradicts_its_sentence():
    conditions = {"temperature": 22.0, "humidity": 85.0}
    sentences = add_readings(["hvpd", "hh"], ["Water evaporates quickly.", "The humidity is high."], conditions)
    assert sentences == ["Water evaporates quickly.", "The humidity is high (humidity 85%)."]
