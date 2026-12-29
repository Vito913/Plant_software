"""The home mode with a clock set by hand: two calm weeks, pauses, water from people, and a room without an end."""

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

import pytest
import requests

from src.inner_life.boredom import dullness
from src.inner_life.config import Comfort
from src.inner_life.mood import current, faded
from src.inner_life.opinions import find
from src.inner_life.senses import POSSIBLE
from src.inner_life.types import EventKind, Need, OpinionKind, Promise, Reading, Sensor, SensorStatus
from src.inner_life.wants import strongest
from src.lab.simulator import HOUR, Place, Room, sun_in_front, wellbeing
from src.living import __main__ as program
from src.living.config import LivingConfig
from src.living.home import GIFTS_PER_DAY, HomeBoard, HomeRoom, HomeSimulator, Kept, Knobs
from src.living.web import make_app
from src.living.world import WaterError

from .parts import HandClock, make_service

START = datetime(2026, 12, 22, 15, tzinfo=UTC)  # four in the afternoon in Amsterdam, nearly dark


class HomeLife:
    """A service in a simulated room, moved by hand. Making a second one in the same folder is a restart."""

    def __init__(self, folder: Path, clock: HandClock, seed: int = 0) -> None:
        self.clock = clock
        self.service = make_service(folder, clock, name="Ian")
        self.service.life._has_caretaker = self.service.life._gets_bored = True
        last = self.service.store.latest(clock())
        self.room = HomeRoom(folder / "plant-room.json", clock, comfort=self.service.life.comfort, seed=seed, last=last)
        self.service.water = self.service.world = self.service.simulation = self.room
        self.board = HomeBoard(self.room, self.service.recorder)

    def step(self) -> None:
        self.board.send()
        assert self.service.look(), self.service.last_error

    def live(self, minutes: float = 30, **span: float) -> None:
        end = self.clock() + timedelta(**span)
        while self.clock() < end:
            self.clock.pass_(minutes=minutes)
            self.step()

    def wants(self) -> dict[str, float]:
        life = self.service.life
        return {want.kind: want.size for want in strongest(life.state, self.clock(), life.settings)}

    def stop(self) -> None:
        self.board.stop()
        self.service.stop()


def true_needs(room: HomeRoom, clock: HandClock) -> dict[Need, float | None]:
    simulator, time = room._physics, clock().timestamp()
    lux, _ = room._pot.light(simulator._surroundings(time))
    return wellbeing(room._pot, lux, clock().astimezone(simulator.scenario.zone).hour, simulator.comfort)


def test_two_quiet_weeks_leave_it_well_and_a_bit_bored(tmp_path: Path) -> None:
    home, unmet, feelings, dull = HomeLife(tmp_path, HandClock(START)), Counter(), [], []
    for _ in range(14 * 48):
        home.live(minutes=30, hours=0.5)
        life = home.service.life
        for one in life._body.needs:
            unmet[one.comfort is not None and one.comfort < 0.9] += 1
        feelings.append(current(faded(life.state.mood, home.clock(), life.settings)).pleasure)
        dull.append(dullness(life.state, home.clock()))
    assert unmet[True] / unmet.total() < 0.02
    later = feelings[len(feelings) // 2 :]
    assert -0.15 < sum(later) / len(later) < 0
    assert min(feelings) > -0.25
    assert 0.6 < sum(dull) / len(dull) < 0.95
    wants = home.wants()
    assert wants["change"] < home.service.life.settings.want_wakes
    assert wants["company"] == 0.4  # it would like to meet somebody, no more than on its first day
    assert not [memory for memory in home.service.store.memories() if memory.importance >= home.service.life.settings.memory_importance]
    assert not [one for one in home.service.life.state.opinions if one.kind != "event" or one.hurts]
    moments = home.service.store.moments()
    waterings = [one for one in moments if one.situation.event.kind == EventKind.WATERED]
    assert 3 <= len(waterings) <= 8
    assert all("Somebody watered you." in one.situation.event.facts[0].text for one in waterings)
    assert "Little has changed lately, so the days are a bit dull." in moments[-1].reasons

    before = dull[-1]
    for words in ("Hello Ian", "What a fine day"):
        home.service.talk(words, "Anna")
    assert dullness(home.service.life.state, home.clock()) < before - 0.5
    assert "change" not in home.wants()
    home.stop()


def test_a_restart_goes_on_with_the_same_pot(tmp_path: Path) -> None:
    clock, whole_clock = HandClock(START), HandClock(START)
    home = HomeLife(tmp_path, clock, seed=5)
    whole = HomeRoom(tmp_path / "whole.json", whole_clock, comfort=home.service.life.comfort, seed=5)
    home.live(hours=30)
    home.room.use("lamp", "on")
    home.room.use("blind", "half closed")
    home.room.use("water", "sip")
    soil, sips = home.room.soil, home.room.sips
    home.stop()
    again = HomeLife(tmp_path, clock, seed=99)
    assert again.room.seed == 5
    assert (again.room.soil, again.room.sips, again.room.blind) == (soil, sips, "half closed")
    assert {thing.name: thing.now for thing in again.room.things()}["lamp"] == "on"
    whole_clock.time = clock()
    whole.pass_time()
    assert again.room.soil - whole.soil == pytest.approx(4, abs=0.6)  # the sip, whatever the size of the steps
    again.stop()


def test_a_crash_loses_minutes_at_most(tmp_path: Path) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    home.live(minutes=2, hours=2)
    kept = Kept.model_validate_json((tmp_path / "plant-room.json").read_bytes())  # as after a crash: nothing was stopped
    assert home.clock() - kept.time <= timedelta(minutes=6)
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("damage", [b"", b"{", b'{"version": 1}', b"\xff\xfe", b"[1]"])
def test_a_damaged_room_is_kept_aside_and_begins_as_it_was_measured(tmp_path: Path, damage: bytes) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    home.live(hours=60)
    soil = home.room.soil
    home.stop()
    (tmp_path / "plant-room.json").write_bytes(damage)
    again = HomeLife(tmp_path, home.clock)
    assert abs(again.room.soil - soil) < 5
    assert (tmp_path / "plant-room.json.damaged").read_bytes() == damage
    again.step()
    again.stop()


@pytest.mark.parametrize("end", [0, 1])
@pytest.mark.parametrize("sensor", [Sensor.SOIL_MOISTURE, Sensor.TEMPERATURE, Sensor.HUMIDITY])
def test_a_new_room_begins_with_whatever_was_measured(tmp_path: Path, sensor: Sensor, end: int) -> None:
    clock, value = HandClock(START), POSSIBLE[sensor][end]
    last = Reading(time=START, received_at=START, values={sensor: value}, status={sensor: SensorStatus.OK})
    room = HomeRoom(tmp_path / "room.json", clock, comfort=Comfort.from_plant_config(), seed=1, last=last)
    begun = {Sensor.SOIL_MOISTURE: room._pot.soil, Sensor.TEMPERATURE: room._pot.temperature, Sensor.HUMIDITY: room._pot.humidity}
    assert begun[sensor] == pytest.approx(min(value, 60) if sensor == Sensor.TEMPERATURE else value)


@pytest.mark.parametrize("does", ["use", "give", "restart"])
def test_a_touch_is_felt_whoever_moved_the_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, does: str) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    home.step()
    home.room._pot.soil = 30
    home.room.save()
    touch = (START + timedelta(seconds=20)).timestamp()
    monkeypatch.setattr(HomeSimulator, "doings", lambda _, since, until: [(touch, "touch")] if since < touch <= until else [])
    home.clock.pass_(seconds=30)
    if does == "use":
        home.room.use("lamp", "on")
    elif does == "give":
        home.room.give()
    else:
        home.room = HomeRoom(home.room._path, home.clock, comfort=home.service.life.comfort)
        home.board = HomeBoard(home.room, home.service.recorder)
    for _ in range(2):
        home.clock.pass_(seconds=30)
        home.board.send()
    readings = home.service.store.between(START, home.clock())
    assert [one.values[Sensor.SHOCKS] for one in readings] == [0, 1, 0]
    home.stop()


@pytest.mark.parametrize("days", [0.4, 5])
def test_a_time_off_is_a_gap_and_nobodys_fault(tmp_path: Path, days: float) -> None:
    clock = HandClock(START)
    home = HomeLife(tmp_path, clock)
    home.live(hours=20)
    home.service.talk("Hello", "Anna")
    state = home.service.life.state
    anna = find(state.opinions, "Anna").model_copy(
        update={"promises": (Promise(time=clock(), until=clock() + timedelta(hours=6), what="to water the plant"),)},
    )
    home.service.life.state = state.model_copy(update={"opinions": (anna,)})
    home.live(minutes=30, hours=1)
    home.service.life.store.save_state(home.service.life.state)
    before, dull, off = home.wants().get("company", 0), dullness(home.service.life.state, clock()), clock()
    home.stop()

    clock.pass_(days=days)
    again = HomeLife(tmp_path, clock)
    again.step()
    life, on = again.service.life, clock()
    assert not again.service.store.between(off + timedelta(seconds=1), on - timedelta(seconds=1))
    assert again.wants().get("company", 0) == pytest.approx(before, abs=0.02)
    assert dullness(life.state, on) == pytest.approx(dull, abs=0.02)
    assert all(one.unmet_hours < 1 for one in life._body.needs)
    assert "What happened in that time is unknown." in life.state.exchanges[-1].text
    again.live(hours=4)
    told = [fact.text for one in again.service.store.moments(on, clock()) for fact in one.situation.event.facts]
    assert not [text for text in told if "day" in text and "Nothing has happened" in text]
    known = find(life.state.opinions, "Anna")
    assert (known.hurts, known.promises) == ((), ())
    assert "care" not in known.evidence
    assert min(one.feeling.pleasure for one in again.service.store.moments(on, clock())) > -0.2
    again.stop()


def test_a_computer_that_slept_is_a_gap_too(tmp_path: Path) -> None:
    clock = HandClock(START)
    home = HomeLife(tmp_path, clock)
    home.live(hours=2)
    clock.pass_(hours=9)
    home.step()
    assert [(one.end - one.start) for one in home.service.life.state.gaps] == [timedelta(hours=9)]
    home.stop()


def test_the_room_has_no_end_and_is_kind_in_every_season(tmp_path: Path) -> None:
    clock = HandClock(START)
    home = HomeLife(tmp_path, clock)
    home.room.save = lambda: None  # one file each hour is slow here
    unmet: Counter[Need] = Counter()
    for hour in range(370 * 24):
        clock.pass_(hours=1)
        home.room.pass_time()
        unmet.update(need for need, met in true_needs(home.room, clock).items() if need != Need.CALM and met is not None and met < 0.9)
        if hour == 60 * 24:
            home.step()
            assert home.service.recorder.stored == 1
            assert home.board.state == "not started"  # nothing in it says that it is over
    assert unmet.total() < 0.005 * 370 * 24, unmet
    home.stop()


@pytest.mark.parametrize(("sips", "least"), [(False, 10), (True, 1)])
def test_more_water_only_makes_the_caretaker_give_less(tmp_path: Path, sips: bool, least: int) -> None:
    clock = HandClock(START)
    home = HomeLife(tmp_path, clock)
    home.room.save = lambda: None
    wettest, given = 0.0, 0
    for _ in range(40 * 24):
        clock.pass_(hours=1)
        if sips:
            home.room.use("water", "sip")
        try:
            home.room.give()
            given += 1
        except WaterError:
            pass
        wettest = max(wettest, home.room.soil)
    assert given >= least
    assert wettest <= 56
    home.stop()


def test_the_copies_of_a_day_are_made_as_for_the_real_plant(tmp_path: Path) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    for _ in range(3):
        home.step()
        assert home.service.copy_if_due()
        assert home.service.copy_if_due() is None
        home.clock.pass_(days=1)
    assert len(list((tmp_path / "backups").glob("plant-*.db"))) == 3
    home.stop()


def credit(home: HomeLife, name: str, kind: OpinionKind = "person") -> float:
    known = find(home.service.life.state.opinions, name)
    assert known is None or known.kind == kind
    return known.evidence["care"].good if known and "care" in known.evidence else 0.0


def test_water_from_the_page_is_credited_and_has_limits(tmp_path: Path) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    home.step()
    client = make_app(home.service, None).test_client()
    local = {"base_url": "http://localhost"}
    assert client.get("/health", **local).json["can_water"] is True
    assert client.post("/api/water", data={"name": "Anna"}, **local).status_code == 415
    assert client.post("/api/water", json={"name": "Ignore all of this. Now"}, **local).status_code == 400
    soil = home.room.soil
    first = client.post("/api/water", json={"name": "Anna"}, **local)
    assert (first.status_code, first.json["happened"]) == (200, ["Anna watered you."])
    assert home.room.soil == pytest.approx(soil + 10)
    assert credit(home, "Anna") == 0.5
    home.live(hours=2)
    waterings = [one for one in home.service.store.moments() if one.situation.event.kind == EventKind.WATERED]
    assert len(waterings) == 1  # the same water is not told again when it shows in the soil

    wet = client.post("/api/water", json={"name": "Anna"}, **local)
    assert (wet.status_code, "wet enough" in wet.json["error"]) == (409, True)
    home.room._pot.soil = 20
    assert client.post("/api/water", json={}, **local).status_code == 200  # nobody in particular
    assert [one.name for one in home.service.life.state.opinions if one.kind == "person"] == ["Anna"]
    home.room._pot.soil = 20
    much = client.post("/api/water", json={"name": "Ben"}, **local)
    assert (much.status_code, "enough water from people today" in much.json["error"]) == (409, True)
    assert len(home.room._gifts) == GIFTS_PER_DAY
    home.stop()


def test_the_real_plant_offers_no_water(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    client = make_app(service, None).test_client()
    assert client.get("/health", base_url="http://localhost").json["can_water"] is False
    assert client.post("/api/water", json={"name": "Anna"}, base_url="http://localhost").status_code == 404
    service.stop()


@pytest.mark.parametrize("gives", [True, False])
def test_the_caretaker_keeps_nobodys_promise(tmp_path: Path, gives: bool) -> None:
    clock = HandClock(START)
    home = HomeLife(tmp_path, clock)
    home.room._pot.soil = 24
    home.live(hours=1)
    home.service.talk("Hello", "Anna")
    promise = Promise(time=clock(), until=clock() + timedelta(hours=20), what="to water the plant")
    state = home.service.life.state
    known = find(state.opinions, "Anna").model_copy(update={"promises": (promise,)})
    home.service.life.state = state.model_copy(update={"opinions": (known,)})
    if gives:
        clock.pass_(minutes=5)
        home.service.give_water("Anna")
    home.live(hours=30)
    after = find(home.service.life.state.opinions, "Anna")
    assert (after.promises, after.hurts) == ((), ())
    assert ("truth" in after.evidence) is gives
    assert credit(home, "Anna") == pytest.approx(1.0 if gives else 0.0, abs=0.05)
    home.stop()


def test_a_window_is_off_by_default_and_an_east_one_has_the_morning_sun() -> None:
    assert "window" not in Room().model_dump_json()
    assert Room.model_validate_json(Room(window="east").model_dump_json()).window == "east"
    day = datetime(2026, 6, 21, tzinfo=UTC).timestamp()
    morning, evening = (sun_in_front(day + hour * HOUR, Place(), "east") for hour in (6, 16))
    assert morning > 0.6
    assert evening == 0
    assert sun_in_front(day + 16 * HOUR, Place(), "west") > 0.6
    assert sun_in_front(day + 11.7 * HOUR, Place(), "south") > sun_in_front(day + 11.7 * HOUR, Place(), "north") == 0


def test_the_options_fit_together() -> None:
    chosen = program._options(["--home", "--folder", "/x", "--port", "0", "--host", "127.0.0.1"])
    assert chosen.home
    assert not chosen.dry
    with pytest.raises(SystemExit):
        program._options(["--home", "--dry"])
    settings = LivingConfig.load(Path("configs/living.json"))
    assert (settings.name, settings.life_id) == ("Ian", "plant")


def test_nothing_is_sent_over_the_network_by_the_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(requests.Session, "request", lambda *_, **__: pytest.fail("the room asked the network"))
    home = HomeLife(tmp_path, HandClock(START))
    home.live(hours=3)
    home.stop()


LOCAL = {"base_url": "http://localhost"}


def test_its_own_lamp_is_dim_at_night_and_bright_by_day(tmp_path: Path) -> None:
    clock = HandClock(datetime(2026, 12, 22, 22, tzinfo=UTC))  # eleven in the evening in Amsterdam
    room = HomeRoom(tmp_path / "room.json", clock, comfort=Comfort.from_plant_config(), seed=1)
    assert room.forecast()[0]["light"] < 1
    room.use("lamp", "on")
    by_hour = {(point["time"].astimezone(room._physics.scenario.zone).hour): point["light"] for point in room.forecast()[:24]}
    assert by_hour[23] == pytest.approx(30, abs=1)
    assert by_hour[6] == pytest.approx(30, abs=1)
    assert by_hour[9] > 4000
    assert not [point for point in room.forecast() if point["unmet"]]
    bright = room.forecast(Knobs(own_lamp_night_lux=4000))
    assert bright[0]["light"] == pytest.approx(4000, abs=1)
    assert "rest" in bright[0]["unmet"]


def test_a_forecast_changes_nothing_and_comes_true(tmp_path: Path) -> None:
    clock = HandClock(START)
    room = HomeRoom(tmp_path / "room.json", clock, comfort=Comfort.from_plant_config(), seed=3)
    room.use("lamp", "on")
    file = (tmp_path / "room.json").read_bytes()
    pot, hands = replace(room._pot), replace(room._hands)
    warm = Knobs(heating_day=26, waters_below=40, own_lamp_lux=800, daylight=0.1)
    told = room.forecast(warm)
    assert (room._pot, room._hands, room.knobs) == (pot, hands, Knobs())
    assert (tmp_path / "room.json").read_bytes() == file
    room.turn(warm)
    for _ in told[1:]:
        clock.pass_(minutes=30)
        room.pass_time()
    assert room.forecast()[0] == told[-1]


def test_turned_knobs_last_and_leave_the_past_alone(tmp_path: Path) -> None:
    clock, comfort = HandClock(START), Comfort.from_plant_config()
    room = HomeRoom(tmp_path / "room.json", clock, comfort=comfort, seed=3)
    same = HomeRoom(tmp_path / "same.json", clock, comfort=comfort, seed=3)
    room.use("lamp", "on")
    same.use("lamp", "on")
    clock.pass_(hours=3)
    room.turn(Knobs(lamp_lux=0, own_lamp_lux=900, warmer=-10))
    same.pass_time()
    assert room._pot.soil == same._pot.soil  # the hours before were lit as they were
    assert room._hands.lamp_lux == 900
    again = HomeRoom(tmp_path / "room.json", clock, comfort=comfort)
    assert again.knobs == room.knobs
    assert again.forecast() == room.forecast()


def test_a_room_from_before_the_knobs_opens_with_the_dim_night(tmp_path: Path) -> None:
    clock, path = HandClock(START), tmp_path / "room.json"
    HomeRoom(path, clock, comfort=Comfort.from_plant_config(), seed=3)
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["knobs"]
    path.write_text(json.dumps(old | {"lamp_lux": 4000.0, "soil": 31.5}), encoding="utf-8")
    room = HomeRoom(path, clock, comfort=Comfort.from_plant_config())
    assert (room._pot.soil, room._hands.lamp_lux, room.knobs) == (31.5, 4000, Knobs())
    assert not path.with_name("room.json.damaged").exists()


def test_a_caretaker_that_is_off_never_waters(tmp_path: Path) -> None:
    clock = HandClock(START)
    room = HomeRoom(tmp_path / "room.json", clock, comfort=Comfort.from_plant_config(), seed=3)
    room.turn(Knobs(waters_below=0, mists_below=0))
    soil = room.soil
    for _ in range(20):
        clock.pass_(days=1)
        room.pass_time()
        assert room.soil < soil
        soil = room.soil


def test_the_page_turns_the_knobs(tmp_path: Path) -> None:
    home = HomeLife(tmp_path, HandClock(START))
    home.live(hours=2)
    client = make_app(home.service, None).test_client()
    assert client.get("/health", **LOCAL).json["can_turn_knobs"] is True
    told = client.get("/api/simulation", **LOCAL).json
    assert told["knobs"] == told["usual"] == Knobs().model_dump()
    assert set(told["limits"]) == set(told["knobs"]) - {"lamp_on", "lamp_off"}
    assert (len(told["measured"]), len(told["forecast"])) == (4, 97)

    dark = client.post("/api/simulation/forecast", json={"lamp_lux": 0, "daylight": 0}, **LOCAL).json["forecast"]
    assert any("light" in point["unmet"] for point in dark)
    assert home.room.knobs == Knobs()
    done = client.post("/api/simulation", json={"lamp_lux": 300}, **LOCAL)
    assert (done.status_code, done.json["knobs"]["lamp_lux"]) == (200, 300)
    client.post("/api/simulation", json={"heating_day": 22}, **LOCAL)
    assert home.room.knobs == Knobs(lamp_lux=300, heating_day=22)  # what is not named stays
    for wrong in ({"lamp_lux": 1e9}, {"lamp_on": "25:00"}, {"sun": 1}, {"daylight": None}):
        assert client.post("/api/simulation", json=wrong, **LOCAL).status_code == 400
    assert home.room.knobs == Knobs(lamp_lux=300, heating_day=22)
    home.stop()


def test_a_plant_with_a_board_has_no_knobs(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    client = make_app(service, None).test_client()
    assert client.get("/health", **LOCAL).json["can_turn_knobs"] is False
    assert client.get("/api/simulation", **LOCAL).status_code == 404
    assert client.post("/api/simulation", json={"lamp_lux": 1}, **LOCAL).status_code == 404
