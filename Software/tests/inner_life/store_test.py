"""One life in one file: nothing lost, nothing half saved, nothing mixed up."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
import hashlib
import io
import signal
import sqlite3
import subprocess  # noqa: S404
import sys
import tarfile
import threading
import time
from typing import TYPE_CHECKING, Self

import numpy as np
import pytest

from src.inner_life import store as store_module
from src.inner_life.forgetting import Forgetting
from src.inner_life.ports import ServiceError
from src.inner_life.store import LocalEmbedder, SqliteStore, StoreError
from src.inner_life.types import Exchange, Known, LifeState, LightColor, Moment, MoodState, RecalledMemory, Sensor

from .fakes import AFRAID, NOON, make_memory, make_reading, make_situation

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from src.inner_life.ports import Embedder, LifeStore

MINUTE = timedelta(minutes=1)
TOKYO = timezone(timedelta(hours=9))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "life.sqlite"


@pytest.fixture
def life(path: Path) -> Iterator[SqliteStore]:
    with SqliteStore(path, "fern") as opened:
        yield opened


def make_moment(id_: str = "a", at: datetime = NOON) -> Moment:
    memory = make_memory()
    recalled = RecalledMemory(memory=memory, score=0.5, likeness=0.5, strength=1, reasons=("same need",))
    mood = MoodState(updated=at)
    situation = make_situation(time=at)
    return Moment(id=id_, time=at, situation=situation, recalled=(recalled,), mood_before=mood, mood_after=mood, feeling=AFRAID)


# ---------- readings ----------


def test_it_is_a_life_store(life: SqliteStore) -> None:
    store: LifeStore = life
    assert store.life_id == "fern"
    assert store.load_state() is None
    assert store.memories() == []
    assert store.moments() == []
    assert store.latest(NOON) is None


def test_readings_come_back_whole(life: SqliteStore) -> None:
    color = LightColor(red=1, green=2, blue=3, clear=6)
    reading = make_reading(humidity=None).model_copy(update={"boot": 2, "sequence": 7, "color": color, "received_at": NOON + MINUTE})
    assert life.add_reading(reading)
    assert life.latest(NOON) == reading
    assert life.latest(NOON - MINUTE) is None


def test_the_same_message_counts_once(life: SqliteStore) -> None:
    first = make_reading().model_copy(update={"boot": 1, "sequence": 1})
    assert life.add_reading(first)
    assert not life.add_reading(first)
    assert not life.add_reading(first.model_copy(update={"time": NOON + MINUTE}))  # sent again, other arrival time
    assert life.add_reading(first.model_copy(update={"sequence": 2}))  # same second, another message
    assert life.add_reading(first.model_copy(update={"boot": 2}))
    assert len(life.between(NOON, NOON)) == 3


@pytest.mark.parametrize("numbers", [{}, {"boot": 1}, {"sequence": 1}])
def test_without_numbers_the_time_decides(life: SqliteStore, numbers: dict[str, int]) -> None:
    reading = make_reading().model_copy(update=numbers)
    assert life.add_reading(reading)
    assert not life.add_reading(reading)
    assert not life.add_reading(make_reading(NOON.astimezone(TOKYO)))
    assert life.add_reading(make_reading(NOON + MINUTE).model_copy(update=numbers))


def test_late_readings_take_their_true_place(life: SqliteStore) -> None:
    for minutes in (0, 20, 10):
        life.add_reading(make_reading(NOON + minutes * MINUTE, temperature=minutes))
    assert [reading.values[Sensor.TEMPERATURE] for reading in life.between(NOON, NOON + 20 * MINUTE)] == [0, 10, 20]
    assert life.latest(NOON + 15 * MINUTE).values[Sensor.TEMPERATURE] == 10


def test_times_compare_across_timezones(life: SqliteStore) -> None:
    life.add_reading(make_reading(NOON.astimezone(TOKYO)))
    life.add_reading(make_reading(NOON + MINUTE))
    assert life.latest(NOON).time == NOON
    assert len(life.between(NOON.astimezone(TOKYO), (NOON + MINUTE).astimezone(TOKYO))) == 2
    assert life.latest(NOON).time.utcoffset() == timedelta(0)


def test_times_are_stored_as_utc(life: SqliteStore, path: Path) -> None:
    there = NOON.astimezone(TOKYO)
    life.save_moment(make_moment(at=there), LifeState.newborn(there), new_memories=[make_memory(time=there)])
    with sqlite3.connect(path) as raw:
        texts = [row[0] for table in ("moments", "state", "memories") for row in raw.execute(f"SELECT data FROM {table}")]
    assert len(texts) == 3
    assert not [text for text in texts if "+09:00" in text]


def test_a_time_without_timezone_is_refused(life: SqliteStore) -> None:
    with pytest.raises(ValueError, match="timezone"):
        life.latest(NOON.replace(tzinfo=None))


def test_value_at_takes_the_closest_usable_value(life: SqliteStore) -> None:
    life.add_reading(make_reading(NOON, temperature=20))
    life.add_reading(make_reading(NOON + 8 * MINUTE, temperature=None))
    life.add_reading(make_reading(NOON + 12 * MINUTE, temperature=25))
    assert life.value_at(Sensor.TEMPERATURE, NOON + 7 * MINUTE) == 25
    assert life.value_at(Sensor.TEMPERATURE, NOON + 5 * MINUTE) == 20
    assert life.value_at(Sensor.TEMPERATURE, NOON + 6 * MINUTE) == 20  # a tie goes to the earlier one
    assert life.value_at(Sensor.TEMPERATURE, NOON - 30 * MINUTE) == 20
    assert life.value_at(Sensor.TEMPERATURE, NOON - 31 * MINUTE) is None
    assert life.value_at(Sensor.TEMPERATURE, NOON + 13 * MINUTE, within_minutes=0.5) is None


def test_many_readings_are_searched_by_index(life: SqliteStore, path: Path) -> None:
    rows = [(store_module.to_micros(NOON + timedelta(seconds=10 * n)),) for n in range(200_000)]
    with sqlite3.connect(path) as raw:
        data = '{"values":{"temperature":20},"status":{}}'
        raw.executemany(f"INSERT INTO readings (time, received_at, data) VALUES (?1, ?1, '{data}')", rows)
    raw.close()
    started = time.perf_counter()
    for day in range(20):
        at = NOON + timedelta(days=day)
        assert life.latest(at).time == at
        assert life.value_at(Sensor.TEMPERATURE, at) == 20
        assert life.value_at(Sensor.HUMIDITY, at) is None
    assert time.perf_counter() - started < 0.5


# ---------- moments ----------


def test_a_moment_is_saved_with_its_state_and_memories(path: Path) -> None:
    state = LifeState.newborn(NOON).model_copy(update={"last_moment": "a", "event_times": {"quiet": NOON}})
    with SqliteStore(path, "fern") as life:
        life.save_moment(make_moment(), state, new_memories=[make_memory("m1"), make_memory("m2")])
        assert (life.memory_reads, life.memory_writes) == (0, 2)
    with SqliteStore(path, "fern") as life:
        assert life.load_state() == state
        assert life.moments() == [make_moment()]
        assert life.memories() == [make_memory("m1"), make_memory("m2")]
        assert (life.memory_reads, life.memory_writes) == (2, 0)


def test_moments_between_two_times(life: SqliteStore) -> None:
    for minutes, id_ in ((10, "b"), (0, "a"), (20, "c")):
        life.save_moment(make_moment(id_, NOON + minutes * MINUTE), LifeState.newborn(NOON))
    assert [moment.id for moment in life.moments()] == ["a", "b", "c"]
    assert [moment.id for moment in life.moments(NOON + 10 * MINUTE)] == ["b", "c"]
    assert [moment.id for moment in life.moments(end=NOON + 10 * MINUTE)] == ["a", "b"]


def test_only_the_strength_of_a_memory_can_change(life: SqliteStore) -> None:
    life.save_moment(make_moment(), LifeState.newborn(NOON), new_memories=[make_memory()])
    later = NOON + timedelta(days=2)
    changed = make_memory(strength=1.2, last_recalled=later, times_recalled=1)
    life.save_moment(make_moment("b"), LifeState.newborn(NOON), refreshed=[changed.model_copy(update={"story": "Rewritten."})])
    assert life.memories() == [changed]
    assert life.memory_writes == 1


def test_a_moment_that_fails_leaves_no_trace(life: SqliteStore) -> None:
    old = LifeState.newborn(NOON)
    life.save_moment(make_moment(), old, new_memories=[make_memory()])
    new = LifeState.newborn(NOON + MINUTE)
    with pytest.raises(StoreError, match="unknown"):
        life.save_moment(make_moment("b"), new, new_memories=[make_memory("m2")], refreshed=[make_memory("unknown")])
    with pytest.raises(StoreError):
        life.save_moment(make_moment("a"), new)
    with pytest.raises(StoreError):
        life.save_moment(make_moment("b"), new, new_memories=[make_memory()])
    assert life.load_state() == old
    assert [moment.id for moment in life.moments()] == ["a"]
    assert [memory.id for memory in life.memories()] == ["m1"]
    assert life.memory_writes == 1
    life.save_moment(make_moment("b"), new)  # and the store still works


CRASHING = """
import sys
from datetime import timedelta
from src.inner_life.store import SqliteStore
from src.inner_life.types import LifeState
from tests.inner_life.fakes import NOON, make_memory, make_reading
from tests.inner_life.store_test import make_moment
with SqliteStore(sys.argv[1], "fern") as life:
    n = len(life.moments())
    while True:
        n += 1
        now = NOON + timedelta(minutes=n)
        life.add_reading(make_reading(now))
        state = LifeState.newborn(now).model_copy(update={"last_moment": str(n)})
        life.save_moment(make_moment(str(n), now), state, new_memories=[make_memory(f"{n}-{k}") for k in range(20)])
        print(n, flush=True)
"""


def test_a_killed_process_loses_nothing(path: Path) -> None:
    """Kill a real process while it saves, several times over: every moment it reported is there, none is half there."""
    for _ in range(4):
        with subprocess.Popen([sys.executable, "-c", CRASHING, str(path)], stdout=subprocess.PIPE, text=True) as process:  # noqa: S603
            reported = [process.stdout.readline() for _ in range(5)]
            process.send_signal(signal.SIGKILL)
            reported += process.stdout.readlines()
        assert process.returncode == -signal.SIGKILL
        last = int([line for line in reported if line.endswith("\n")][-1])
        with SqliteStore(path, "fern") as life:
            saved = [int(moment.id) for moment in life.moments()]
            assert saved == list(range(1, len(saved) + 1))
            assert last <= len(saved) <= last + 1
            assert life.load_state().last_moment == str(saved[-1])
            assert {memory.id for memory in life.memories()} == {f"{n}-{k}" for n in saved for k in range(20)}
        with sqlite3.connect(path) as raw:
            assert raw.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        raw.close()


def test_an_unfinished_save_is_not_there(path: Path) -> None:
    """Die inside the transaction itself, after the first of its writes."""
    with SqliteStore(path, "fern") as life:
        life.save_moment(make_moment(), LifeState.newborn(NOON), new_memories=[make_memory()])
    code = (
        "import os, signal, sys\n"
        "from src.inner_life.store import SqliteStore\n"
        "from src.inner_life.types import LifeState\n"
        "from tests.inner_life.fakes import NOON, make_memory\n"
        "from tests.inner_life.store_test import make_moment\n"
        "def dying():\n"
        "    yield make_memory('m2')\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
        "SqliteStore(sys.argv[1], 'fern').save_moment(make_moment('b'), LifeState.newborn(NOON), new_memories=dying())\n"
    )
    assert subprocess.run([sys.executable, "-c", code, str(path)], check=False).returncode == -signal.SIGKILL  # noqa: S603
    with SqliteStore(path, "fern") as life:
        assert [moment.id for moment in life.moments()] == ["a"]
        assert [memory.id for memory in life.memories()] == ["m1"]


def test_threads_can_read_and_take_in_readings_while_moments_are_saved(life: SqliteStore) -> None:
    problems: list[Exception] = []
    done = threading.Event()

    def guarded(work: object) -> None:
        try:
            work()
        except Exception as error:  # noqa: BLE001
            problems.append(error)

    def take_in() -> None:
        for n in range(200):
            life.add_reading(make_reading(NOON + n * MINUTE))

    def look() -> None:
        while not done.is_set():
            life.latest(NOON + timedelta(days=1))
            state, moments = life.load_state(), life.moments()
            assert state is None or int(state.last_moment) <= len(moments)

    writers = [threading.Thread(target=guarded, args=(take_in,))]
    readers = [threading.Thread(target=guarded, args=(look,)) for _ in range(3)]
    for thread in (*writers, *readers):
        thread.start()
    for n in range(1, 51):
        state = LifeState.newborn(NOON).model_copy(update={"last_moment": str(n)})
        life.save_moment(make_moment(str(n), NOON + n * MINUTE), state, new_memories=[make_memory(str(n))])
    writers[0].join()
    done.set()
    for thread in readers:
        thread.join()
    assert problems == []
    assert len(life.between(NOON, NOON + timedelta(days=1))) == 200
    assert len(life.moments()) == 50


# ---------- the file ----------


def test_a_life_opens_only_as_itself(path: Path) -> None:
    SqliteStore(path, "fern").close()
    with pytest.raises(StoreError, match=r"'fern'.*'lab-7'"):
        SqliteStore(path, "lab-7")
    SqliteStore(path, "fern").close()


def test_a_newer_file_is_refused_untouched(path: Path) -> None:
    SqliteStore(path, "fern").close()
    with sqlite3.connect(path) as raw:
        raw.execute("PRAGMA user_version = 99")
    raw.close()
    before = path.read_bytes()
    with pytest.raises(StoreError, match="99"):
        SqliteStore(path, "fern")
    assert path.read_bytes() == before


def test_a_life_from_before_character_opens_as_it_was(path: Path) -> None:
    memory = make_memory()
    with SqliteStore(path, "fern") as store:
        store.save_moment(make_moment(), LifeState.newborn(NOON), new_memories=[memory])
    with sqlite3.connect(path) as raw:  # as version 1 wrote it
        raw.execute("ALTER TABLE memories DROP COLUMN pull")
        raw.execute("ALTER TABLE memories DROP COLUMN softened")
        raw.execute("UPDATE memories SET data = json_remove(data, '$.pull', '$.softened')")
        raw.execute("UPDATE state SET data = json_remove(data, '$.character', '$.last_night_step')")
        raw.execute("UPDATE moments SET data = json_remove(data, '$.traits', '$.character_steps')")
        raw.execute("DROP TABLE turns")
        raw.execute("PRAGMA user_version = 1")
    raw.close()
    with pytest.raises(StoreError, match="fern"):
        SqliteStore(path, "another")
    for _ in range(2):  # the second time nothing is left to do
        with SqliteStore(path, "fern") as store:
            assert store.memories() == [memory]
            assert store.load_state() == LifeState.newborn(NOON)
            assert store.moments() == [make_moment()]
    softer = memory.model_copy(update={"pull": 0.95, "softened": NOON})
    with SqliteStore(path, "fern") as store:
        store.save_moment(make_moment("later"), LifeState.newborn(NOON), refreshed=[softer])
        assert store.memories() == [softer]


def test_other_files_are_refused_untouched(tmp_path: Path) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("Water the fern on Tuesday. " * 100, encoding="utf-8")
    other = tmp_path / "other.sqlite"
    with sqlite3.connect(other) as raw:
        raw.execute("CREATE TABLE plants (id)")
    raw.close()
    for file in (text, other):
        before = file.read_bytes()
        with pytest.raises(StoreError, match="not a saved life"):
            SqliteStore(file, "fern")
        assert file.read_bytes() == before


def test_backup_is_a_whole_life(life: SqliteStore, tmp_path: Path) -> None:
    copy = tmp_path / "copies" / "monday.sqlite"
    life.add_reading(make_reading())
    life.save_moment(make_moment(), LifeState.newborn(NOON), new_memories=[make_memory()])
    life.backup(copy)
    life.save_moment(make_moment("b"), LifeState.newborn(NOON))
    with SqliteStore(copy, "fern") as opened:
        assert [moment.id for moment in opened.moments()] == ["a"]
        assert opened.memories() == [make_memory()]
        assert opened.latest(NOON) == make_reading()
    life.backup(copy)  # the next day's copy replaces it
    with SqliteStore(copy, "fern") as opened:
        assert len(opened.moments()) == 2


FACT = Known(text="they have a rash", learned=NOON)
GONE = Forgetting.of("Anna", (FACT,), (), lambda _start, _end: ())


def tell(life: SqliteStore) -> None:
    line = Exchange(time=NOON, speaker="person", who="Anna", text="I have a rash.")
    life.save_moment(make_moment(), LifeState(mood=MoodState(updated=NOON), talk=(line,)))


def is_told_on_disk(path: Path) -> bool:
    return any(b"rash" in file.read_bytes() for file in path.parent.glob(f"{path.name}*"))


def test_what_a_reader_keeps_in_the_log_goes_as_soon_as_it_can(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "BUSY_SECONDS", 0.05)
    with SqliteStore(path, "fern") as life:
        tell(life)
        reader = sqlite3.connect(path, isolation_level=None)
        reader.execute("BEGIN")
        reader.execute("SELECT data FROM state").fetchall()
        life.forget(GONE, LifeState(mood=MoodState(updated=NOON)))
        assert is_told_on_disk(path)  # the reader still needs the old pages
        assert not life.load_state().talk
        reader.close()
        life.save_state(LifeState(mood=MoodState(updated=NOON + MINUTE)))
        assert not is_told_on_disk(path)


def test_forgetting_waits_for_a_copy_that_is_being_made(path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "BUSY_SECONDS", 0.05)
    connect, is_copying = store_module._connect, threading.Event()

    class Slow(sqlite3.Connection):
        def backup(self, target: sqlite3.Connection, **_: object) -> None:
            self.execute("BEGIN")
            self.execute("SELECT data FROM state").fetchall()
            is_copying.set()
            time.sleep(0.5)
            self.execute("COMMIT")
            super().backup(target)

    with SqliteStore(path, "fern") as life:
        tell(life)
        slow = {"timeout": 0.05, "isolation_level": None, "check_same_thread": False, "factory": Slow}
        monkeypatch.setattr(store_module, "_connect", lambda of: sqlite3.connect(of, **slow) if of == path else connect(of))
        copying = threading.Thread(target=life.backup, args=(tmp_path / "copies" / "copy.sqlite",))
        copying.start()
        assert is_copying.wait(5)
        life.forget(GONE, LifeState(mood=MoodState(updated=NOON)))
        assert not is_told_on_disk(path)
        copying.join()


def test_backup_never_overwrites_something_else(life: SqliteStore, path: Path, tmp_path: Path) -> None:
    SqliteStore(tmp_path / "cactus.sqlite", "cactus").close()
    for target in (path, tmp_path / "cactus.sqlite"):
        with pytest.raises(StoreError):
            life.backup(target)
    SqliteStore(tmp_path / "cactus.sqlite", "cactus").close()


def test_closing_twice_is_fine(path: Path) -> None:
    life = SqliteStore(path, "fern")
    life.close()
    life.close()


# ---------- text similarity ----------


class CountingEmbedder(LocalEmbedder):
    """Skips the model, and keeps what the model would have been asked."""

    def __init__(self, cache_dir: Path, **limits: int) -> None:
        super().__init__(cache_dir, **limits)
        self.asked: list[str] = []

    def _vectors(self, texts: Sequence[str]) -> np.ndarray:
        self.asked += texts
        return np.array([[len(text), 0.0] for text in texts], dtype=np.float32)


def test_known_texts_are_not_embedded_again(tmp_path: Path) -> None:
    embedder = CountingEmbedder(tmp_path)
    assert embedder.embed(["a", "bb", "a"]) == [[1, 0], [2, 0], [1, 0]]
    assert embedder.embed(["bb", "ccc"]) == [[2, 0], [3, 0]]
    assert embedder.asked == ["a", "bb", "ccc"]
    assert embedder.embed([]) == []


def test_the_cache_has_a_limit(tmp_path: Path) -> None:
    embedder = CountingEmbedder(tmp_path, cache_limit=2)
    assert embedder.embed(["a", "bb", "ccc"]) == [[1, 0], [2, 0], [3, 0]]  # more than fits is still answered
    embedder.embed(["bb"])
    embedder.embed(["dddd"])  # pushes out ccc, the one not used for longest
    embedder.asked.clear()
    embedder.embed(["bb", "dddd"])
    assert embedder.asked == []
    embedder.embed(["ccc"])
    assert embedder.asked == ["ccc"]


class FakeDownload:
    """Stands in for `requests.get`."""

    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls = 0

    def __call__(self, url: str, **_: object) -> Self:
        assert url.startswith("https://")
        self.calls += 1
        return self

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, _: int) -> list[bytes]:
        return [self.content]


def make_archive(files: dict[str, bytes]) -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return packed.getvalue()


def use_download(monkeypatch: pytest.MonkeyPatch, content: bytes, *, sha256: str | None = None) -> FakeDownload:
    download = FakeDownload(content)
    monkeypatch.setattr(store_module.requests, "get", download)
    monkeypatch.setattr(store_module, "ARCHIVE_SHA256", sha256 or hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(store_module, "MODEL_FILES", {name: hashlib.sha256(name.encode()).hexdigest() for name in store_module.MODEL_FILES})
    return download


def test_only_the_expected_files_are_unpacked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = {f"onnx/{name}": name.encode() for name in store_module.MODEL_FILES}
    download = use_download(monkeypatch, make_archive({**good, "../escaped": b"x", "onnx/extra.py": b"x"}))
    embedder: Embedder = LocalEmbedder(tmp_path / "models")
    with pytest.raises(ServiceError):  # the files are there, but they are no model
        embedder.embed(["a"])
    assert {file.name for file in tmp_path.rglob("*") if file.is_file()} == set(store_module.MODEL_FILES)
    with pytest.raises(ServiceError):
        LocalEmbedder(tmp_path / "models").embed(["a"])
    assert download.calls == 1  # files that are already there and correct are not fetched again


def test_an_archive_with_another_hash_is_not_unpacked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_download(monkeypatch, make_archive({f"onnx/{name}": name.encode() for name in store_module.MODEL_FILES}), sha256="0" * 64)
    with pytest.raises(ServiceError, match="hash"):
        LocalEmbedder(tmp_path).embed(["a"])
    assert not [file for file in tmp_path.rglob("*") if file.is_file()]


def test_a_failed_download_is_not_tried_at_every_moment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def offline(*_: object, **__: object) -> None:
        calls.append(1)
        msg = "no internet"
        raise store_module.requests.ConnectionError(msg)

    monkeypatch.setattr(store_module.requests, "get", offline)
    embedder = LocalEmbedder(tmp_path)
    for _ in range(3):
        with pytest.raises(ServiceError, match="no internet"):
            embedder.embed(["a"])
    assert len(calls) == 1
    monkeypatch.setattr(store_module, "RETRY_SECONDS", 0)
    with pytest.raises(ServiceError):
        embedder.embed(["a"])
    assert len(calls) == 2


def test_the_store_loads_no_heavy_packages() -> None:
    code = "import sys, src.inner_life.store, src.inner_life.recall; print({'chromadb', 'torch', 'onnxruntime'} & set(sys.modules))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.strip() == "set()"


def test_times_are_exact_to_the_microsecond() -> None:
    at = datetime(2025, 6, 1, 10, 0, 0, 123457, tzinfo=UTC)
    assert store_module.from_micros(store_module.to_micros(at)) == at


def test_the_model_is_loaded_ahead_and_nobody_waits_for_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    may_finish = threading.Event()
    monkeypatch.setattr(LocalEmbedder, "_loaded", lambda _: may_finish.wait(5))
    embedder = LocalEmbedder(tmp_path)
    thread = embedder.load_ahead()
    with pytest.raises(ServiceError, match="still being loaded"):
        embedder.embed(["a"])
    may_finish.set()
    thread.join(5)
    monkeypatch.setattr(LocalEmbedder, "_vectors", lambda _, texts: np.ones((len(texts), 384)))
    assert len(embedder.embed(["a"])) == 1


def test_a_model_that_cannot_be_loaded_ahead_stops_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: Path) -> None:
        raise TimeoutError

    monkeypatch.setattr("src.inner_life.store._download_model", fail)
    embedder = LocalEmbedder(tmp_path)
    embedder.load_ahead().join(5)
    with pytest.raises(ServiceError, match="unavailable"):
        embedder.embed(["a"])
