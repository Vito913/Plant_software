"""One life in one SQLite file, and the small local model that compares texts."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Final, NamedTuple, Self

import numpy as np
from pydantic_core import to_json
import requests

from .ports import ServiceError
from .types import LifeState, Memory, Moment, OwnTurn, Reading

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from .forgetting import Forgetting
    from .types import Sensor, Shape

logger = logging.getLogger("living.store")

SCHEMA_VERSION: Final = 3
BUSY_SECONDS: Final = 30
EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
MICROSECOND: Final = timedelta(microseconds=1)

TURNS: Final = "CREATE TABLE turns (id TEXT PRIMARY KEY, time INTEGER NOT NULL, data TEXT NOT NULL)"

# Times are whole microseconds since 1970, UTC. `data` is JSON.
# The changing part of a memory has its own columns, so that its facts, feelings and story are never written again.
SCHEMA: Final = (
    "CREATE TABLE life (id TEXT NOT NULL)",
    """CREATE TABLE readings (
        id INTEGER PRIMARY KEY, time INTEGER NOT NULL, received_at INTEGER NOT NULL, boot INTEGER, sequence INTEGER, data TEXT NOT NULL
    )""",
    "CREATE INDEX readings_time ON readings (time)",
    "CREATE UNIQUE INDEX readings_message ON readings (boot, sequence) WHERE boot IS NOT NULL AND sequence IS NOT NULL",
    "CREATE TABLE moments (id TEXT PRIMARY KEY, time INTEGER NOT NULL, data TEXT NOT NULL)",
    "CREATE INDEX moments_time ON moments (time)",
    "CREATE TABLE state (one INTEGER PRIMARY KEY CHECK (one = 1), data TEXT NOT NULL)",
    """CREATE TABLE memories (
        id TEXT PRIMARY KEY, time INTEGER NOT NULL, strength REAL NOT NULL, last_recalled INTEGER NOT NULL,
        times_recalled INTEGER NOT NULL, data TEXT NOT NULL, pull REAL NOT NULL DEFAULT 1, softened INTEGER
    )""",
    TURNS,
)
# What a file of an older version still needs, by the version that it has
UPGRADES: Final = {
    1: ("ALTER TABLE memories ADD COLUMN pull REAL NOT NULL DEFAULT 1", "ALTER TABLE memories ADD COLUMN softened INTEGER"),
    2: (TURNS,),
}


class StoreError(Exception):
    """A life could not be opened, saved or copied."""


def to_micros(moment: datetime) -> int:
    """Return a time as microseconds since 1970. A time without a timezone is refused."""
    if moment.utcoffset() is None:
        msg = f"{moment} has no timezone"
        raise ValueError(msg)
    return (moment.astimezone(UTC) - EPOCH) // MICROSECOND


def from_micros(micros: int) -> datetime:
    """Return the time that `to_micros` was given, in UTC."""
    return EPOCH + micros * MICROSECOND


class Tally(NamedTuple):
    """What was done since the life began: `heard` and `answered` are messages, `acts` what it did in its own time."""

    since: datetime | None
    heard: int
    answered: int
    memories: int
    turns: int
    acts: dict[str, int]


class SqliteStore:
    """One life on disk; see `ports.LifeStore`.

    Any thread may use it. Reading has its own connection, so it never waits for a moment that is being saved.
    """

    def __init__(self, path: Path | str, life_id: str) -> None:
        """Open a life, or start one when there is no file yet.

        Args:
            path: The file of this life
            life_id: Name of the life; a file of another life is refused

        Raises:
            StoreError: The file belongs to another life, is newer than this code, or is not a life at all
        """
        self.life_id = life_id
        self.path = Path(path).absolute()
        self.memory_reads = 0
        self.memory_writes = 0
        self._write_lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._copy_lock = threading.Lock()  # a copy reads for as long as it takes, and what it reads stays in the log
        self._has_leftovers = False  # forgotten texts are still in the log beside the file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = _connect(self.path)
        self._writer.execute("PRAGMA secure_delete = ON")  # so that what is forgotten is not left in unused parts of the file
        try:
            self._prepare()
            self._reader = _connect(self.path)
        except BaseException:
            self._writer.close()
            raise

    def _prepare(self) -> None:
        """Check whose life this is before anything is written, then make the tables of a new one."""
        if _life_in(self._writer, self.path) is None:
            with self._transaction():
                if _life_in(self._writer, self.path) is None:  # another process may just have made it
                    for statement in SCHEMA:
                        self._writer.execute(statement)
                    self._writer.execute("INSERT INTO life VALUES (?)", (self.life_id,))
                    self._writer.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        if (found := _life_in(self._writer, self.path)) != self.life_id:
            msg = f"{self.path} is the life of {found!r}, not of {self.life_id!r}"
            raise StoreError(msg)
        if _version(self._writer) < SCHEMA_VERSION:
            self._upgrade()
        self._writer.execute("PRAGMA journal_mode = WAL")

    def _upgrade(self) -> None:
        """Bring a file of an older version up to date, all of it or nothing."""
        with self._transaction():
            for version in range(_version(self._writer), SCHEMA_VERSION):  # read again: another process may just have done it
                for statement in UPGRADES[version]:
                    self._writer.execute(statement)
            self._writer.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def __enter__(self) -> Self:
        """Return the open store."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the file."""
        self.close()

    def close(self) -> None:
        """Close the file. The store cannot be used afterwards."""
        with self._write_lock, self._read_lock:
            self._reader.close()
            self._writer.close()

    def backup(self, path: Path | str) -> None:
        """Copy the whole life to another file while it goes on. Replaces an older copy only when the new one is complete.

        Raises:
            StoreError: The target is this file or holds something else than a copy of this life, or copying failed
        """
        target = Path(path).absolute()
        if target.exists():
            if target.samefile(self.path):
                msg = f"{target} is the life itself"
                raise StoreError(msg)
            with closing(_connect(target)) as old:
                if (found := _life_in(old, target)) != self.life_id:
                    msg = f"{target} holds {found!r}, not a copy of {self.life_id!r}"
                    raise StoreError(msg)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        partial.unlink(missing_ok=True)
        try:
            with self._copy_lock, closing(_connect(self.path)) as source, closing(_connect(partial)) as copy:
                source.backup(copy)
            partial.replace(target)
        except (sqlite3.Error, OSError) as error:
            partial.unlink(missing_ok=True)
            msg = f"no copy made at {target}: {error}"
            raise StoreError(msg) from error

    # ---------- readings ----------

    def add_reading(self, reading: Reading) -> bool:
        """Store a reading at its own time; False when this message was already stored.

        Not forced to the disk one by one, which would cost 8 ms each and wear out an SD card. A crash of this
        program loses none; a power cut may lose the last ones since a moment was saved.

        Raises:
            StoreError: The disk failed
        """
        moment = to_micros(reading.time)
        data = _as_json(reading, leave_out={"time", "received_at", "boot", "sequence"})
        row = (moment, to_micros(reading.received_at), reading.boot, reading.sequence, data)
        numbered = reading.boot is not None and reading.sequence is not None
        known = "boot = ?3 AND sequence = ?4" if numbered else "time = ?1"
        query = f"""INSERT INTO readings (time, received_at, boot, sequence, data)
            SELECT ?1, ?2, ?3, ?4, ?5 WHERE NOT EXISTS (SELECT 1 FROM readings WHERE {known})"""
        try:
            with self._transaction(durable=False):
                return self._writer.execute(query, row).rowcount == 1
        except sqlite3.Error as error:
            msg = f"reading of {reading.time} not saved: {error}"
            raise StoreError(msg) from error

    def latest(self, before: datetime) -> Reading | None:
        """Return the newest reading at or before a time."""
        rows = self._read(f"{_READINGS} WHERE time <= ? ORDER BY time DESC, id DESC LIMIT 1", to_micros(before))
        return _reading(rows[0]) if rows else None

    def between(self, start: datetime, end: datetime) -> list[Reading]:
        """Return the readings from start up to and including end, oldest first."""
        rows = self._read(f"{_READINGS} WHERE time BETWEEN ? AND ? ORDER BY time, id", to_micros(start), to_micros(end))
        return [_reading(row) for row in rows]

    def value_at(self, sensor: Sensor, time: datetime, *, within_minutes: float = 30) -> float | None:
        """Return the value of one sensor closest to a time, or None when there is none that close."""
        middle = to_micros(time)
        span = round(within_minutes * 60_000_000)
        found = []
        for low, high, order in ((middle - span, middle, "DESC"), (middle, middle + span, "ASC")):
            found += self._read(
                f"""SELECT time, json_extract(data, ?1) AS value FROM readings
                    WHERE time BETWEEN ?2 AND ?3 AND value IS NOT NULL ORDER BY time {order}, id LIMIT 1""",
                f"$.values.{sensor}",
                low,
                high,
            )
        return min(found, key=lambda row: abs(row[0] - middle))[1] if found else None

    # ---------- moments, state and memories ----------

    def load_state(self) -> LifeState | None:
        """Return the state after the last complete moment, None for a new life."""
        rows = self._read("SELECT data FROM state")
        return LifeState.model_validate_json(rows[0][0]) if rows else None

    def memories(self) -> list[Memory]:
        """Return every memory, oldest first."""
        rows = self._read("SELECT data, strength, last_recalled, times_recalled, pull, softened FROM memories ORDER BY time, id")
        self.memory_reads += len(rows)
        return [
            Memory.model_validate_json(data).model_copy(
                update={
                    "strength": strength,
                    "last_recalled": from_micros(last),
                    "times_recalled": times,
                    "pull": pull,
                    "softened": None if softened is None else from_micros(softened),
                },
            )
            for data, strength, last, times, pull, softened in rows
        ]

    def save_moment(
        self,
        moment: Moment,
        state: LifeState,
        *,
        new_memories: Iterable[Memory] = (),
        refreshed: Iterable[Memory] = (),
    ) -> None:
        """Save a moment with its new state and memories in one transaction: all of it, or nothing.

        Of refreshed memories only strength, last_recalled, times_recalled, pull and softened are saved; the rest can never change.

        Raises:
            StoreError: The moment or a new memory is already there, a refreshed one is not, or the disk failed
        """
        written = 0
        try:
            with self._transaction():
                self._writer.execute("INSERT INTO moments VALUES (?, ?, ?)", (moment.id, to_micros(moment.time), _as_json(moment)))
                self._writer.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (_as_json(state),))
                for memory in new_memories:
                    query = f"INSERT INTO memories (id, time, data, {', '.join(CHANGING)}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    self._writer.execute(query, (memory.id, to_micros(memory.time), _as_json(memory), *_changing(memory)))
                    written += 1
                for memory in refreshed:
                    query = f"UPDATE memories SET {', '.join(f'{name} = ?' for name in CHANGING)} WHERE id = ?"
                    if not self._writer.execute(query, (*_changing(memory), memory.id)).rowcount:
                        msg = f"moment {moment.id!r} not saved: memory {memory.id!r} is not in this life"
                        raise StoreError(msg)
        except sqlite3.Error as error:
            msg = f"moment {moment.id!r} not saved: {error}"
            raise StoreError(msg) from error
        self.memory_writes += written
        self._clear_leftovers()

    def save_turn(self, turn: OwnTurn, state: LifeState) -> None:
        """Save what the plant did in its own time with its new state: both, or nothing.

        Raises:
            StoreError: The turn is already there, or the disk failed
        """
        try:
            with self._transaction():
                self._writer.execute("INSERT INTO turns VALUES (?, ?, ?)", (turn.id, to_micros(turn.time), _as_json(turn)))
                self._writer.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (_as_json(state),))
        except sqlite3.Error as error:
            msg = f"turn {turn.id!r} not saved: {error}"
            raise StoreError(msg) from error
        self._clear_leftovers()

    def save_state(self, state: LifeState) -> None:
        """Save a state that changed between moments.

        Raises:
            StoreError: The disk failed
        """
        try:
            with self._transaction():
                self._writer.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (_as_json(state),))
        except sqlite3.Error as error:
            msg = f"state not saved: {error}"
            raise StoreError(msg) from error
        self._clear_leftovers()

    def forget(self, gone: Forgetting, state: LifeState) -> None:
        """Take what somebody wants forgotten out of all memories, moments and turns, and save the new state.

        This is the only way in which what was kept is ever written again. Copies made before still hold the texts. So does the
        log beside the file while another program reads it: it is emptied after a later save then, and a warning is logged.

        Raises:
            StoreError: The disk failed; nothing is forgotten then
        """
        times = {to_micros(time) for time in gone.times}
        kinds = (("memories", Memory, gone.memory), ("moments", Moment, gone.moment), ("turns", OwnTurn, gone.turn))
        try:
            with self._transaction():
                for table, shape, cleaned in kinds:
                    rows = self._writer.execute(f"SELECT rowid, time, data FROM {table}")
                    found = ((row, shape.model_validate_json(data)) for row, time, data in rows if time in times or gone.may_be_in(data))
                    changed = [(_as_json(new), row) for row, old in found if (new := cleaned(old)) is not old]
                    self._writer.executemany(f"UPDATE {table} SET data = ? WHERE rowid = ?", changed)
                self._writer.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (_as_json(state),))
        except sqlite3.Error as error:
            msg = f"nothing forgotten: {error}"
            raise StoreError(msg) from error
        with self._copy_lock:
            self._has_leftovers = not self._empty_log()
        if self._has_leftovers:
            logger.warning("What was forgotten is still in the log beside %s, because something reads it; tried again later", self.path)

    def _clear_leftovers(self) -> None:
        """Try again to empty the log after something was forgotten, without waiting for whoever reads."""
        if self._has_leftovers:
            self._has_leftovers = not self._empty_log(wait_seconds=0)

    def _empty_log(self, *, wait_seconds: float | None = None) -> bool:
        """Move the log into the file and cut it off. False when somebody still reads from it: SQLite returns that, it raises nothing."""
        with self._write_lock:
            try:
                if wait_seconds is not None:
                    self._writer.execute(f"PRAGMA busy_timeout = {round(wait_seconds * 1000)}")
                is_busy = self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            except sqlite3.Error:
                logger.exception("The log beside %s could not be emptied", self.path)
                return False
            finally:
                self._writer.execute(f"PRAGMA busy_timeout = {round(BUSY_SECONDS * 1000)}")
        return not is_busy

    def tally(self) -> Tally:
        """Count what was done since the life began, without reading each moment whole. Only what was done counts, not what failed."""
        said = "json_extract(data, '$.situation.event.message') IS NOT NULL"
        words = "json_extract(data, '$.reply.text') IS NOT NULL"
        [(heard, answered, first)] = self._read(f"SELECT total({said}), total({said} AND {words}), min(time) FROM moments")
        [(turns, first_turn)] = self._read("SELECT count(*), min(time) FROM turns")
        [(memories,)] = self._read("SELECT count(*) FROM memories")
        [(first_reading,)] = self._read("SELECT min(time) FROM readings")
        acts = self._read(
            "SELECT json_extract(act.value, '$.action'), count(*) FROM turns, json_each(turns.data, '$.acts') AS act "
            "WHERE json_extract(act.value, '$.is_done') GROUP BY 1",
        )
        began = min((one for one in (first, first_turn, first_reading) if one is not None), default=None)
        since = None if began is None else datetime.fromtimestamp(began / 1e6, UTC)
        return Tally(since, int(heard), int(answered), memories, turns, dict(acts))

    def turns(self, limit: int) -> list[OwnTurn]:
        """Return the last turns of its own, oldest first."""
        rows = self._read("SELECT data FROM turns ORDER BY time DESC, rowid DESC LIMIT ?", limit)
        return [OwnTurn.model_validate_json(row[0]) for row in reversed(rows)]

    def moments(self, start: datetime | None = None, end: datetime | None = None) -> list[Moment]:
        """Return saved moments from start up to and including end, oldest first."""
        rows = self._read(
            "SELECT data FROM moments WHERE time BETWEEN ? AND ? ORDER BY time, rowid",
            -(2**63) if start is None else to_micros(start),
            2**63 - 1 if end is None else to_micros(end),
        )
        return [Moment.model_validate_json(row[0]) for row in rows]

    def _read(self, query: str, *values: object) -> list[tuple]:
        try:
            with self._read_lock:
                return self._reader.execute(query, values).fetchall()
        except sqlite3.Error as error:
            msg = f"{self.path} cannot be read: {error}"
            raise StoreError(msg) from error

    @contextmanager
    def _transaction(self, *, durable: bool = True) -> Iterator[None]:
        """Do all or nothing. When durable, the result also survives a power cut."""
        with self._write_lock:
            self._writer.execute(f"PRAGMA synchronous = {'FULL' if durable else 'NORMAL'}")
            self._writer.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._writer.execute("COMMIT")
            except BaseException:
                if self._writer.in_transaction:
                    self._writer.execute("ROLLBACK")
                raise


_READINGS: Final = "SELECT time, received_at, boot, sequence, data FROM readings"


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path, timeout=BUSY_SECONDS, isolation_level=None, check_same_thread=False)


def _version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def _life_in(connection: sqlite3.Connection, path: Path) -> str | None:
    """Return whose life a file holds, or None when it is empty."""
    try:
        version = _version(connection)
        if version > SCHEMA_VERSION:
            msg = f"{path} was written by a newer version ({version}, this one knows {SCHEMA_VERSION})"
            raise StoreError(msg)
        if version == 0 and not connection.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
            return None
        return connection.execute("SELECT id FROM life").fetchone()[0]
    except (sqlite3.DatabaseError, TypeError) as error:
        msg = f"{path} is not a saved life, or it is damaged: {error}"
        raise StoreError(msg) from error


CHANGING: Final = ("strength", "last_recalled", "times_recalled", "pull", "softened")


def _changing(memory: Memory) -> tuple[float, int, int, float, int | None]:
    softened = None if memory.softened is None else to_micros(memory.softened)
    return memory.strength, to_micros(memory.last_recalled), memory.times_recalled, memory.pull, softened


def _reading(row: tuple) -> Reading:
    moment, received_at, boot, sequence, data = row
    times = {"time": from_micros(moment), "received_at": from_micros(received_at)}
    return Reading.model_validate({**json.loads(data), **times, "boot": boot, "sequence": sequence})


def _as_json(shape: Shape, *, leave_out: set[str] | None = None) -> str:
    return to_json(_in_utc(shape.model_dump(exclude=leave_out))).decode()


def _in_utc(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, datetime):
        return value.astimezone(UTC)
    if isinstance(value, dict):
        return {key: _in_utc(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_in_utc(item) for item in value]
    return value


# ---------- text similarity ----------

# The archive that chromadb uses too, so an existing check of it holds here.
ARCHIVE_URL: Final = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
ARCHIVE_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MODEL_FILES = {
    "model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}
LARGEST_DOWNLOAD: Final = 200_000_000
RETRY_SECONDS = 600.0
MAX_TOKENS: Final = 256
BATCH: Final = 32


class LocalEmbedder:
    """Compares texts with all-MiniLM-L6-v2 on this computer; see `ports.Embedder`.

    The first use downloads the model once, about 80 MB. Later uses need no network.
    """

    name = "all-MiniLM-L6-v2"

    def __init__(self, cache_dir: Path | str, *, cache_limit: int = 20_000) -> None:
        """Remember where the model is kept; nothing is loaded yet.

        Args:
            cache_dir: Folder for the model files
            cache_limit: Vectors kept in memory, about 2 kB each. Keep it above twice the number of memories,
                or every recall computes them all again.
        """
        self.folder = Path(cache_dir) / self.name
        self.cache_limit = cache_limit
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._model: tuple[Any, Any] | None = None  # tokenizer and session
        self._failure: tuple[float, str] | None = None  # when loading failed, and why
        self._is_loading = threading.Event()

    def load_ahead(self) -> threading.Thread:
        """Load the model in the background, so that nobody waits for a download in the middle of a talk.

        Until it is there `embed` fails at once, and recall goes by feeling and words alone.
        """
        self._is_loading.set()

        def load() -> None:
            try:
                with self._lock:
                    self._loaded()
            except ServiceError as error:
                logging.getLogger("living.memory").warning("memories are found less well: %s", error)
            finally:
                self._is_loading.clear()

        thread = threading.Thread(target=load, name="text model", daemon=True)
        thread.start()
        return thread

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector of length 1 per text.

        Raises:
            ServiceError: The model could not be downloaded, loaded or run, or is still being loaded ahead
        """
        if self._is_loading.is_set():
            msg = f"{self.name} is still being loaded"
            raise ServiceError(msg)
        with self._lock:
            known = {text: self._cache[text] for text in dict.fromkeys(texts) if text in self._cache}
            missing = [text for text in dict.fromkeys(texts) if text not in known]
            if missing:
                known.update(zip(missing, self._vectors(missing), strict=True))
            for text, vector in known.items():
                self._cache[text] = vector
                self._cache.move_to_end(text)
            while len(self._cache) > self.cache_limit:
                self._cache.popitem(last=False)
        return [known[text].tolist() for text in texts]

    def _vectors(self, texts: Sequence[str]) -> np.ndarray:
        tokenizer, session = self._loaded()
        by_length = sorted(range(len(texts)), key=lambda index: len(texts[index]))  # little padding within a batch
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        try:
            for start in range(0, len(texts), BATCH):
                batch = by_length[start : start + BATCH]
                tokens = tokenizer.encode_batch([texts[index] for index in batch])
                ids = np.array([one.ids for one in tokens], dtype=np.int64)
                mask = np.array([one.attention_mask for one in tokens], dtype=np.int64)
                states = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
                means = (states * mask[:, :, None]).sum(axis=1)
                vectors[batch] = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        except Exception as error:  # onnxruntime has no common error class
            msg = f"{self.name} failed: {error}"
            raise ServiceError(msg) from error
        return vectors

    def _loaded(self) -> tuple[Any, Any]:
        if self._model is None:
            if self._failure and time.monotonic() - self._failure[0] < RETRY_SECONDS:
                raise ServiceError(self._failure[1])
            try:
                if not all(_has_hash(self.folder / name, sha256) for name, sha256 in MODEL_FILES.items()):
                    _download_model(self.folder)
                self._model = _load_model(self.folder)
            except Exception as error:  # network, disk, archive, tokenizers and onnxruntime each have their own errors
                msg = f"{self.name} unavailable: {error}"
                self._failure = (time.monotonic(), msg)
                raise ServiceError(msg) from error
        return self._model


def _load_model(folder: Path) -> tuple[Any, Any]:
    import onnxruntime  # noqa: PLC0415 - slow to import and only needed for recall
    from tokenizers import Tokenizer  # noqa: PLC0415

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return tokenizer, onnxruntime.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])


def _has_hash(path: Path, sha256: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == sha256


def _download_model(folder: Path) -> None:
    """Fetch the archive, check it, and take only the expected files out of it."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        packed = Path(temporary) / "model.tar.gz"
        size = 0
        with requests.get(ARCHIVE_URL, stream=True, timeout=30) as answer, packed.open("wb") as file:
            answer.raise_for_status()
            for chunk in answer.iter_content(1 << 20):
                size += len(chunk)
                if size > LARGEST_DOWNLOAD:
                    msg = "the download is larger than expected"
                    raise ServiceError(msg)
                file.write(chunk)
        if not _has_hash(packed, ARCHIVE_SHA256):
            msg = "the download does not have the expected hash"
            raise ServiceError(msg)
        with tarfile.open(packed) as archive:
            for name, sha256 in MODEL_FILES.items():
                unpacked = Path(temporary) / name  # our own name, never a path from the archive
                content = archive.extractfile(f"onnx/{name}")
                if content is None:
                    msg = f"{name} is not a file in the archive"
                    raise ServiceError(msg)
                unpacked.write_bytes(content.read(LARGEST_DOWNLOAD))
                if not _has_hash(unpacked, sha256):
                    msg = f"{name} does not have the expected hash"
                    raise ServiceError(msg)
                unpacked.replace(folder / name)
