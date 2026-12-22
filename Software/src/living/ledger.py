"""Small counts that must survive a restart but are not part of the life.

Taps not stored yet, paid calls, what was read elsewhere, and when things were used.
"""

from datetime import date
from pathlib import Path
import sqlite3
import threading
from typing import Final, NamedTuple

BUSY_SECONDS: Final = 5
SCHEMA: Final = (
    """CREATE TABLE IF NOT EXISTS taps (
        one INTEGER PRIMARY KEY CHECK (one = 1), waiting INTEGER NOT NULL, given INTEGER NOT NULL, given_at INTEGER
    )""",
    "CREATE TABLE IF NOT EXISTS calls (service TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (service, day))",
    "CREATE TABLE IF NOT EXISTS heard (place TEXT PRIMARY KEY, message INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS people (account TEXT PRIMARY KEY, key TEXT NOT NULL UNIQUE, name TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS used (thing TEXT PRIMARY KEY, time INTEGER NOT NULL)",
)


class Taps(NamedTuple):
    """Taps that are in no stored reading yet.

    Attributes:
        waiting: All of them
        given: How many of those were being stored with the reading of `given_at`. If that reading exists, they are done
        given_at: Time of that reading in microseconds
    """

    waiting: int = 0
    given: int = 0
    given_at: int | None = None


class Ledger:
    """The counts on disk. Any thread may use it; every call can raise sqlite3.Error."""

    def __init__(self, path: Path) -> None:
        """Open the file, or make it."""
        self._lock = threading.Lock()
        self._file = sqlite3.connect(path, timeout=BUSY_SECONDS, isolation_level=None, check_same_thread=False)
        self._file.execute("PRAGMA journal_mode = WAL")
        for statement in SCHEMA:
            self._file.execute(statement)

    def close(self) -> None:
        """Close the file."""
        with self._lock:
            self._file.close()

    def taps(self) -> Taps:
        """Return the taps as last kept."""
        with self._lock:
            row = self._file.execute("SELECT waiting, given, given_at FROM taps").fetchone()
        return Taps(*row) if row else Taps()

    def keep_taps(self, taps: Taps) -> None:
        """Replace the taps. A power cut may undo the last change, a crash of this program does not."""
        with self._lock:
            self._file.execute("PRAGMA synchronous = NORMAL")
            self._file.execute("INSERT OR REPLACE INTO taps VALUES (1, ?, ?, ?)", taps)

    def spend(self, service: str, day: date, limit: int) -> bool:
        """Count one paid call before it is made; False, and nothing counted, when the limit of the day is reached."""
        with self._lock:
            self._file.execute("PRAGMA synchronous = FULL")
            added = self._file.execute(
                """INSERT INTO calls SELECT ?1, ?2, 1 WHERE ?3 > 0
                   ON CONFLICT (service, day) DO UPDATE SET count = count + 1 WHERE count < ?3""",
                (service, day.isoformat(), limit),
            )
            return added.rowcount == 1

    def spent(self, service: str, day: date) -> int:
        """Return how many calls were made on a day."""
        with self._lock:
            row = self._file.execute("SELECT count FROM calls WHERE service = ? AND day = ?", (service, day.isoformat())).fetchone()
        return row[0] if row else 0

    def last_heard(self, place: str) -> int | None:
        """Return the number of the last message that was heard in a place outside, such as a Discord channel."""
        with self._lock:
            row = self._file.execute("SELECT message FROM heard WHERE place = ?", (place,)).fetchone()
        return row[0] if row else None

    def keep_heard(self, place: str, message: int) -> None:
        """Remember the last message that was heard in a place; never an earlier one than before."""
        with self._lock:
            self._file.execute("PRAGMA synchronous = FULL")
            self._file.execute(
                "INSERT INTO heard VALUES (?, ?) ON CONFLICT (place) DO UPDATE SET message = max(message, excluded.message)",
                (place, message),
            )

    def calls_ever(self) -> int:
        """Return how many calls to paid services were made in all."""
        with self._lock:
            row = self._file.execute("SELECT coalesce(sum(count), 0) FROM calls WHERE service LIKE 'claude%' OR service = 'jev'").fetchone()
        return row[0]

    def name_of(self, account: str) -> str | None:
        """Return the name under which the plant knows an account elsewhere."""
        with self._lock:
            row = self._file.execute("SELECT name FROM people WHERE account = ?", (account,)).fetchone()
        return row[0] if row else None

    def account_of(self, key: str) -> str | None:
        """Return the account that has a name, given by its key."""
        with self._lock:
            row = self._file.execute("SELECT account FROM people WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def keep_name(self, account: str, key: str, name: str) -> None:
        """Give an account its name for good. sqlite3.IntegrityError when it has one, or another account has this name."""
        with self._lock:
            self._file.execute("PRAGMA synchronous = FULL")
            self._file.execute("INSERT INTO people VALUES (?, ?, ?)", (account, key, name))

    def last_used(self, thing: str) -> int | None:
        """Return when a thing was last used, or tried, in microseconds."""
        with self._lock:
            row = self._file.execute("SELECT time FROM used WHERE thing = ?", (thing,)).fetchone()
        return row[0] if row else None

    def keep_used(self, thing: str, time: int) -> None:
        """Remember when a thing is used, before it is."""
        with self._lock:
            self._file.execute("PRAGMA synchronous = FULL")
            self._file.execute("INSERT OR REPLACE INTO used VALUES (?, ?)", (thing, time))
