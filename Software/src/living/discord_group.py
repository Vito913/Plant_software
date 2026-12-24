"""What the plant can do by itself in its channel besides talking: an emoji, a question to everybody, and a line under its name."""

from collections import deque
from collections.abc import Callable
import random
import re
import sqlite3
import threading
import time
from typing import Any, Final, NamedTuple

from src.inner_life.judges.rules import weight_of_words
from src.inner_life.reasons import ago, quoted
from src.inner_life.types import Heard as Meaning
from src.utils import get_time

from .ledger import Ledger
from .service import Service

EMOJI: Final = (  # words tell the model little here, so these are given as they are
    "❤️", "💚", "😂", "😊", "😮", "😢", "🤔", "👀", "👋", "👍", "🙏", "🎉", "✨", "🔥",
    "🌱", "🌿", "🌸", "🍂", "🌧️", "☀️", "🌙", "💤", "🐛", "☕",
)
SAID_KEPT: Final = 8  # messages
EMOJI_A_DAY: Final = 10
ASKED_A_DAY: Final = 1
OPEN_FOR: Final = 23  # hours, so that one question is closed before the next day's
LONGEST_QUESTION, LONGEST_CHOICE = 300, 55  # characters that Discord takes
LINE_LASTS: Final = 6 * 3600.0  # seconds
LONGEST_LINE: Final = 60  # characters
POLL_RESULT: Final = 46  # type of a message
ASKED, TOLD = "discord question", "discord question told"  # places in the ledger
IN_PASSING: Final = 1 / 6  # of what is not for it and gets an emoji all the same
UNPLEASANT: Final = -0.15  # words that touch it like this, or worse, get none
WAVE: Final = "👋"
GREETING: Final = re.compile(
    r"\W*(?:hi+|hey+|hello|yo|hoi+|hallo|hai|heya|howdy|good (?:morning|afternoon|evening)|morning"
    r"|goede?(?:morgen|middag|navond|n?avond))"
    r"(?:\s+(?:to\s+)?(?:all|y'?all|everyone|everybody|there|guys|folks|people|allemaal|iedereen|jongens|mensen|@everyone|@here))?\W*",
    re.IGNORECASE,
)
GLOOMY: Final = re.compile(
    r"[😢😭😞😔😟🙁☹😣😖😩😫😰😨😱💔😠😡🤬👎🖕🤮🤢💀]"
    r"|\b(?:sad|cry\w*|died|dead|death|dying|kill\w*|funeral|cancer|hospital|hurts?|accident|fired|alone|lonely|depress\w*|awful|terrible|horrible|worst"
    r"|hate\w*|stupid|idiot\w*|ugly|shut up|fuck (?:you|off|him|her|them)|asshole|bitch|sorry"
    r"|verdriet\w*|huil\w*|dood|overleden|begrafenis|kanker\w*|ziek\w*|ongeluk|pijn|eenzaam|vreselijk|stom\w*|lelijk|haat"
    r"|kut\w*|klote\w*|hou je bek)\b",
    re.IGNORECASE,
)
FITTING: Final = (  # the first that is found in the words
    (re.compile(r"[😂🤣😆😹]|\b(?:(?:ha|he|hi){2,}h?|lol|lmf?ao|rofl)\b", re.IGNORECASE), "😂"),
    (re.compile(r"[🎉🥳]|\b(?:congrat\w*|gefeliciteerd|birthday|jarig|we won|i passed|geslaagd)\b", re.IGNORECASE), "🎉"),
    (re.compile(r"\b(?:spitting|banger)\b|🔥", re.IGNORECASE), "🔥"),
    (re.compile(r"\b(?:coffee|tea|koffie|thee)\b|☕", re.IGNORECASE), "☕"),
    (re.compile(r"\b(?:plants?|planten|garden|tuin|flowers?|bloem\w*)\b|[🌱🌿🌸]", re.IGNORECASE), "🌿"),
    (re.compile(r"\b(?:thanks|thank you|thx|dank\w*|bedankt|love|lovely|cute|sweet|lief|mooi|nice|leuk)\b", re.IGNORECASE), "😊"),
)
OTHERWISE: Final = "👀"


class Heard(NamedTuple):
    """A message that the plant heard in its channel since the program began."""

    number: int
    who: str
    text: str


class ChannelGroup:
    """The people in the channel, as the plant can reach them in its own time. Nothing here is said in words: that goes the usual way."""

    def __init__(self, service: Service, ledger: Ledger, react: Callable[[int, str], None]) -> None:
        """Join it to the plant; `react` puts an emoji on a message."""
        self._service, self._ledger, self._put = service, ledger, react
        self._heard: deque[Heard] = deque(maxlen=SAID_KEPT)
        self._marked: set[int] = set()
        self._chance: Callable[[], float] = random.random  # noqa: S311 - not a secret
        self._question: tuple[str, tuple[str, ...]] | None = None
        self._line: tuple[str, float] | None = None
        self._lock = threading.Lock()

    def keep(self, number: int, who: str, text: str) -> None:
        """Keep what somebody said, so that it can get an emoji later."""
        with self._lock:
            self._heard.append(Heard(number, who, text))

    def pass_by(self, number: int, text: str, heard: Meaning | None, *, wants_quiet: bool) -> bool:
        """Stay out of words that were not for the plant: now and then with an emoji, and always with a wave at a bare greeting.

        Returns:
            Whether it gave an emoji
        """
        emoji = passing_sign(text, heard)
        if emoji is None or (emoji != WAVE and (wants_quiet or self._chance() >= IN_PASSING)):
            return False
        self.leave(number)
        self._put(number, emoji)
        return True

    def leave(self, number: int) -> None:
        """Give a message no emoji from now on, because it has one or the plant said something about it."""
        with self._lock:
            self._marked.add(number)

    def has_emoji(self, number: int) -> bool:
        """Tell whether the plant gave a message an emoji."""
        return number in self._marked

    # ---------- what the plant does ----------

    def said(self) -> tuple[str, ...]:
        """Return what was said lately, each with its number. What is secret or forgotten by now is not in the talk, and so not here."""
        state, now = self._service.life.state, self._service.now()
        lines = [line for line in (*state.exchanges, *state.talk) if line.speaker == "person" and not line.is_private] if state else []
        times = {line.text: line.time for line in lines}
        with self._lock:
            return tuple(
                f"{place}. {one.who}, {ago(times[one.text], now)}: {quoted(one.text, 200)}"
                for place, one in enumerate(self._heard, 1) if one.text in times and one.number not in self._marked
            )

    def emoji(self) -> tuple[str, ...]:  # noqa: PLR6301 - part of what a Group has
        """Return the emoji that it can give."""
        return EMOJI

    def react(self, place: str, emoji: str) -> tuple[bool, str]:
        """Put an emoji on one of the messages in `said`."""
        with self._lock:
            one = self._heard[int(place) - 1] if place.isdecimal() and 0 < int(place) <= len(self._heard) else None
        if one is None or not any(line.startswith(f"{place}. ") for line in self.said()):
            return False, "There is no message with that number."
        if emoji not in EMOJI:
            return False, "That is none of the emoji that you have."
        if not self._may(f"{ASKED} emoji", EMOJI_A_DAY):
            return False, "You gave enough emoji today."
        self._marked.add(one.number)
        self._put(one.number, emoji)
        return True, f"{one.who} can see your {emoji}."

    def why_no_question(self) -> str | None:
        """Tell why it cannot ask everybody something now, None when it can."""
        try:
            is_free = self._ledger.spent(ASKED, get_time().date()) < ASKED_A_DAY
        except sqlite3.Error:
            is_free = False
        return None if is_free else "you asked everybody something today already"

    def ask(self, question: str, choices: tuple[str, ...]) -> None:
        """Get a question ready. It goes out with the words themselves, once these are kept."""
        self._may(ASKED, ASKED_A_DAY)
        self._question = (question, choices)

    def show(self, text: str) -> None:
        """Set the line under its name for some hours."""
        self._line = (text, time.monotonic() + LINE_LASTS)

    def _may(self, what: str, limit: int) -> bool:
        try:
            return self._ledger.spend(what, get_time().date(), limit)
        except sqlite3.Error:
            return False

    # ---------- what the bot asks ----------

    def line(self) -> str | None:
        """Return the line that it chose, None when it is over."""
        return self._line[0] if self._line and time.monotonic() < self._line[1] else None

    def poll_for(self, text: str) -> dict[str, Any] | None:
        """Return the question that belongs to words, as Discord wants it, once."""
        if self._question is None or self._question[0] != text:
            return None
        (question, choices), self._question = self._question, None
        answers = [{"poll_media": {"text": one}} for one in choices]
        return {"question": {"text": question}, "answers": answers, "duration": OPEN_FOR, "allow_multiselect": False}

    def asked(self, number: int) -> None:
        """Remember the message that holds its question, to know the result when it comes."""
        self._ledger.keep_heard(ASKED, number)

    def take_result(self, data: dict[str, Any]) -> None:
        """Let the plant notice what people chose, once."""
        number = int((data.get("message_reference") or {}).get("message_id") or 0)
        if number != self._ledger.last_heard(ASKED) or number <= (self._ledger.last_heard(TOLD) or 0):
            return
        self._ledger.keep_heard(TOLD, number)
        fields = {str(one.get("name")): str(one.get("value")) for it in data.get("embeds") or () for one in it.get("fields") or ()}
        question, chosen = fields.get("poll_question_text", "your question"), fields.get("victor_answer_text")
        votes, most = (int(fields.get(name) or 0) for name in ("total_votes", "victor_answer_votes"))
        if not votes:
            told = "Nobody answered, and that is fine."
        elif chosen is None:
            told = "People did not agree: no answer was chosen more than the others."
        else:
            told = f"{'Everybody who answered' if votes == most else 'Most who answered'} chose {quoted(chosen, LONGEST_CHOICE)}."
        self._service.notice(f"You asked everybody {quoted(question, LONGEST_QUESTION)}. {told}", is_answer=bool(votes))


def passing_sign(text: str, heard: Meaning | None) -> str | None:
    """Return a light emoji that fits words between others; None when they are not clearly free of anything sad or unkind."""
    if GLOOMY.search(text) or weight_of_words(text) <= UNPLEASANT:  # the plant itself keeps no tone of words to others
        return None
    if GREETING.fullmatch(text):
        return WAVE
    if heard is None or heard.effect <= UNPLEASANT or heard.offence > 0 or heard.needs_help or heard.may_need_help:
        return None
    return next((emoji for sign, emoji in FITTING if sign.search(text)), OTHERWISE)
