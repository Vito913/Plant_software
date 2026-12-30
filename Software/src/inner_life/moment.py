"""One life: readings and words go in, moments come out. Joins every part and holds no rules of its own feeling.

A moment runs in this order, and is saved as a whole or not at all:

    end an old talk -> body -> listen -> recall -> judge -> appraise -> feel -> speak -> hear itself -> close episodes -> remember

At the first moment of a night the day that ended also shapes the character a little, see `character.py`; that holds from
the next moment on. When the judge or the language model cannot answer, the moment goes on with what is left and says so
in its notes.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
import logging
from random import Random
import re
import threading
from typing import Any, Final, NamedTuple
from zoneinfo import ZoneInfo

from src.utils.logging_config import get_component_logger

from .appraisal import appraise, reasoned_strength
from .awaiting import after_words as after_words_there, answers_it, with_lines, with_talk
from .body import NEWS, event_keys, look, notice
from .boredom import after_event as freshness_after, dullness, reason as boredom_in_words
from .character import after_night, changes, is_asked, is_well, rest_in_words, settled, traits_of, trusting
from .claims import WHY as WHY_WRONG, Claims, of_memories, of_talk
from .config import Comfort, Settings, Switches
from .emotions import closest_emotion
from .fading import refreshed, softened
from .forgetting import REQUEST, Forgetting, Things, all_said, all_things, asked_things, has_things, in_quotes, means_all
from .games import Turn, after_turn, as_a_guess, is_move, turn_of, without_secret as games_without_secret
from .gaps import after_gap, lived
from .impulses import (
    AT_GOODBYE,
    CARING,
    FELT_BY_JUDGE,
    NOTHING_COUNTED,
    SAD,
    Impulse,
    asks_times,
    calmed,
    directions,
    fresh_start,
    impulses,
    liking,
    push_of,
    used_to,
    with_impulse,
    worry_about,
)
from .jokes import Offered, after_answer as after_joking, after_words as after_words_on_jokes, offered
from .judges import judge_input
from .knowing import FAULT, FORGOTTEN, JUST_SAID, about_words, facts_in_words, is_named, shares, without, words_of_names
from .later import (
    SAID_IT,
    after_answer as after_leaving_open,
    after_turn as after_coming_back,
    after_words as after_words_on_later,
    due as due_later,
    planned,
    woken,
)
from .listening import ASKS_VIEW, RulesListener, is_name
from .mood import (
    CONCERN,
    apart_from_concern,
    cared,
    close_episodes,
    concern_moved,
    current,
    faded,
    felt,
    grip_of,
    met_by,
    reflected,
    released,
    stirred,
    with_concern_for,
)
from .opinions import (
    OFFENCE,
    SOMEONE,
    after_event,
    after_gift,
    after_sign,
    after_talk,
    after_words,
    as_meant,
    blame_left,
    blame_of,
    coloured,
    find,
    in_words,
    introduced,
    is_hurt_by,
    key_of,
    lean,
    shrugged_off,
    soreness,
    spoke_nameless,
    taken_lightly,
    with_promises_settled,
)
from .own_mind import (
    TROUBLE_LASTS,
    BroughtUp,
    after_failing,
    after_use,
    brought_up,
    by_itself,
    fit_to_tell,
    is_time,
    look_back,
    seen_from,
    seen_to,
    talks_in_words,
)
from .own_time import Surroundings, about, after_own_words, after_unasked, take_turn, unasked, why_unsaid, with_side_talk
from .own_words import TELLS_WHAT_IT_SAID, OwnWords, earlier_in_words
from .photos import after_showing, compared, is_calm as is_calm_for_photos, without_secret as looks_without_secret
from .ports import Embedder, FormFiller, Group, Judge, LanguageModel, LifeStore, Listener, Messenger, ServiceError, World
from .reasons import LINGERS_HOURS, ago, pull_of_words, quoted, reasons, straight
from .recall import Relation, recall
from .reflection import reflect
from .response import Beside, Forgot, feeling_in_words, may_reach_out, may_speak, respond, urge
from .room import (
    after_words as after_words_on_room,
    for_listener,
    in_words as room_in_words,
    is_about_room,
    to_ask,
    with_day_that_ended,
    without_day,
)
from .showing import ASKS_ABOUT, SPARES_BELOW, Choice, Told, after_choosing, choose, told_with
from .storytelling import tell
from .talk import (
    for_ears_of,
    goes_on,
    importance,
    in_facts,
    in_view_of,
    is_moving,
    is_over,
    memory_for,
    said,
    without_talk,
    worth_keeping,
)
from .talking import (
    ABOUT_ITSELF,
    ASKS_FOR_A_TALE,
    NOD_REASON,
    OVERHEARD_REASON,
    QUIET_REASON,
    RESTED_AGAIN,
    Dice,
    Manner,
    after_answer,
    after_checking_on,
    after_joining,
    answers_at,
    chances,
    dice_of,
    in_words as talking_in_words,
    is_quiet,
    is_urgent,
    let_go,
    manner_beside,
    manner_of,
    may_nod,
    may_write,
    must_say_sorry,
    shaped,
    tired_by,
)
from .trying import has_watered_itself, looked_at
from .types import (
    NEUTRAL,
    Act,
    Appraisal,
    BodyState,
    Character,
    CharacterStep,
    Episode,
    Event,
    EventKind,
    Exchange,
    Fact,
    Freshness,
    Heard,
    Judgement,
    Known,
    LeftOpen,
    LifeState,
    Memory,
    Moment,
    MoodState,
    Need,
    Opinion,
    OpinionKind,
    OwnTurn,
    Pad,
    Privacy,
    Reading,
    RecalledMemory,
    Reflection,
    Regret,
    Reply,
    Sensor,
    Situation,
    Span,
    Story,
    Traits,
)
from .wants import calls, with_untold, woken_by

NO_PICTURE: Final = "Nothing yet: you have not felt enough days here to tell. Say that you do not know how it looks."
RECENT_DAYS: Final = 2  # what a judge hears about when asked how unexpected something is
RECENT_FACTS: Final = 12
CLOCK_SLACK: Final = timedelta(minutes=5)  # less is a message that waited for the moment before it, not a wrong clock
NIGHT_FACTS: Final = 5  # most that a nightly memory tells of its day
NIGHT_WORDS: Final = ("The night began", "The night ended")  # these happen every day, so a day is not told by them
NUMBER: Final = re.compile(r"\d+(?:\.\d+)?")
ABOUT_NEEDS: Final = "The need for "  # start of the facts that tell of a need instead of a measurement
A_PHOTO: Final = "A photo was held up. What could be seen in it:"
SEEN_KEPT: Final = 600  # characters of what a photo showed
ONLY_A_PHOTO: Final = "(shows you a photo and says nothing)"
IN_CONFIDENCE: Final = "(something that was said in confidence)"
# How somebody leaves it to the plant what to talk about. It has to be all that they say, or they have a subject after all
GIVES_NOTHING: Final = re.compile(
    r"(?:(?:hey|hi|hello|yo|ok|okay|so|well|please|pls|just|come on|hoi|hallo|he|nou|kom op|and|en)\W+)*"
    r"(?:(?:say something|talk to me|entertain me|(?:i'?m |im )?(?:so |really )?bored|what'?s on your mind|"
    r"zeg (?:eens |dan )?(?:iets|wat)|ik verveel me(?: zo)?|vertel (?:eens |me )?(?:iets|wat))\W*){1,3}"
    r"(?:(?:please|pls|man|bro|dan|haha|lol)\W*)*",
    re.IGNORECASE,
)
VERY_SAD: Final = -0.5
SOON: Final = timedelta(minutes=10)
IS_TROUBLE: Final = 0.5  # trouble of theirs that does the same, however they sound
FEELS_BAD: Final = -0.4  # their mood from which its own views stay out for a while
# A whole message that asks for a joke or story. Said to nobody in particular it is for the plant; "did you hear the story" is not
WANTS_A_TALE: Final = re.compile(
    r"\W*(?:(?:hey|yo|ok|okay|please|pls|now|nou)\W+)*(?:tell|give|vertel)(?: (?:me|us|ons|eens|dan))*"
    r" (?:a|an|another|one more|een|nog een)(?: \w+){0,2}? (?:joke|riddle|story|mop|mopje|grap|grapje|raadsel|verhaal|verhaaltje)"
    r"(?:\W+(?:please|pls|then|dan|bro|man))*\W*",
    re.IGNORECASE,
)
ASKS_WHY: Final = re.compile(r"\b(?:why|how come|how so|what makes you|waarom|hoezo|hoe komt|hoe dat zo)\b", re.IGNORECASE)
ONLY_WHY: Final = re.compile(
    r"\W*(?:(?:but|and|oh|maar|en) )?(?:why(?:'s that| is that| though)?|how come|waarom|hoezo|hoe komt dat)(?: dan)?\W*", re.IGNORECASE,
)
# People often leave the question mark out of a chat
ASKS_SOMETHING: Final = re.compile(
    r"\?\W*$|^\W*(?:what'?s?|which|who|how|is|are|do|does|did|can|could|would|should|will|wat|welke?|wie|hoe|zijn|zou|kun|vind)\b|"
    r"^\W*(?:\w+ ){0,2}\w+ (?:or|of) (?:\w+ ?){1,3}\W*$",
    re.IGNORECASE,
)
# A "why" that says nothing of its own, so that it can only be about what was said just before
WHY_THAT: Final = re.compile(
    r"\W*(?:[\w' ]{1,30}[,.] ?)?(?:(?:but|and|oh|maar|en) )?(?:why(?:'s that| is that| though| not| (?:that|this)(?: \w+)?"
    r"| do you (?:think|say) (?:that|so))?|how come|waarom|hoezo|hoe komt dat)(?: dan)?\W*",
    re.IGNORECASE,
)
# They tell what they did or have. "I think" and "I read that" bring up a subject instead
TELLS_OWN: Final = re.compile(
    r"\b(?:my|our|mijn|ons|onze) \w|"
    r"\b(?:i|we|ik|wij)(?:'m|'ve|'ll|m| am| was| have| had| just| got| bought| went| did| made| finally| need| ben| heb| had| ga| moet)\b",
    re.IGNORECASE,
)
# What can be worth a word when somebody comes by, the most telling first
OF_ITS_DAY: Final = (EventKind.WATERED, EventKind.NEED_MET, EventKind.NEED_UNMET, EventKind.SUDDEN_CHANGE, EventKind.TOUCHED)
TELLS_OF_ITS_DAY: Final = 0.5  # how often it is given something of its day at the first words of a talk
TEASED: Final = 0.5
OFFENDED: Final = 0.5  # how insulting a question is from which it needs no answer
TOLD_TO_OTHERS: Final = "(something private, told to others)"  # in place of such words, which are kept nowhere
BEFORE_A_NAME: Final = frozenset({"of", "about", "know", "like", "van", "je", "jij"})  # then the name is what is asked about
TALKED_WITH_IT: Final = timedelta(minutes=10)
SOMEBODY_ELSE: Final = "somebody else"  # to whom words are, when that is no name
ASKED_BEFORE: Final = "(what they had asked everybody before)"  # in the moment of a second look, so that no words are kept twice
NEWS_OF_WATER: Final = "as after watering"  # in the fact that `body` writes
WATERED_BY_SOMEBODY: Final = "Somebody watered you. Who it was is unknown."
TALKS_TOGETHER: Final = timedelta(minutes=5)  # so long after words among people a question can still be for one of them
SPOKE_LATELY: Final = timedelta(days=1)  # own words that somebody can still call wrong


class _Stir(NamedTuple):
    """What words do beside what a judge feels about them."""

    push: Pad = NEUTRAL  # on the talk layer
    worry: float = 0.0  # how much the speaker's own trouble weighs on it, see `worry_about`
    by: str = ""  # the key of the speaker's name
    counted: Mapping[str, float] = NOTHING_COUNTED  # share of each score that the judge had felt already


class Life:
    """A being that senses, feels, speaks and remembers. One object per life; safe to call from several threads."""

    def __init__(
        self,
        store: LifeStore,
        *,
        judge: Judge,
        model: LanguageModel,
        embedder: Embedder,
        comfort: Comfort,
        settings: Settings | None = None,
        switches: Switches | None = None,
        seed: int = 0,
        always_speaks: bool = False,
        listener: Listener | None = None,
        name: str | None = None,
        neighbours: tuple[str, ...] = (),
        dice: Dice | None = None,
        has_caretaker: bool = False,
        gets_bored: bool = False,
    ) -> None:
        """Wake up where the stored life stopped, or be born at the first call.

        Args:
            store: This life on disk
            judge: Answers the questions of reasoning, reflection and tone
            model: Writes replies and stories
            embedder: Compares texts
            comfort: Ranges in which the plant is well
            settings: Weights and limits, with the temperament that it is born with
            switches: Which parts are on
            seed: Decides what shuffled recall draws
            always_speaks: Say something in every moment, for the lab; otherwise the urge to speak decides
            listener: Finds out what a person's words mean; without one a few word rules do
            name: What people call this plant
            neighbours: Names of other plants that may talk to it; whoever gives such a name is a plant to it
            dice: Decide what is left to chance in talking, see `talking`; by default they follow from the seed and the occasion
            has_caretaker: Somebody it never talks with looks after it, so water without a known giver is credited to nobody
            gets_bored: Quiet days make it a little bored. Off in the lab, whose lives are compared without it
        """
        self.store = store
        self._born = settings or Settings()
        self.switches = switches or Switches()
        self.comfort = comfort
        self.state: LifeState | None = store.load_state()
        self._judge = judge
        self._model = model
        self._embedder = embedder
        self._own_words = OwnWords(store, embedder)
        self._seed = seed
        self._always_speaks = always_speaks
        self._listener = listener or RulesListener()
        self.name = " ".join(name.split()) if name else None
        self.neighbours = neighbours
        self._has_caretaker = has_caretaker
        self._gets_bored = gets_bored
        self._plants = {key_of(one) for one in neighbours}
        self._dice = dice or dice_of(f"{seed} {self.name}")
        self._body: BodyState | None = self.state.body if self.state else None
        self._clock_is_back = False  # so that it is logged once
        self._zone = ZoneInfo(comfort.timezone)
        self._is_vouched = self._can_nod = self._is_overheard = False  # about the words that are being heard
        self._is_addressed = True
        self._lock = threading.RLock()
        self._logger = get_component_logger(component="inner_life", name="life", level=logging.INFO)

    # ---------- character ----------

    @property
    def character(self) -> Character:
        """What life has made of it so far. As born when the switch is off, whatever was saved before."""
        return self.state.character if self.state and self.switches.character else Character()

    @property
    def settings(self) -> Settings:
        """Weights and limits as they hold now: the temperament is its present resting mood."""
        return settled(self._born, self.character)

    @property
    def traits(self) -> Traits:
        """What its character comes down to now."""
        return traits_of(self.character, self._born)

    def how_it_changed(self) -> tuple[str, ...]:
        """Say in neutral sentences how it differs from how it was born, and through what. Empty when it hardly does."""
        return changes(self.character, self._born)

    def _after_night(self, day: Sequence[Moment], state: LifeState, local: datetime) -> tuple[Character, tuple[CharacterStep, ...]]:
        """Let the day that ended shape the character. Nights that were missed get their own step."""
        last = state.last_night_memory
        nights = (self._night_of(local) - self._night_of(last.astimezone(self._zone))).days if last else 1
        return after_night(state.character, day, local.astimezone(UTC), self._born, nights=max(1, nights))

    def _night_of(self, local: datetime) -> date:
        """Return the date on which the night of a time began, or the last night before it."""
        return (local - timedelta(hours=self.comfort.night_hours[0])).date()

    # ---------- what comes in ----------

    def sense(self, reading: Reading) -> bool:
        """Store a reading. Call `tick` afterwards to notice what it means."""
        return self.store.add_reading(reading)

    def tick(self, now: datetime) -> Moment | None:
        """Look at the body, and live a moment if something happened. Also call it when no readings arrive."""
        with self._lock:
            now = now.astimezone(UTC)  # in one timezone, because of summer time
            state = self._awake(now)
            if self.switches.memory:
                state = self._with_room(state, now)
            self._body = self._look(now)
            event = notice(now, self._body, state, self.store, comfort=self.comfort, settings=self.settings)
            if event is None and state is self.state:
                mood = released(state.mood, self._body, now.astimezone(self._zone), self.settings)
                if mood is not state.mood:  # once, when a need has quietly passed
                    self.state = state = state.model_copy(update={"mood": mood})
                    self.store.save_state(state)
            if event is None and state is self.state and not self._is_night(now.astimezone(self._zone)):
                want = calls(state, now, self.settings)
                if want and (want.kind == "curiosity" or (
                    may_reach_out(state, now, is_night=False, settings=self.settings)[0] and self._may_write(state, None, now)[0]
                )):
                    # Not saved before the next moment, like `sleep_until`
                    self.state = woken_by(state, want, now)
            if event is None and state is self.state and self._minds_people():
                self.state = planned(state, now, dice=self._dice, settings=self.settings, is_night=self._is_night_at)
                if self._left_open(self.state, now):
                    self.state = woken(self.state, now)
            return self._live(self._with_giver(event, state, now), state, now) if event else None

    def _with_giver(self, event: Event, state: LifeState, now: datetime) -> Event:
        """Say of water from the caretaker that somebody gave it, so that nobody it talks with is taken for them."""
        if not self._has_caretaker or EventKind.WATERED not in event_keys(event) or has_watered_itself(state, now):
            return event

        def told(fact: Fact) -> Fact:
            is_it = NEWS_OF_WATER in fact.text
            return fact.model_copy(update={"text": f"{fact.text} {WATERED_BY_SOMEBODY}"}) if is_it else fact

        return event.model_copy(update={"facts": tuple(map(told, event.facts))})

    def receive_water(self, now: datetime, who: str | None = None) -> Moment:
        """Live the moment in which somebody is seen to water it. Without a name they are credited with nothing."""
        with self._lock:
            now = now.astimezone(UTC)
            state = self._awake(now)
            self._body = self._look(now)
            who = " ".join(who.split()) if who else None
            who = who if who and is_name(who) and key_of(who) != key_of(self.name) and not self._is_plant(who) else None
            text = f"{who} watered you." if who else WATERED_BY_SOMEBODY
            fact = Fact(text=text, sensors=(Sensor.SOIL_MOISTURE,))
            return self._live(Event(kind=EventKind.WATERED, time=now, who=who, facts=(fact,)), state, now)

    def sleep_through(self, start: datetime, end: datetime) -> None:
        """Keep that it did not live between two times, because the program was off, so that nothing is felt about them.

        Raises:
            StoreError: It could not be saved
        """
        with self._lock:
            if self.state is None or end <= start:
                return
            gap = Span(start=start.astimezone(UTC), end=end.astimezone(UTC))
            state = after_gap(self.state, gap, exchanges_kept=self.settings.exchanges_kept)
            self.store.save_state(state)
            self.state, self._body = state, state.body

    def _with_room(self, state: LifeState, now: datetime) -> LifeState:
        """Take in the day that ended, once. Not saved before the next moment; after a crash it is worked out again."""
        try:
            room = with_day_that_ended(state.room, now, self.store, self._zone)
        except (ArithmeticError, LookupError, TypeError, ValueError):  # one odd day may not stop the plant from living
            self._logger.exception("A day told nothing of the room")
            room = without_day(state.room, now, self._zone)
        if room is state.room or self.state is None:
            return state
        is_same = state is self.state
        self.state = self.state.model_copy(update={"room": room})
        return self.state if is_same else state.model_copy(update={"room": room})

    def notice_sign(self, now: datetime, who: str, *, is_kind: bool) -> None:
        """Take in a small sign that somebody gave to its words, such as a heart. No moment is lived and no model is asked.

        Raises:
            StoreError: It could not be saved
        """
        with self._lock:
            now = now.astimezone(UTC)
            is_person = is_name(who) and not self._is_plant(who) and key_of(who) != key_of(self.name)
            if self.state is None or not self.switches.opinions or not is_person:
                return
            state = self._awake(now)
            line = Exchange(time=now, speaker="surroundings", text=f"{who} {'liked' if is_kind else 'did not like'} what you said.")
            state = state.model_copy(update={
                "opinions": after_sign(state.opinions, who, now, self.settings, is_kind=is_kind),
                "exchanges": (*state.exchanges, line)[-self.settings.exchanges_kept :],
            })
            self.store.save_state(state)
            self.state = state

    def notice(self, text: str, now: datetime, *, is_answer: bool) -> None:
        """Take in something that happened around it, in a neutral sentence. No moment is lived; it can think of it in its own time.

        `is_answer` is for what people did in answer to its own words.

        Raises:
            StoreError: It could not be saved
        """
        with self._lock:
            if self.state is None:
                return
            now = now.astimezone(UTC)
            state = self._awake(now)
            line = Exchange(time=now, speaker="surroundings", text=text)
            update = {"exchanges": (*state.exchanges, line)[-self.settings.exchanges_kept :]}
            if is_answer:
                update |= {"unanswered": 0, "wakes_at": now, "wakes_because": "People answered something that you asked everybody."}
            state = state.model_copy(update=update)
            self.store.save_state(state)
            self.state = state

    def hear(
        self, message: str, now: datetime, who: str | None = None, *,
        seen: str | None = None, is_vouched: bool = False, can_nod: bool = False, is_overheard: bool = False,
        is_addressed: bool = True, to: str | None = None,
    ) -> Moment:
        """Live the moment in which a person or another plant says something, and try to answer.

        Args:
            message: Their words; may be blank only with a photo
            now: The present time
            who: The name that they give. Without one they are unknown, whoever spoke before; a name that they say in the
                message counts for it, see `situation.event.who` of the moment
            seen: What a photo showed that they held up, in neutral sentences
            is_overheard: Others can read the answer too
            is_vouched: `who` is sure, because of an account; then no name in their words makes them somebody else
            can_nod: A sign can be given in place of an answer; the reason of the reply is then `NOD_REASON`
            is_addressed: The words are surely meant for the plant. False when that cannot be told; then what they mean decides,
                and of words to others it keeps only the line. The reason of the reply is then `OVERHEARD_REASON`, unless it joins in
            to: The name of the other person whom the words answer or tag, only for words that are not surely for the plant. They are
                then not for it, unless they hold its name or are a clear cry for help

        Raises:
            ValueError: If the message is blank
        """
        seen = " ".join(seen.split()) if seen else None
        message = message.strip() or (ONLY_A_PHOTO if seen else "")
        if not message:
            msg = "a message needs words"
            raise ValueError(msg)
        with self._lock:
            now = now.astimezone(UTC)
            state = self._awake(now)
            self._body = self._look(now)
            who = " ".join(who.split()) if who else None
            if who and not self._is_plant(who) and (not is_name(who) or key_of(who) == key_of(self.name)):
                who = None  # it could pass for the plant itself or for an instruction
            facts = (Fact(text=f"{A_PHOTO} {quoted(seen, SEEN_KEPT)}"),) if seen else ()
            to = None if is_addressed else self._other(to, who)
            event = Event(kind=EventKind.CHAT, time=now, message=message, who=who, to=to, seen=seen, facts=facts)
            self._is_vouched, self._can_nod, self._is_overheard = is_vouched and who is not None, can_nod, is_overheard
            self._is_addressed = is_addressed
            try:
                return self._live(event, state, now)
            finally:
                self._is_vouched = self._can_nod = self._is_overheard = False
                self._is_addressed = True

    def _other(self, to: str | None, who: str | None) -> str | None:
        """Return the name of whom words are for, None when that is the plant itself or whoever says them."""
        to = " ".join(to.split()) if to else ""
        if not to or key_of(to) in {key_of(name) for name in (who, self.name) if name}:
            return None
        return to if is_name(to) else SOMEBODY_ELSE

    def join_later(
        self, now: datetime, who: str | None, text: str, is_still_open: Callable[[], bool] = lambda: True,
    ) -> Moment | None:
        """Look again at something that somebody asked everybody and nobody answered, and perhaps answer it.

        Nobody listens to the words again, and the line in the talk stays the only one. `is_still_open` is asked once the remark is
        there and before anything is kept, because somebody can answer while the model writes.

        Returns:
            The moment with its remark; None when it stays out, or when the line is gone or answered

        Raises:
            StoreError: It could not be saved
        """
        with self._lock:
            now = now.astimezone(UTC)
            state = self._awake(now)
            asked = self._still_open(state, who, text.strip(), now) if self.switches.talking and self.switches.response else None
            if asked is None or asked.heard is None:
                return None
            self._body = self._look(now)
            local, heard, who = now.astimezone(self._zone), asked.heard, asked.situation.event.who
            before, person = self._mood_before(state.mood, local), find(state.opinions, who)
            manner = manner_beside(
                heard, person, state, apart_from_concern(before).pleasure, now, dice=self._dice, settings=self.settings, asked=asked.time,
            )
            if manner.does != "joins_in":
                return None
            event = Event(kind=EventKind.CHAT, time=now, message=text.strip(), who=who)
            state, self._is_overheard = state.model_copy(update={"talks_with": who}), True
            try:
                reply, state = self._joined(self._situation(event, local), state, before, heard, person, manner, "later")
                if not reply.text or not is_still_open():
                    return None
                event = event.model_copy(update={"message": ASKED_BEFORE})
                moment = self._moment_beside(self._new_id(event, now), self._situation(event, local), before, heard, reply)
                return self._kept(moment, event, state, state.urge, (), (), [])
            finally:
                self._is_overheard = False

    def _still_open(self, state: LifeState, who: str | None, text: str, now: datetime) -> Moment | None:
        """Return the moment in which somebody asked everybody this, unless that is long ago or somebody spoke to them since."""
        key = key_of(who)
        places = [
            place for place, line in enumerate(state.talk)
            if line.speaker == "person" and line.is_overheard and line.text == text and key_of(line.who) == key
        ]
        if not places or is_over(state, now, self.settings):
            return None
        asked = state.talk[places[-1]].time
        for line in state.talk[places[-1] + 1 :]:
            is_own = line.speaker == "plant" and key_of(line.who) in {key, key_of(None)}
            is_by_others = line.speaker == "person" and line.is_overheard and key_of(line.who) != key
            if is_own or (is_by_others and (line.to is None or key_of(line.to) == key)):
                return None
        return next((
            one for one in self.store.moments(asked, asked)
            if one.heard and one.heard.asks_everybody and _is_beside(one) and one.situation.event.message == text
        ), None)

    def forget(self, name: str, text: str) -> bool:
        """Forget something that somebody told about their own life, with the words in which they told it.

        Returns:
            Whether it was known

        Raises:
            StoreError: It could not be saved; it is then still known
        """
        with self._lock:
            known = find(self.state.opinions, name) if self.state else None
            if self.state is None or known is None:
                return False
            _, gone = without(known, text)
            if not gone:
                return False
            self._forget(self._forgetting(known.name, gone, self.state))
            return True

    def forget_everything(self, name: str) -> bool:
        """Forget all that somebody ever said, what is known of them, and their jokes, photos, scores and what was left open with them.

        Returns:
            Whether there was anything

        Raises:
            StoreError: It could not be saved; everything is still there then
        """
        with self._lock:
            if self.state is None:
                return False
            known, things = find(self.state.opinions, name), self._everything_of(name, self.state)
            facts = known.known if known else ()
            if not facts and not things.is_any:
                return False
            self._forget(self._forgetting(name, facts, self.state).and_things(things, self.store.moments))
            return True

    def has_anything_of(self, name: str) -> bool:
        """Tell quickly whether there can be anything that `forget_everything` would take away: it knows them, or keeps something."""
        state = self.state
        return state is not None and (find(state.opinions, name) is not None or all_things(state, name).is_any)

    def _everything_of(self, name: str | None, state: LifeState) -> Things:
        """Return all that somebody ever said, with everything else besides facts that is kept of them. It reads the whole life."""
        return all_things(state, name) | all_said(self.store.moments(), name)

    def _forgetting(self, name: str | None, gone: Sequence[Known], state: LifeState) -> Forgetting:
        return Forgetting.of(name, gone, state.opinions, self.store.moments)

    def _forget(self, gone: Forgetting) -> None:
        """Take it out of everything that was kept, and save that at once."""
        if self.state:
            after = gone.state(self.state)
            self.store.forget(gone, after)
            self._own_words.renew()
            self.state = after

    def _is_plant(self, name: str | None) -> bool:
        return name is not None and key_of(name) in self._plants

    def own_turn(
        self,
        now: datetime,
        *,
        mind: FormFiller,
        world: World,
        messenger: Messenger | None = None,
        group: Group | None = None,
        may_go_on: Callable[[], bool] = lambda: True,
    ) -> OwnTurn:
        """Let it do what it wants by itself, until it wants to sleep.

        Raises:
            ServiceError: The model could not answer; nothing has happened then. After a look back it gets a short turn instead
        """
        with self._lock:
            now = now.astimezone(UTC)
            state = self._awake(now)
            self._body = self._look(now)
            local = now.astimezone(self._zone)
            settled_opinions = with_promises_settled(state.opinions, now, self.settings, was_watered=False)
            state = state.model_copy(update={"opinions": settled_opinions})
            state = looked_at(state, world.things(), now, lambda sensor, time: self.store.value_at(sensor, time, within_minutes=10))
            state, looked_back = self._looked_back(state, mind, now)
            last = next(iter(self.store.moments(now - timedelta(hours=LINGERS_HOURS), now)[-1:]), None)
            has_feelings = self.switches.body or self.switches.reasoning

            def look_around() -> tuple[str, ...]:
                body = self._look(now)
                return tuple(fact.text for fact in body.facts) if body else ()

            around = Surroundings(
                now=local,
                look=look_around,
                feeling=feeling_in_words(current(self._mood_before(state.mood, local))) if has_feelings else None,
                reasons=last.reasons if last else (),
                recall=lambda text: self._about(text, now),
                is_night=self._is_night(local),
                name=self.name,
                plants=messenger.names() if messenger else (),
                ask_plant=messenger.say if messenger else None,
                learn_from=lambda state, name, text, answer: self._after_side_talk(state, name, text, answer, now),
                measure=lambda: self._measured(now),
                may_write=lambda state, name: self._may_write(state, name, now),
                group=group,
                own_notes=lambda state: by_itself(state.own_mind) if self.switches.own_mind else (),
                made_up=lambda state, name, text: self._made_up(state, name, text, now),
            )
            if left_open := self._left_open(state, now, in_channel=group is not None):
                answers_open = state.unanswered
                around = around._replace(left_open=left_open, may_write=lambda state, name: (
                    (False, SAID_IT) if state.unanswered > answers_open else self._may_write(state, name, now)
                ))
            earlier = self.store.turns(3)
            if looked_back and not may_go_on():  # somebody waits, and that was a call already
                return self._short_turn(looked_back, state, now)
            try:
                turn, after = take_turn(
                    state, around, mind=mind, world=world, settings=self.settings, earlier=earlier, may_go_on=may_go_on,
                )
            except ServiceError:
                if not looked_back:
                    raise
                return self._short_turn(looked_back, state, now)
            turn = turn.model_copy(update={"acts": (*looked_back, *turn.acts)})
            after = after_coming_back(after, left_open, now)
            if self.switches.talking:
                turn, after = self._after_talking(turn, after, now)
            self.store.save_turn(turn, after)
            self.state = after
            return turn

    def _short_turn(self, acts: tuple[Act, ...], state: LifeState, now: datetime) -> OwnTurn:
        """Keep a turn in which it only looked back."""
        wakes_at, why = now + SOON, "You had only looked back."
        turn = OwnTurn(
            id=f"{now.astimezone(self._zone).isoformat()}-own-time", time=now,
            woke_because=state.wakes_because or "You woke up by yourself.",
            acts=acts, wakes_at=wakes_at, why=why,
        )
        state = state.model_copy(update={"wakes_at": wakes_at, "wakes_because": why, "last_turn": now})
        self.store.save_turn(turn, state)
        self.state = state
        return turn

    # ---------- coming back later, and jokes ----------

    def _minds_people(self) -> bool:
        """Tell whether it comes back to what was left open and keeps jokes: on together with what it wants to do in a talk."""
        return self.switches.talking and self.switches.impulses

    def _is_night_at(self, time: datetime) -> bool:
        return self._is_night(time.astimezone(self._zone))

    def _left_open(self, state: LifeState, now: datetime, *, in_channel: bool = False) -> LeftOpen | None:
        """Return what it may come back to now."""
        if not state.later.left_open or not self._minds_people():
            return None
        return due_later(
            state, now, settings=self.settings, is_night=self._is_night_at(now), in_channel=in_channel,
            may_write=lambda name: self._may_write(state, name, now)[0],
        )

    def _after_hearing(self, state: LifeState, event: Event, heard: Heard | None, now: datetime) -> LifeState:
        """Let go of what was open with whoever speaks, and of jokes that they call a secret."""
        if heard is None or self._is_plant(event.who) or not self._minds_people():
            return state
        message = event.message or ""
        return after_words_on_jokes(after_words_on_later(state, message, heard, now, name=self.name), message, heard, now)

    def _after_answering(
        self, state: LifeState, event: Event, heard: Heard | None, wants: tuple[Impulse, ...] | None, reply: Reply | None,
        joke: Offered | None, now: datetime,
    ) -> LifeState:
        """Keep what this moment leaves open, and what they laugh about."""
        if heard is None or wants is None or not self._minds_people():
            return state
        state = after_leaving_open(state, event, heard, wants, reply, now, self.settings, is_open=self._is_overheard)

        def moment_at(time: datetime) -> Moment | None:
            return next((one for one in self.store.moments(time, time) if one.situation.event.message is not None), None)

        return after_joking(
            state, event, heard, reply.text if reply else None, now, self.settings,
            told=joke, moment_at=moment_at, is_open=self._is_overheard, name=self.name,
        )

    def _joke(
        self, event: Event, heard: Heard | None, state: LifeState, manner: Manner | None, wants: tuple[Impulse, ...] | None,
    ) -> Offered | None:
        """Return a joke on which it may play in this answer. It gives the same one each time for the same words."""
        is_limited = manner is not None and (manner.does != "answers" or manner.words is not None or manner.is_free)
        if heard is None or wants is None or is_limited or not self._minds_people():
            return None
        is_first = not any(line.speaker == "plant" for line in for_ears_of(event.who, state.talk))

        def chance() -> float:
            found, day = self._dice(f"joke {event.time.isoformat()}"), self._dice(f"of its day {event.time.isoformat()}")
            if not is_first:
                return found
            return 1.0 if day < TELLS_OF_ITS_DAY else found * (1 - TELLS_OF_ITS_DAY)  # never with news of its day, as often as ever

        return offered(
            state, event, heard, now=event.time, settings=self.settings, chance=chance, impulse=wants[0].name if wants else None,
            is_first=is_first, is_open=self._is_overheard, name=self.name,
        )

    # ---------- how much it feels like talking ----------

    def _pleasure(self, state: LifeState, now: datetime) -> float:
        return apart_from_concern(self._mood_before(state.mood, now.astimezone(self._zone))).pleasure

    def _may_write(self, state: LifeState, name: str | None, now: datetime) -> tuple[bool, str]:
        """Tell whether it feels like writing first, and why not."""
        if not self.switches.talking:
            return True, ""
        person = find(state.opinions, name) if name else None
        return may_write(state, person, self._pleasure(state, now), now, dice=self._dice, settings=self.settings)

    def _after_talking(self, turn: OwnTurn, state: LifeState, now: datetime) -> tuple[OwnTurn, LifeState]:
        """Let what it said in a turn of its own tire it, and see to it that it wakes up when it can answer what is still open."""
        for act in turn.acts:
            if act.action in {"say", "poll"} and act.is_done:
                state = tired_by(state, now, self.settings.talk_plant_tires if self._is_plant(act.to) else 1.0, self.settings)
                state = self._checked_on(state, act.to, now)
        can_answer = self._answers_at(state, now)
        if can_answer is None:
            return turn, state
        if can_answer > now:
            if can_answer < turn.wakes_at:
                turn = turn.model_copy(update={"wakes_at": can_answer, "why": RESTED_AGAIN})
                state = state.model_copy(update={"wakes_at": can_answer, "wakes_because": RESTED_AGAIN})
        elif turn.acts[-1].action == "sleep":
            is_night = self._is_night(now.astimezone(self._zone))
            if may_reach_out(state, now, is_night=is_night, settings=self.settings)[0]:
                state = let_go(state)  # it saw what was open, could answer, and chose to sleep
        return turn, state

    def _checked_on(self, state: LifeState, to: str | None, now: datetime) -> LifeState:
        """Keep that it wrote unasked, to somebody or, during a talk, to whoever talks with it."""
        return after_checking_on(state, to or (state.talks_with if goes_on(state, now, self.settings) else None), now)

    def _answers_at(self, state: LifeState, now: datetime) -> datetime | None:
        return answers_at(state, now, self.settings, self._after_the_night)

    def _after_the_night(self, time: datetime) -> datetime:
        """Return a time itself, or the end of the night in which it falls."""
        local = time.astimezone(self._zone)
        if not self._is_night(local):
            return time
        end = local.replace(hour=self.comfort.night_hours[1], minute=0, second=0, microsecond=0)
        return (end if end > local else end + timedelta(days=1)).astimezone(UTC)

    def feels_like_talking(self, now: datetime) -> dict[str, Any]:
        """Tell how much it feels like talking, in words and as chances, to whoever talks with it now or else to anybody."""
        state, settings = self.state, self.settings
        if state is None or not self.switches.talking:
            return {"words": "", "chances": None, "quiet_until": None}
        person = find(state.opinions, state.talks_with) if state.talk and not is_over(state, now, settings) else None
        pleasure, local = self._pleasure(state, now), now.astimezone(self._zone)
        wish = chances(state, person, pleasure, now, settings)
        return {
            "words": talking_in_words(wish, state, person, pleasure, local, settings),
            "chances": {name: round(value, 2) for name, value in wish._asdict().items()},
            "quiet_until": state.talked.quiet.end if state.talked.quiet and is_quiet(state, now) else None,
        }

    def _manner(
        self, event: Event, heard: Heard | None, person: Opinion | None, state: LifeState, told: Sequence[str],
        wants: tuple[Impulse, ...] = (),
    ) -> Manner | None:
        """Decide how a person's words are answered; None is as ever, and so are the words of another plant."""
        if not self.switches.talking or event.message is None or self._is_plant(event.who):
            return None
        manner = manner_of(
            event, heard, person, state, apart_from_concern(state.mood).pleasure, dice=self._dice, settings=self.settings,
            must_say_sorry=must_say_sorry(told),
            asks_times=asks_times(wants, has_just_asked="?" in "".join(self._own_lines(event, state)[-1:])) if wants else 1.0,
        )
        is_plain = manner is not None and manner.does == "answers" and not manner.is_free
        lines = for_ears_of(event.who, state.talk)
        has_answered = bool(lines) and lines[-1].speaker == "plant"  # one sign after the other would look like silence
        is_enough = self._can_nod and is_plain and has_answered and may_nod(event, heard, person, state, self.settings)
        if is_enough and self._dice(f"nod {event.time.isoformat()}") < self.settings.nod_chance:
            return Manner("nods", may_ask=False)
        return manner

    def _after_reply(self, state: LifeState, manner: Manner | None, reply: Reply | None, event: Event, heard: Heard | None) -> LifeState:
        """Keep what this moment did to how much it feels like talking."""
        if not self.switches.talking:
            return state
        if event.message is not None and not self._is_plant(event.who):
            return after_answer(state, manner, reply, event, heard, self.settings)
        if not reply or not reply.text:
            return state
        if event.message is None:
            state = self._checked_on(state, None, event.time)
        return tired_by(state, event.time, self.settings.talk_plant_tires if event.message is not None else 1.0, self.settings)

    def _measured(self, now: datetime) -> dict[Sensor, float]:
        found = {sensor: self.store.value_at(sensor, now, within_minutes=10) for sensor in Sensor}
        return {sensor: value for sensor, value in found.items() if value is not None}

    def _after_side_talk(self, state: LifeState, name: str, text: str, answer: str, now: datetime) -> LifeState:
        """Learn from what another plant answered, as from words, and keep both lines apart from the talk with people."""
        lines = (*self._side_talk(state, name, now), Exchange(time=now, speaker="plant", text=text, who=name))
        if self.switches.opinions:
            heard = self._listener.listen(answer, lines, name, now=now.astimezone(self._zone))
            opinions = after_words(
                state.opinions, name, answer, heard, now, self.settings, kind="plant", own_name=self.name, has_spoken=True,
            )
            state = state.model_copy(update={"opinions": opinions})
        state = with_side_talk(state, name, (*lines, Exchange(time=now, speaker="person", text=answer, who=name)))
        noticed = Exchange(
            time=now, speaker="surroundings", text=f"You talked with {name}, another plant. It said {quoted(answer, 200)}",
        )
        exchanges = (*state.exchanges, noticed)
        return state.model_copy(update={
            "exchanges": exchanges[max(0, len(exchanges) - self.settings.exchanges_kept) :],
            "last_company": self._company_after(state, now),
            "fresh": self._fresh(state, Event(kind=EventKind.CHAT, time=now), now),
        })

    def _side_talk(self, state: LifeState, name: str | None, now: datetime) -> tuple[Exchange, ...]:
        """Return the talk that goes on with another plant."""
        lines = state.side_talks.get(key_of(name), ())
        is_old = not lines or now - lines[-1].time > timedelta(minutes=self.settings.talk_pause_minutes)
        return () if is_old else lines

    @staticmethod
    def _company_after(state: LifeState, now: datetime) -> datetime:
        """Another plant is company too, but it eases only half of the want for people."""
        return now if state.last_company is None else state.last_company + (now - state.last_company) / 2

    def sleep_until(self, time: datetime, why: str) -> None:
        """Set when it wakes up by itself, when it could not decide that. Not saved before the next moment."""
        with self._lock:
            if self.state:
                self.state = self.state.model_copy(update={"wakes_at": time, "wakes_because": why})

    def _about(self, text: str, now: datetime) -> list[Memory]:
        memories = self.store.memories() if self.switches.memory else []
        # Alone it can think of what anybody told, but of a memory that several share only as of one of them
        memories = [
            view for one in memories if one.privacy != "secret"
            for name in (one.confided_by or (None,)) if (view := memory_for(name if one.privacy != "open" else None, one))
        ]
        if not memories:
            return []
        told = [" ".join(memory.facts) for memory in memories]
        try:
            wanted, *vectors = self._embedder.embed([text, *told])
            likeness = [sum(a * b for a, b in zip(wanted, vector, strict=True)) for vector in vectors]
        except ServiceError:
            likeness = [0.0] * len(memories)
        return about(text, memories, likeness, now, self.settings)

    def _fresh(self, state: LifeState, event: Event, now: datetime) -> Freshness | None:
        return freshness_after(state, event, now) if self._gets_bored else None

    def _is_night(self, local: datetime) -> bool:
        start, end = self.comfort.night_hours
        return start <= local.hour < end or (start > end and (local.hour >= start or local.hour < end))

    def _look(self, now: datetime) -> BodyState | None:
        dull = dullness(self.state, now)
        return look(
            now, self.store, self._body, comfort=self.comfort, settings=self.settings, sensitivity=self.traits.sensitivity, dullness=dull,
        )

    def _awake(self, now: datetime) -> LifeState:
        if self.state is None:
            self.state = LifeState.newborn(now, self._born.temperament)
        latest = max([self.state.mood.updated, *self.state.event_times.values()])
        is_back = latest - now > CLOCK_SLACK
        if is_back and not self._clock_is_back:
            self._logger.warning("The clock went back from %s to %s", latest, now)
        self._clock_is_back = is_back
        # Not kept before the next moment, because the clock may be right again at the next look
        return _not_ahead(self.state, now) if latest > now else self.state

    # ---------- one moment ----------

    def _live(self, event: Event, state: LifeState, now: datetime) -> Moment:  # noqa: PLR0914, PLR0915 - one value for each step
        settings, switches, notes = self.settings, self.switches, []
        local = now.astimezone(self._zone)
        situation = self._situation(event, local)
        before = self._mood_before(state.mood, local)
        moment_id = self._new_id(event, now)
        new: list[Memory] = []
        if is_over(state, now, settings):
            new = self._of_talk(state, moment_id, notes) if switches.memory else []
            state = without_talk(state).model_copy(update={"opinions": after_talk(state.opinions)})
        if self._is_plant(event.who):
            side = self._side_talk(state, event.who, now)
            state = state.model_copy(update={"talk": side, "talk_began": side[0].time if side else None, "talks_with": event.who})

        opinions = state.opinions  # from before these words
        heard, person, state = self._heard(event, with_talk(state, event, now, is_open=self._is_overheard), now, notes)
        if event.message is not None and event.who != state.talks_with:
            event = event.model_copy(update={"who": state.talks_with})
            situation, before = self._situation(event, local), self._mood_before(state.mood, local)  # bad news of theirs moved too
        if heard is not None and not heard.is_for_plant:
            if heard.is_personal or heard.is_secret or heard.problem:  # the word rules cannot tell what is personal
                event = event.model_copy(update={"message": TOLD_TO_OTHERS, "seen": None, "facts": ()})
                situation = self._situation(event, local)
            moment, state = self._beside(moment_id, situation, state, before, heard, person)
            return self._kept(moment, event, state, state.urge, (), new, notes)
        if heard is not None:
            before = met_by(before, key_of(state.talks_with), settings)
        recalled = self._recalled(situation, before, moment_id, now, state.model_copy(update={"opinions": opinions}), new)
        colour = self._colour(event, heard, person, state, now)
        judgement = None
        if switches.reasoning and self._judge.reads == "situation":
            judgement = self._judged(situation, recalled, None, now, notes, colour, heard)
        stir = self._stir(event, heard, person, judgement, state, now)
        appraisal, mood = self._felt(situation, judgement, recalled, before, stir)

        feeling = current(mood)
        wish = urge(state.model_copy(update={"mood": before}), appraisal, situation, now, settings)
        causes = self._reasons(situation, feeling, appraisal, judgement, before, recalled, state, person, heard, mood)
        state = self._learned(event, appraisal, state, now)
        told = self._opinion_told(event, state, now)
        is_hurt = heard is not None and not heard.leaves and self._may_ignore(heard, find(state.opinions, state.talks_with), now)
        felt_state = state.model_copy(update={"mood": mood})
        wants = self._wants(event, heard, person, felt_state)
        game, manner, wants = self._game(
            event, heard, felt_state, self._manner(event, heard, person, felt_state, told, wants or ()), wants,
            may_play=not is_hurt and not must_say_sorry(told),
        )
        choice = None if game else self._chosen(event, heard, person, felt_state, feeling, wants, now)
        reply = self._reply(
            situation, feeling, recalled, felt_state, wish, now, causes, told, heard, person, may_be_silent=is_hurt, manner=manner,
            wants=wants, game=game, choice=choice,
        )
        state = after_choosing(state, choice, reply.text if reply else None, now)
        state = self._after_game(self._after_notes(
            self._used_to(state, heard, person, wants, now, stir.counted), reply,
            BroughtUp() if game else self._brought_up(event, heard, felt_state, wants), now,
        ), game, reply, event, heard)
        if reply and reply.text:
            is_answer = event.message is not None
            is_need = event.kind == EventKind.NEED_UNMET
            state = (after_own_words(state, {state.talks_with: True}, reply.text, now, self.settings) if is_answer
                     else after_unasked(state, "", reply.text, now, self.settings, is_need=is_need))
        state = self._after_answering(
            # A move is no joke; but words that begin a game can hold a laugh at what was said before it
            self._after_reply(state, manner, reply, event, heard), event, heard,
            None if game and game.before else wants, None if game else reply,
            self._joke(event, heard, felt_state, manner, wants), now,
        )
        if switches.reasoning and self._judge.reads == "reply" and reply and reply.text:
            # Such a judge hears the feeling in the words, so the moment is felt again, now with reasoning
            judgement = self._judged(situation, recalled, reply.text, now, notes, colour, heard)
            appraisal, mood = self._felt(situation, judgement, recalled, before, stir)
        reflection = self._heard_itself(situation, appraisal, reply, notes)
        if reflection:
            mood = reflected(mood, reflection, settings)
        mood, closed = close_episodes(mood, situation.body, local, settings)

        moment = Moment(
            id=moment_id,
            time=now,
            situation=situation,
            recalled=recalled,
            judgement=judgement,
            appraisal=appraisal,
            mood_before=before,
            mood_after=mood,
            feeling=feeling,
            reasons=causes,
            impulses=tuple(one.name for one in wants or ()),
            reply=reply,
            reflection=reflection,
            traits=self.traits if self.character.influences else None,
            switches=switches.model_dump(),
            heard=heard,
            opinion=told,
            is_game=game is not None and reply is not None and bool(reply.text),
            shown=choice.shown if choice and reply and reply.text else None,
        )
        if heard and heard.asks_to_forget:
            gone = self._let_go(heard, person, event, state)
            state, new = gone.state(state), [gone.memory(memory) for memory in new]
            event = event.model_copy(update={"message": REQUEST, "seen": None, "facts": ()})
            asked = heard.model_copy(update={"gist": "asked you to forget something", "forget": (), "facts": (), "own_fault_what": ""})
            situation = situation.model_copy(update={"event": event})
            moment = gone.moment(moment.model_copy(update={"situation": situation, "heard": asked}))
        return self._kept(moment, event, state, wish, closed, new, notes)

    def _beside(
        self, moment_id: str, situation: Situation, state: LifeState, before: MoodState, heard: Heard, person: Opinion | None,
    ) -> tuple[Moment, LifeState]:
        """Live the moment of words that were not for it: nothing is felt about them, and mostly nothing said."""
        event, feeling = situation.event, apart_from_concern(before)
        state = _with_trouble(state, heard, event.time)
        now, reply = event.time, Reply(text=None, reason=OVERHEARD_REASON) if self.switches.response else None
        manner = manner_beside(
            heard, person, state, feeling.pleasure, now, dice=self._dice, settings=self.settings, message=event.message or "",
        )
        if reply and self.switches.talking and manner.does == "joins_in":
            remark, state = self._joined(situation, state, before, heard, person, manner, "now")
            # Nobody waits for these words, so nobody needs to know why there are none
            reply = remark if remark.text else reply.model_copy(update={"model": remark.model})
        return self._moment_beside(moment_id, situation, before, heard, reply), state

    def _joined(
        self,
        situation: Situation,
        state: LifeState,
        before: MoodState,
        heard: Heard,
        person: Opinion | None,
        manner: Manner,
        beside: Beside,
    ) -> tuple[Reply, LifeState]:
        """Let it make a remark about words that were not for it; return that and the state after it. It can have nothing to add."""
        event, now = situation.event, situation.event.time
        own, state_then = apart_from_concern(before), state.model_copy(update={"mood": before})
        wants = impulses(heard, own, person, state_then, now, self.settings) if self._is_driven(heard, event) else None
        impulse = [read for one in wants[:1] for read in directions((one,), own, 0.5, with_length=False)] if wants else None
        notes = self._brought_up(event, heard, state, wants)
        looked, ids = self._looks_up(event, heard, state, wants)
        reply = respond(
            situation, current(before) if self.switches.body or self.switches.reasoning else None, (),
            state.model_copy(update={"mood": before}),
            model=self._model, settings=self.settings, name=self.name, language=heard.language, manner=manner.told,
            is_overheard=self._is_overheard, beside=beside,
            impulses=impulse, **self._told_notes(notes),
            shows_itself=wants is None or heard.about_plant,
            claims=self._claims(event, heard, state, person),
            **looked,
        )
        reply = reply.model_copy(update={"earlier": tuple(ids)}) if ids else reply
        reply = shaped(reply, manner, heard.language, who=state.talks_with, talk=state.talk)
        if not reply.text:
            return reply, state
        lines = for_ears_of(event.who, (*state.talk, *state.exchanges))  # a remark can repeat what they told before
        is_personal = bool(person and person.known) or any(line.is_personal or line.is_private for line in lines)
        state = after_own_words(state, {state.talks_with: True}, reply.text, now, self.settings)
        state = self._after_notes(state, reply, notes, now)
        return reply.model_copy(update={"is_personal": is_personal}), after_joining(state, now, self.settings)

    def _moment_beside(self, moment_id: str, situation: Situation, before: MoodState, heard: Heard, reply: Reply | None) -> Moment:
        return Moment(
            id=moment_id,
            time=situation.event.time,
            situation=situation,
            mood_before=before,
            mood_after=before,
            feeling=current(before),
            reply=reply,
            traits=self.traits if self.character.influences else None,
            switches=self.switches.model_dump(),
            heard=heard,
        )

    # ---------- games, and photos of itself ----------

    def _game(
        self, event: Event, heard: Heard | None, state: LifeState, manner: Manner | None, wants: tuple[Impulse, ...] | None, *,
        may_play: bool,
    ) -> tuple[Turn | None, Manner | None, tuple[Impulse, ...] | None]:
        """Return its move when words are one in a game or ask for one, with how it answers and what it wants: a move sets these aside.

        It begins no game while it wants quiet.
        """
        may_play = may_play and self.switches.talking and not event.seen and not self._is_plant(event.who)
        if heard is None or not event.message or not may_play:
            return None, manner, wants
        turn = turn_of(
            event.message, heard, event.who, state, event.time, is_open=self._is_overheard, dice=self._dice, name=self.name,
        )
        wants_quiet = manner is not None and manner.does in {"quiet", "says_quiet"}
        if turn is None or (turn.before is None and wants_quiet):
            return None, manner, wants
        return turn, Manner(), None if wants is None else ()

    def _after_game(self, state: LifeState, game: Turn | None, reply: Reply | None, event: Event, heard: Heard | None) -> LifeState:
        """Keep a move in a game, and how it looked on a photo. A move that was not said did not happen."""
        if heard is not None and event.seen and self.switches.memory and not self._is_plant(event.who):
            state = after_showing(
                state, event.message or "", event.seen, heard, event.who, event.time, self.name, is_open=self._is_overheard,
            )
        if game is None or heard is None or reply is None or not reply.text:
            return state
        return after_turn(state, game, reply.text, event.message or "", heard, event.who, event.time, is_open=self._is_overheard)

    def _played(self, situation: Situation, state: LifeState, heard: Heard, game: Turn) -> Reply:
        """Say its move in a game. It is told only how the game stands, so that nothing else gets in the way."""
        going_on = game.game or game.before
        reply = respond(
            situation, None, (), state, model=self._model, settings=self.settings, name=self.name,
            language=heard.language or (going_on.language if going_on else None),
            manner=game.told, is_overheard=self._is_overheard, shows_itself=False, guard=game.guard, in_game=True,
        )
        return reply.model_copy(update={"is_personal": heard.is_personal}) if reply.text else reply

    # ---------- impulses ----------

    def _is_driven(self, heard: Heard, event: Event) -> bool:
        """Tell whether words stir it and make it want something. The word rules see too little for that, and plants chat as ever."""
        is_understood = not heard.problem and heard.listener != RulesListener.name
        return self.switches.impulses and is_understood and not self._is_plant(event.who)

    def _wants(
        self, event: Event, heard: Heard | None, person: Opinion | None, state: LifeState,
    ) -> tuple[Impulse, ...] | None:
        """Return what words make it want to do; None when it is told what it feels instead."""
        feeling = apart_from_concern(state.mood)  # to be sad for somebody makes it no less willing or warm
        if heard is None or not self._is_driven(heard, event):
            return None
        if self._leaves_it_open(event, heard):
            return (Impulse("say your view", 1.0),)
        if self._asks_how_it_is(event, heard, state):
            heard = heard.model_copy(update={"asks_how_it_is": True})
        rested = chances(state, person, feeling.pleasure, event.time, self.settings).rested if self.switches.talking else 1.0
        words = straight(event.message or "")
        is_asked = heard.asks_view or (ASKS_SOMETHING.search(words) is not None and not WHY_THAT.fullmatch(words))
        tells_own = not is_asked and (bool(heard.facts) or TELLS_OWN.search(words) is not None)
        return impulses(
            heard, feeling, person, state, event.time, self.settings, rested=rested, is_asked=is_asked, tells_own=tells_own,
        )

    def _must_answer(self, event: Event, heard: Heard, state: LifeState, choice: Choice | None) -> bool:
        """Tell whether they ask for an answer of its own that it should not talk around.

        What it feels, and what it thinks of somebody it knows, it may keep to itself. Whoever is in trouble needs something else first.
        "Be honest" after a lie is about that lie: it stays with it or owns up, see `showing.py`.
        """
        if not heard.asks_view or heard.needs_help or heard.may_need_help or heard.leaves or heard.offence >= OFFENDED:
            return False
        if self._asks_how_it_is(event, heard, state) or (choice is not None and (choice.wants or choice.earlier)):
            return False
        return not self._asked_about(event, state)

    @staticmethod
    def _asked_about(event: Event, state: LifeState) -> list[Opinion]:
        """Return the people it knows of whom they ask its opinion, without whoever speaks."""
        if not ASKS_ABOUT.search(straight(event.message or "")):  # that the words are for it is known by now
            return []
        words = (event.message or "").casefold()
        return [
            one for one in state.opinions
            if one.kind == "person" and key_of(one.name) not in {key_of(state.talks_with), key_of(None)}
            and re.search(rf"\b{re.escape(key_of(one.name))}\b", words)
        ]

    def _chosen(
        self, event: Event, heard: Heard | None, person: Opinion | None, state: LifeState, feeling: Pad,
        wants: tuple[Impulse, ...] | None, now: datetime,
    ) -> Choice | None:
        """Return what it lets whoever speaks see of itself; None when it makes no choice about that."""
        if not self.switches.hides or heard is None or wants is None or event.message is None:
            return None
        disliked = tuple(
            line for one in self._asked_about(event, state)[:1] if liking(one, now, self.settings) < SPARES_BELOW
            for line in in_words(one, now, self.settings, to_others=True)
        )
        return choose(
            heard, straight(event.message), feeling, state, now, wants=wants, liked=liking(person, now, self.settings),
            sore=soreness(person, now, self.settings) if person else 0.0, is_group=self._is_overheard,
            chance=self._dice(f"shows {now.isoformat()}"), disliked=disliked,
            may_play=not ASKS_FOR_A_TALE.search(event.message) and self._claims(event, heard, state, person) is not None,
        )

    def _leaves_it_open(self, event: Event, heard: Heard) -> bool:
        """Tell whether they leave it to the plant what to talk about."""
        words = " ".join(re.sub(rf"\b{re.escape(self.name or 'plant')}\b", "", straight(event.message or ""), flags=re.IGNORECASE).split())
        is_grave = heard.needs_help or heard.may_need_help or heard.offence or heard.own_fault or heard.their_mood < VERY_SAD
        return not is_grave and GIVES_NOTHING.fullmatch(words) is not None

    @staticmethod
    def _asks_how_it_is(event: Event, heard: Heard, state: LifeState) -> bool:
        """Tell whether they ask how it is, also when only the plainest words show it, or ask why right after that."""
        words, before = straight(event.message or ""), state.talked
        goes_on_about_it = before.impulse == "say how it is" and before.impulse_to == key_of(state.talks_with) and ONLY_WHY.fullmatch(words)
        return heard.asks_how_it_is or bool(ABOUT_ITSELF.search(words)) or bool(goes_on_about_it)

    def _used_to(
        self, state: LifeState, heard: Heard | None, before: Opinion | None, wants: tuple[Impulse, ...] | None, now: datetime,
        counted: Mapping[str, float] = NOTHING_COUNTED,
    ) -> LifeState:
        """Keep what it wanted, and let it get used to how whoever speaks talks with it."""
        if heard is None:
            return state
        state = _with_trouble(state, heard, now)  # also when no model could tell what the words mean
        if wants is None:
            return state
        state = with_impulse(state, wants, now, heard)
        speaker = find(state.opinions, state.talks_with)
        if speaker is None:
            return state
        after = used_to(speaker, heard, liking(before, now, self.settings), self.settings, counted=counted)
        return state.model_copy(update={"opinions": tuple(after if one is speaker else one for one in state.opinions)})

    def _shows_itself(self, situation: Situation, heard: Heard, state: LifeState) -> bool:
        """Tell whether its body and feeling belong in this answer: they talk about it, or a need is urgent and it has not said so yet."""
        event = situation.event
        if heard.needs_help or heard.may_need_help:
            return self._asks_how_it_is(event, heard, state)  # what it feels itself is nothing to bring up now
        if heard.about_plant or self._asks_how_it_is(event, heard, state) or is_asked(situation, state.talk):
            return True
        has_spoken = any(line.speaker == "plant" for line in for_ears_of(event.who, state.talk))
        needs = situation.body.needs if situation.body else ()
        is_bad = any(one.reliable and one.comfort is not None and one.comfort < self.settings.urgent_comfort for one in needs)
        return is_bad and not has_spoken

    def _driven(
        self, situation: Situation, heard: Heard, state: LifeState, manner: Manner | None, wants: tuple[Impulse, ...],
        choice: Choice | None = None,
    ) -> dict[str, Any]:
        """Return what `respond` is told of its impulses."""
        event = situation.event
        # Whoever is limited by being tired or by a goodbye gets that limit alone, not a second one beside it
        is_plain = (manner is None or (manner.words is None and not manner.is_free)) and not heard.leaves
        if heard.leaves:
            wants = tuple(one for one in wants if one.name in AT_GOODBYE)
        cares = bool(wants) and wants[0].name in CARING
        is_tale = not cares and bool(ASKS_FOR_A_TALE.search(event.message or ""))  # it has a length and a wish of its own
        chance = self._dice(f"length {event.time.isoformat()}")
        joke = self._joke(event, heard, state, manner, wants)
        extra = choice.extra if choice else ()
        return {
            "joke": joke.text if joke else None,
            "impulses": extra if is_tale else extra + directions(
                choice.instead_of(wants) if choice else wants, _tone(state, choice), chance, with_length=is_plain,
                earlier=self._own_lines(event, state),
                concern=state.mood.concern_for(key_of(state.talks_with)),
                must_answer=self._must_answer(event, heard, state, choice),
            ),
            "meant": self._meant(event, state),
            **self._told_notes(self._brought_up(event, heard, state, wants)),
            "shows_itself": self._shows_itself(situation, heard, state),
        }

    @staticmethod
    def _meant(event: Event, state: LifeState) -> str | None:
        """Return its own words that a short "why" is about: the last line of all if that was its own, else its last one to them."""
        if not WHY_THAT.fullmatch(straight(event.message or "")):
            return None
        talk = for_ears_of(event.who, state.talk)
        own = [
            line.text for line in talk if line.speaker == "plant" and (line is talk[-1] or key_of(line.who) == key_of(event.who))
        ]
        return own[-1] if own else None

    def _of_its_day(self, event: Event, heard: Heard | None, state: LifeState, person: Opinion | None, now: datetime) -> str | None:
        """Return one thing that happened to it since it last talked with this person, for the first words of a talk.

        They may not have asked for anything else, and be well. Since it is from after their last talk, nobody hears it twice.
        """
        if heard is None or heard.their_mood <= SAD or heard.is_private or heard.is_secret:
            return None
        if any(line.speaker == "plant" for line in for_ears_of(event.who, state.talk)):
            return None
        words = straight(event.message or "")
        if (heard.asks_view or ASKS_SOMETHING.search(words)) and not self._asks_how_it_is(event, heard, state):
            return None
        if self._dice(f"of its day {now.isoformat()}") >= TELLS_OF_ITS_DAY:
            return None
        yesterday = now - timedelta(days=1)
        since = max(person.last, yesterday) if person else yesterday
        found = [
            one for one in self.store.moments(since, now)
            if one.time > since and one.situation.event.message is None and one.situation.event.kind in OF_ITS_DAY
            and one.situation.event.facts
        ]
        if not found:
            return None
        chosen = min(found, key=lambda one: (OF_ITS_DAY.index(one.situation.event.kind), -one.time.timestamp()))
        return f"{ago(chosen.time, now)}: {' '.join(fact.text for fact in chosen.situation.event.facts)}"

    @staticmethod
    def _own_lines(event: Event, state: LifeState) -> list[str]:
        return [line.text for line in for_ears_of(event.who, state.talk) if line.speaker == "plant"]

    def _brought_up(self, event: Event, heard: Heard | None, state: LifeState, wants: Sequence[Impulse] | None) -> BroughtUp:
        """Return what comes to mind of its own notes. Nothing does while somebody needs it, or when they go."""
        if heard is None or not self._has_views(event, heard, state, wants):
            return BroughtUp()
        mind = fit_to_tell(state.own_mind, state.opinions, words_of_names(state.opinions))
        return brought_up(
            mind, event.message or "", lambda key: self._dice(f"{key} {event.time.isoformat()}"),
            since=state.talk_began, is_about_it=heard.about_plant, is_open=self._leaves_it_open(event, heard),
            asks_why=ASKS_WHY.search(event.message or "") is not None,
        )

    def _has_views(self, event: Event, heard: Heard, state: LifeState, wants: Sequence[Impulse] | None) -> bool:
        """Tell whether this is a talk for views of its own: not while somebody needs it, nor when they go."""
        if not self.switches.own_mind or wants is None:
            return False
        is_open = self._leaves_it_open(event, heard)
        is_theirs = heard.needs_help or heard.may_need_help or heard.is_private or heard.their_mood <= SAD or heard.own_fault
        trouble = state.talked.trouble.get(key_of(state.talks_with))
        is_after_trouble = trouble is not None and event.time - trouble <= TROUBLE_LASTS
        cares = bool(wants) and wants[0].name in CARING
        return not any((heard.leaves, is_after_trouble, cares, is_theirs and not is_open))

    def _looks_up(
        self, event: Event, heard: Heard, state: LifeState, wants: Sequence[Impulse] | None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Return what `respond` is told of its earlier words, and a list of the moments that these are from, which it can add to."""
        ids: list[str] = []
        seen: list[str] = []
        if event.message is None or WHY_THAT.fullmatch(straight(event.message)) or not self._has_views(event, heard, state, wants):
            return {}, ids

        def look_up(text: str, *, is_draft: bool = True) -> tuple[str, ...]:
            found = self._own_words.about(
                text, state, event.time, is_plant=self._is_plant, name=self.name,
                who=None if self._is_overheard else event.who, without=ids, seen=" ".join(seen), is_draft=is_draft,
            )
            seen.extend((text, *(f"{one.asked} {one.answer}" for one in found)))
            ids.extend(one.id for one in found)
            return earlier_in_words(found, event.time)

        is_claimed = TELLS_WHAT_IT_SAID.search(straight(event.message)) is not None
        return {"said": look_up(event.message, is_draft=False), "look_up": look_up, "is_claimed": is_claimed}, ids

    def _claims(
        self, event: Event, heard: Heard | None, state: LifeState, person: Opinion | None, recalled: Sequence[RecalledMemory] = (),
    ) -> Claims | None:
        """Return what its answer is held against, so that it makes nothing up. None while somebody needs it, is hurt or goes."""
        if not self.switches.own_mind or heard is None or event.message is None or ASKS_FOR_A_TALE.search(event.message):
            return None  # a story may be made up
        is_grave = heard.needs_help or heard.may_need_help or heard.their_mood <= SAD or heard.leaves
        is_theirs = heard.is_secret or heard.is_private or heard.asks_to_forget
        trouble = state.talked.trouble.get(key_of(state.talks_with))
        is_after_trouble = trouble is not None and event.time - trouble <= TROUBLE_LASTS
        if is_grave or is_theirs or is_after_trouble or heard.offence >= OFFENCE or heard.own_fault >= FAULT:
            return None
        memories = [one.memory for one in recalled]
        return self._held_against(state, event.who, person, event.time, message=event.message, memories=memories)

    def _held_against(
        self, state: LifeState, who: str | None, person: Opinion | None, now: datetime, *, message: str = "",
        memories: Sequence[Memory] = (),
    ) -> Claims:
        """Return what is known to have been said, as far as `who` may hear of it, and whoever else reads along."""
        is_open = self._is_overheard or key_of(who) == key_of(None)
        remembered, given = of_memories(one for one in memories if not is_open or one.privacy == "open")
        given += [one.text for one in person.known] if person and not is_open else []
        earlier = of_talk(for_ears_of(None if is_open else who, state.exchanges), is_now=False)
        others = [one for lines in state.side_talks.values() for one in of_talk(for_ears_of(who, lines), is_now=False)]
        in_view = in_view_of(who, state.talk, is_open=self._is_overheard)
        talk = [line for line in in_view if not (is_open and line.is_private)]
        return Claims(
            message, who, [*remembered, *others, *earlier, *of_talk(talk)], given=given,
            names=[one.name for one in state.opinions if one.kind in {"person", "plant"}],
            older=lambda words: self._own_words.lines(
                words, state, now, is_plant=self._is_plant, who=None if is_open else who,
            ),
        )

    def _made_up(self, state: LifeState, name: str | None, text: str, now: datetime) -> str | None:
        """Tell what is wrong with unasked words that hold something made up, None when nothing is."""
        if not self.switches.own_mind:
            return None
        person = find(state.opinions, name) if name else None
        if not self._held_against(state, name, person, now).found(text):
            return None
        memories = [view for one in self._about(text, now) if (view := memory_for(name, one))]  # it can just have thought of these
        found = self._held_against(state, name, person, now, memories=memories).found(text)
        return f"{WHY_WRONG[found[0].kind]} Say it without that, or leave it." if found else None

    @staticmethod
    def _told_notes(notes: BroughtUp) -> dict[str, Any]:
        return {"views": notes.views, "way": notes.way}

    @staticmethod
    def _after_notes(state: LifeState, reply: Reply | None, notes: BroughtUp, now: datetime) -> LifeState:
        """Keep that these notes came to mind, if it said anything."""
        is_used = reply is not None and reply.text
        return state.model_copy(update={"own_mind": after_use(state.own_mind, notes, now)}) if is_used else state

    def _looked_back(self, state: LifeState, mind: FormFiller, now: datetime) -> tuple[LifeState, tuple[Act, ...]]:
        """Let it go over its own notes when it is time for that, nobody talks with it, and there is something to look back at."""
        if not self.switches.own_mind or goes_on(state, now, self.settings) or not is_time(state, now, self.settings):
            return state, ()
        begins = seen_from(state, now)
        moments = self.store.moments(begins - TROUBLE_LASTS, now)
        if not (talks := talks_in_words(moments, state, begins, seen_to(now), is_plant=self._is_plant)):
            return state, ()
        feeling = feeling_in_words(current(self._mood_before(state.mood, now.astimezone(self._zone))))
        acts: tuple[Act, ...] = ()
        try:
            state, acts = look_back(state, talks, feeling, now, model=mind, settings=self.settings, name=self.name)
        except ServiceError:
            state = after_failing(state, now, self.settings)
            acts = (Act(thought="", action="look_back", result="You could not get to it now.", is_done=False),)
        self.store.save_state(state)  # it is paid for, whatever comes of the rest of this turn
        self.state = state
        return state, acts

    def _hushed(self, state: LifeState, who: str | None, now: datetime) -> LifeState:
        """Take the text of what somebody just said to others out of all that was kept, because they now call it a secret."""
        just_before = [one for one in self.store.moments(now - JUST_SAID, now) if _is_beside(one)]
        said = [one for one in just_before if key_of(one.situation.event.who) == key_of(who)]
        times = frozenset(one.time for one in said if one.situation.event.message not in {TOLD_TO_OTHERS, FORGOTTEN})
        state = state.model_copy(update={
            "looks": looks_without_secret(state.looks, who, now), "games": games_without_secret(state.games, who, now),
        })
        if not times or self.state is None:
            return state

        def without_text(kept: LifeState) -> LifeState:
            theirs = [(line, line.time in times and key_of(line.who) == key_of(who)) for line in kept.talk]
            return kept.model_copy(update={"talk": tuple(
                line.model_copy(update={"text": TOLD_TO_OTHERS}) if is_it else line
                for line, is_it in theirs if not is_it or line.speaker == "person"  # what it said of it can repeat it
            )})

        after = without_text(self.state)
        self.store.forget(Forgetting(key_of(who), times=times), after)
        self._own_words.renew()
        self.state = after
        return without_text(state)

    def _things_to_forget(self, state: LifeState, event: Event) -> Things:
        """Return what somebody means besides facts, also of before these words, which already closed what was left open with them."""
        lately = self.store.moments(event.time - timedelta(days=1), event.time)
        found = Things()
        for one in (self.state, state):
            found |= asked_things(one, lately, event.who, event.message or "", event.time) if one else Things()
        return found | all_said(self.store.moments(), event.who) if means_all(event.message or "") else found

    def _let_go(self, heard: Heard, person: Opinion | None, event: Event, state: LifeState) -> Forgetting:
        """Forget what somebody wants forgotten; return what has to go, the words of the asking among it."""
        facts = [one for text in heard.forget for one in (without(person, text)[1] if person else ())]
        if person and event.who and means_all(event.message or ""):
            facts = list(person.known)  # whichever the listener named
        gone = self._forgetting(event.who, facts, state)  # as it is now, because they can have given their name in these words
        things = self._things_to_forget(state, event)
        gone = gone.and_things(things, self.store.moments)
        if facts or things.is_any:
            self._forget(gone)
        return gone._replace(times=gone.times | {event.time}, messages=(*gone.messages, in_quotes(event.message or "")))

    # ---------- opinions ----------

    def _heard(
        self, event: Event, state: LifeState, now: datetime, notes: list[str],
    ) -> tuple[Heard | None, Opinion | None, LifeState]:
        """Find out what words mean; return that, the opinion of the speaker from before them, and the state after them."""
        if event.message is None:
            return None, None, state
        if not self.switches.opinions:
            return None, None, state.model_copy(update={"talks_with": event.who})
        known = find(state.opinions, event.who)
        guesses = {} if self._is_plant(event.who) else for_listener(state.room, event.message, now)
        heard = self._listener.listen(
            event.message,
            in_view_of(event.who, state.talk, is_open=self._is_overheard),
            event.who,
            known=[one.text for one in known.known] if known else (),
            now=now.astimezone(self._zone),
            **({"room": guesses} if guesses else {}),
            **({"to": event.to} if event.to else {}),
        )
        heard = as_a_guess(heard, event.message, event.who, state, now, is_open=self._is_overheard, name=self.name)
        heard = shrugged_off(taken_lightly(as_meant(heard)), self.settings)
        if heard.problem:
            notes.append(f"heard by {heard.listener}, because {heard.problem}")
        if heard.name and (self._is_plant(heard.name) or key_of(heard.name) == key_of(self.name)):
            heard = heard.model_copy(update={"name": None})  # nobody becomes a plant, or this one, by saying so
        if self._is_vouched:
            heard = heard.model_copy(update={"name": None})  # nor somebody else than the account says
        is_for_it = self._is_for_it(event, heard, state)
        heard = heard.model_copy(update={"is_for_plant": True}) if is_for_it else _said_to_others(heard, event.to)
        is_known = self._is_plant(event.who) or (event.who and heard.name and key_of(event.who) == key_of(heard.name))
        who = event.who if is_known else heard.name or event.who  # a name given in these words counts for them
        # Before these words count, or a promise that ran out could still be put off
        opinions = with_promises_settled(state.opinions, now, self.settings, was_watered=False)
        if event.who is None and who and all(line.who is None for line in state.talk):  # else it can have been anybody
            opinions = introduced(opinions, who, state.talk_began, now, self.settings)
            if state.talk and state.talk_began:
                opinions = spoke_nameless(opinions, who, state.talk_began, now)
            state = state.model_copy(update={
                "mood": concern_moved(state.mood, key_of(None), key_of(who), state.talk_began) if state.talk_began else state.mood,
                "talk": tuple(line if line.is_private else line.model_copy(update={"who": who}) for line in state.talk),
            })
        before = find(opinions, who)
        other = find(opinions, event.to) if event.to and not heard.is_for_plant else None  # it can be about their life too
        # Words about what others just told everybody are personal too
        wanted = _words_of_lives(opinions, before, other, *(find(opinions, line.who) for line in self._news_of_others(who, state)))
        gist = "" if heard.offence >= OFFENCE else heard.gist  # an insult is no part of somebody's life
        is_personal = heard.is_personal or bool(heard.facts) or shares(wanted, f"{event.message} {gist} {event.seen or ''}")
        # The word rules cannot tell what is personal, and only guessed that these words are for it
        is_personal = is_personal or (heard.problem is not None and not self._is_addressed)
        heard = heard.model_copy(update={"is_personal": is_personal})
        felt = heard  # what counts for the opinion of them
        if not heard.is_for_plant:
            is_told = is_personal or heard.is_secret
            heard = heard.model_copy(update={"gist": "" if is_told else heard.gist})  # it can repeat what they told
            felt = heard.model_copy(update={"effect": 0.0, "offence": 0.0})
        kind: OpinionKind = "plant" if self._is_plant(who) else "person"
        spoke = any(
            line.speaker == "plant" and now - line.time < SPOKE_LATELY and key_of(line.who) == key_of(who)
            for line in (*state.talk, *(line for line in state.exchanges if line.who))
        )
        if heard.is_for_plant or (heard.is_secret and before):  # a secret covers also what they told the plant just before
            opinions = after_words(
                opinions, who, event.message, felt, now, self.settings, kind=kind, own_name=self.name, has_spoken=spoke,
            )
        left = {key: time for key, time in state.left.items() if key != key_of(who)}
        if heard.leaves and kind == "person":
            left[key_of(who)] = now

        def kept(lines: Iterable[Exchange]) -> tuple[Exchange, ...]:
            return tuple(
                line.model_copy(update={"is_private": True})
                if heard.is_secret and now - line.time <= JUST_SAID and key_of(line.who) == key_of(who) and (line.who or line in state.talk)
                else line
                for line in lines
            )

        if heard.is_secret:
            state = self._hushed(state, who, now)
        room = state.room
        if kind == "person" and self.switches.memory:
            room = after_words_on_room(room, heard, before, who, now, self.settings)
        after = {
            "room": room,
            "opinions": opinions,
            "talks_with": who,
            "left": left,
            "talk": kept(state.talk),
            "exchanges": kept(state.exchanges),
            "awaited": with_lines(state.awaited, kept),
        }
        if state.talked.to_answer:
            after["talked"] = state.talked.model_copy(update={"to_answer": kept(state.talked.to_answer)})
        return heard, before, self._after_hearing(state.model_copy(update=after), event, heard, now)

    def _news_of_others(self, who: str | None, state: LifeState) -> list[Exchange]:
        """Return what others told of their own life in this talk, as far as `who` read it too. An answer can repeat it."""
        own = for_ears_of(who, state.talk)
        return [line for line in in_view_of(who, state.talk, is_open=self._is_overheard) if line not in own]

    def _is_for_it(self, event: Event, heard: Heard, state: LifeState) -> bool:
        """Tell whether words are meant for the plant, or cannot be left without an answer."""
        is_called = self.name is not None and is_named(event.message or "", (self.name,))
        # A joke that it is asked for and a tease are about it, unless they hold anything of people's own life
        is_theirs = heard.is_private or heard.is_personal or heard.is_secret or heard.facts or heard.may_need_help
        is_plainly = self.switches.impulses and not is_theirs and not heard.asks_everybody and (
            heard.tease >= TEASED or WANTS_A_TALE.fullmatch(event.message or "") is not None
        )
        is_plainly = is_plainly or (self.switches.talking and not is_theirs and is_move(
            event.message or "", event.who, state, event.time, is_open=self._is_overheard, name=self.name,
        ))
        is_plainly = is_plainly or (self._is_overheard and answers_it(state, event, heard))
        is_to_it = event.to is None and (heard.is_for_plant or is_plainly or self._asks_its_view(event, state))
        return self._is_addressed or is_to_it or heard.needs_help or is_called or self._is_plant(event.who)

    @staticmethod
    def _asks_its_view(event: Event, state: LifeState) -> bool:
        """Tell whether somebody asks "what do you think" while they talk with nobody else, so that the plant is meant.

        Somebody who talked with the plant lately and asks about another person also means the plant, whoever spoke in between.
        """
        message = event.message or ""
        if not ASKS_VIEW.search(message):
            return False
        key = key_of(event.who)
        others = [one.name for one in state.opinions if one.kind == "person" and key_of(one.name) not in {key, key_of(None)}]
        names = "|".join(map(re.escape, others))
        if names and (last := re.search(rf"(\w+) (?:{names})\W*$", message, re.IGNORECASE)):
            if last[1].casefold() not in BEFORE_A_NAME:
                return False  # it is asked of that person
            to_it = [line for line in state.talk if line.speaker == "person" and not line.is_overheard and key_of(line.who) == key]
            if to_it and event.time - to_it[-1].time <= TALKED_WITH_IT:
                return True
        overheard = [line for line in state.talk if line.is_overheard and line.speaker == "person"]
        lately = [line for line in overheard if event.time - line.time <= TALKS_TOGETHER]
        return not any(
            line.to is not None if key_of(line.who) == key else line.to is None or key_of(line.to) == key for line in lately
        )

    @staticmethod
    def _new_regret(state: LifeState, now: datetime) -> Regret | None:
        """Return what the plant has just come to regret."""
        speaker = find(state.opinions, state.talks_with)
        return next((one for one in speaker.regrets if one.time == now), None) if speaker else None

    def _stir(
        self, event: Event, heard: Heard | None, person: Opinion | None, judgement: Judgement | None, state: LifeState, now: datetime,
    ) -> _Stir:
        """Return what words stir up beside what the judge has felt."""
        counted = self._counted(judgement, state, now)
        is_driven = heard is not None and self._is_driven(heard, event)
        if heard is None or not is_driven:
            return _Stir(counted=counted)
        push = push_of(heard, person, now, self.settings, counted=counted)
        return _Stir(push, worry_about(heard, liking(person, now, self.settings)), key_of(state.talks_with), counted)

    def _counted(self, judgement: Judgement | None, state: LifeState, now: datetime) -> Mapping[str, float]:
        """Return what share of which scores the judge has already felt, so that the talk does not make it feel them again.

        A weak feeling has little grip on the one before it, so of small kindness and harshness most is left for the talk.
        """
        if judgement is None:
            return NOTHING_COUNTED
        names = FELT_BY_JUDGE | {"own_fault"} if self._new_regret(state, now) else FELT_BY_JUDGE
        return dict.fromkeys(names, grip_of(reasoned_strength(judgement)))

    def _colour(
        self, event: Event, heard: Heard | None, person: Opinion | None, state: LifeState, now: datetime,
    ) -> tuple[float | None, float, float | None]:
        """Return what the words do, None without words, what an old hurt, a regret or earlier events like this add, and the blame."""
        if heard:
            words, older = coloured(heard, person, now, self.settings)
            regret = self._new_regret(state, now)
            blame = blame_of(heard)
            if words >= 0 and not regret:  # then what hurts is only what they did before
                blame = 0.0 if heard.needs_help or heard.may_need_help else blame_left(person, now, self.settings)
            return words, max(-1.0, older - (self.settings.regret_weight * regret.size if regret else 0.0)), blame
        return None, lean(state.opinions, event, now, self.settings) if self.switches.opinions else 0.0, None

    def _learned(self, event: Event, appraisal: Appraisal | None, state: LifeState, now: datetime) -> LifeState:
        """Let an event itself leave an opinion, and see which promises came true."""
        if not self.switches.opinions:
            return state
        opinions = state.opinions
        if appraisal and event.message is None:
            opinions = after_event(opinions, event, appraisal.feeling.pleasure, now, self.settings)
        was_watered = EventKind.WATERED in event_keys(event)  # a touch can come with it, and then names the event
        by_itself = not event.who and (self._has_caretaker or has_watered_itself(state, now))  # or of somebody it does not know
        opinions = with_promises_settled(
            opinions, now, self.settings, was_watered=was_watered and not by_itself, by_itself=was_watered and by_itself, by=event.who,
        )
        if was_watered and event.who:
            opinions = after_gift(opinions, event.who, now, self.settings)
        return state.model_copy(update={"opinions": opinions})

    def _opinion_told(self, event: Event, state: LifeState, now: datetime) -> tuple[str, ...]:
        """Say what it thinks of whoever speaks, and of whom they talk about."""
        if event.message is None or not self.switches.opinions:
            return ()
        words = event.message.casefold()
        others = [
            one for one in state.opinions
            if one.kind != "event"
            and key_of(one.name) not in {key_of(state.talks_with), key_of(None)}
            and re.search(rf"\b{re.escape(key_of(one.name))}\b", words)
        ]
        speaker = find(state.opinions, state.talks_with)
        told = [in_words(speaker, now, self.settings)] if speaker else []
        told += [in_words(one, now, self.settings, to_others=True) for one in others[:2]]
        return tuple(text for texts in told for text in texts)

    def _between_them(self, person: Opinion | None, heard: Heard | None, state: LifeState, now: datetime) -> list[tuple[str, float]]:
        """Say what still hurts about whoever speaks, and what the plant just came to regret, each with how it pulls."""
        found: list[tuple[str, float]] = []
        if heard and person and person.hurts and (pull := coloured(heard, person, now, self.settings)[1]):
            worst = max(person.hurts, key=lambda one: one.left)
            name = "this person" if key_of(person.name) == key_of(None) else person.name
            found.append((f"It still hurts what {name} did, {ago(worst.time, now)}: {quoted(worst.what)}.", pull))
        if heard and (regret := self._new_regret(state, now)):
            found.append((f"It regrets its own words: it {quoted(regret.what)}.", -self.settings.regret_weight * regret.size))
        return found

    def _may_ignore(self, heard: Heard, person: Opinion | None, now: datetime) -> bool:
        is_worried = heard.needs_help or heard.may_need_help
        return is_hurt_by(person, now, self.settings) and not is_worried and not heard.apology

    def _kept(
        self,
        moment: Moment,
        event: Event,
        state: LifeState,
        wish: float,
        closed: Sequence[Episode],
        new: Sequence[Memory],
        notes: list[str],
    ) -> Moment:
        """Save a moment with the memories that it leaves, `new` ones among them, and go on from there."""
        now, switches = moment.time, self.switches
        is_night_due = self._is_night_due(state, moment.situation.time)
        memories = [*new, *self._remembered(moment, event, state, closed, new, notes, with_night=is_night_due)] if switches.memory else []
        character, steps = state.character, ()
        if is_night_due and switches.character:
            character, steps = self._after_night(
                list(map(_without_their_tone, (*self._last_day(state, now), moment))), state, moment.situation.time,
            )
        left = {"remembered": tuple(memory.id for memory in memories), "notes": tuple(notes), "character_steps": steps}
        moment = moment.model_copy(update=left)
        after = self._state_after(state, moment, event, wish, is_night_due=is_night_due)
        after = after.model_copy(update={"character": character, "last_night_step": moment.id if steps else state.last_night_step})
        # As they are kept, because a memory that several people share came up without the part of the others
        again = {item.memory.id for item in moment.recalled} - {memory.id for memory in new}
        whole = {memory.id: memory for memory in self.store.memories() if memory.id in again} if again else {}
        self.store.save_moment(
            moment,
            after,
            new_memories=memories,
            refreshed=[self._recalled_again(whole[item.memory.id], moment) for item in moment.recalled if item.memory.id in whole],
        )
        self.state = after  # only now, so that a failed save changes nothing
        return moment

    def _recalled_again(self, memory: Memory, moment: Moment) -> Memory:
        """Return a memory after it surfaced: stronger, and softer if it was painful and all is well now."""
        memory = refreshed(memory, moment.time, self.settings)
        if self.switches.character and is_well(moment.situation.body):
            return softened(memory, moment.time, self.settings)
        return memory

    def _last_day(self, state: LifeState, now: datetime) -> list[Moment]:
        """Return the moments since the last night, at most a day back."""
        yesterday = now - timedelta(days=1)
        return _with_names(self.store.moments(max(state.last_night_memory or yesterday, yesterday), now), state)

    def _situation(self, event: Event, local: datetime) -> Situation:
        """Collect what the plant faces. With body feeling off, measurements stay but nothing tells of needs."""
        body = self._body
        if self.switches.body:
            return Situation(time=local, event=event, body=body)

        def measured(facts: Iterable[Fact]) -> tuple[Fact, ...]:
            return tuple(fact for fact in facts if not fact.text.startswith(ABOUT_NEEDS))

        if body:
            body = body.model_copy(update={"needs": (), "facts": measured(body.facts), "gut": NEUTRAL, "gut_strength": 0.0})
        return Situation(time=local, event=event.model_copy(update={"facts": measured(event.facts), "needs": ()}), body=body)

    def _mood_before(self, mood: MoodState, local: datetime) -> MoodState:
        if self.switches.mood:
            return faded(mood, local, self.settings)
        return MoodState(updated=local, mood=self.settings.temperament)

    def _new_id(self, event: Event, now: datetime) -> str:
        first = f"{now.isoformat()}-{event.kind}"
        taken = sum(moment.id.startswith(first) for moment in self.store.moments(now, now))
        return f"{first}-{taken + 1}" if taken else first

    def _recalled(
        self,
        situation: Situation,
        mood: MoodState,
        moment_id: str,
        now: datetime,
        state: LifeState,
        new: Sequence[Memory],
    ) -> tuple[RecalledMemory, ...]:
        if not self.switches.recall:
            return ()  # without even reading them, which the lab checks
        who = situation.event.who if situation.event.message is not None else None
        memories = [view for one in (*self.store.memories(), *new) if (view := memory_for(who, one))]
        speaker = find(state.opinions, situation.event.who) if situation.event.message is not None else None
        relation = Relation(speaker.name, self._soreness(speaker, now)) if speaker and situation.event.who else None
        if situation.event.message is None:
            # Needs tell `recall` which trouble still goes on. Without body feeling only an open episode does
            open_since = [one.started for one in mood.episodes if one.need is None and one.event_kind == EventKind.NEED_UNMET]
            memories = [memory for memory in memories if not open_since or memory.time < min(open_since)]
        return recall(
            situation,
            current(mood),
            memories,
            now=now,
            embedder=self._embedder,
            settings=self.settings,
            switches=self.switches,
            rng=Random(f"{self._seed} {moment_id}"),  # noqa: S311 - equal draws after a restart
            talk=in_view_of(situation.event.who, state.talk, is_open=self._is_overheard),
            relation=relation,
        )

    def _soreness(self, person: Opinion, now: datetime) -> float:
        return soreness(person, now, self.settings) if is_hurt_by(person, now, self.settings) else 0.0

    def _judged(
        self,
        situation: Situation,
        recalled: Sequence[RecalledMemory],
        reply: str | None,
        now: datetime,
        notes: list[str],
        colour: tuple[float | None, float, float | None],
        heard: Heard | None = None,
    ) -> Judgement | None:
        given = judge_input(situation, recalled, self._recent(now))
        blame = colour[2]
        given = given.model_copy(update={
            "reply": reply, "words": colour[0], "lean": colour[1], "blame": blame,
            **({"caused_by": "person", "intent": heard.intent} if heard and blame is not None else {}),
        })
        try:
            judgement = self._judge.judge_situation(given)
        except ServiceError as error:
            notes.append(f"no judgement: {error}")
            return None
        if problem := getattr(self._judge, "last_problem", None):
            notes.append(f"judged by {judgement.judge}, because {problem}")
        # Of a judge that knows no blame, what the listener found counts
        return judgement if judgement.blame is not None else judgement.model_copy(update={"blame": blame})

    def _recent(self, now: datetime) -> tuple[str, ...]:
        """Return what happened in the last days, newest first, without measurements. What differs only in numbers is given once."""
        moments = self.store.moments(now - timedelta(days=RECENT_DAYS), now)
        facts = [fact.text for moment in reversed(moments) for fact in moment.situation.event.facts if fact.text.startswith(tuple(NEWS))]
        return _each_once(facts)[:RECENT_FACTS]

    def _felt(
        self,
        situation: Situation,
        judgement: Judgement | None,
        recalled: Sequence[RecalledMemory],
        before: MoodState,
        stir: _Stir,
    ) -> tuple[Appraisal | None, MoodState]:
        """Feel a moment, and what its words stir up beside that."""
        push, by = stir.push, key_of(situation.event.who)
        counted_on = trusting(judgement, situation.body, self.traits, self._born) if judgement else None
        appraisal = appraise(situation, counted_on, recalled, settings=self.settings, switches=self.switches)
        if appraisal is None:
            return None, cared(stirred(before, push, self.settings, by), stir.worry, stir.by, situation.time)
        if judgement and counted_on and counted_on.relief != judgement.relief:
            appraisal = appraisal.model_copy(update={"expected_relief": counted_on.relief})
        is_small_talk = situation.event.message is not None and not is_moving(pull_of_words(judgement, appraisal))
        mood = felt(before, appraisal, situation, self.settings, is_small_talk=is_small_talk)
        return appraisal, cared(stirred(mood, push, self.settings, by), stir.worry, stir.by, situation.time)

    def _reasons(
        self,
        situation: Situation,
        feeling: Pad,
        appraisal: Appraisal | None,
        judgement: Judgement | None,
        before: MoodState,
        recalled: Sequence[RecalledMemory],
        state: LifeState,
        person: Opinion | None,
        heard: Heard | None,
        mood: MoodState | None = None,
    ) -> tuple[str, ...]:
        if not (self.switches.body or self.switches.reasoning):
            return ()
        earlier = self.store.moments(situation.time - timedelta(hours=LINGERS_HOURS), situation.time) if self.switches.mood else []
        earlier = _for_ears_of(situation.event.who, _with_names(earlier, state))
        return reasons(
            situation,
            feeling,
            appraisal,
            judgement=judgement,
            before=before,
            recalled=recalled,
            earlier=earlier,
            settings=self.settings,
            resting=rest_in_words(self.character, self._born),
            between_them=self._between_them(person, heard, state, situation.event.time),
            dull=boredom_in_words(state, situation.event.time) if self.switches.body else None,
            stirred=mood.talk if mood else None,
            stirred_by_them=mood is None or mood.talk_by == key_of(situation.event.who),
            concern=mood.concern * CONCERN.pleasure if mood else 0.0,
            concern_theirs=mood.concern_for(key_of(situation.event.who)) * CONCERN.pleasure
            if mood and situation.event.message is not None else 0.0,
        )

    def _reply(  # noqa: PLR0914 - one value for each thing that an answer depends on
        self,
        situation: Situation,
        feeling: Pad,
        recalled: Sequence[RecalledMemory],
        state: LifeState,
        wish: float,
        now: datetime,
        causes: Sequence[str],
        opinion: Sequence[str],
        heard: Heard | None,
        person: Opinion | None,
        *,
        may_be_silent: bool,
        manner: Manner | None = None,
        wants: tuple[Impulse, ...] | None = None,
        game: Turn | None = None,
        choice: Choice | None = None,
    ) -> Reply | None:
        if not self.switches.response:
            return None
        may, why = may_speak(state, wish, situation, now, comfort=self.comfort, settings=self.settings)
        if may and situation.event.message is None and not is_urgent(situation, self.settings):
            may, why = self._may_write(state, None, now)
        if not may and not self._always_speaks:
            return Reply(text=None, reason=why)
        if manner and manner.does == "quiet":
            return Reply(text=None, reason=QUIET_REASON, kind="wants_quiet")
        if manner and manner.does == "nods":
            return Reply(text=None, reason=NOD_REASON)
        if game and heard:
            return self._played(situation, state, heard, game)
        has_feelings = self.switches.body or self.switches.reasoning
        is_hidden, is_lie = choice is not None and choice.is_hidden, choice is not None and choice.shown.way == "lies"
        shown, causes, recalled, opinion = told_with(choice, Told(feeling if has_feelings else None, causes, recalled, opinion))
        is_about_character = self.switches.character and has_feelings and not is_hidden and is_asked(situation, state.talk)
        changed = self.how_it_changed() if is_about_character else None
        speaker = find(state.opinions, state.talks_with) if heard else None
        has_name = situation.event.who is not None  # nobody can be told apart without one
        facts = facts_in_words(speaker, now, message=situation.event.message or "") if speaker and has_name else ()
        is_calm = heard is not None and not (
            heard.leaves or heard.needs_help or heard.may_need_help or heard.offence or heard.own_fault
        )
        forgot: Forgot | None = None
        if heard and heard.asks_to_forget:
            has_gone = person is not None and any(without(person, text)[1] for text in heard.forget)
            has_gone = has_gone or self._things_to_forget(state, situation.event).is_any
            has_more = bool(person and person.known) or has_things(state, situation.event.who)
            forgot = "gone" if has_gone else "unclear" if has_more else "unknown"
        driven = self._driven(situation, heard, state, manner, wants, choice) if heard and wants is not None else {}
        looked, ids = self._looks_up(situation.event, heard, state, wants) if heard else ({}, [])
        may_tell = driven.get("shows_itself", True) or not state.talk
        reply = respond(
            situation,
            shown,
            recalled,
            state,
            model=self._model,
            settings=self.settings,
            reasons=causes,
            changed=changed,
            opinion=opinion,
            may_be_silent=may_be_silent,
            name=self.name,
            facts=facts,
            on_mind=state.untold[-1].text
            if state.untold and is_calm and may_tell and not is_hidden and not self._is_plant(state.talks_with) else None,
            leaves=heard is not None and heard.leaves,
            needs_help=heard is not None and heard.needs_help,
            language=heard.language if heard else None,
            forgot=forgot,
            manner=manner.told if manner else (),
            room=self._room_told(state, situation.event, heard, now, may_ask=manner is None or manner.may_ask),
            is_overheard=self._is_overheard,
            of_its_day=self._of_its_day(situation.event, heard, state, person, now) if driven and is_calm else None,
            claims=None if is_lie else self._claims(situation.event, heard, state, speaker, recalled),  # a lie is no mistake
            looks=self._looks(situation.event, heard, state),
            **driven,
            **looked,
        )
        reply = reply.model_copy(update={"earlier": tuple(ids)}) if ids else reply
        if driven and reply.text:
            reply = reply.model_copy(update={
                "text": fresh_start(calmed(reply.text, _tone(state, choice)), self._own_lines(situation.event, state)),
            })
        reply = shaped(reply, manner, heard.language if heard else None, who=state.talks_with, talk=state.talk)
        if not reply.text or heard is None:
            is_unasked, is_need = situation.event.message is None, situation.event.kind == EventKind.NEED_UNMET
            why = why_unsaid(state, "", reply.text, now, self.settings, is_need=is_need) if reply.text and is_unasked else None
            return Reply(text=None, reason=f"not said: {why}", model=reply.model) if why else reply
        return reply.model_copy(update={
            "is_personal": heard.is_personal or bool(facts) or bool(self._news_of_others(situation.event.who, state)),
        })

    def _looks(self, event: Event, heard: Heard | None, state: LifeState) -> str | None:
        """Tell how it looked on earlier photos when somebody holds up one of itself, and nothing else comes first."""
        if heard is None or not event.seen or not self.switches.memory or self._is_plant(event.who) or not is_calm_for_photos(heard):
            return None
        return compared(state, event.message or "", event.seen, event.who, event.time, self.name, is_open=self._is_overheard)

    @staticmethod
    def _room_told(state: LifeState, event: Event, heard: Heard | None, now: datetime, *, may_ask: bool) -> tuple[str, ...]:
        """Tell how it pictures its room, only when the words are about that, with a guess that it may ask about."""
        is_answer = heard is not None and bool(heard.room_right or heard.room_wrong or heard.room_told)
        if event.message is None or not (is_answer or is_about_room(event.message)):
            return ()
        ask = None if is_answer or not may_ask or (heard and heard.leaves) else to_ask(state.room, now)
        question = [f"You may ask, if it fits, whether it is right that {ask.text}."] if ask else []
        return (*(room_in_words(state.room, now, with_reasons=True) or (NO_PICTURE,)), *question)

    def _heard_itself(
        self,
        situation: Situation,
        appraisal: Appraisal | None,
        reply: Reply | None,
        notes: list[str],
    ) -> Reflection | None:
        if not self.switches.reflection or appraisal is None or reply is None or not reply.text:
            return None
        try:
            return reflect(situation, reply, judge=self._judge, settings=self.settings)
        except ServiceError as error:
            notes.append(f"no reflection: {error}")
            return None

    # ---------- memory ----------

    def _is_night_due(self, state: LifeState, local: datetime) -> bool:
        """Tell whether this is the first moment of a night."""
        start, end = self.comfort.night_hours
        is_night = start <= local.hour < end or (start > end and (local.hour >= start or local.hour < end))
        if not is_night:
            return False
        began = local.replace(hour=start, minute=0, second=0, microsecond=0)
        if began > local:
            began -= timedelta(days=1)
        return state.last_night_memory is None or state.last_night_memory < began

    def _remembered(
        self,
        moment: Moment,
        event: Event,
        state: LifeState,
        closed: Sequence[Episode],
        new: Sequence[Memory],
        notes: list[str],
        *,
        with_night: bool,
    ) -> list[Memory]:
        """Write what is worth keeping: episodes that ended, the moment in which things became grave, and each day.

        What a person says is left to the memory of the whole talk, see `_of_talk`.
        """
        memories = [self._of_episode(episode, moment, state, notes) for episode in closed if not self._is_told_by_talk(episode, state, new)]
        appraisal, is_chat = moment.appraisal, event.kind == EventKind.CHAT
        is_grave = appraisal is not None and appraisal.importance >= self.settings.memory_importance
        if appraisal and is_grave and not is_chat and not self._is_already_grave(moment, state):
            felt_before, felt_then = current(moment.mood_before), moment.feeling
            memories.append(
                self._memory(
                    f"{moment.id}/moment",
                    "moment",
                    moment,
                    facts=moment.situation.fact_texts,
                    needs=_comfort_in([moment]),
                    feelings=(felt_before, felt_then, current(moment.mood_after)),
                    importance=appraisal.importance,
                    notes=notes,
                ),
            )
        if with_night and (memory := self._of_day(moment, state, notes)):
            memories.append(memory)
        return memories

    def _of_talk(self, state: LifeState, moment_id: str, notes: list[str]) -> list[Memory]:
        """Make one memory of a talk that is over, if something in it mattered. It is as old as its last line."""
        began, ended = state.talk_began or state.talk[0].time, state.talk[-1].time
        moments = _meant_for_it([
            one for one in _with_names(self.store.moments(began, ended), state)
            if one.situation.event.message is not None and not self._is_plant(one.situation.event.who)
        ])
        kept = worth_keeping(moments, began)
        if not kept:
            return []
        personal = {one.id for one, privacy in zip(moments, _privacies(moments), strict=True) if privacy != "open"}
        facts, owners = in_facts(kept, began, ended, is_open=not personal, personal=personal)
        rest = self.settings.temperament
        return [
            self._memory(
                f"{moment_id}/talk/{began.isoformat()}",
                "talk",
                moments[-1],
                facts=facts,
                owners=owners,
                needs={},  # or the talk would pass for a memory of the thirst that happened to go on
                feelings=(
                    current(moments[0].mood_before),
                    max((one.feeling for one in moments), key=rest.distance),
                    current(moments[-1].mood_after),
                ),
                importance=importance(kept),
                notes=notes,
                who=_who_was_there(moments),
                talk=moments,
            ),
        ]

    def _is_told_by_talk(self, episode: Episode, state: LifeState, new: Sequence[Memory]) -> bool:
        """Tell whether an episode began with a person's words in a talk that has its own memory, or will have it."""
        if episode.event_kind != EventKind.CHAT or episode.need is not None:
            return False
        if state.talk_began and state.talk_began <= episode.started:
            return True
        talks = [memory for memory in (*self.store.memories(), *new) if memory.kind == "talk"]
        return any(datetime.fromisoformat(talk.id.rpartition("/")[2]) <= episode.started <= talk.time for talk in talks)

    def _is_already_grave(self, moment: Moment, state: LifeState) -> bool:
        """Tell whether a trouble this grave goes on already. In a long trouble everything is important, and it is one memory."""
        if any(episode.importance >= self.settings.memory_importance for episode in moment.mood_before.episodes):
            return True
        earlier = self.store.moments(moment.time - timedelta(days=1), moment.time)
        last = next((one for one in reversed(earlier) if one.id == state.last_moment), None)
        return bool(last and last.appraisal and last.appraisal.importance >= self.settings.memory_importance)

    def _of_episode(self, episode: Episode, moment: Moment, state: LifeState, notes: list[str]) -> Memory:
        during = [*_with_names(self.store.moments(episode.started, moment.time), state), moment]
        talks = during[:1] if episode.event_kind == EventKind.CHAT and episode.need is None else []
        need, ended = episode.need, ""
        spoken = (said for one in during if episode.event_kind == EventKind.CHAT and need is None and (said := _said(one.situation.event)))
        words = next(spoken, ())  # what began it
        if need is not None:
            during = [min(during, key=lambda one: _comfort_in([one]).get(need, 1.0))]
            is_met = _comfort_in([moment]).get(need) is not None
            ended = f", when the need for {need.replace('_', ' ')} was met" if is_met else ""
        return self._memory(
            f"{moment.id}/episode/{episode.id}",
            "episode",
            moment,
            facts=(*words, *episode.facts, f"It ended after {_lasted(lived(episode.started, moment.time, state.gaps))}{ended}."),
            needs=_comfort_in(during),
            feelings=(episode.before, episode.peak, episode.end),
            importance=episode.importance,
            notes=notes,
            event_kind=episode.event_kind,
            who=_who_was_there(talks),
            talk=talks,
        )

    def _of_day(self, moment: Moment, state: LifeState, notes: list[str]) -> Memory | None:
        """Look back on the time since the last nightly memory, at most a day. Nothing felt, nothing written."""
        day = [one for one in (*self._last_day(state, moment.time), moment) if one.appraisal]
        if not day:
            return None
        weight = {one.id: one.appraisal.importance if one.appraisal else 0.0 for one in day}
        rest = self.settings.temperament
        strongest = max(day, key=lambda one: one.feeling.distance(rest))
        news = {
            one.id: [] if _is_beside(one) else [fact for fact in _news(_in_company(one, day)) if not fact.startswith(NIGHT_WORDS)]
            for one in day
        }
        chats = [one for one in day if one.situation.event.message is not None and not _is_beside(one)]
        fullest = max(chats, key=lambda one: len(one.situation.event.message or ""), default=None)
        eventful = [one for one in day if news[one.id] and (one not in chats or one is fullest)]  # a talk is one thing in a day
        told = sorted(sorted(eventful, key=lambda one: weight[one.id], reverse=True)[:NIGHT_FACTS], key=lambda one: one.time)
        facts = _each_once([news[one.id][0] for one in told])
        return self._memory(
            f"{moment.id}/night",
            "night",
            moment,
            facts=facts or ("Nothing in particular happened that day.",),
            needs=_comfort_in(day),
            feelings=(current(day[0].mood_before), strongest.feeling, current(moment.mood_after)),
            importance=max(weight.values()),
            notes=notes,
            event_kind=EventKind.NIGHT_BEGAN,
            who=_who_was_there(chats),
        )

    def _memory(
        self,
        memory_id: str,
        kind: str,
        moment: Moment,
        *,
        facts: tuple[str, ...],
        needs: dict[Need, float],
        feelings: tuple[Pad, Pad, Pad],
        importance: float,
        notes: list[str],
        event_kind: EventKind | None = None,
        who: tuple[str, ...] = (),
        talk: Sequence[Moment] = (),
        owners: tuple[str, ...] = (),
    ) -> Memory:
        """Make a memory. Without a language model it is kept without a story, because the facts and feelings count."""
        try:
            story = tell(facts, *feelings, model=self._model, judge=self._judge, settings=self.settings)
        except ServiceError as error:
            story = Story(text="")
            notes.append(f"a memory without a story: {error}")
        before, peak, end = feelings
        return Memory.model_validate({
            "id": memory_id,
            "time": moment.time,
            "kind": kind,
            "event_kind": event_kind or moment.situation.event.kind,
            "facts": facts,
            "needs": needs,
            "before": before,
            "peak": peak,
            "end": end,
            "emotion": closest_emotion(peak),
            "importance": importance,
            "story": story.text,
            "story_warning": story.warning,
            "last_recalled": moment.time,
            "who": who,
            "privacy": max(_privacies(talk), key=PRIVACY.index, default="open"),
            "confided_by": tuple(dict.fromkeys(
                one.situation.event.who or SOMEONE for one, privacy in zip(talk, _privacies(talk), strict=True) if privacy != "open"
            )),
            "owners": owners,
        })

    # ---------- what is kept ----------

    def _state_after(self, state: LifeState, moment: Moment, event: Event, wish: float, *, is_night_due: bool) -> LifeState:
        now, answer = moment.time, moment.reply.text if moment.reply else None
        talk, noticed = list(state.talk), list(state.exchanges)
        is_plant, who = event.message is not None and self._is_plant(event.who), state.talks_with
        heard, is_beside = moment.heard, _is_beside(moment)
        # What the word rules only guessed to be for the plant is for its speaker alone
        is_open = self._is_overheard and not (heard is not None and heard.problem and heard.is_personal)
        kept = {"time": now, "who": who, "is_private": heard is not None and heard.is_secret, "is_open": is_open}
        if event.message is not None:
            kept["is_personal"] = heard is not None and heard.is_personal
            if not (is_beside and event.message == ASKED_BEFORE):  # that line is there already
                talk.append(Exchange(speaker="person", text=event.message, is_overheard=is_beside, to=event.to, **kept))
            talk += [Exchange(speaker="surroundings", text=fact.text, **kept) for fact in event.facts]
        elif event.facts and event.kind != EventKind.QUIET and (answer or talk):
            noticed.append(Exchange(time=now, speaker="surroundings", text=" ".join(fact.text for fact in moment.situation.event.facts)))
        if answer:
            is_personal = moment.reply is not None and moment.reply.is_personal
            if event.message is None:
                noticed.append(unasked(state, "", answer, now, self.settings))
            else:
                talk.append(Exchange(speaker="plant", text=answer, is_overheard=is_beside, **(kept | {"is_personal": is_personal})))
        spoken = [time for time in state.spoken_times if time > now - timedelta(days=1)]
        if answer and event.message is None:
            spoken.append(now)
        if is_plant:
            state = with_side_talk(state, event.who or "", talk)
            before = self.state  # the talk with people goes on as if this had been said elsewhere
            talk = list(before.talk) if before and not is_over(before, now, self.settings) else []
            state = state.model_copy(update={
                "talk_began": before.talk_began if before and talk else None, "talks_with": before.talks_with if before and talk else None,
            })
        is_person = event.message is not None and not is_plant and not is_beside
        if is_beside and not answer and self.state and not is_over(self.state, now, self.settings) and self.state.talk:
            state = state.model_copy(update={"talks_with": self.state.talks_with})  # it still talks with whom it did
        if event.message is None and not answer and self._is_worth_telling(moment, state):
            state = with_untold(state, event.facts[0].text, now)
        if event.message is not None and self._is_overheard and not is_plant:
            there = state.model_copy(update={"talk": tuple(talk)})
            state = after_words_there(there, who, moment.reply, heard, now, is_beside=is_beside)
        return state.model_copy(update={
            "mood": moment.mood_after,
            "body": self._body,
            "event_times": {**state.event_times, **dict.fromkeys(event_keys(event), event.time)},
            "exchanges": tuple(noticed[max(0, len(noticed) - self.settings.exchanges_kept) :]),
            "talk": tuple(talk[max(0, len(talk) - self.settings.talk_lines_kept) :]),
            "talk_began": state.talk_began or (now if talk else None),
            "spoken_times": tuple(spoken),
            "urge": wish,
            "last_night_memory": now if is_night_due else state.last_night_memory,
            "last_moment": moment.id,
            "fresh": self._fresh(state, event, now),
            **self._waking(state, moment),
            "unanswered": 0 if is_person else state.unanswered + bool(answer and event.message is None),
            "last_company": now if is_person else self._company_after(state, now) if is_plant else state.last_company,
        })

    def _is_worth_telling(self, moment: Moment, state: LifeState) -> bool:
        is_grave = moment.appraisal is not None and moment.appraisal.importance >= self.settings.memory_importance
        return is_grave and bool(moment.situation.event.facts) and not self._is_already_grave(moment, state)

    def _waking(self, state: LifeState, moment: Moment) -> dict[str, Any]:
        """Return when it wants to wake up and why: soon after words or something grave, else as it had decided."""
        now = moment.time
        soon = now + timedelta(minutes=self.settings.wake_after_talk_minutes)
        is_grave = moment.appraisal is not None and moment.appraisal.importance >= self.settings.memory_importance
        event = moment.situation.event
        is_to_it = event.message is not None and not _is_beside(moment)
        if is_to_it and not self._is_plant(event.who):  # or two plants would keep each other awake
            has_left = moment.heard is not None and moment.heard.leaves
            if self.switches.talking and is_quiet(state, now) and moment.reply and moment.reply.kind == "wants_quiet":
                can_answer, kept = self._answers_at(state, now), state.wakes_at
                if can_answer and (kept is None or can_answer < kept):
                    return {"wakes_at": can_answer, "wakes_because": RESTED_AGAIN}
                if kept is not None:
                    return {"wakes_at": kept, "wakes_because": state.wakes_because}
            why = "Somebody said goodbye to you just before." if has_left else "Somebody spoke with you just before."
            return {"wakes_at": soon, "wakes_because": why}
        if state.wakes_at is None or (is_grave and state.wakes_at > soon and not self._is_already_grave(moment, state)):
            why = "Something happened that matters to you." if is_grave else "You are awake for the first time."
            return {"wakes_at": soon, "wakes_because": why}
        return {"wakes_at": state.wakes_at, "wakes_because": state.wakes_because}


def _words_of_lives(opinions: Iterable[Opinion], *people: Opinion | None) -> set[str]:
    """Return the words that say what the known facts of some people's lives are about."""
    names = words_of_names(opinions)
    facts = [about_words(one.text) for person in people if person for one in person.known]
    # That a name says nothing holds unless the fact has nothing else: "they love Carl"
    return {word for words in facts for word in words - names or words}


def _said_to_others(heard: Heard, to: str | None) -> Heard:
    """Keep of words that were not for the plant what protects people, and their tone. Nothing in them was asked, told or done to it.

    Nothing is felt about the tone. It tells the caller what not to be cheerful about.
    """
    return Heard(
        is_for_plant=False,
        joining=heard.joining,
        asks_everybody=heard.asks_everybody and to is None,
        effect=heard.effect,
        intent=heard.intent,
        offence=heard.offence,
        may_need_help=heard.may_need_help,
        leaves=heard.leaves,
        language=heard.language,
        gist=heard.gist,
        about_plant=heard.about_plant,
        fun=heard.fun,
        interest=heard.interest,
        surprise=heard.surprise,
        their_mood=heard.their_mood,
        is_personal=heard.is_personal or bool(heard.facts) or heard.is_private,
        is_secret=heard.is_secret,
        listener=heard.listener,
        problem=heard.problem,
    )


def _is_beside(moment: Moment) -> bool:
    """Tell whether the words of a moment were not for the plant."""
    return moment.heard is not None and not moment.heard.is_for_plant


def _without_their_tone(moment: Moment) -> Moment:
    """Leave out how kind words were that were not for the plant, because they teach it nothing about people."""
    return moment.model_copy(update={"heard": None}) if _is_beside(moment) else moment


def _meant_for_it(moments: Sequence[Moment]) -> list[Moment]:
    """Leave out what people said to others. When that asked to keep a secret, it still counts for what they said just before."""
    if not any(map(_is_beside, moments)):
        return list(moments)
    return [
        one.model_copy(update={"heard": one.heard.model_copy(update={"is_secret": privacy == "secret"})}) if one.heard else one
        for one, privacy in zip(moments, _privacies(moments), strict=True) if not _is_beside(one)
    ]


PRIVACY: Final[tuple[Privacy, ...]] = ("open", "personal", "secret")


def _privacy(moment: Moment) -> Privacy:
    """Tell for whom the words of a moment are."""
    if moment.heard is None:
        return "open"
    return "secret" if moment.heard.is_secret else "personal" if moment.heard.facts or moment.heard.is_personal else "open"


def _privacies(moments: Sequence[Moment]) -> list[Privacy]:
    """Tell the same of moments that follow each other: "tell nobody" is also about what that person said just before."""

    def is_kept(moment: Moment) -> bool:
        who = key_of(moment.situation.event.who)
        return moment.heard is not None and any(
            _privacy(one) == "secret" and key_of(one.situation.event.who) == who and timedelta(0) <= one.time - moment.time <= JUST_SAID
            for one in moments
        )

    return ["secret" if is_kept(one) else _privacy(one) for one in moments]


def _with_names(moments: Sequence[Moment], state: LifeState) -> list[Moment]:
    """Give the moments of a talk before somebody gave their name to them, except secrets: it is likely, not sure, that it was they."""
    spans = [(span, one.name) for one in state.opinions for span in one.nameless]
    if not spans:
        return list(moments)

    def named(moment: Moment, privacy: Privacy) -> Moment:
        event = moment.situation.event
        name = next((name for span, name in spans if span.start <= moment.time <= span.end), None)
        if name is None or event.message is None or event.who or privacy == "secret":
            return moment
        return moment.model_copy(update={
            "situation": moment.situation.model_copy(update={"event": event.model_copy(update={"who": name})}),
        })

    return list(map(named, moments, _privacies(moments)))


def _who_was_there(moments: Iterable[Moment]) -> tuple[str, ...]:
    """Return the names of the people who spoke, each once."""
    names = {key_of(one.situation.event.who): one.situation.event.who for one in moments if one.situation.event.who}
    return tuple(names.values())


def _for_ears_of(who: str | None, moments: Sequence[Moment]) -> list[Moment]:
    """Hide what somebody else told about themselves, because reasons are told to whoever speaks now."""

    def heard(moment: Moment, privacy: Privacy) -> Moment:
        event = moment.situation.event
        if privacy == "open" or (event.who and key_of(event.who) == key_of(who)):
            return moment
        hidden = moment.situation.model_copy(update={"event": event.model_copy(update={"message": IN_CONFIDENCE, "facts": ()})})
        return moment.model_copy(update={"situation": hidden})

    return list(map(heard, moments, _privacies(moments)))


def _in_company(moment: Moment, day: Iterable[Moment]) -> Event:
    """Return the event as a memory of the day may tell it, which anybody can bring back: without what is personal."""
    event, who = moment.situation.event, moment.situation.event.who
    has_secret = any(_privacy(one) == "secret" and one.situation.event.who == who for one in day)
    if event.message is None or (_privacy(moment) == "open" and not has_secret):
        return event
    return event.model_copy(update={"message": None, "facts": (Fact(text=f"{who or 'A person'} and the plant talked."),)})


def _said(event: Event) -> tuple[str, ...]:
    return () if event.message is None else (said(event.message, event.who),)


def _news(event: Event) -> tuple[str, ...]:
    """Return what happened, in words. That nothing did is no news."""
    return () if event.kind == EventKind.QUIET else (*_said(event), *(fact.text for fact in event.facts))


def _each_once(facts: Iterable[str]) -> tuple[str, ...]:
    """Keep the first of the facts that differ only in their numbers."""
    first: dict[str, str] = {}
    for fact in facts:
        first.setdefault(NUMBER.sub("", fact), fact)
    return tuple(first.values())


def _not_ahead(state: LifeState, now: datetime) -> LifeState:
    """Return the state with every time that lies ahead set to now, in the same order.

    After a clock was set back, feelings would otherwise not fade, and a need that was told as met in the future would
    be told as unmet again at every look.
    """
    kept = [state.mood.updated, *state.event_times.values(), *state.spoken_times, *(line.time for line in (*state.exchanges, *state.talk))]
    kept += [episode.started for episode in state.mood.episodes]
    kept += [time for time in (state.last_night_memory, state.talk_began, state.talked.as_of, state.talked.joined) if time]
    ahead = sorted({time.astimezone(UTC) for time in kept if time > now}, reverse=True)
    moved = {time: now - place * timedelta(microseconds=1) for place, time in enumerate(ahead)}

    def at(time: datetime) -> datetime:
        return moved.get(time.astimezone(UTC), time)

    episodes = tuple(episode.model_copy(update={"started": at(episode.started)}) for episode in state.mood.episodes)
    return state.model_copy(
        update={
            # What a need holds is held anew when the body tells of it next
            "mood": state.mood.model_copy(update={
                "updated": at(state.mood.updated), "episodes": episodes, "held": NEUTRAL, "held_until": None,
            }),
            "event_times": {key: at(time) for key, time in state.event_times.items()},
            "spoken_times": tuple(map(at, state.spoken_times)),
            "exchanges": tuple(line.model_copy(update={"time": at(line.time)}) for line in state.exchanges),
            "talk": tuple(line.model_copy(update={"time": at(line.time)}) for line in state.talk),
            "talk_began": at(state.talk_began) if state.talk_began else None,
            "last_night_memory": at(state.last_night_memory) if state.last_night_memory else None,
            "talked": state.talked.model_copy(update={
                "as_of": at(state.talked.as_of) if state.talked.as_of else None,
                "joined": at(state.talked.joined) if state.talked.joined else None,
            }),
        },
    )


def _comfort_in(moments: Iterable[Moment]) -> dict[Need, float]:
    """Return the lowest known comfort of each need."""
    lowest: dict[Need, float] = {}
    for moment in moments:
        for need in moment.situation.body.needs if moment.situation.body else ():
            if need.reliable and need.comfort is not None:
                lowest[need.need] = min(need.comfort, lowest.get(need.need, 1.0))
    return lowest


def _lasted(time: timedelta) -> str:
    hours = max(0, round(time / timedelta(hours=1)))
    if hours < 1:
        return "less than an hour"
    count, unit = (round(hours / 24), "day") if hours >= 48 else (hours, "hour")
    return f"about {count} {unit}{'' if count == 1 else 's'}"


def _tone(state: LifeState, choice: Choice | None) -> Pad:
    """Return the feeling that sets the tone of an answer: what it chose to show, or else what it feels."""
    return choice.shown.feeling if choice else _shown_to_them(state)


def _shown_to_them(state: LifeState) -> Pad:
    """Return the feeling that sets the tone towards whoever speaks. Somebody's trouble does so only towards that person."""
    return with_concern_for(state.mood, key_of(state.talks_with))


def _with_trouble(state: LifeState, heard: Heard, now: datetime) -> LifeState:
    """Keep that whoever speaks is in trouble or feels bad, so that no game or joke comes right after it."""
    if not (heard.needs_help or heard.may_need_help or heard.their_mood <= FEELS_BAD or heard.trouble >= IS_TROUBLE):
        return state
    trouble = {who: time for who, time in state.talked.trouble.items() if now - time <= TROUBLE_LASTS}
    trouble[key_of(state.talks_with)] = now
    return state.model_copy(update={"talked": state.talked.model_copy(update={"trouble": trouble})})
