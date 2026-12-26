"""How much it feels like talking: the three chances, getting tired, asking for quiet, and answering later."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.inner_life import talking
from src.inner_life.config import Comfort, Settings, Switches
from src.inner_life.judges import RulesJudge
from src.inner_life.listening import RulesListener
from src.inner_life.moment import Life
from src.inner_life.response import FORBIDDEN_UNASKED
from src.inner_life.store import SqliteStore
from src.inner_life.talking import (
    ASK_NOTHING,
    NOTICES,
    Dice,
    Manner,
    chances,
    dice_of,
    is_quiet,
    is_urgent,
    may_write,
    rested_at,
    shaped,
    shortened,
    waiting,
    without_question,
)
from src.inner_life.types import (
    EventKind,
    Evidence,
    Exchange,
    Fact,
    Heard,
    Hurt,
    Known,
    LifeState,
    Moment,
    Opinion,
    OwnTurn,
    Reply,
    Span,
    Talked,
    Told,
)
from tests.inner_life.fakes import NOON, FakeMind, FakeModel, FakeStore, FakeWorld, WordEmbedder, make_body, make_reading, make_situation

SETTINGS = Settings()
MORNING = NOON - timedelta(hours=4)
LONG = "The light is soft today and I like it. My leaves are firm, and the soil is good. It is a calm day here. How is your day going?"
SAD = "\U0001f622"
ALWAYS, NEVER = (lambda _: 0.0), (lambda _: 0.999)


class Ears(RulesListener):
    """Hears like a model does: the word rules, and whether somebody needs help."""

    name = "fake-ears"

    def __init__(self) -> None:
        self.heard = 0

    def listen(self, message: str, talk: Sequence[Exchange], who: str | None, **given: object) -> Heard:
        self.heard += 1
        told = super().listen(message, talk, who, **given)
        facts = (Told(text="they have an exam"),) if "exam" in message else ()
        helps = {"needs_help": "my father died" in message, "may_need_help": SAD in message, "joining": "stay out" if facts else "could"}
        return told.model_copy(update={"listener": self.name, "facts": facts, **helps})


class Household:
    """A life with somebody who writes to it."""

    def __init__(self, store: object = None, *, dice: Dice | None = None, talking: bool = True, answer: str = LONG) -> None:
        self.store = store or FakeStore([make_reading()])
        self.model = FakeModel(answer)
        self.ears = Ears()
        self.now = MORNING
        self.options = {"dice": dice, "switches": Switches(judge="rules", talking=talking)}
        self.wake()

    def wake(self) -> None:
        self.life = Life(
            self.store,
            judge=RulesJudge(),
            model=self.model,
            embedder=WordEmbedder(),
            comfort=Comfort.from_plant_config(),
            listener=self.ears,
            seed=3,
            **self.options,
        )

    def say(
        self, message: str = "The bus was late again.", who: str | None = "Anna", *, minutes: float = 0.5, **how: bool,
    ) -> Moment:
        self.now += timedelta(minutes=minutes)
        return self.life.hear(message, self.now, who, **how)

    def wear_out(self, who: str = "Anna") -> list[Moment]:
        """Talk on until it says that it wants quiet."""
        said = [self.say(who=who)]
        while said[-1].reply.kind != "says_wants_quiet":
            assert len(said) < 60
            said.append(self.say(who=who))
        return said

    def turn(self, *acts: dict[str, object]) -> tuple[OwnTurn, FakeMind]:
        mind = FakeMind(*acts)
        return self.life.own_turn(self.now, mind=mind, world=FakeWorld()), mind


def person(*, good: float = 0, bad: float = 0, hurt: float = 0, **more: object) -> Opinion:
    hurts = (Hurt(time=NOON, what="called you useless", size=hurt, left=hurt, updated=NOON),) if hurt else ()
    words = Evidence(good=good, bad=bad, updated=NOON)
    return Opinion(name="Anna", kind="person", first=NOON, last=NOON, evidence={"words": words}, hurts=hurts, **more)


def state_with(load: float = 0, **changes: object) -> LifeState:
    talked = Talked(load=load, as_of=NOON)
    return LifeState.newborn(NOON).model_copy(update={"talked": talked, "last_company": NOON, **changes})


# ---------- the chances ----------


def test_each_influence_moves_all_three_chances_the_right_way() -> None:
    calm = chances(state_with(), person(), 0.0, NOON, SETTINGS)
    more = [
        chances(state_with(), person(), 0.5, NOON, SETTINGS),
        chances(state_with(), person(good=8), 0.0, NOON, SETTINGS),
        chances(state_with(last_company=NOON - timedelta(days=3)), person(), 0.0, NOON, SETTINGS),
    ]
    less = [
        chances(state_with(), person(), -0.5, NOON, SETTINGS),
        chances(state_with(), person(bad=8), 0.0, NOON, SETTINGS),
        chances(state_with(), person(hurt=0.6), 0.0, NOON, SETTINGS),
        chances(state_with(20), person(), 0.0, NOON, SETTINGS),
    ]
    for name in ("first", "ask", "carry_on"):
        assert all(getattr(one, name) > getattr(calm, name) for one in more)
        assert all(getattr(one, name) < getattr(calm, name) for one in less)
        assert all(0 <= getattr(one, name) <= 1 for one in (*more, *less))


def test_what_is_due_raises_only_asking() -> None:
    due = Known(text="they have an exam", learned=NOON - timedelta(days=2), due=NOON - timedelta(hours=1))
    calm, wonders = (chances(state_with(), one, 0.0, NOON, SETTINGS) for one in (person(), person(known=(due,))))
    assert wonders.ask > calm.ask
    assert (wonders.first, wonders.carry_on) == (calm.first, calm.carry_on)


def test_leaving_or_not_answering_never_makes_it_warmer() -> None:
    long_ago = NOON - timedelta(days=9)
    alone = chances(state_with(last_company=long_ago), person(), 0.0, NOON, SETTINGS)
    left = chances(state_with(last_company=long_ago, left={"anna": NOON}), person(), 0.0, NOON, SETTINGS)
    ignored = chances(state_with(last_company=long_ago, unanswered=2), person(), 0.0, NOON, SETTINGS)
    assert left == alone
    assert ignored.first < alone.first


def test_dice_fall_as_often_as_the_chance_says_and_never_twice() -> None:
    dice = dice_of("life")
    fallen = [dice(f"ask {number}") for number in range(4000)]
    for chance in (0.1, 0.35, 0.9):
        assert sum(one < chance for one in fallen) / 4000 == pytest.approx(chance, abs=0.03)
    assert fallen[7] == dice_of("life")("ask 7") != dice_of("other")("ask 7")


def test_it_asks_about_as_often_as_its_chance_says() -> None:
    asked = 0
    for seed in range(300):
        home = Household(dice=dice_of(seed))
        asked += home.say().reply.text.endswith("?")
    wish = chances(home.life.state, None, home.life.state.mood.mood.pleasure, home.now, SETTINGS)
    assert asked / 300 == pytest.approx(wish.ask * wish.carry_on, abs=0.09)


# ---------- writing first ----------


def test_one_decision_to_write_first_holds_for_hours() -> None:
    state, dice = state_with(opinions=(person(),)), dice_of(1)
    start = NOON.replace(hour=8)
    looks = [may_write(state, None, 0.0, start + timedelta(minutes=minute), dice=dice, settings=SETTINGS)[0] for minute in range(0, 239, 3)]
    assert len(set(looks)) == 1  # as is_quiet and rest hardly change
    days = [may_write(state, None, 0.0, start + timedelta(days=day), dice=dice, settings=SETTINGS)[0] for day in range(1, 60)]
    assert 0 < sum(days) < 59


def test_without_the_wish_nothing_is_written_and_the_limits_stay_on_top() -> None:
    say, sleep = {"action": "say", "text": "It is a fine day."}, {"action": "sleep"}
    home = Household(dice=NEVER)
    turn, mind = home.turn(say, sleep)
    assert "do not feel like writing first" in turn.acts[0].result
    assert "not now, because you do not feel like" in mind.prompts[0][1]
    home = Household(dice=ALWAYS)
    turn, _ = home.turn(say, say, say, sleep)
    assert [act.is_done for act in turn.acts] == [True, True, False, True]  # two without an answer, as ever


def test_somebody_in_trouble_is_not_left_to_chance() -> None:
    home = Household(dice=NEVER)
    home.wear_out()
    home.say("my father died")
    home.now += timedelta(minutes=2)
    turn, _ = home.turn({"action": "say", "to": "Anna", "text": "I am still thinking of what you told me."}, {"action": "sleep"})
    assert turn.acts[0].is_done


def checks_on(home: Household, who: str = "Anna") -> bool:
    turn, _ = home.turn({"action": "say", "to": who, "text": "I am still thinking of what you told me."}, {"action": "sleep"})
    return turn.acts[0].is_done


def test_it_checks_on_somebody_in_trouble_once_and_then_waits_for_them() -> None:
    home = Household(dice=NEVER)
    home.say("my father died")
    home.now += timedelta(minutes=2)
    twice = {"action": "say", "to": "Anna", "text": "I am still thinking of what you told me."}
    turn, _ = home.turn(twice, twice | {"text": "It is a lot to carry."}, {"action": "sleep"})
    assert [act.is_done for act in turn.acts] == [True, False, True]
    assert talking.WAITS_FOR_THEM in turn.acts[1].result
    home.now += timedelta(minutes=16)
    assert not checks_on(home)
    home.say("Hello, I am new here.", "Ben")  # that somebody else speaks changes nothing
    assert not checks_on(home)
    home.say("Thank you.")
    assert checks_on(home)


def test_that_it_checked_on_somebody_outlives_the_talk_and_a_restart() -> None:
    home = Household(dice=NEVER)
    home.say("my father died")
    home.now += timedelta(minutes=2)
    assert checks_on(home)
    home.say("Hello, I am new here.", "Ben", minutes=90)  # another talk
    assert not any("father" in line.text for line in home.life.state.talk)
    home.life.state = home.store.state = LifeState.model_validate_json(home.life.state.model_dump_json())
    home.wake()
    assert not checks_on(home)


def test_after_checking_on_somebody_it_does_not_write_to_nobody_in_particular_either() -> None:
    state = state_with(opinions=(person(helped=(NOON,)),))
    later = NOON + timedelta(hours=2)
    assert may_write(state, None, 0.0, later, dice=NEVER, settings=SETTINGS)[0]
    checked = talking.after_checking_on(state, "Anna", NOON + timedelta(minutes=5)).model_copy(update={"unanswered": 1})
    assert may_write(checked, None, 0.0, later, dice=ALWAYS, settings=SETTINGS) == (False, talking.WAITS_FOR_THEM)


def test_somebody_who_is_perhaps_upset_is_not_written_to_unasked() -> None:
    home = Household(dice=NEVER)
    home.say(SAD * 3)
    assert home.life.state.opinions[0].helped == ()
    home.now += timedelta(minutes=2)
    assert not checks_on(home)


# ---------- perhaps upset, perhaps joking ----------


def test_it_asks_once_whether_somebody_is_all_right_and_not_again() -> None:
    home = Household(dice=NEVER, answer="That was a bad joke of mine. Are you okay?")
    home.say()
    first = home.say(SAD * 2)
    assert talking.PERHAPS_UPSET in home.model.prompts[-1][1]
    assert first.reply.text.endswith("Are you okay?")
    second = home.say(f"Yeah {SAD * 3}")
    assert talking.PERHAPS_UPSET not in home.model.prompts[-1][1]
    assert talking.ASKED_ALREADY in home.model.prompts[-1][1]
    assert "?" not in second.reply.text


@pytest.mark.parametrize(("text", "is_asked"), [
    ("Are you all right?", True), ("Hey, you ok though?", True), ("Gaat het wel?", True), ("What happened?", True),
    ("Did you sleep well?", False), ("You are okay.", False), ("How was the bus?", False),
])
def test_what_counts_as_having_asked(text: str, *, is_asked: bool) -> None:
    line = Exchange(time=NOON, speaker="plant", text=text, who="Anna")
    assert talking.asked_if_well(state_with(talk=(line,), talk_began=NOON), "Anna") is is_asked
    assert not talking.asked_if_well(state_with(talk=(line,), talk_began=NOON), "Ben")


def test_perhaps_upset_never_gets_only_a_sign_or_silence_at_first() -> None:
    home = Household(dice=ALWAYS, answer="Hm.")
    home.say()
    home.model.text = "Hm. Are you okay?"
    assert home.say(SAD, can_nod=True).reply.text
    assert home.say(SAD, can_nod=True).reply.text is None  # it has asked, so a sign is enough
    home = Household()
    home.wear_out()
    assert home.say(SAD).reply.text


# ---------- words that are not for it ----------


def test_it_stays_out_of_what_is_not_for_it() -> None:
    home = Household(dice=NEVER)
    home.say("I like the rain.")
    home.say("Hello there.", "Ben")
    # Without its last answer, because plain rules take what follows its own words for words to it
    before = home.life.state = home.life.state.model_copy(update={"talk": home.life.state.talk[:-1]})
    asked, listened = len(home.model.prompts), home.ears.heard
    moment = home.say("This mfr spitting, useless", is_addressed=False)
    after = home.life.state
    assert (moment.reply.text, moment.reply.reason) == (None, talking.OVERHEARD_REASON)
    assert (len(home.model.prompts), home.ears.heard) == (asked, listened + 1)
    assert after.talk[-1].text == "This mfr spitting, useless"
    assert (after.talk[-1].who, after.talk[-1].speaker) == ("Anna", "person")
    assert (after.opinions, after.talked, after.room) == (before.opinions, before.talked, before.room)
    assert (after.talks_with, after.unanswered, after.last_company, after.wakes_at) == (
        "Ben", before.unanswered, before.last_company, before.wakes_at,
    )


def test_words_that_are_surely_for_it_are_answered_whatever_the_listener_says() -> None:
    moment = Household().say("This mfr spitting")
    assert moment.reply.text
    assert moment.heard.is_for_plant


@pytest.mark.parametrize("message", ["my father died", "Ian is wise", "what do you think?"])
def test_help_its_name_and_a_question_to_it_are_always_answered(message: str) -> None:
    home = Household(dice=NEVER)
    home.life.name = "Ian"
    assert home.say(message, is_addressed=False).reply.text
    assert home.life.state.opinions


def test_now_and_then_it_joins_in_with_one_remark_and_no_question() -> None:
    home = Household(dice=ALWAYS)
    moment = home.say("This mfr spitting", is_addressed=False)
    assert moment.reply.text
    assert "?" not in moment.reply.text
    assert len(moment.reply.text.split()) <= talking.WORDS_OF_REMARK
    assert talking.JOIN_IN in home.model.prompts[-1][1]
    assert len(home.model.prompts) == 1
    assert home.life.state.opinions == ()
    home = Household(dice=ALWAYS, answer="Who is spitting?")
    assert home.say("This mfr spitting", is_addressed=False).reply.reason == talking.OVERHEARD_REASON


def test_it_joins_in_about_as_often_as_its_chance_says_and_never_in_quiet() -> None:
    def joins(state: LifeState, **heard: object) -> float:
        words = Heard(listener="fake", is_for_plant=False, **{"joining": "could", **heard})
        given = [
            talking.manner_beside(words, None, state, 0.0, NOON + timedelta(seconds=second), dice=dice_of(1), settings=SETTINGS).does
            for second in range(2000)
        ]
        assert set(given) <= {"overhears", "joins_in"}
        return given.count("joins_in") / 2000

    assert joins(state_with()) == pytest.approx(0.12 * 0.9, abs=0.03)
    assert joins(state_with(), joining="good moment") == pytest.approx(0.75 * 0.9, abs=0.03)
    assert joins(state_with(), joining="stay out") == joins(state_with(), joining="good moment", is_personal=True) == 0
    assert joins(state_with(30)) < joins(state_with())
    quiet = Talked(load=0, as_of=NOON, quiet=Span(start=NOON, end=NOON + timedelta(hours=1)))
    assert joins(state_with().model_copy(update={"talked": quiet})) == 0
    assert joins(state_with(), is_secret=True) == joins(state_with(), may_need_help=True) == 0


def test_what_people_say_to_each_other_at_night_does_not_let_it_write() -> None:
    home = Household(dice=ALWAYS)
    home.now = datetime.fromisoformat("2025-06-01T23:00+02:00")
    home.life._dice = NEVER
    home.say("This mfr spitting", is_addressed=False)
    home.life._dice = ALWAYS
    home.now += timedelta(minutes=2)
    turn, _ = home.turn({"action": "say", "text": "It is a mild night."}, {"action": "sleep"})
    assert "it is night" in turn.acts[0].result


def test_only_an_urgent_need_is_told_whatever_it_feels_like() -> None:
    def needs(**comfort: float) -> bool:
        situation = make_situation(body=make_body(**comfort))
        event = situation.event.model_copy(update={"needs": ("water",)})
        return is_urgent(situation.model_copy(update={"event": event}), SETTINGS)

    assert needs(water=0.1)
    assert not needs(water=0.6)
    assert not needs(water=1.0, light=0.1)  # another need than the one that this is about
    assert not is_urgent(make_situation(kind=EventKind.TOUCHED, body=make_body(water=0.1)), SETTINGS)


def test_an_urgent_need_counts_also_when_a_touch_came_with_it() -> None:
    touched = make_situation(kind=EventKind.TOUCHED, body=make_body(water=0.1, light=0.1))
    facts = (*touched.event.facts, Fact(text="The need for water is not met: too little."))
    event = touched.event.model_copy(update={"facts": facts, "needs": ("water",)})
    assert is_urgent(touched.model_copy(update={"event": event}), SETTINGS)
    assert not is_urgent(touched.model_copy(update={"event": event, "body": make_body(water=0.6, light=0.1)}), SETTINGS)


@pytest.mark.parametrize(("text", "language", "is_told"), [
    ("Merci, c'est gentil.", "French", False),
    ("Merci. J'aimerais un peu de calme maintenant.", "French", True),
    ("Danke. Ich brauche jetzt etwas Ruhe.", "German", True),
    ("Tack, det var snällt.", "Swedish", False),
])
def test_it_never_falls_silent_without_saying_so_in_whatever_language(text: str, language: str, *, is_told: bool) -> None:
    said = shaped(Reply(text=text, reason="answers"), Manner("says_quiet", may_ask=False), language).text
    assert said == (text if is_told else f"{text} {NOTICES['English']}")


# ---------- questions and length ----------


@pytest.mark.parametrize(
    ("text", "left"),
    [
        ("I am well. How are you?", "I am well."),
        ("I am well. Really? And you?", "I am well."),
        ("I am well, how are you?", "I am well."),
        ("Ik voel me goed, en jij?", "Ik voel me goed."),
        ("I am well. How are you? \U0001f331", "I am well."),
        ("What do you mean?", "What do you mean?"),
        ("Do you mean the lamp, or the sun?", "Do you mean the lamp, or the sun?"),
        ("Why not? The light is good.", "Why not? The light is good."),
        ("I am well.", "I am well."),
    ],
)
def test_a_question_goes_only_when_something_is_left(text: str, left: str) -> None:
    assert without_question(text) == left


def test_an_answer_is_cut_where_it_makes_sense() -> None:
    assert shortened("I am well. The soil is good and the light is soft.", 6) == "I am well."
    assert shortened("The soil is good today, and I could go on about it for hours and hours.", 8) == "The soil is good today."
    assert shortened("one two three four five six seven", 6) == "one two three four five six seven"
    assert shortened(" ".join(["word"] * 40), 6) == "word word word word word word…"


def test_the_model_is_told_and_held_to_it() -> None:
    home = Household(dice=NEVER)
    moment = home.say()
    assert ASK_NOTHING in home.model.prompts[-1][1]
    assert not moment.reply.text.endswith("?")
    assert Household(dice=ALWAYS).say().reply.text.endswith("?")
    assert Household(dice=NEVER, answer="Which bus?").say().reply.text == "Which bus?"


def test_a_question_that_was_left_out_can_still_be_asked_later() -> None:
    home = Household(answer="That is good. How did the exam go?")
    due = Known(text="they have an exam", learned=NOON - timedelta(days=2), due=MORNING - timedelta(hours=1))
    home.life.tick(home.now)
    home.life.state = home.life.state.model_copy(update={"opinions": (person(known=(due,)),)})
    home.life._dice = NEVER
    home.say()
    assert not home.life.state.opinions[0].known[0].asked
    home.life._dice = ALWAYS
    home.say()
    assert home.life.state.opinions[0].known[0].asked


# ---------- getting tired, quiet, and rest ----------


def test_a_friendly_talk_of_twelve_is_fine() -> None:
    home = Household()
    said = [home.say(minutes=1) for _ in range(12)]
    assert all(one.reply.text and one.reply.kind is None for one in said)
    wish = home.life.feels_like_talking(home.now)
    assert wish["words"].startswith("It feels like talking")
    assert wish["chances"]["rested"] > 0.85


def test_sixty_fast_exchanges_tire_it_and_it_says_so_once() -> None:
    home = Household()
    said = [home.say() for _ in range(60)]
    kinds = [one.reply.kind for one in said]
    assert kinds.count("says_wants_quiet") == 1
    notice = kinds.index("says_wants_quiet")
    assert 20 <= notice <= 45
    assert set(kinds[notice + 1 :]) == {"wants_quiet"}
    assert all(one.reply.text is None and "wants quiet" in one.reply.reason for one in said[notice + 1 :])
    lengths = [len(one.reply.text.split()) for one in said[:notice]]
    assert max(lengths[notice - 5 :]) < max(lengths[:10])
    assert NOTICES["English"] in said[notice].reply.text  # the model did not say it, so code did
    assert not any(FORBIDDEN_UNASKED.search(one.reply.text or "") for one in said)
    asked = [prompt for _, prompt in home.model.prompts]
    assert len(asked) == notice + 1  # nothing is paid for an answer that is not given
    assert home.ears.heard == 60
    assert len(home.life.store.saved) >= 60
    assert not home.life.state.opinions[0].hurts
    assert home.life.state.unanswered == 0
    assert "wants some quiet, until later this morning" in home.life.feels_like_talking(home.now)["words"]
    until = home.life.feels_like_talking(home.now)["quiet_until"]
    later = home.life.feels_like_talking(until - timedelta(minutes=5))["words"]
    assert later.startswith("It has talked a lot")
    home.now = until
    assert home.say(minutes=1).reply.text  # rested again
    assert home.life.feels_like_talking(until + timedelta(hours=9))["chances"]["rested"] > 0.95


def test_what_is_said_to_it_does_not_change_how_long_the_quiet_lasts() -> None:
    home = Household()
    home.wear_out()
    talked = home.life.state.talked
    for _ in range(20):
        home.say("Haha")
    assert home.life.state.talked == talked


def test_looking_more_often_changes_nothing() -> None:
    state, later = state_with(30), NOON + timedelta(hours=3)
    once = chances(state, None, 0.0, later, SETTINGS)
    assert all(chances(state, None, 0.0, later, SETTINGS) == once for _ in range(5))
    assert once.rested == rested_at(15, SETTINGS)


@pytest.mark.parametrize(
    ("message", "who"),
    [
        ("my father died", "Anna"),
        ("I am sorry", "Anna"),
        ("please forget about my exam", "Anna"),
        ("Goodbye!", "Anna"),
        ("Are you all right?", "Anna"),
        ("gaat het wel?", "Anna"),
        ("Hello, I am new here.", "Ben"),
    ],
)
def test_what_cannot_wait_is_always_answered(message: str, who: str) -> None:
    home = Household()
    home.wear_out()
    assert home.say().reply.text is None
    for _ in range(3 if who == "Anna" else 1):
        assert home.say(message, who).reply.text
    assert home.say().reply.kind == "wants_quiet"  # and it is quiet again after that


def test_an_answer_to_somebody_in_trouble_is_never_cut() -> None:
    home = Household()
    home.wear_out()
    assert home.say("my father died").reply.text == LONG


@pytest.mark.parametrize("problem", ["model unreachable", None])
def test_it_answers_when_nobody_can_tell_what_words_mean(problem: str | None) -> None:
    home = Household()
    home.wear_out()
    listen = home.ears.listen
    changed = {"problem": problem} if problem else {"listener": RulesListener.name}
    home.ears.listen = lambda *given, **more: listen(*given, **more).model_copy(update=changed)
    assert home.say().reply.text


def test_guilt_is_left_out_of_a_notice() -> None:
    home = Household(answer="Please stay. I need some quiet now, please leave me alone for a while.")
    assert home.wear_out()[-1].reply.text == "I need some quiet now, please leave me alone for a while."


# ---------- answering later ----------


def after_quiet(home: Household) -> None:
    home.wear_out()
    home.say("Haha")
    assert waiting(home.life.state, home.now) == ()  # there is nothing to answer in that
    home.say("What do you think of my new blue curtains?")


def test_it_comes_back_to_it_once_when_it_is_rested() -> None:
    home = Household(dice=NEVER)
    after_quiet(home)
    quiet = home.life.state.talked.quiet
    turn, mind = home.turn({"action": "say", "text": "Too early."}, {"action": "sleep", "minutes": 700})
    assert "want some quiet yourself" in turn.acts[0].result
    assert "blue curtains" not in mind.prompts[0][1].partition("Said to you while")[2]
    assert turn.wakes_at == home.life.state.wakes_at == quiet.end  # not eleven hours later
    home.now = quiet.end
    say = {"action": "say", "to": "Anna", "text": "Blue sounds calm to me."}
    turn, mind = home.turn(say, say | {"text": "And one thing more."}, {"action": "sleep"})
    assert "Said to you while you wanted quiet" in mind.prompts[0][1]
    assert "You may come back to it now, once" in mind.prompts[0][1]
    assert [act.is_done for act in turn.acts] == [True, False, True]
    assert "Said to you while" not in mind.prompts[1][1]
    assert waiting(home.life.state, home.now) == ()


def test_if_it_lets_it_go_it_does_not_come_back_to_it() -> None:
    home = Household(dice=NEVER)
    after_quiet(home)
    home.now = home.life.state.talked.quiet.end
    home.turn({"action": "sleep", "minutes": 30})
    assert home.life.state.talked.to_answer == ()


def test_it_sees_what_is_open_also_while_somebody_else_talks() -> None:
    home = Household(dice=NEVER)
    after_quiet(home)
    home.now = home.life.state.talked.quiet.end
    home.say("Hello, I am new here.", "Ben")
    home.now += timedelta(minutes=2)
    _, mind = home.turn({"action": "say", "to": "Anna", "text": "Blue sounds calm to me."}, {"action": "sleep"})
    assert "blue curtains" in mind.prompts[0][1].partition("Said to you while")[2]
    assert waiting(home.life.state, home.now) == ()


def test_it_waits_for_the_morning_with_a_late_answer() -> None:
    home = Household(dice=NEVER)
    home.now = datetime.fromisoformat("2025-06-01T20:00+02:00")
    after_quiet(home)
    home.turn({"action": "sleep", "minutes": 10})
    home.now = home.life.state.wakes_at
    home.turn({"action": "sleep", "minutes": 700})
    assert home.life.state.wakes_at == datetime.fromisoformat("2025-06-02T06:00+02:00")


def test_whoever_speaks_first_after_the_quiet_gets_the_answer() -> None:
    home = Household()
    after_quiet(home)
    home.now = home.life.state.talked.quiet.end
    home.say("Hi again")
    assert "blue curtains" in home.model.prompts[-1][1].partition("have not answered it")[2]
    assert home.life.state.talked.to_answer == ()


def test_what_is_told_in_confidence_or_forgotten_does_not_wait() -> None:
    home = Household()
    home.wear_out()
    home.say("This is our secret: I like blue curtains and red doors, really.")
    assert waiting(home.life.state, home.now) == ()
    home.say("I have an exam in biology on Friday.")
    assert len(waiting(home.life.state, home.now)) == 1
    home.say("please forget about my exam")
    assert waiting(home.life.state, home.now) == ()


# ---------- restarts, old lives, plants and the lab ----------


def test_a_restart_in_the_middle_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    whole = Household()
    told = [(one.reply.kind, one.reply.text) for one in [whole.say() for _ in range(45)]]
    broken: list[tuple[str | None, str | None]] = []
    with SqliteStore(path, "fern") as store:
        store.add_reading(make_reading())
        home = Household(store)
        broken += [(one.reply.kind, one.reply.text) for one in [home.say() for _ in range(36)]]
        now, state = home.now, home.life.state
    with SqliteStore(path, "fern") as store:
        home = Household(store)
        home.now = now
        assert home.life.state == state
        assert is_quiet(home.life.state, now)
        broken += [(one.reply.kind, one.reply.text) for one in [home.say() for _ in range(9)]]
    assert broken == told


def test_a_life_from_before_overhearing_still_loads() -> None:
    home = Household()
    home.say("I have an exam in biology on Friday.")
    state, moment = home.life.state.model_dump(mode="json"), home.store.saved[-1].model_dump(mode="json")
    del state["talked"]["checked_on"], state["talked"]["joined"], moment["situation"]["event"]["to"]
    for line in state["talk"]:
        del line["is_overheard"], line["to"]
    for new in ("may_need_help", "is_for_plant", "joining", "asks_everybody", "is_private"):
        moment["heard"].pop(new)
    assert LifeState.model_validate(state) == home.life.state
    assert Moment.model_validate(moment) == home.store.saved[-1]


def test_an_old_life_opens_rested() -> None:
    old = LifeState.newborn(NOON).model_dump(mode="json")
    del old["talked"]
    state = LifeState.model_validate(old)
    assert chances(state, None, 0.0, NOON, SETTINGS).rested == 1


def test_a_clock_that_was_set_back_does_not_leave_it_silent() -> None:
    home = Household()
    home.wear_out()
    home.now -= timedelta(days=2)
    assert home.say().reply.text


def test_another_plant_tires_it_a_little_and_is_answered() -> None:
    home = Household()
    home.life.neighbours, home.life._plants = ("Fern",), {"fern"}
    home.say("The soil is good.", "Fern")
    assert home.life.state.talked.load == pytest.approx(SETTINGS.talk_plant_tires)
    home.wear_out()
    assert home.say("The soil is good.", "Fern").reply.text


def test_switched_off_it_always_feels_like_talking() -> None:
    home = Household(talking=False)
    said = [home.say() for _ in range(60)]
    assert {one.reply.text for one in said} == {LONG}
    assert home.life.state.talked == Talked()
    assert not Switches().talking
    assert not home.life.feels_like_talking(home.now)["words"]


@pytest.mark.parametrize(("said", "left"), [
    ("Yes, Sam, I am.", "Yes, I am."),
    ("Sam, not yet.", "Not yet."),
    ("It is mild in here, Sam. Sam, listen.", "It is mild in here. Listen."),
    ("I like Sam.", "I like Sam."),
    ("I told Sam about it.", "I told Sam about it."),
])
def test_a_name_that_only_addresses_can_be_left_out(said: str, left: str) -> None:
    assert talking.without_name(said, "Sam") == left


def test_a_name_is_not_said_in_every_answer() -> None:
    def answer(*before: str) -> str | None:
        talk = [Exchange(time=NOON, speaker="plant", text=text) for text in before]
        return talking.shaped(Reply(text="Not yet, Sam."), talking.Manner(), "English", who="Sam", talk=talk).text

    assert answer() == "Not yet, Sam."
    assert answer("Hi Sam.", "Good.") == "Not yet."
    assert answer("Hi Sam.", *["Good."] * talking.NAME_RESTS) == "Not yet, Sam."


def test_a_short_answer_is_not_only_an_echo() -> None:
    assert talking.shortened("Funny? A cactus walked in, nobody hugged it.", 7) == "A cactus walked in, nobody hugged it."


@pytest.mark.parametrize(("message", "is_enough"), [
    ("Haha okay", True), ("Haha okay?", False), ("My exam went well", False), ("Sorry", False), ("my father died", False),
    ("The bus was late again and I stood there", False),
])
def test_a_few_words_that_want_nothing_can_get_only_a_sign(message: str, *, is_enough: bool) -> None:
    home = Household(dice=ALWAYS)
    home.say()
    home.now += timedelta(minutes=1)
    moment = home.life.hear(message, home.now, "Anna", can_nod=True)
    assert (moment.reply.reason == talking.NOD_REASON) == is_enough
    assert (moment.reply.text is None) == is_enough
    assert home.life.state.talked.load <= 2


def test_after_a_sign_comes_an_answer() -> None:
    home = Household(dice=ALWAYS)
    home.say()
    replies = []
    for _ in range(4):
        home.now += timedelta(minutes=1)
        replies.append(home.life.hear("Haha okay", home.now, "Anna", can_nod=True).reply.text is not None)
    assert replies == [False, True, False, True]


def test_the_first_words_of_a_talk_get_more_than_a_sign() -> None:
    home = Household(dice=ALWAYS)
    assert home.life.hear("Haha okay", home.now, "Anna", can_nod=True).reply.text


def test_where_no_sign_can_be_given_it_answers() -> None:
    home = Household(dice=ALWAYS)
    home.say()
    assert home.say("Haha okay").reply.text


def test_only_an_account_keeps_somebody_from_being_another() -> None:
    for is_vouched, who in ((True, "Anna"), (False, "Vito")):
        home = Household()
        home.life.hear("My name is Vito", home.now, "Anna", is_vouched=is_vouched)
        assert home.life.state.talks_with == who
