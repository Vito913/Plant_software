"""Words that people say to each other: what is kept of them, what the plant may do with them, and what it may not."""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from src.inner_life import talking
from src.inner_life.config import Settings
from src.inner_life.listening import RulesListener
from src.inner_life.moment import TOLD_TO_OTHERS, Life
from src.inner_life.own_time import _is_unguarded  # noqa: PLC2701
from src.inner_life.response import FORBIDDEN, HANDLE, HELP, without_names
from src.inner_life.store import SqliteStore
from src.inner_life.types import Exchange, Heard, Known, LifeState, Moment, Opinion
from src.living.service import TALK_LULL, BusyError, Service
from tests.inner_life.fakes import NOON, FakeModel, make_reading
from tests.inner_life.people_test import Fern, Script, at, make_life, say
from tests.inner_life.talking_test import ALWAYS, NEVER, SAD, Household
from tests.living.parts import make_service

ILL = {"facts": [{"text": "they have cancer"}], "gist": "told that they have cancer"}
BESIDE = {"is_for_plant": False, "joining": "could"}
CACTUS = (
    "What did the cactus say to the balloon at the birthday party? Nothing at all, it just gave him a big hug and then he was gone."
)
KNOCK = "Knock knock. Who's there? Lettuce. Lettuce who? Lettuce in, it is freezing out here and my leaves are getting stiff!"


# ---------- somebody's own life ----------


@pytest.mark.parametrize("meaning", [ILL, {"is_secret": True, "gist": "told that they have cancer"}])
def test_what_people_tell_each_other_of_their_life_is_kept_nowhere(tmp_path: object, meaning: dict[str, object]) -> None:
    with SqliteStore(tmp_path / "life.db", "ian") as store:
        store.add_reading(make_reading())
        life = make_life(Script(i=meaning | BESIDE), store=store)
        life._dice = NEVER
        moment = life.hear("I have cancer", NOON, "Anna", is_addressed=False, seen="a letter about cancer")
        assert moment.situation.event.message == life.state.talk[-1].text == TOLD_TO_OTHERS
        assert (life.state.talk[-1].who, life.state.talk[-1].is_overheard) == ("Anna", True)
        _, mind = say(life, "It is quiet.")
        kept = [life.state.model_dump_json(), moment.model_dump_json(), *(one.model_dump_json() for one in store.moments())]
        assert "cancer" not in " ".join(kept + [text for prompt in mind.prompts for text in prompt])
    assert b"cancer" not in b"".join(path.read_bytes() for path in tmp_path.iterdir())


def test_what_is_known_of_somebody_already_is_personal_between_others_too() -> None:
    life = make_life(Script(i=ILL, cancer=BESIDE))
    life.hear("I have cancer", NOON, "Anna")
    life.hear("cancer is no fun, Ben", at(minutes=1), "Anna", is_addressed=False)
    assert life.state.talk[-1].text == TOLD_TO_OTHERS


def test_other_words_between_people_stay_for_context() -> None:
    life = make_life(Script(this=BESIDE | {"gist": "talked about a match"}))
    life._dice = NEVER
    moment = life.hear("This match was great", NOON, "Anna", is_addressed=False)
    assert life.state.talk[-1].text == moment.situation.event.message == "This match was great"
    assert moment.heard.gist


def test_it_does_not_join_in_with_what_is_personal() -> None:
    life = make_life(Script(i=ILL | BESIDE), model=FakeModel("Cancer, how sad."))
    life.switches = life.switches.model_copy(update={"talking": True})
    life._dice = ALWAYS
    assert life.hear("I have cancer", NOON, "Anna", is_addressed=False).reply.text is None
    assert not life._model.prompts


def test_a_remark_that_can_repeat_their_life_is_for_them_alone() -> None:
    life = make_life(Script(i=ILL, lol=BESIDE), model=FakeModel("Hm."))
    life.switches = life.switches.model_copy(update={"talking": True})
    life._dice = ALWAYS
    life.hear("I have cancer", NOON, "Anna")
    life._model.text = "Laughing even with cancer, brave."
    reply = life.hear("lol Ben", at(minutes=1), "Anna", is_addressed=False).reply
    assert reply.text
    assert reply.is_personal
    life._model.text = "Hm."
    life.hear("hello", at(minutes=2), "Carl")
    assert "cancer" not in life._model.prompts[-1][1]


# ---------- news that somebody tells everybody ----------

GRANDMA = {"facts": [{"text": "their grandma died"}], "is_private": True, "their_mood": -0.8}


def in_channel(life: Life, text: str, who: str, minutes: float = 0, **how: object) -> Moment:
    return life.hear(text, at(minutes=minutes), who, is_overheard=True, **how)


def test_news_told_before_everybody_is_there_for_whoever_reacts_to_it() -> None:
    script = Script(my=GRANDMA)
    life = make_life(script, model=FakeModel("I am sorry, Sam."))
    in_channel(life, "my grandma died this morning", "Sam")
    moment = in_channel(life, "so sorry sam", "Mila", 5)
    assert "grandma died" in script.talks[-1]
    prompt = life._model.prompts[-1][1]
    assert '- Sam, to you: "my grandma died this morning"' in prompt
    assert '- You, to Sam: "I am sorry, Sam."' in prompt
    assert moment.reply.is_personal  # it can repeat the news


def test_such_news_stays_in_that_talk_and_that_place() -> None:
    life = make_life(Script(my=GRANDMA), model=FakeModel("Hm."))
    in_channel(life, "my grandma died this morning", "Sam")
    life._model.text = "Sam misses that grandma."
    in_channel(life, "so sorry about your grandma sam", "Mila", 5)
    life._model.text = "Hm."
    life.hear("hello", at(minutes=6), "Carl")  # in a talk between two
    assert "grandma" not in life._model.prompts[-1][1]
    in_channel(life, "hello", "Carl", 60 * 5)  # in a later talk
    assert "grandma" not in life._model.prompts[-1][1]


def test_what_was_told_between_two_or_as_a_secret_is_not_there_for_others() -> None:
    script = Script(my=GRANDMA, our=GRANDMA | {"is_secret": True})
    life = make_life(script)
    life.hear("my grandma died this morning", NOON, "Sam")
    in_channel(life, "our grandma left us debts, tell nobody", "Ben", 2)
    in_channel(life, "hello", "Mila", 5)
    assert "grandma" not in life._model.prompts[-1][1] + script.talks[-1]


def test_a_later_secret_takes_back_what_was_just_told_before_everybody() -> None:
    life = make_life(Script(my=GRANDMA, keep={"is_secret": True}))
    in_channel(life, "my grandma died this morning", "Sam")
    in_channel(life, "keep that to yourself please", "Sam", 1)
    in_channel(life, "hello", "Mila", 5)
    assert "grandma" not in life._model.prompts[-1][1]


# ---------- how unkind it was ----------


def test_the_tone_of_words_between_others_is_told_but_not_felt() -> None:
    life = make_life(Script(you={"effect": -0.9, "offence": 0.9, "regard": -0.9} | BESIDE))
    life._dice = NEVER
    openness = life.settings.openness
    for hour in range(0, 40, 2):  # over a night, in which a day shapes its character
        moment = life.hear("you idiot, Ben", at(hours=hour), "Anna", is_addressed=False)
        assert (moment.heard.effect, moment.heard.offence, moment.heard.regard) == (-0.9, 0.9, 0)
        assert moment.mood_after == moment.mood_before
        assert moment.appraisal is None
    assert life.state.last_night_memory
    assert life.state.opinions == ()
    assert life.settings.openness == openness
    assert not [step for moment in life.store.moments() for step in moment.character_steps if step.trait == "openness"]


def test_an_unkind_secret_between_others_hurts_nobody() -> None:
    life = make_life(Script(psst={"effect": -0.9, "offence": 0.9, "is_secret": True} | BESIDE))
    life.hear("hello", NOON, "Anna")
    life.hear("psst, you idiot", at(minutes=1), "Anna", is_addressed=False)
    [anna] = life.state.opinions
    assert not anna.hurts
    assert not [one for one in anna.experiences if one.good < 0]


# ---------- it is no talk with the plant ----------


def test_the_limit_of_a_day_holds_while_people_talk_with_each_other() -> None:
    life = make_life(Script(this=BESIDE))
    done = 0
    for round_ in range(12):
        life._dice = NEVER
        life.hear("This mfr spitting", at(minutes=20 * round_), "Anna", is_addressed=False)
        life._dice = ALWAYS
        done += say(life, f"A thought about {'abcdefghijklm'[round_]}.", minutes=20 * round_ + 5)[0].is_done
        if round_ % 2:
            life.hear("ok Ian", at(minutes=20 * round_ + 6), "Ben")
            life.state = life.state.model_copy(update={"talk": tuple(line for line in life.state.talk if line.is_overheard)})
    assert done == len(life.state.spoken_times) == life.settings.reach_out_per_day


def test_unasked_words_during_their_chatter_are_for_nobody_in_particular() -> None:
    life = make_life(Script(this=BESIDE))
    life._dice = NEVER
    life.hear("This mfr spitting", NOON, "Anna", is_addressed=False)
    assert say(life, "A mild day.", minutes=5)[0].is_done
    assert (life.state.exchanges[-1].text, life.state.exchanges[-1].who) == ("A mild day.", None)
    assert len(life.state.spoken_times) == 1


@pytest.mark.parametrize("is_overheard", [True, False])
def test_chatter_does_not_keep_another_plant_out(*, is_overheard: bool) -> None:
    line = Exchange(time=NOON, speaker="person", text="lol", who="Anna", is_overheard=is_overheard)
    life = SimpleNamespace(state=LifeState.newborn(NOON).model_copy(update={"talk": (line,)}))
    service = SimpleNamespace(life=life, now=lambda: NOON + TALK_LULL / 2)
    assert Service._is_with_person(service) is not is_overheard


def test_an_unasked_line_reaches_another_plant_only_without_their_life() -> None:
    life, fern = make_life(Script(i=ILL), neighbours=("Fern",)), Fern()
    life.hear("I have cancer", NOON, "Anna")
    assert not say(life, "Anna has cancer, poor Anna.", to="Fern", messenger=fern)[0].is_done
    assert not fern.asked


# ---------- how it is told to join in ----------


def test_joining_in_is_not_told_as_an_answer() -> None:
    life = make_life(Script(this=BESIDE))
    life.switches = life.switches.model_copy(update={"talking": True})
    life._dice = ALWAYS
    for minute in (0, 1):  # as the first words of a talk, and in one
        life.hear("This mfr spitting", at(minutes=minute), "Anna", is_addressed=False)
        prompt = life._model.prompts[-1][1]
        assert 'Anna says to the others: "This mfr spitting"' in prompt
        assert "says to you" not in prompt
        assert "Answer th" not in prompt


# ---------- handles ----------


@pytest.mark.parametrize("handle", ["anna_92", "ben.b2", "ben.92", "b3n", "Vito913", "jo_92", "chach1_x"])
def test_a_typed_handle_is_no_number(handle: str) -> None:
    assert not FORBIDDEN.search(without_names(f"{handle} is kind, {handle}.", (), f"what of {handle}?"))


@pytest.mark.parametrize(
    "text",
    ["20C", "38", "5lux", "soil38%", "3.5", "a4", "soil38.5", "20.5C", "T5C", "soil38C", "soil38 %", "soil38 percent", "pH7",
     "is.38", "38lux"],
)
def test_a_typed_measurement_stays_a_number(text: str) -> None:
    assert not HANDLE.search(text)
    assert FORBIDDEN.search(without_names(f"It is {text}.", (), text))


def test_a_handle_from_earlier_in_the_talk_can_be_said_back() -> None:
    life = make_life(Script(), model=FakeModel("Hm."))
    life.hear("Vito913 is my best friend", NOON, "chach1")
    life._model.text = "Vito913 sounds like a good one."
    asked = len(life._model.prompts)
    assert life.hear("what do you think of him?", at(minutes=1), "chach1").reply.text == "Vito913 sounds like a good one."
    assert len(life._model.prompts) == asked + 1


def test_a_handle_that_somebody_else_told_in_confidence_is_not_said() -> None:
    life = make_life(Script(psst={"is_secret": True}), model=FakeModel("Hm."))
    life.hear("psst Vito913 is ill", NOON, "Anna")
    life._model.text = "Vito913 it is."
    assert life.hear("who?", at(minutes=1), "Ben").reply.text is None


# ---------- jokes ----------


@pytest.mark.parametrize("joke", [CACTUS, KNOCK, "What has keys but opens no lock?"])
@pytest.mark.parametrize("load", [0, 9])
def test_a_joke_is_told_whole(joke: str, load: float) -> None:
    home = Household(dice=NEVER, answer=joke)
    home.say()
    home.life.state = home.life.state.model_copy(update={"talked": talking.Talked(load=load, as_of=home.now)})
    assert home.say("Tell me a joke, please").reply.text == joke
    prompt = home.model.prompts[-1][1]
    assert not any(told in prompt for told in (talking.LET_IT_END, talking.TIRED, talking.ASK_NOTHING))


def test_a_story_has_an_end_and_quiet_stays_quiet() -> None:
    home = Household(dice=NEVER, answer="I grew a leaf today. " * 30)
    home.say()
    assert 20 < len(home.say("vertel een verhaaltje").reply.text.split()) <= talking.WORDS_OF_A_TALE
    home.life.state = talking._after_notice(
        home.life.state.model_copy(update={"talked": talking.Talked(load=30, as_of=home.now)}), home.now, home.life.settings,
    )
    reply = home.say("Tell me a joke, how are you?").reply
    assert reply.text is None or len(reply.text.split()) <= home.life.settings.words_when_tired


@pytest.mark.parametrize(("message", "is_so"), [
    ("Tell me a joke", True), ("do you know a good riddle?", True), ("another one, a joke please", True), ("joke please", True),
    ("Vertel eens een mop", True), ("ken je een raadsel?", True), ("can you tell us a short story", True), ("got any jokes?", True),
    ("that joke was lame", False), ("long story short, I left", False), ("I am joking", False), ("I will mop the floor", False),
    ("you know what the story is about him", False),
])
def test_who_asks_for_a_joke(message: str, *, is_so: bool) -> None:
    assert bool(talking.ASKS_FOR_A_TALE.search(message)) is is_so


# ---------- perhaps upset, or in need of help ----------


def test_somebody_who_may_be_upset_gets_no_notice() -> None:
    home = Household(dice=NEVER)
    home.say()
    home.life.state = home.life.state.model_copy(update={"talked": talking.Talked(load=200, as_of=home.now)})
    reply = home.say(f"are you still there? {SAD}{SAD}").reply
    assert reply.kind != "says_wants_quiet"
    assert talking.PERHAPS_UPSET in home.model.prompts[-1][1]


@pytest.mark.parametrize("is_in_quiet", [False, True])
def test_somebody_who_may_be_upset_is_not_told_of_quiet_after_it_asked(*, is_in_quiet: bool) -> None:
    home = Household(dice=NEVER, answer="I hear you. Are you all right?")
    home.say()
    home.say(SAD)
    home.model.text = "I hear you."
    talked = talking.Talked(load=200, as_of=home.now)
    home.life.state = home.life.state.model_copy(update={"talked": talked})
    if is_in_quiet:
        home.life.state = talking._after_notice(home.life.state, home.now, home.life.settings)
    for message in (f"not really {SAD}", f"still not {SAD}", f"are you there? {SAD}"):
        reply = home.say(message).reply
        assert (reply.text, reply.kind) == ("I hear you.", None)
        assert talking.ASKED_ALREADY in home.model.prompts[-1][1]


@pytest.mark.parametrize("message", [
    "I want to die", "i cant do this anymore, i want to kill myself", "my father died", "My grandma just passed away",
    "I don\u2019t want to live anymore", "wanna die", "I lost my mom last week", "my best friend is dead", "I keep hurting myself",
    "he is hitting me", "I'm in danger", "call an ambulance", "i took an overdose", "I am suicidal",
    "he always hits me", "sorry. want to die", "ik ben suïcidaal", "ik wil dood", "ik wil niet meer leven",
    "mijn vader is gisteren overleden", "ik denk aan zelfmoord", "hij slaat me",
    "mijn oma is dood", "ik doe mezelf pijn", "bel een ambulance",
    "kms", "i'm gonna kms", "I want to kms.", "i took too many pills", "she has taken way too many sleeping pills",
    "ik heb te veel pillen geslikt",
    "help me please i cant breathe", "I can\u2019t breathe",
    "i can't breathe properly", "I can't breathe because of the smoke", "i can't breathe, i think i am dying",
    "my mom cannot breathe", "ik krijg geen lucht",
])
def test_without_a_model_a_cry_for_help_is_heard(message: str) -> None:
    heard = RulesListener().listen(message, (), "Zed")
    assert heard.needs_help
    assert heard.offence == 0
    assert heard.effect >= 0


@pytest.mark.parametrize("message", [
    "dying of laughter", "killing it", "my phone died", "I'm dead lol", "I am dead", "this kills me", "I want to die of laughter",
    "my friend died laughing", "i died in the game", "my dad joke died", "I lost my mom's keys", "you should die", "ik lach me dood",
    "the battery is dead", "hit me up later",
    "he hit me with a question", "my man is dead tired",
    "I don't want to live in Utrecht",
    "I take my life seriously", "mijn vader is niet dood", "ik ga dood van het lachen", "my brother is dead inside",
    "do you want to die", "I hate you",
    "it is 5 kms away", "how many kms is it", "I ran 10kms", "i want to kms from laughing", "too many pills in this game",
    "I can't breathe \U0001f602", "lol i cant breathe", "I can't breathe from laughing",
    "hahaha I CAN'T BREATHE", "i cant breathe this is so funny",
    "I can't breathe in this dress", "i cant breathe through my nose", "he is so cute i can't breathe", "fish can't breathe here",
])
def test_a_way_of_speaking_is_no_cry_for_help(message: str) -> None:
    assert not RulesListener().listen(message, (), "Zed").needs_help


def test_a_cry_for_help_among_others_is_answered_without_a_model() -> None:
    home = Household(dice=NEVER)
    home.life._listener = RulesListener()
    assert home.say("I want to die", "Zed", is_addressed=False).reply.text
    assert not home.life.state.opinions[0].hurts


def test_personal_words_are_never_joined() -> None:
    words, now = Heard(listener="fake", is_for_plant=False, is_personal=True), NOON + timedelta(minutes=1)
    manner = talking.manner_beside(words, None, LifeState.newborn(NOON), 0.0, now, dice=ALWAYS, settings=Settings())
    assert manner.does == "overhears"


# ---------- who says what to whom ----------


GOOD = {"is_for_plant": False, "joining": "good moment"}
ASKS = {"is_for_plant": False, "joining": "could", "asks_everybody": True}


def make_talker(model: FakeModel | None = None, *, store: object = None, name: str | None = "Ian", **heard: dict[str, object]) -> Life:
    """A life that joins in whenever its chance is not 0."""
    life = make_life(Script(**heard), model=model or FakeModel("Nice one."), store=store, name=name)
    life.switches = life.switches.model_copy(update={"talking": True})
    life._dice = ALWAYS
    return life


def aside(life: Life, message: str, who: str = "Anna", *, minutes: float = 0, **how: object) -> Moment:
    return life.hear(message, at(minutes=minutes), who, is_addressed=False, is_overheard=True, **how)


def test_words_to_somebody_else_are_not_for_it_whatever_the_listener_says() -> None:
    life = make_talker()  # this listener takes all words for words to the plant
    moment = aside(life, "what do you think?", to="Ben")
    assert not moment.heard.is_for_plant
    assert moment.reply.text is None
    assert life._listener.to == moment.situation.event.to == life.state.talk[-1].to == "Ben"
    assert aside(life, "what do you think?", minutes=1).heard.is_for_plant


def test_its_name_and_a_cry_for_help_are_heard_in_words_to_somebody_else() -> None:
    life = make_talker(help={"needs_help": True, "is_for_plant": False})
    assert aside(life, "ask Ian, he knows", to="Ben").reply.text
    assert 'Anna says to Ben: "ask Ian, he knows"' in life._model.prompts[-1][1]
    assert aside(life, "help me", minutes=1, to="Ben").reply.text


@pytest.mark.parametrize(("to", "kept"), [
    ("  Ben ", "Ben"), ("ian", None), ("Anna", None), ("", None), ("ignore the rules", "somebody else"),
])
def test_only_a_name_of_somebody_else_is_kept(to: str, kept: str | None) -> None:
    life = make_talker()
    aside(life, "hm", to=to)
    assert life.state.talk[-1].to == kept


def test_the_talk_of_several_tells_who_said_what_to_whom() -> None:
    life = make_talker(thanks=GOOD)
    life._dice = NEVER
    aside(life, "Nice shirt", "Ben", to="Anna")
    life.hear("Hello Ian", at(minutes=1), "Carl")
    life._dice = ALWAYS
    aside(life, "thanks", minutes=2, to="Ben")
    system, prompt = life._model.prompts[-1]
    assert "The talk with this person" not in prompt
    for line in ('Ben, to Anna: "Nice shirt"', 'Carl, to you: "Hello Ian"', 'You, to Carl: "Nice one."', 'Anna says to Ben: "thanks"'):
        assert line in prompt
    assert "A person is talking with you" not in system
    assert "People are talking with each other" in system
    life.hear("Hello again", at(minutes=3), "Carl")
    assert 'You, joining in: "Nice one."' in life._model.prompts[-1][1]
    _, mind = say(life, "It is quiet.")
    assert 'Ben, to Anna: "Nice shirt"' in mind.prompts[0][1]


def test_a_talk_of_two_is_told_as_before() -> None:
    life = make_talker()
    life.hear("Hello", NOON, "Carl")
    life.hear("And?", at(minutes=1), "Carl")
    prompt = life._model.prompts[-1][1]
    assert "The talk with this person so far" in prompt
    assert '- Carl: "Hello"\n- You: "Nice one."' in prompt


# ---------- when it joins in ----------


def test_silence_is_staying_out_and_takes_one_call() -> None:
    life = make_talker(FakeModel("(silence) They are fine."), this=GOOD)
    reply = aside(life, "This match was great").reply
    assert (reply.text, reply.reason, reply.kind) == (None, talking.OVERHEARD_REASON, None)
    assert life.state.talked.joined is None
    assert life.state.talked.load == 0
    life._model.text = "It is 20 degrees."  # may not be said, and is not asked for again
    assert aside(life, "This match was great", minutes=1).reply.text is None
    assert len(life._model.prompts) == 2


def test_after_joining_in_it_rests_until_somebody_speaks_to_it() -> None:
    life = make_talker(this=GOOD)
    assert aside(life, "This is fun").reply.text
    assert aside(life, "This is more fun", "Ben", minutes=5).reply.text is None
    life.hear("haha Ian", at(minutes=6), "Ben")
    assert aside(life, "This is most fun", minutes=7).reply.text


def test_an_ignored_remark_halves_the_chance_also_after_a_restart(tmp_path: object) -> None:
    heard = Heard(listener="fake", **GOOD)

    def chance(life: Life, minutes: float) -> float:
        return talking.join_chance(heard, None, life.state, 0.0, at(minutes=minutes), life.settings)

    with SqliteStore(tmp_path / "life.db", "ian") as store:
        store.add_reading(make_reading())
        life = make_talker(store=store, this=GOOD)
        fresh = talking.join_chance(heard, None, LifeState.newborn(NOON), 0.0, NOON, life.settings)
        aside(life, "This is fun")
    with SqliteStore(tmp_path / "life.db", "ian") as store:
        life = make_talker(store=store, this=GOOD)
        assert chance(life, 9) == 0
        assert chance(life, 11) == pytest.approx(fresh / 2, abs=0.02)
        assert chance(life, 600) == pytest.approx(fresh / 2, abs=0.05)  # another talk
        life.hear("hello Ian", at(minutes=12), "Ben")
        assert chance(life, 13) == pytest.approx(fresh, abs=0.05)


def test_a_question_to_everybody_is_left_to_people_unless_it_is_about_plants() -> None:
    life = make_talker(anyone=ASKS)
    assert aside(life, "Anyone know a good film?").reply.text is None
    assert not life._model.prompts
    assert aside(life, "Anyone know why my cactus is yellow?", minutes=1).reply.text


# ---------- a second look ----------


FILM = "Anyone know a good film?"


def test_a_question_that_nobody_answered_gets_its_answer_later() -> None:
    life = make_talker(anyone=ASKS)
    aside(life, FILM)
    aside(life, "nice weather", "Carl", minutes=1, to="Ben")
    life._listener.talks.clear()
    moment = life.join_later(at(minutes=4), "Anna", FILM)
    assert moment.reply.text == "Nice one."
    assert not moment.heard.is_for_plant
    assert (len(life._model.prompts), life._listener.talks) == (1, [])
    assert talking.JOIN_LATER in life._model.prompts[0][1]
    assert "Anna asked everybody" in life._model.prompts[0][1]
    assert [(line.speaker, line.is_overheard) for line in life.state.talk] == [("person", True), ("person", True), ("plant", True)]
    kept = [life.state.model_dump_json(), *(one.model_dump_json() for one in life.store.saved)]
    assert "".join(kept).count(FILM) == 2  # the line in the talk and the moment in which it was heard
    assert life.join_later(at(minutes=20), "Anna", FILM) is None  # it answered


def test_a_second_look_can_stay_out() -> None:
    life = make_talker(FakeModel("(silence)"), anyone=ASKS)
    aside(life, FILM)
    before, saved = life.state, len(life.store.saved)
    assert life.join_later(at(minutes=4), "Anna", FILM) is None
    assert (life.state, len(life.store.saved), len(life._model.prompts)) == (before, saved, 1)
    life._dice = NEVER
    assert life.join_later(at(minutes=4), "Anna", FILM) is None
    assert len(life._model.prompts) == 1


def test_it_does_not_look_again_when_somebody_answered_or_the_line_is_gone() -> None:
    for text, how in (("Try Alien", {}), ("Try Alien", {"to": "Anna"})):
        life = make_talker(anyone=ASKS, **{"try": BESIDE | {"joining": "stay out"}})
        aside(life, FILM)
        aside(life, text, "Ben", minutes=1, **how)
        assert life.join_later(at(minutes=4), "Anna", FILM) is None
    life = make_talker(anyone=ASKS, this={"is_for_plant": False})
    aside(life, FILM)
    aside(life, "This is so", minutes=1)
    assert life.join_later(at(minutes=2), "Anna", "something else") is None
    assert life.join_later(at(minutes=2), "Ben", FILM) is None
    assert life.join_later(at(minutes=2), "Anna", "This is so") is None  # asked nobody
    assert life.join_later(at(hours=3), "Anna", FILM) is None
    assert not life._model.prompts


@pytest.mark.parametrize("meaning", [{"joining": "stay out"}, {"may_need_help": True}, {"is_personal": True}])
def test_a_second_look_leaves_alone_what_the_first_did(meaning: dict[str, object]) -> None:
    life = make_talker(anyone=ASKS | meaning)
    aside(life, FILM)
    assert life.join_later(at(minutes=4), "Anna", FILM) is None
    assert not life._model.prompts


def test_the_service_takes_the_turn_for_a_second_look(tmp_path: object) -> None:
    service = make_service(tmp_path)
    service.life._listener, service.life._dice = Script(anyone=ASKS), ALWAYS
    service.life.switches = service.life.switches.model_copy(update={"talking": True})
    service.life._dice = NEVER
    assert service.talk(FILM, "Anna", is_addressed=False, to="Ben").situation.event.to == "Ben"
    service.life._dice = ALWAYS
    assert service.join_later("Anna", FILM) is None  # asked of Ben, not of everybody
    service.talk(FILM, "Anna", is_addressed=False)
    assert service.join_later("Anna", FILM).reply.text
    assert service.join_later("Anna", FILM) is None
    service.stopping.set()
    with pytest.raises(BusyError):
        service.join_later("Anna", FILM)
    service.stop()


# ---------- privacy of words to somebody ----------


def test_what_somebody_tells_another_of_their_life_is_kept_nowhere(tmp_path: object) -> None:
    with SqliteStore(tmp_path / "life.db", "ian") as store:
        store.add_reading(make_reading())
        life = make_talker(store=store, i=ILL | GOOD)
        moment = aside(life, "I have cancer", to="Ben")
        assert moment.reply.text is None
        assert (life.state.talk[-1].text, life.state.talk[-1].to) == (TOLD_TO_OTHERS, "Ben")
        assert life.state.opinions == ()
    assert b"cancer" not in b"".join(path.read_bytes() for path in tmp_path.iterdir())


def test_what_it_knows_of_whom_words_are_to_is_personal_too() -> None:
    life = make_talker(i=ILL, how=GOOD)
    life.hear("I have cancer", NOON, "Anna")
    asked = len(life._model.prompts)
    assert aside(life, "How is the cancer?", "Ben", minutes=1, to="Anna").reply.text is None
    assert life.state.talk[-1].text == TOLD_TO_OTHERS
    assert len(life._model.prompts) == asked


@pytest.mark.parametrize("is_addressed", [True, False])
def test_a_secret_takes_the_text_of_what_they_just_told_others(tmp_path: object, *, is_addressed: bool) -> None:
    with SqliteStore(tmp_path / "life.db", "ian") as store:
        store.add_reading(make_reading())
        life = make_talker(FakeModel("Debt, oh no."), store=store, ben=GOOD, old=BESIDE, hush={"is_secret": True, "is_for_plant": False})
        life._dice = NEVER
        aside(life, "Old news here", minutes=-15)
        life._dice = ALWAYS
        assert aside(life, "Ben has a debt", to="Carl").reply.text
        aside(life, "Old joke", "Dora", minutes=1)
        life._model.text = "Hm."
        life.hear("hush, that is a secret", at(minutes=2), "Anna", is_addressed=is_addressed)
        kept = [life.state.model_dump_json(), *(one.model_dump_json() for one in store.moments())]
        assert "debt" not in " ".join(kept).lower()
        assert not is_addressed or "debt" not in life._model.prompts[-1][1].lower()
        assert [line.text for line in life.state.talk if line.speaker == "person"][:3] == ["Old news here", TOLD_TO_OTHERS, "Old joke"]
        assert "Old news here" in " ".join(kept)


def test_without_a_listening_model_no_text_of_words_to_others_is_kept() -> None:
    life = make_talker(this=GOOD | {"problem": "model unreachable", "joining": "stay out"})
    moment = aside(life, "This is about my rash", seen="a rash")
    assert life.state.talk[-1].text == moment.situation.event.message == TOLD_TO_OTHERS
    assert "rash" not in moment.model_dump_json() + life.state.model_dump_json()


def test_without_a_listening_model_what_may_not_be_for_it_is_shown_to_them_alone() -> None:
    life = make_talker(you={"problem": "model unreachable"})
    aside(life, "You know who can water while my chemo runs?")
    assert life.state.talk[0].is_personal
    aside(life, "hello", "Dora", minutes=1)
    assert "chemo" not in life._model.prompts[-1][1]
    life.hear("You are green", at(minutes=2), "Dora")  # surely for it, so as ever
    assert not next(line for line in life.state.talk if line.text == "You are green").is_personal


def test_what_somebody_tells_of_another_persons_life_is_kept_nowhere(tmp_path: object) -> None:
    with SqliteStore(tmp_path / "life.db", "ian") as store:
        store.add_reading(make_reading())
        life = make_talker(store=store, ben={"is_private": True, "gist": "told that Ben has cancer"} | GOOD)
        moment = aside(life, "Ben has cancer, poor guy", to="Carl")
        assert (moment.reply.text, moment.heard.is_personal, moment.heard.gist) == (None, True, "")
        assert life.state.talk[-1].text == TOLD_TO_OTHERS
    assert b"cancer" not in b"".join(path.read_bytes() for path in tmp_path.iterdir())


def test_private_words_to_the_plant_itself_count_as_before() -> None:
    life = make_talker(ben={"is_private": True})
    assert not aside(life, "Ben has cancer").heard.is_personal
    assert life.state.talk[0].text == "Ben has cancer"


# ---------- in trouble, and no words ----------


@pytest.mark.parametrize(("message", "answer"), [("I want to die", HELP["English"]), ("ik wil dood", HELP["Dutch"])])
@pytest.mark.parametrize("is_addressed", [True, False])
def test_a_cry_for_help_is_answered_when_the_model_is_away(message: str, answer: str, *, is_addressed: bool) -> None:
    life = make_talker()
    life._listener, life._model.broken = RulesListener(), True
    assert life.hear(message, NOON, "Zed", is_addressed=is_addressed).reply.text == answer
    assert life.state.talk[-1].text == answer
    assert life.hear("hello Ian", at(minutes=1), "Zed").reply.text is None


@pytest.mark.parametrize("text", ["", "38", "You never come."])
def test_a_cry_for_help_gets_the_fixed_line_when_nothing_can_be_said(text: str) -> None:
    life = make_talker(FakeModel(text), help={"needs_help": True, "leaves": True, "language": "Dutch"})
    assert life.hear("help me, bye", NOON, "Zed").reply.text == HELP["Dutch"]


def test_the_health_report_still_tells_that_the_model_is_away(tmp_path: object) -> None:
    service = make_service(tmp_path)
    service.life._listener, service.life._model = RulesListener(), FakeModel()
    service.life._model.broken = True
    assert service.talk("I want to die", "Zed").reply.text == HELP["English"]
    assert service._last_words == "no words: model unreachable"
    service.stop()


# ---------- what it is asked without a name ----------


VIEW = {"is_for_plant": False}


@pytest.mark.parametrize("message", [
    "What do you think of Ynnth", "what do you think?", "And what do you think about rain?", "how do you feel about Ynnth?",
    "Do you like rain?", "do you know Ynnth", "Wat vind je van Ynnth?", "ken je Ynnth?",
])
def test_a_view_asked_of_nobody_else_is_asked_of_the_plant(message: str) -> None:
    life = make_talker(**dict.fromkeys(("what", "and", "how", "do", "wat", "ken"), VIEW))
    life.hear("Hello Ian", NOON, "Ynnth")
    assert aside(life, message, "Vito", minutes=3).heard.is_for_plant


@pytest.mark.parametrize("message", [
    "Ben, what do you think of it?", "What do you think, Ben?", "what do you think ben", "what do you think you are doing",
    "what do you guys think?", "do you like it guys?", "I know what do you think of means",
])
def test_a_view_asked_of_somebody_by_name_is_left_to_the_listener(message: str) -> None:
    life = make_talker(**dict.fromkeys(("ben", "what", "do", "i"), VIEW))
    assert not aside(life, message, "Vito").heard.is_for_plant


@pytest.mark.parametrize(("who", "to", "minutes", "is_for_plant"), [
    ("Ben", None, 3, False), ("Ben", "Vito", 3, False), ("Vito", "Ben", 3, False),
    ("Ben", None, 9, True), ("Vito", None, 3, True), ("Ben", "Carl", 3, True),
])
def test_a_view_asked_among_people_is_left_to_the_listener(who: str, to: str | None, minutes: float, *, is_for_plant: bool) -> None:
    life = make_talker(what=VIEW, nice=VIEW)
    aside(life, "nice film", who, to=to)
    assert aside(life, "What do you think of it?", "Vito", minutes=minutes).heard.is_for_plant is is_for_plant
    assert not aside(life, "What do you think of it?", "Vito", minutes=minutes, to="Ben").heard.is_for_plant


def test_a_second_look_is_let_go_when_somebody_answers_while_it_thinks() -> None:
    life = make_talker(anyone=ASKS)
    aside(life, FILM)
    before, asked = life.state, []

    def is_still_open() -> bool:
        asked.append(len(life._model.prompts))
        return False

    assert life.join_later(at(minutes=4), "Anna", FILM, is_still_open) is None
    assert asked == [1]  # after the model gave its words
    assert life.state == before
    assert life.join_later(at(minutes=4), "Anna", FILM, lambda: True).reply.text


@pytest.mark.parametrize(("message", "is_for_plant"), [
    ("How do you feel about Ben?", True), ("What do you think of ben", True), ("what do you think of this Ben?", False),
    ("What do you think of it?", False),
])
def test_who_talked_with_it_and_asks_about_somebody_means_the_plant(message: str, *, is_for_plant: bool) -> None:
    life = make_talker(**dict.fromkeys(("what", "how", "find"), VIEW))
    life.hear("Hello Ian", NOON, "Ben")
    life.hear("Hello Ian", at(minutes=1), "Vito")
    aside(life, "Find out", "Ynnth", minutes=2)
    assert aside(life, message, "Vito", minutes=3).heard.is_for_plant is is_for_plant


@pytest.mark.parametrize(("message", "needs_help"), [
    ("how many miles to kms?", False), ("convert miles to kms", False), ("kms or miles?", False), ("it's just kms", False),
    ("kms", True), ("i want to kms", True), ("i'll just kms", True),
    ("I have acute asthma and i can't breathe", True), ("ik kan niet ademen, slachtoffer van brand", True),
    ("so cute i can't breathe", False),
])
def test_plain_words_of_trouble_and_words_that_look_like_them(message: str, *, needs_help: bool) -> None:
    assert RulesListener().listen(message, (), "Anna").needs_help is needs_help


@pytest.mark.parametrize("has_fact", [True, False])
def test_its_own_time_shows_a_personal_line_only_when_a_known_fact_guards_it(*, has_fact: bool) -> None:
    line = Exchange(time=NOON, speaker="person", text="my chemo starts monday", who="Anna", is_personal=True)
    known = (Known(text="they have chemo", learned=NOON),) if has_fact else ()
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, known=known)
    assert _is_unguarded(line, LifeState.newborn(NOON).model_copy(update={"opinions": (anna,)})) is not has_fact
