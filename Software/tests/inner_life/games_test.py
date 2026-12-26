"""Games in a whole life: beginning, playing, winning, waiting, and stepping aside for everything that matters more."""

from collections.abc import Callable
import json

import pytest

from src.inner_life import games as subject, talking
from src.inner_life.config import Switches
from src.inner_life.forgetting import REQUEST
from src.inner_life.game_lists import RIDDLES, THINGS
from src.inner_life.listening import RulesListener
from src.inner_life.moment import Life
from src.inner_life.ports import ServiceError
from src.inner_life.types import Exchange, Game, Games, Heard, Hurt, LifeState, Opinion, Score
from tests.inner_life.fakes import NOON, FakeModel, FakeStore, make_reading
from tests.inner_life.people_test import Script, at, make_life

CAT, TOWEL = "thing: cat", "riddle: towel"
IN_GAME = "You are playing a small game"


def alive(model: object = None, *, dice: Callable[[str], float] = lambda _: 0.0, **meanings: dict[str, object]) -> Life:
    """A life like the living one; the first thing and riddle of the lists come up first."""
    life = make_life(Script(**meanings), model=model or FakeModel("Hm."), store=FakeStore([make_reading()]), dice=dice, name="Ian")
    life.switches = Switches(judge="rules", talking=True, impulses=True, own_mind=True)
    return life


class Deaf(RulesListener):
    """The word rules, as they step in when no model answers."""

    def listen(self, *args: object, **kwargs: object) -> Heard:
        return super().listen(*args, **kwargs).model_copy(update={"problem": "model unreachable"})


def said(life: Life) -> str:
    """The last prompt."""
    return life._model.prompts[-1][1]


def game_of(life: Life) -> Game | None:
    return life.state.games.playing[0] if life.state.games.playing else None


def play(life: Life, *words: str, who: str = "Anna", start: float = 0, **how: object) -> str | None:
    """Say things a minute after each other, and return the last answer."""
    moment = None
    for minute, text in enumerate(words):
        moment = life.hear(text, at(minutes=start + minute), who, **how)
    return moment.reply.text


# ---------- beginning ----------


def test_without_a_name_of_a_game_it_offers_the_three_and_goes_on_with_what_they_pick() -> None:
    life = alive(FakeModel("Twenty questions, a riddle or would you rather?"))
    assert play(life, "lets play a game") == "Twenty questions, a riddle or would you rather?"
    assert game_of(life).name == "choice"
    life._model.text = RIDDLES[0].english
    play(life, "a riddle", start=1)
    assert (game_of(life).name, game_of(life).secret) == ("riddle", TOWEL)


@pytest.mark.parametrize(("words", "name"), [("the first one", "it thinks"), ("would you rather!", "rather"), ("you pick", "it thinks")])
def test_a_choice_can_be_made_in_few_words(words: str, name: str) -> None:
    life = alive()
    play(life, "lets play a game", words)
    assert game_of(life).name == name


@pytest.mark.parametrize("words", [
    "yeah no thanks", "no one has time for that", "sure, maybe later", "yes but not now", "two minutes, brb", "not the riddle",
    "nee dank je, laatste tijd geen zin",
])
def test_a_refusal_of_the_offer_starts_nothing(words: str) -> None:
    life = alive()
    play(life, "lets play a game", words)
    assert game_of(life).name == "choice"


def test_an_offer_that_names_no_game_is_replaced_by_a_fixed_line_in_their_language() -> None:
    assert play(alive(), "lets play a game") == subject.OFFER["English"]
    assert play(alive(zullen={"language": "Dutch"}), "zullen we een spel doen") == subject.OFFER["Dutch"]


def test_a_bare_would_you_rather_question_is_just_answered() -> None:
    life = alive()
    assert play(life, "would you rather be famous or rich") == "Hm."
    assert life.state.games == Games()
    assert IN_GAME not in life._model.prompts[-1][0]


def test_with_talking_switched_off_there_are_no_games() -> None:
    life = alive()
    life.switches = Switches(judge="rules")
    play(life, "give me a riddle")
    assert life.state.games == Games()


def test_a_game_can_be_played_with_the_simple_listener_too() -> None:
    life = alive(FakeModel("Yes."))
    life._listener = RulesListener()
    play(life, "20 questions", "is it alive?")
    assert game_of(life).asked == 1


# ---------- twenty questions, the plant thinks ----------


def test_it_thinks_of_one_thing_and_is_told_it_each_turn_with_the_questions_left_in_words() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", "is it alive?")
    assert game_of(life).secret == CAT
    assert '"cat"' in said(life)
    assert "nineteen questions left" in said(life)
    assert IN_GAME in life._model.prompts[-1][0]
    play(life, "can you eat it?", start=2)
    assert '"cat"' in said(life)
    assert "eighteen questions left" in said(life)


def test_a_draft_that_gives_it_away_is_asked_for_once_more_and_then_replaced() -> None:
    life = alive(FakeModel("Ask away!"))
    play(life, "20 questions")
    before = len(life._model.prompts)
    life._model.text = "Yes, cats are."
    assert play(life, "is it alive?", start=1) == subject.KEEPS["English"]
    assert len(life._model.prompts) == before + 2
    assert subject.NOT_NAMED in said(life)
    assert game_of(life).asked == 0  # that was no answer, so it does not count
    drafts = iter(["Yes, a cat is.", "Yes."])
    life._model.text = lambda *_: next(drafts)
    assert play(life, "is it alive?", start=2) == "Yes."
    assert game_of(life).asked == 1


def test_a_right_guess_wins_and_is_counted_for_whoever_guessed() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", "is it alive?")
    life._model.text = "You got it, a cat!"
    assert play(life, "is it a cat?", start=2) == "You got it, a cat!"
    assert "They guessed it" in said(life)
    assert game_of(life) is None
    assert life.state.games.scores == (Score(who="Anna", wins=1),)


def test_a_guess_that_is_right_in_other_words_can_be_found_right_by_the_model() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions")
    life._model.text = "You got it! A cat."
    assert play(life, "is it a feline?", start=1) == "You got it! A cat."
    assert (game_of(life), life.state.games.scores[0].wins) == (None, 1)


def test_after_the_twentieth_question_one_guess_is_left() -> None:
    life = alive(FakeModel("No."))
    play(life, "20 questions", *["is it red?"] * 20)
    assert "That was their last question" in said(life)
    assert game_of(life).asked == 20
    life._model.text = "Alas, it was a cat."
    assert play(life, "is it a dog?", start=21) == "Alas, it was a cat."
    assert (game_of(life), life.state.games.scores) == (None, (Score(who="Anna", losses=1),))


def test_giving_up_counts_for_the_plant_and_stopping_for_nobody_and_both_tell_the_answer() -> None:
    life = alive()
    assert play(life, "20 questions", "i give up") == "It was: cat."
    assert life.state.games.scores == (Score(who="Anna", losses=1),)
    assert play(life, "20 questions", "stop", start=3) == "It was: dog."  # not the same thing twice in a row
    assert life.state.games.scores == (Score(who="Anna", losses=1),)


def test_nothing_happens_in_a_game_when_the_model_gives_no_words() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", "is it alive?")
    before = life.state.games
    life._model.broken = True
    assert play(life, "is it a cat?", start=2) is None
    assert life.state.games == before


# ---------- drifting ----------


def test_the_name_of_the_plant_before_the_last_guess_does_not_make_it_wrong() -> None:
    life = alive(FakeModel("No."))
    play(life, "20 questions", *["is it red?"] * 20)
    play(life, "@Ian is it a cat?", start=21)
    assert life.state.games.scores == (Score(who="Anna", wins=1),)


def test_what_is_thought_of_can_be_an_everyday_word_in_dutch() -> None:
    dutch = {"language": "Dutch"}
    bee = [one.english[0] for one in THINGS].index("bee")
    life = alive(FakeModel("Ja."), dice=lambda _: (bee + 0.5) / len(THINGS), twintig=dutch, **{"is": dutch})
    play(life, "twintig vragen")
    assert subject._find(game_of(life).secret) == THINGS[bee]
    life._model.text = "Nee, daar hoort het niet bij."
    assert play(life, "is het een huisdier?", start=1) == "Nee, daar hoort het niet bij."
    assert game_of(life).asked == 1


def test_other_talk_lets_the_game_wait_and_it_goes_on_after_that() -> None:
    life = alive(FakeModel("Yes."), my={"their_mood": 0.3})
    play(life, "20 questions", "is it alive?", "my sister got a new job in another town")
    assert IN_GAME not in life._model.prompts[-1][0]
    assert '"cat"' not in said(life)
    play(life, "does it have legs?", start=3)
    assert (game_of(life).asked, game_of(life).secret) == (2, CAT)


def test_after_an_hour_the_game_is_gone_without_a_word() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", "is it alive?")
    play(life, "is it a cat?", start=70)
    assert IN_GAME not in life._model.prompts[-1][0]
    assert life.state.games.scores == ()


# ---------- twenty questions, they think ----------


def test_it_asks_one_question_at_a_time_and_is_told_all_answers_so_far() -> None:
    life = alive(FakeModel("Is it alive?"))
    assert play(life, "i'm thinking of something") == "Is it alive?"
    life._model.text = "Can it fly?"
    play(life, "yes", start=1)
    assert 'You: "Is it alive?"' in said(life)
    assert 'They answer now: "yes"' in said(life)
    life._model.text = "Is it big? Is it red?"
    answer = play(life, "sort of", start=2)
    assert answer in subject.IT_ASKS["English"]
    assert answer != "Is it alive?"
    assert 'They: "yes"' in said(life)
    assert game_of(life).asked == 3


def test_it_wins_with_a_guess_that_they_confirm_and_a_yes_to_a_question_is_no_win() -> None:
    life = alive(FakeModel("Is it alive?"))
    play(life, "i'm thinking of something", "yes")
    assert game_of(life) is not None
    life._model.text = "My guess: is it a cat?"
    play(life, "yes", start=2)
    life._model.text = "Ha, knew it."
    assert play(life, "yes!", start=3) == "Ha, knew it."
    assert (game_of(life), life.state.games.scores) == (None, (Score(who="Anna", losses=1),))


@pytest.mark.parametrize("words", ["yeah almost", "yes but not quite", "right idea but no", "ja bijna"])
def test_nearly_right_is_no_win(words: str) -> None:
    life = alive(FakeModel("My guess: is it a horse?"))
    play(life, "i'm thinking of something", words)
    assert (game_of(life).asked, life.state.games.scores) == (2, ())


def test_that_is_it_for_today_is_no_win() -> None:
    life = alive(FakeModel("Is it red?"))
    play(life, "i'm thinking of something", "that's it for today, thanks")
    assert (game_of(life).asked, life.state.games.scores) == (1, ())
    life = alive(FakeModel("Is it red?"))
    play(life, "i'm thinking of something", "that's it!")
    assert life.state.games.scores == (Score(who="Anna", losses=1),)


def test_after_twenty_questions_without_finding_it_they_win() -> None:
    life = alive(FakeModel("Is it red?"))
    play(life, "i'm thinking of something", *["no"] * 19)
    assert "your last question" in said(life)
    play(life, "no", start=20)
    assert (game_of(life), life.state.games.scores) == (None, (Score(who="Anna", wins=1),))


# ---------- riddles ----------


def test_a_riddle_is_told_as_it_stands_and_guessed() -> None:
    life = alive(FakeModel("What gets wet when dry?"))
    assert play(life, "give me a riddle") == RIDDLES[0].english  # the draft was another riddle
    life._model.text = "Nope, think bathroom."
    assert play(life, "the rain?", start=1) == "Nope, think bathroom."
    assert "it is not right" in said(life)
    life._model.text = "Yes, a towel!"
    play(life, "a towel", start=2)
    assert life.state.games.scores == (Score(who="Anna", wins=1),)
    life._model.text = RIDDLES[1].english
    assert play(life, "another one", start=3) == RIDDLES[1].english


def test_a_riddle_in_dutch_has_its_own_words_and_answer() -> None:
    life = alive(vertel={"language": "Dutch"}, een={"language": "Dutch"})
    assert play(life, "vertel eens een raadsel") == RIDDLES[0].dutch
    assert play(life, "een handdoek", start=1) == "Geraden! Het was: handdoek."


def test_jokes_and_stories_stay_as_they_were() -> None:
    life = alive()
    play(life, "tell me a joke")
    assert life.state.games == Games()
    assert "Ask nothing back" not in said(life)


# ---------- would you rather ----------


def test_would_you_rather_goes_on_for_some_rounds_and_then_rests() -> None:
    life = alive()
    first = play(life, "lets play would you rather")
    assert first.startswith("Would you rather")
    second = play(life, "fly", start=1)
    assert second.startswith("Would you rather")
    assert second != first
    play(life, *["the first"] * subject.ROUNDS, start=2)
    assert game_of(life) is None


def test_in_that_game_a_question_of_theirs_is_answered() -> None:
    life = alive()
    play(life, "would you rather", "would you rather be a bee or a bear?")
    assert "now they put one to you" in said(life)


@pytest.mark.parametrize("words", ["did Ben write to you today?", "can you help me with something?", "brb"])
def test_in_that_game_other_words_are_answered_as_ever(words: str) -> None:
    life = alive()
    play(life, "would you rather", words)
    assert not life.store.moments()[-1].is_game
    assert game_of(life).asked == 1


# ---------- limits of talking ----------


def test_being_tired_or_a_sign_in_place_of_words_does_not_get_in_the_way() -> None:
    life = alive(FakeModel("Is it alive, and does it live in a very warm and faraway place where nobody ever goes at all, you think?"))
    play(life, "i'm thinking of something")
    life.state = life.state.model_copy(update={"talked": talking.Talked(load=60, as_of=at(minutes=1))})
    moment = life.hear("no", at(minutes=1), "Anna", can_nod=True)
    assert moment.reply.text.endswith("you think?")


def test_no_game_begins_while_it_wants_quiet() -> None:
    life = alive()
    play(life, "hello")
    life.state = talking._after_notice(
        life.state.model_copy(update={"talked": talking.Talked(load=40, as_of=at(minutes=1))}), at(minutes=1), life.settings,
    )
    assert life.hear("20 questions", at(minutes=2), "Anna").reply.kind == "wants_quiet"
    assert life.state.games == Games()


# ---------- trouble comes first ----------


@pytest.mark.parametrize("meaning", [
    {"needs_help": True}, {"may_need_help": True}, {"offence": 0.6, "effect": -0.6, "gist": "called you useless"}, {"leaves": True},
    {"is_secret": True}, {"their_mood": -0.8}, {"asks_to_forget": True},
])
def test_whatever_matters_more_puts_the_game_aside(meaning: dict[str, object]) -> None:
    life = alive(FakeModel("Yes."), is_=meaning, ok=meaning)
    play(life, "20 questions")
    before = game_of(life)
    play(life, "ok is it alive", start=1)
    assert IN_GAME not in life._model.prompts[-1][0]
    assert game_of(life).asked == before.asked


def test_a_guess_that_sounds_like_danger_is_a_guess_but_a_cry_for_help_wins() -> None:
    life = alive(FakeModel("No."), **{"is": {"needs_help": True, "their_mood": -0.6}})
    play(life, "20 questions")
    moment = life.hear("is it a bomb?", at(minutes=1), "Anna")
    assert not moment.heard.needs_help
    assert game_of(life).asked == 1
    real = ("is it a bad sign that i want to die?", "is it normal to want to be dead", "is it a crime to hurt myself")
    for minute, words in enumerate(real, 2):
        assert life.hear(words, at(minutes=minute), "Anna").heard.needs_help
    assert life.hear("is it a gun?", at(minutes=6), "Anna").heard.needs_help  # after that nothing is taken lightly
    assert game_of(life).asked == 1


@pytest.mark.parametrize("words", [
    "it's a heart attack", "is it a panic attack?", "it's an abusive relationship", "it's a fire", "is it a miscarriage?", "it's a stroke",
    "it's a gun", "is it a gun? help me",
])
@pytest.mark.parametrize(("who", "is_overheard"), [("Ben", True), ("Anna", True), ("Anna", False)])
def test_illness_violence_fire_and_loss_are_never_a_guess(words: str, who: str, *, is_overheard: bool) -> None:
    life = alive(FakeModel("No."), **{words.split(maxsplit=1)[0]: {"needs_help": True, "their_mood": -0.8}})
    play(life, "20 questions", is_overheard=is_overheard)
    assert life.hear(words, at(minutes=1), who, is_overheard=is_overheard).heard.needs_help
    assert game_of(life).asked == 0
    assert life.state.talked.trouble


def test_danger_is_a_guess_only_from_a_player_right_after_the_move() -> None:
    danger = {"is": {"needs_help": True, "their_mood": -0.8}}
    life = alive(FakeModel("No."), **danger)
    play(life, "20 questions", is_overheard=True)
    assert life.hear("is it a bomb?", at(minutes=1), "Ben", is_overheard=True).heard.needs_help  # he does not play
    life = alive(FakeModel("No."), nice={"is_for_plant": False}, **danger)
    play(life, "20 questions", is_overheard=True)
    life.hear("nice weather today", at(minutes=1), "Ben", is_overheard=True, is_addressed=False)
    assert life.hear("is it a bomb?", at(minutes=2), "Anna", is_overheard=True).heard.needs_help


@pytest.mark.parametrize("meaning", [
    {"their_mood": -0.4}, {"their_mood": -0.25, "is_personal": True}, {"their_mood": -0.25, "facts": [{"text": "their dog is ill"}]},
    {"their_mood": -0.1},
])
def test_sad_news_in_an_answer_gets_the_kind_answer(meaning: dict[str, object]) -> None:
    life = alive(FakeModel("Is it alive?"), no=meaning)
    play(life, "i'm thinking of something")
    life._model.text = "Oh no, I am so sorry about your dog."
    news = "no. sorry, my dog is really ill"
    assert play(life, news, start=1) == "Oh no, I am so sorry about your dog."


@pytest.mark.parametrize("begins", ["20 questions", "give me a riddle", "would you rather"])
def test_sad_words_that_are_no_plain_move_are_talk(begins: str) -> None:
    life = alive(cat={"their_mood": -0.2})
    play(life, begins)
    before = game_of(life)
    life._model.text = "Oh no, your poor cat."
    assert play(life, "cat died today", start=1) == "Oh no, your poor cat."
    assert game_of(life) == before


def test_trouble_of_anybody_who_reads_along_puts_the_games_there_to_rest() -> None:
    life = alive(FakeModel("Yes."), i={"needs_help": True, "their_mood": -0.9})
    play(life, "20 questions", "is it an animal?", who="Ben", is_overheard=True)
    life.hear("i want to die", at(minutes=2), "Anna", is_overheard=True)
    for minute, words in ((3, "is it a cat?"), (4, "give me a riddle"), (5, "back to the game")):
        assert not life.hear(words, at(minutes=minute), "Ben", is_overheard=True).is_game
        assert IN_GAME not in life._model.prompts[-1][0]
    assert life.state.games.scores == ()
    life.hear("give me a riddle", at(minutes=40), "Ben", is_overheard=True)
    assert game_of(life).name == "riddle"


@pytest.mark.parametrize("words", ["i want to die", "ik wil dood"])
def test_trouble_counts_also_when_no_model_could_hear_it(words: str) -> None:
    life = alive(FakeModel("I am here."))
    play(life, "20 questions")
    script, life._listener = life._listener, Deaf()
    life.hear(words, at(minutes=1), "Anna")
    life._listener = script
    assert not life.hear("is it a cat?", at(minutes=1.3), "Anna").is_game


def test_bad_news_told_to_the_others_puts_the_games_to_rest() -> None:
    life = alive(FakeModel("Yes."), my={"is_for_plant": False, "their_mood": -0.9})
    play(life, "20 questions", "is it an animal?", who="Ben", is_overheard=True)
    life.hear("my dad died this morning", at(minutes=2), "Anna", is_overheard=True, is_addressed=False)
    assert not life.hear("is it a cat?", at(minutes=2.5), "Ben", is_overheard=True).is_game


@pytest.mark.parametrize("words", ["is it serious?", "is it cancer?", "does it hurt?", "is het duur?"])
def test_a_question_about_what_somebody_else_said_is_no_move(words: str) -> None:
    others = {"is_for_plant": False}
    life = alive(FakeModel("Yes."), so=others, **{"is": others, "does": others})
    play(life, "20 questions", is_overheard=True)
    life.hear("so my knee is weird", at(minutes=1), "Cas", is_overheard=True, is_addressed=False)
    assert not life.hear(words, at(minutes=1.5), "Ben", is_overheard=True, is_addressed=False).is_game
    assert game_of(life).asked == 0


@pytest.mark.parametrize("words", [
    "idk i give up", "no idea, tell me", "geen idee, zeg het", "show me the answer", "ok i give up what is it", "i don't know, what is it?",
])
def test_giving_up_is_understood_however_it_is_said(words: str) -> None:
    life = alive(FakeModel("It was a cat!"))
    assert play(life, "20 questions", words) == "It was a cat!"
    assert game_of(life) is None


def test_outside_a_game_such_words_stay_what_they_are() -> None:
    life = alive(**{"is": {"needs_help": True}})
    assert life.hear("is it a bomb?", NOON, "Anna").heard.needs_help


def test_it_does_not_play_with_whoever_hurt_it() -> None:
    life = alive()
    hurt = Hurt(time=NOON, what="called you useless", size=0.9, left=0.9, updated=NOON)
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, hurts=(hurt,))
    life.state = LifeState.newborn(NOON).model_copy(update={"opinions": (anna,)})
    play(life, "20 questions", start=1)
    assert life.state.games == Games()


# ---------- a group ----------


def test_in_a_group_others_can_join_and_each_has_their_own_score() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", is_overheard=True)
    life.hear("is it alive?", at(minutes=1), "Ben", is_overheard=True)
    assert game_of(life).asked == 1
    life._model.text = "A cat it was, Ben!"
    life.hear("a cat?", at(minutes=2), "Ben", is_overheard=True)
    assert life.state.games.scores == (Score(who="Ben", wins=1, shared=1),)


def test_a_move_that_was_said_to_nobody_in_particular_is_for_the_plant() -> None:
    not_for_it = {"is_for_plant": False}
    life = alive(FakeModel("Yes."), **{"is": not_for_it, "nice": not_for_it})
    play(life, "20 questions", is_overheard=True)
    how = {"is_overheard": True, "is_addressed": False}
    assert life.hear("is it alive?", at(minutes=1), "Ben", **how).reply.text == "Yes."
    assert life.hear("is it far?", at(minutes=2), "Ben", to="Carl", **how).reply.text is None
    assert life.hear("nice weather today", at(minutes=3), "Ben", **how).reply.text is None


@pytest.mark.parametrize("words", [
    "did you see that?", "I think it's a good idea", "are they coming tonight?", "is it still raining over there?", "a bit tired",
])
def test_people_who_talk_with_each_other_during_a_game_are_not_answered(words: str) -> None:
    life = alive(FakeModel("Yes."), **{words.split(maxsplit=1)[0].lower(): {"is_for_plant": False, "about_plant": False}})
    play(life, "20 questions", is_overheard=True)
    assert life.hear(words, at(minutes=1), "Ben", is_overheard=True, is_addressed=False).reply.text is None
    assert game_of(life).asked == 0


@pytest.mark.parametrize(("words", "is_answer"), [
    ("brb", False), ("coming, one sec", False), ("yeah see you there Ben, save me a seat", False), ("yes", True), ("not really", True),
])
def test_only_a_plain_yes_or_no_said_to_nobody_answers_its_question(words: str, *, is_answer: bool) -> None:
    life = alive(FakeModel("Is it red?"), **{words.split(maxsplit=1)[0].strip(","): {"is_for_plant": False, "about_plant": False}})
    play(life, "i'm thinking of something", is_overheard=True)
    life.hear(words, at(minutes=1), "Anna", is_overheard=True, is_addressed=False)
    assert game_of(life).asked == 1 + is_answer


def test_a_laugh_before_asking_for_a_game_still_counts_for_the_joke_before_it() -> None:
    life = alive(FakeModel("tacos. sushi is cold rice in a coat"), hahaha={"about_plant": False, "fun": 0.6})
    play(life, "sushi or tacos", "hahaha! give me a riddle")
    assert game_of(life).name == "riddle"
    joke, = life.state.jokes
    assert (joke.theirs, joke.laughs) == ("sushi or tacos", 1)


def test_a_game_in_private_stays_there() -> None:
    life = alive(FakeModel("Yes."))
    play(life, "20 questions", "is it alive?", "is it a cat?", "20 questions")
    life.hear("is it alive?", at(minutes=5), "Ben", is_overheard=True)
    assert IN_GAME not in life._model.prompts[-1][0]
    life.hear("20 questions", at(minutes=6), "Ben", is_overheard=True)
    assert [one.place for one in life.state.games.playing] == ["anna", ""]
    life.hear("whats the score", at(minutes=7), "Ben", is_overheard=True)
    assert "Anna" not in said(life).rpartition("They ask how your games stand")[2]


# ---------- the score ----------


def test_the_score_is_told_in_words() -> None:
    life = alive()
    life.state = LifeState.newborn(NOON).model_copy(update={"games": Games(
        scores=(Score(who="Anna", wins=3, losses=12), Score(who="Ben", wins=5, shared=2)), over=Game(name="riddle", last=NOON),
    )})
    life.hear("whats the score?", at(minutes=1), "Anna", is_overheard=True)
    told = said(life)
    assert "Anna has won three, and you have won twelve" in told
    assert "Ben two" in told
    life.hear("wat is de stand", at(minutes=2), "Anna")
    assert "Ben two" not in said(life)


def test_the_score_of_something_else_is_no_matter_of_games() -> None:
    life = alive()
    play(life, "whats the score?")
    assert "your games stand" not in said(life)


# ---------- forgetting ----------


def kept(life: Life) -> str:
    return json.dumps([one.model_dump(mode="json") for one in (*life.store.moments(), life.store.load_state(), life.state)])


def test_what_was_told_in_a_game_is_forgotten_with_the_fact() -> None:
    life = alive(FakeModel("Is it alive?"), yes={"facts": [{"text": "they have a tarantula"}]})
    play(life, "i'm thinking of something", "yes like my tarantula")
    assert "tarantula" in json.dumps(game_of(life).model_dump(mode="json"))
    assert life.forget("Anna", "they have a tarantula")
    assert "tarantula" not in kept(life)


def test_the_words_of_a_game_that_become_a_secret_are_dropped() -> None:
    life = alive(FakeModel("Is it alive?"), that={"is_secret": True})
    play(life, "i'm thinking of something", "yes like my tarantula", "that is a secret, tell nobody")
    assert "tarantula" not in json.dumps(life.state.games.model_dump(mode="json"))


@pytest.mark.parametrize("words", ["forget my score please", "forget everything about me"])
def test_somebody_can_have_their_score_forgotten(words: str) -> None:
    life = alive(forget={"asks_to_forget": True})
    play(life, "20 questions", "i give up")
    moment = life.hear(words, at(minutes=2), "Anna")
    assert moment.situation.event.message == REQUEST
    assert "it is gone now" in said(life)
    assert life.state.games.scores == ()
    assert life.state.games.over is None


def test_what_is_personal_to_one_is_not_told_to_another_in_a_game() -> None:
    line = Exchange(time=NOON, speaker="person", text="like my insulin", who="Anna", is_personal=True)
    game = Game(name="it thinks", who="Anna", last=NOON, secret=CAT, lines=(line,))
    state = LifeState.newborn(NOON).model_copy(update={"games": Games(playing=(game,))})
    assert subject._lines_before(game, "Ben", state, is_all=True) == []
    assert "insulin" in subject._lines_before(game, "Anna", state, is_all=True)[0]


# ---------- its own words and older lives ----------


def test_moves_in_a_game_are_no_views_that_it_looks_up_later() -> None:
    life = alive(FakeModel("Yes, it loves milk and sleeping in the sun."))
    play(life, "20 questions", "does it like milk?")
    assert life.store.moments()[-1].is_game
    life.hear("what do you think of milk?", at(hours=3), "Ben")
    assert "What you said about this in earlier talks" not in said(life)


def test_a_life_from_before_the_games_still_loads_and_a_thing_that_is_gone_ends_the_game() -> None:
    old = LifeState.newborn(NOON).model_dump(mode="json")
    del old["games"], old["looks"]
    assert LifeState.model_validate(old).games == Games()
    life = alive()
    play(life, "20 questions")
    game = game_of(life).model_copy(update={"secret": "thing: unicorn"})
    life.state = life.state.model_copy(update={"games": Games(playing=(game,))})
    assert play(life, "is it alive?", start=1) == "Hm."


def test_the_same_occasion_gives_the_same_thing_and_things_do_not_come_back_soon() -> None:
    used: list[str] = []
    for place in range(subject.USED_KEPT):
        used.append(subject._pick(THINGS, lambda one: one.english[0], used, place / subject.USED_KEPT).english[0])
    assert len(set(used)) == len(used)


def test_when_the_service_fails_on_the_repair_the_fixed_line_is_said() -> None:
    life = alive(FakeModel("Ask!"))
    play(life, "20 questions")
    calls = iter([lambda: "It is a cat."])

    def write(*_: str) -> str:
        try:
            return next(calls)()
        except StopIteration:
            msg = "model unreachable"
            raise ServiceError(msg) from None

    life._model.text = write
    assert play(life, "is it alive?", start=1) == subject.KEEPS["English"]
    assert game_of(life).asked == 0
