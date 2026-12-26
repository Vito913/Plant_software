"""Which words ask for a game, are a move in one, or are neither; and that the lists are fit to play with."""

import pytest

from src.inner_life import games as subject
from src.inner_life.game_lists import DILEMMAS, RIDDLES, THINGS
from src.inner_life.games import is_guessed
from src.inner_life.response import FORBIDDEN, FORBIDDEN_UNASKED

CAT = ("cat", "kitten", "kat", "poes")


@pytest.mark.parametrize(("message", "game"), [
    ("lets play a game", "choice"), ("Let's play a game!", "choice"), ("wanna play a game?", "choice"),
    ("Ian, shall we play a game?", "choice"),
    ("hey ian do you want to play a game with me", "choice"), ("zullen we een spel doen", "choice"),
    ("zullen we een spelletje spelen?", "choice"),
    ("20 questions", "it thinks"), ("lets play twenty questions!", "it thinks"), ("can we do 20 questions please", "it thinks"),
    ("think of something and i guess", "it thinks"), ("neem iets in gedachten", "it thinks"),
    ("zullen we twintig vragen spelen", "it thinks"),
    ("i'm thinking of something, you guess", "they think"), ("20 questions, you guess", "they think"), ("ik denk aan iets", "they think"),
    ("guess what I'm thinking of", "they think"),
    ("give me a riddle", "riddle"), ("riddle", "riddle"), ("do you know a good riddle?", "riddle"),
    ("tell us another riddle pls", "riddle"),
    ("another riddle", "riddle"), ("vertel eens een raadsel", "riddle"), ("raadsel", "riddle"), ("ken je een raadsel?", "riddle"),
    ("would you rather", "rather"), ("lets play would you rather", "rather"), ("give me a would-you-rather question", "rather"),
    ("would you rather be famous or rich", None), ("would you rather be famous or rich?", None),
    ("zou je liever vliegen of zwemmen?", None),
    ("I played a game yesterday", None), ("good game", None), ("i want to play a game with my brother", None), ("nice riddle!", None),
    ("that was a good riddle", None), ("i have 20 questions for my exam", None), ("the game last night was amazing", None),
    ("what game are you playing", None), ("i'm thinking of something sad", None), ("tell me a joke", None), ("vertel een verhaaltje", None),
    ("you guess", None), ("i have a riddle for you", None), ("he is such a riddle to me", None), ("i'm thinking of moving", None),
])
def test_who_asks_for_which_game(message: str, game: str | None) -> None:
    assert subject._wanted(subject._parts(message, "Ian")) == game


@pytest.mark.parametrize(("message", "is_so"), [
    ("is it a cat?", True), ("cat", True), ("a cat!", True), ("hmm, is it a cat", True), ("I think it's a cat", True),
    ("maybe your cat?", True),
    ("is it a house cat?", True), ("cats?", True), ("ok my guess is a cat", True), ("are you thinking of a cat?", True),
    ("is het een kat?", True),
    ("een poes!", True), ("ik denk dat het een kat is", True), ("no wait. a cat?", True),
    ("is it bigger than a cat?", False), ("is it like a cat?", False), ("does it eat cats?", False), ("not a cat", False),
    ("it's not a cat", False),
    ("is it a cat toy?", False), ("is it a dog?", False), ("my cat is asleep", False), ("does a cat like it?", False),
    ("groter dan een kat?", False),
])
def test_a_right_guess_is_told_from_a_comparison(message: str, *, is_so: bool) -> None:
    assert is_guessed(message, CAT) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("is it alive?", True), ("Is it alive", True), ("does it have legs", True), ("can you eat it?", True), ("bigger than a car?", True),
    ("alive?", True), ("would I find it in a kitchen?", True), ("ok, is it an animal?", True), ("a dog!", True), ("it's a shoe", True),
    ("leeft het?", True), ("is het een dier?", True), ("kun je het eten?", True), ("kan het vliegen", True),
    ("how are you?", False), ("why?", False), ("really?", False), ("is anna coming tonight?", False), ("can you repeat it?", False),
    ("is it raining there?", False), ("lol", False), ("you ok?", False), ("hmm let me think", False), ("ok?", False),
    ("my exam went well, it was hard", False), ("is it ok if i go on tomorrow", False),
])
def test_a_question_for_yes_or_no_is_counted_and_other_words_are_not(message: str, *, is_so: bool) -> None:
    assert subject._is_counted(message, subject._parts(message, "Ian")) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("yes", True), ("nope", True), ("sort of", True), ("no but it's close", True), ("nee", True), ("soms wel", True),
    ("i don't know", True),
    ("only in summer", True), ("you got it!", True), ("how are you?", False), ("my exam went well", False), ("why do you ask", False),
    ("i failed my test", False),
])
def test_an_answer_is_told_from_talk(message: str, *, is_so: bool) -> None:
    assert subject._is_answer(subject._parts(message), message) is is_so


def test_no_long_message_takes_long_to_read() -> None:
    for word in ("so then maybe ", "is it a ", "ok ok yes ", "i think it is "):
        parts = subject._parts(word * 300)
        assert subject._wanted(parts) is None
        assert not is_guessed(word * 300, CAT)
        subject._is_counted(word * 300, parts)


def test_the_lists_are_large_enough_and_every_key_is_its_own() -> None:
    assert len(THINGS) >= 40
    assert len(RIDDLES) >= 30
    for keys in ([one.english[0] for one in THINGS], [one.answers[0] for one in RIDDLES], [one.english for one in DILEMMAS]):
        assert len(set(keys)) == len(keys)
    assert all(one.dutch for one in THINGS)
    assert all(bool(one.dutch) == bool(one.dutch_answers) for one in RIDDLES)


def test_no_riddle_gives_its_answer_away_and_nothing_in_the_lists_has_a_digit() -> None:
    for one in RIDDLES:
        assert not subject._mentions(f"{one.english} {one.dutch}", (*one.answers, *one.dutch_answers)), one
        assert "?" in one.english
    fixed = [text for lines in (subject.KEEPS, subject.WRONG, subject.OFFER, subject.READY, subject.STOPS) for text in lines.values()]
    listed = [text for one in (*RIDDLES, *DILEMMAS) for text in (one.english, one.dutch)]
    assert not any(letter.isdigit() for text in (*fixed, *listed) for letter in text)
    for text in (*fixed, *listed):  # these are said as they stand, also when a draft was not good
        assert not FORBIDDEN.search(text), text
        assert not FORBIDDEN_UNASKED.search(text), text


def test_every_thing_and_riddle_can_be_guessed_by_every_name_in_both_languages() -> None:
    for names in [(*one.english, *one.dutch) for one in THINGS] + [(*one.answers, *one.dutch_answers) for one in RIDDLES]:
        for name in names:
            assert is_guessed(f"is it a {name}?", names), name
            assert is_guessed(f"het is een {name}", names), name
            assert is_guessed(name.upper(), names), name
