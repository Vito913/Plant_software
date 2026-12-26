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
    ("I'm bored. Give me a riddle!", "riddle"), ("hahaha! give me a riddle", "riddle"), ("no, give me a riddle", "riddle"),
    ("20 questions, you think of something and I guess", "it thinks"), ("ik denk aan iets, jij raadt", "they think"),
    ("I need a gift for my mom. Can you think of something?", None), ("I'm bored, can you think of something?", None),
    ("Ik verveel me, bedenk iets", None), ("I'm thinking of something, maybe moving to Utrecht", None),
    ("I'll think of something", None), ("No 20 questions please", None), ("no would you rather please", None),
    ("nee geen raadsel", None), ("my exam has 40 pages, 20 questions", None), ("what about the game?", None),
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
    ("groter dan een kat?", False), ("@Ian is it a cat?", True), ("Ian is it a cat?", True), ("isn't it a cat?", True),
    ("sorry, my cat", False),
])
def test_a_right_guess_is_told_from_a_comparison(message: str, *, is_so: bool) -> None:
    assert is_guessed(message, CAT, "Ian") is is_so


@pytest.mark.parametrize(("message", "names", "is_so"), [
    ("Morgen!", ("future", "tomorrow", "toekomst", "morgen"), False), ("goede morgen", ("future", "tomorrow", "morgen"), False),
    ("ok tomorrow then", ("future", "tomorrow", "morgen"), False), ("is it tomorrow?", ("future", "tomorrow", "morgen"), True),
    ("tomorrow", ("future", "tomorrow", "morgen"), True), ("it's cold today", ("cold", "kou"), False), ("so cold!", ("cold", "kou"), False),
    ("a cold", ("cold", "kou"), True), ("ben weg", ("road", "weg"), False), ("sorry, moet weg", ("road", "weg"), False),
    ("een weg", ("road", "weg"), True), ("is het een weg?", ("road", "weg"), True), ("what's your name", ("name", "naam"), False),
    ("your name?", ("name", "your name"), True), ("hold on, my phone", ("telephone", "phone"), False),
    ("a phone?", ("telephone", "phone"), True),
])
def test_a_greeting_or_a_remark_with_an_everyday_word_is_no_guess(message: str, names: tuple[str, ...], *, is_so: bool) -> None:
    assert is_guessed(message, names) is is_so


@pytest.mark.parametrize(("key", "text", "is_so"), [
    ("thing: bee", "Nee, daar hoort het niet bij.", False), ("thing: bee", "Ja, vooral bij mooi weer.", False),
    ("thing: bee", "No, it has never been in a house.", False), ("thing: bee", "Ja, het is een bij.", True),
    ("thing: bee", "Bijen zijn het.", False), ("thing: bee", "Yes, bees do.", True), ("thing: bee", "Ja, hommels wel.", True),
    ("riddle: glove", "Nee, want dat zou raar zijn.", False), ("riddle: glove", "Warm, een want!", True),
    ("riddle: light", "Een klein licht hintje: buiten.", False), ("riddle: future", "Misschien morgen.", False),
    ("thing: cat", "Yes, cats are.", True),
])
def test_everyday_words_in_an_answer_do_not_give_it_away(key: str, text: str, *, is_so: bool) -> None:
    assert subject._mentions(text, subject._names(subject._find(key))) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("stop het spel", True), ("stop met het spel", True), ("stop game", True), ("let's not play anymore", True), ("stop", True),
    ("no, stop", True), ("ik wil niet meer spelen", True), ("stop maar", True), ("i want to stop playing", True),
    ("haha stop, I'm laughing so hard", False), ("never mind, is it alive?", False), ("don't stop", False), ("does it stop?", False),
])
def test_only_words_that_ask_for_it_stop_a_game(message: str, *, is_so: bool) -> None:
    assert subject._is_said(subject.STOP, message, subject._parts(message)) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("i give up", True), ("ok, tell me", True), ("I give up, what is it?", True), ("I give up on this one, tell me the answer", True),
    ("Tell me, is it alive?", False), ("ok tell me: can it fly?", False), ("i give up. is it a dog?", False),
])
def test_a_question_beside_it_goes_before_giving_up(message: str, *, is_so: bool) -> None:
    assert subject._is_said(subject.GIVES_UP, message, subject._parts(message)) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("is it alive?", True), ("Is it alive", True), ("does it have legs", True), ("can you eat it?", True), ("bigger than a car?", True),
    ("alive?", True), ("would I find it in a kitchen?", True), ("ok, is it an animal?", True), ("a dog!", True), ("it's a shoe", True),
    ("leeft het?", True), ("is het een dier?", True), ("kun je het eten?", True), ("kan het vliegen", True),
    ("how are you?", False), ("why?", False), ("really?", False), ("is anna coming tonight?", False), ("can you repeat it?", False),
    ("is it raining there?", False), ("lol", False), ("you ok?", False), ("hmm let me think", False), ("ok?", False),
    ("my exam went well, it was hard", False), ("is it ok if i go on tomorrow", False),
    ("are they coming tonight?", False), ("did you see that?", False), ("it's a nice day", False), ("I think it's a good idea", False),
])
def test_a_question_for_yes_or_no_is_counted_and_other_words_are_not(message: str, *, is_so: bool) -> None:
    assert subject._is_counted(message, subject._parts(message, "Ian")) is is_so


@pytest.mark.parametrize(("message", "is_so"), [
    ("yes", True), ("nope", True), ("sort of", True), ("no but it's close", True), ("nee", True), ("soms wel", True),
    ("i don't know", True),
    ("only in summer", True), ("you got it!", True), ("how are you?", False), ("my exam went well", False), ("why do you ask", False),
    ("i failed my test", False), ("brb", False), ("one sec", False), ("it's my birthday tomorrow!", False), ("it's yellow", True),
    ("no way, did Ben really say that?", False),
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
            is_whose = name.split()[0] in {"your", "my", "je", "mijn"}  # "your name" takes no article
            assert is_guessed(f"is it {name}?" if is_whose else f"is it a {name}?", names), name
            assert is_guessed(f"het is {name}" if is_whose else f"het is een {name}", names), name
            assert is_guessed(name.upper(), names) or name in subject.GREETS, name  # "Morgen!" says hello
