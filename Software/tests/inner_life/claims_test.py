"""That it makes nothing up: no shared past that nobody shares, and no life that a plant in a pot cannot have."""

from collections.abc import Sequence
from datetime import timedelta

import pytest

from src.inner_life import claims as subject
from src.inner_life.claims import Claims, Line
from src.inner_life.moment import Life
from src.inner_life.ports import ServiceError
from src.inner_life.response import CHECK, SAY_AGAIN
from src.inner_life.types import Exchange, Reply
from src.living.views import why
from tests.inner_life.fakes import NOON, FakeModel
from tests.inner_life.impulses_test import alive
from tests.inner_life.people_test import say

CHAT = {"interest": 0.5, "about_plant": False}
DAY = timedelta(days=1)
NAMES = ("Tom", "Mila", "Sam")


def kinds(draft: str, message: str = "ok", lines: Sequence[Line] = (), **more: object) -> list[str]:
    return [one.kind for one in Claims(message, "Tom", lines, names=NAMES, **more).found(draft)]


def tom(text: str, *, is_now: bool = False) -> Line:
    return Line("tom", text, is_now)


def itself(text: str, *, is_now: bool = False) -> Line:
    return Line(None, text, is_now)


# ---------- what it made up in the recorded trials ----------


@pytest.mark.parametrize(("message", "draft", "lines", "kind"), [
    ("be honest, are my puns bad?",
     "Some are groaners, but the one about the bread had me. Keep the bad ones coming, they're half the fun.",
     [Line("mila", "whats a food you would defend in court"), itself("Bread. Plain bread, warm from the oven.")], "past"),
    ("boring answer, try again", "Boring? Your last question was 'hi', Tom. Sorry, I'm a plant, not a poet.", [], "past"),
    ("what would you do with a day off", "Probably sleep in, then walk somewhere with no plans at all.", [], "life"),
    ("sushi or tacos", "tacos. sushi takes too long to eat with your hands full of soil.", [], "life"),
    ("do you think you are the same as two weeks ago?",
     "Not really. Two weeks ago I was just soil and light, now I'm wondering about things.",
     [itself("Mostly because sunrises get praised. Plenty of mornings it's just grey light.")], "past"),
])
def test_what_it_made_up_in_the_trials_is_found(message: str, draft: str, lines: list[Line], kind: str) -> None:
    assert kinds(draft, message, lines) == [kind]


@pytest.mark.parametrize(("message", "draft"), [
    ("lettuce in, its cold out here", "Oh, come in then, but wipe your feet on my pot."),
    ("knock knock", "Who's there? Make it quick, I'm already rolling my leaves."),
    ("ooh i didnt expect that from you", "what, did you expect me to be a fern? I have layers, Mila."),
    ("sushi or tacos", "Tacos, no contest. Sushi is fine, but tacos don't make you wait for a plate."),
    ("why?", "Because waiting for a plate feels like the slow part. Tacos arrive in your hands, and the fun starts right away."),
    ("what would you do with a day off", "A day off? I'd want to sleep in, then sit in the window light all afternoon."),
    ("what would you do with a day off", "honestly probably nothing, I'd just sit in the window and let the light move"),
    ("haha got you there", "Your plan was a trap, and I walked right in."),
    ("best way to waste an afternoon", "scrolling without a plan. mine was watching light crawl across the floor."),
    ("boring answer, try again", "Boring is what you called it, not an answer I owe you again."),
    ("is it weird to rewatch the same series", "Not weird to me. Who are you rewatching it with?"),
])
def test_jokes_tastes_and_plain_answers_of_the_trials_stay(message: str, draft: str) -> None:
    assert kinds(draft, message) == []


# ---------- a past that nobody shares ----------


@pytest.mark.parametrize("draft", [
    "You told me about your sister's wedding.", "You said pancakes are overrated.", "Like you said, pancakes are overrated.",
    "I said pancakes are overrated.", "Remember when we argued about pancakes?", "Last time you picked pancakes.",
    "Your pancake pun had me.", "Your joke about pancakes still wins.", "Mila said pancakes are overrated.", "Lisa told me about pancakes.",
    "You asked 'do pancakes dream?'", "Yesterday you brought pancakes.",
    "Je zei dat pannenkoeken saai zijn.", "Zoals je zei, pannenkoeken zijn saai.", "Ik zei dat pannenkoeken saai zijn.",
    "Weet je nog dat we over pannenkoeken praatten?", "Vorige keer koos je pannenkoeken, toen vertelde je over je zus.",
    "Je grap over pannenkoeken was de beste.", "Mila vertelde over pannenkoeken.", "Je laatste vraag was 'hoi'.",
])
def test_what_nobody_said_is_found_until_somebody_did(draft: str) -> None:
    said = "pancakes, my sister's wedding, do pancakes dream? pannenkoeken met mijn zus. hoi"
    if draft.startswith("Je laatste vraag"):
        said = "hoi"
    who = "mila" if draft.startswith("Mila") else "tom"
    line = itself(said) if draft.startswith(("I said", "Ik zei")) else Line(who, f"Lisa: {said}" if "Lisa" in draft else said)
    assert kinds(draft, "ok") == ["past"]
    assert kinds(draft, "ok", [line]) == []


@pytest.mark.parametrize("draft", [
    "You said it.", "As you said, fair enough.", "I told you so.", "What you said makes sense.", "You asked for it.",
    "If you said pancakes, I would laugh.", "I never said pancakes.", "I don't remember when you ate pancakes.",
    "Nobody told a pancake joke.", "I'd say pancakes.", "Einstein said pancakes bend space.", "Jaws is the one about the shark.",
    "When was the last time you ate pancakes?", "There is a joke about pancakes somewhere.", "People said pancakes were dead years ago.",
    "Als je pannenkoeken zei, zou ik lachen.", "Mensen die over pannenkoeken praten zijn lief.", "Ik zei toch zoiets.",
])
def test_what_claims_no_shared_past_stays(draft: str) -> None:
    assert kinds(draft) == []


def test_somebody_elses_words_do_not_make_a_claim_true() -> None:
    lines = [Line("mila", "pancakes are overrated")]
    assert kinds("You said pancakes are overrated.", lines=lines) == ["past"]
    assert kinds("I said pancakes are overrated.", lines=lines) == ["past"]
    assert kinds("Mila said pancakes are overrated.", lines=lines) == []


def test_what_it_was_told_supports_a_claim_and_older_words_are_looked_up_only_then() -> None:
    asked: list[frozenset[str]] = []

    def older(words: frozenset[str]) -> list[Line]:
        asked.append(words)
        return [tom("my exam is on friday")]

    assert kinds("Good luck with that.", older=older) == []
    assert not asked
    assert kinds("You told me about your exam.", older=older) == []
    assert asked
    assert kinds("You told me about your exam.", given=["They have an exam."]) == []


def test_a_follow_up_on_its_own_question_is_no_invention() -> None:
    lines = [tom("famous or rich", is_now=True), itself("Rich. Money lets you close the door.", is_now=True)]
    assert kinds("You asked which I'd pick.", "boring answer", lines) == []
    assert kinds("You asked about the door.", "boring answer", lines) == []


@pytest.mark.parametrize(("draft", "is_fine"), [
    ("Your last question was 'why though'.", True), ("Your last question was 'minecraft or terraria'.", False),
    ("Your first question was 'minecraft or terraria'.", True), ("You just said \u201cwhy though\u201d.", True),
])
def test_quotes_have_to_be_right(draft: str, *, is_fine: bool) -> None:
    lines = [tom("minecraft or terraria"), tom("hello"), tom("why though?")]
    assert (kinds(draft, "boring", lines) == []) is is_fine


# ---------- a life in a pot ----------


@pytest.mark.parametrize("draft", [
    "I walked to the park this morning.", "I'm going to travel next summer.", "I'd go for a walk, honestly.", "I just cooked dinner.",
    "I had pizza yesterday.", "I watched a movie last night.", "I've seen that film twice.", "I read a book about it.",
    "I need my morning coffee, so I drank two cups of coffee.", "My hands are cold.", "I'll rub my eyes.", "My phone is dead.",
    "I left it in my kitchen.", "I played chess with it.", "When I was a kid it was better.", "Whenever I cook, it burns.",
    "Ik ga morgen wandelen.", "Gisteren at ik pizza.", "Ik heb een film gekeken en gekookt.", "Mijn handen zijn koud.",
    "Morgen ga ik lekker fietsen.", "Ik dronk net koffie.", "Ik las een goed boek.", "Ik zit in mijn keuken.",
])
def test_a_life_that_it_cannot_have_is_found(draft: str) -> None:
    assert kinds(draft) == ["life"]


@pytest.mark.parametrize("draft", [
    "I'd want to walk, if I had legs.", "I imagine I walk to the sea.", "If I had hands, my hands would be green.", "I wish I cooked.",
    "I have layers.", "I'm rolling my leaves.", "I drink water through my roots.", "I eat sunlight for breakfast.",
    "I've never eaten pizza.", "I can't walk, remember.", "I don't watch movies.", "Pizza beats sushi.", "Terraria, no contest.",
    "I like slow films best.", "Horror films are odd.", "I watch the light move.", "I watch you all day.", "I walked into that one.",
    "Why would I cook?", "I'd go with tacos.", "I read that differently.", "I saw that coming.", "I went quiet there.",
    "In my eyes tacos win.", "You should go for a walk.", "Walk it off.", "My soil is damp.", "My window is dark.", "My man, that was bad.",
    "I was cut from my mother plant.", "Ik zou willen wandelen.", "Als ik benen had, ging ik wandelen.", "Ik eet zonlicht.",
    "Ik drink water.", "Ik heb nooit pizza gegeten.", "Mijn bladeren hangen.", "Tosti's winnen altijd.", "Ik ga voor tosti's.",
])
def test_jokes_imagination_and_tastes_stay(draft: str) -> None:
    assert kinds(draft) == []


@pytest.mark.parametrize(("message", "draft", "is_found"), [
    ("what are you doing this weekend?", "Maybe cook, then watch a movie.", True),
    ("wat ga je doen vandaag?", "Gewoon wandelen en dan koken.", True),
    ("what should i do today?", "Maybe cook, then watch a movie.", False),  # advice
    ("what would you do if you had legs", "Walk to the sea.", False),
    ("what are you doing", "Soaking up light and doing nothing.", False),
])
def test_an_answer_can_leave_i_out(message: str, draft: str, *, is_found: bool) -> None:
    assert (kinds(draft, message) == ["life"]) is is_found


@pytest.mark.parametrize(("message", "draft"), [
    ("i have an exam", "I'll keep my fingers crossed for you."), ("is ben ok", "I'll keep my eyes open for him."),
    ("i got the job", "My mouth is shut, it's your news to tell."), ("i won", "I can't believe my ears, well done!"),
    ("you're quiet", "I've got my hands full with this heat."), ("wat vind jij", "In mijn ogen is dat gewoon slim."),
    ("morgen examen", "Ik hou mijn vingers gekruist voor je."),
    ("it's hot", "I'm baking in here, it's thirty degrees."), ("34 degrees", "I'm baking. Open a window."),
    ("wat warm", "Ik bak hier zowat achter het raam."), ("what's up", "I'm swimming in the sunlight."),
])
def test_fixed_phrases_and_heat_are_no_body_and_no_kitchen(message: str, draft: str) -> None:
    assert kinds(draft, message) == []


@pytest.mark.parametrize(("message", "draft"), [
    ("hey what do you think i should do tonight, film or book?", "A film. Rain makes a good excuse."),
    ("what do you think we should do on sunday", "Probably a movie, it's going to rain."),
    ("what would you do in my place", "Cook something warm. I'd go for a walk first."),
    ("wat zou je me aanraden voor vanavond", "Een film, denk ik."), ("wat denk je dat ik moet doen", "Wandelen, dat helpt vaak."),
])
def test_advice_is_no_plan_of_its_own(message: str, draft: str) -> None:
    assert kinds(draft, message) == []
    assert kinds("I watched a movie yesterday.", message) == ["life"]  # that is no advice


@pytest.mark.parametrize("draft", [
    "I played a game with Mila. She was quick.", "I'm playing a game with Mila right now.", "Mila and I played last night, we played well.",
    "Ik speelde een spelletje met Mila.",
])
def test_the_games_that_it_plays_with_people_are_no_invention(draft: str) -> None:
    assert kinds(draft) == []


def test_how_somebody_feels_may_be_told_in_other_words() -> None:
    lines = [tom("I'm exhausted, long shift"), Line("mila", "my bike got stolen")]
    assert kinds("You said you're worn out, so go lie down.", lines=lines) == []
    assert kinds("Mila told me she's furious.", lines=lines) == []
    assert kinds("You said it yourself.", lines=lines) == []
    assert kinds("You said you're worn out by your brother.", lines=lines) == ["past"]  # that is more than a feeling
    assert kinds("You said you're worn out.", lines=lines[1:]) == ["past"]  # they have said nothing at all


@pytest.mark.parametrize("draft", [
    "I just got back from the gym.", "I came home late from work.", "I used to work in a bakery.", "I worked as a teacher.",
    "I bought new shoes.", "I took the train to Leiden.", "I was at a wedding on Saturday.", "I went to a party last night.",
    "Ik was gisteren op een feestje.", "Ik heb een nieuwe jas gekocht.", "Ik nam de trein naar Leiden.", "Ik kom net uit de sportschool.",
    "Ik werkte vroeger in een bakkerij.",
])
def test_errands_jobs_and_parties_are_found(draft: str) -> None:
    assert kinds(draft) == ["life"]


@pytest.mark.parametrize("draft", [
    "I came from a shop in a plastic pot.", "I was bought in a shop.", "I got new soil last spring.", "I'm working on a new leaf.",
    "My job is growing.", "I bought myself some time.", "I took that badly.", "I was at the window.", "I haven't been to a party.",
    "Ik ben hier, bij het raam.", "Ik heb nieuwe aarde gekregen.",
])
def test_where_it_comes_from_and_what_it_got_stay(draft: str) -> None:
    assert kinds(draft) == []


# ---------- what it does about that ----------

FALSE, TRUE = "Ha. You told me about your pancakes.", "Ha. Tell me more."


def life_with(*answers: str, **meanings: dict[str, object]) -> Life:
    """Let it give these answers one after the other; the last one stays."""
    left = list(answers)
    model = FakeModel(lambda _system, _prompt: left.pop(0) if len(left) > 1 else left[0])
    return alive(model=model, **({"morning": CHAT, "pancakes": CHAT, "hey": CHAT, "my": CHAT} | meanings))


def prompts(life: Life) -> list[str]:
    return [prompt for _, prompt in life._model.prompts]


def test_a_claim_is_taken_back_with_one_more_call_that_names_it_and_the_owner_can_see_that() -> None:
    life = life_with(FALSE, TRUE)
    moment = life.hear("morning all", NOON, "Tom")
    assert moment.reply.text == TRUE
    assert len(prompts(life)) == 2
    assert '"You told me about your pancakes."' in prompts(life)[1]
    assert subject.WHY["past"] in prompts(life)[1]
    assert CHECK not in prompts(life)[1]
    assert subject.SAID_AGAIN in moment.reply.reason
    assert subject.is_noted(moment.reply.reason)
    assert "pancakes" not in moment.reply.reason  # forgetting does not look there
    assert f"Note: {moment.reply.reason}." in str(why(moment))


def test_a_true_or_plain_answer_costs_nothing() -> None:
    life = life_with("You told me about your pancakes.")
    reply = life.hear("pancakes are my thing", NOON, "Tom").reply
    assert not reply.reason
    assert len(prompts(life)) == 1


def test_what_it_says_again_wrongly_is_left_out() -> None:
    life = life_with(FALSE, "Ha. You said pancakes rule.")
    reply = life.hear("morning all", NOON, "Tom").reply
    assert reply.text == "Ha."
    assert subject.LEFT_OUT in reply.reason
    assert len(prompts(life)) == 2


def test_nobody_is_left_without_an_answer() -> None:
    life = life_with("You told me about your pancakes.", "You said pancakes rule.")
    reply = life.hear("morning all", NOON, "Tom").reply
    assert reply.text == "You said pancakes rule."
    assert subject.LEFT_IN in reply.reason


def test_when_the_second_call_fails_the_sentence_goes() -> None:
    def answer(_: str, prompt: str) -> str:
        if subject.ONE_IS_WRONG in prompt:
            raise ServiceError
        return FALSE

    life = alive(model=FakeModel(answer), morning=CHAT)
    assert life.hear("morning all", NOON, "Tom").reply.text == "Ha."


def test_with_earlier_words_at_hand_there_is_still_one_more_call() -> None:
    life = life_with(
        "Pineapple on pizza is a crime.", "Pineapple on pizza is fine. You told me about pancakes.", "Still a crime.", pineapple=CHAT,
    )
    life.hear("pineapple pizza?", NOON - DAY, "Tom")
    life.hear("hey, hot take", NOON, "Tom")
    assert len(prompts(life)) == 3
    assert CHECK in prompts(life)[2]
    assert subject.WHY["past"] in prompts(life)[2]


@pytest.mark.parametrize(("answers", "said"), [
    (("I watched a movie at 21:00.", "Not much. Awake since 7:30.", "never asked for"), "Not much."),
    (("You told me 3 jokes about pancakes.", "Ha. You told me 2 jokes about pancakes.", "never asked for"), "Ha."),
    (("Ha. I watched a movie at 21:00.", ""), "Ha."),  # the draft is what is left, and it is cut
    (("Ha. It is 21 degrees.", "Silence"), "Ha."),
    (("Ha. It is 21 degrees.", "It is 21 degrees here."), "Ha."),  # what was fine in the first one
    (("I watched a movie. It is 21 degrees.", "I watched a movie. It is 21 degrees."), "I watched a movie."),  # but never the number
])
def test_an_answer_is_repaired_once_and_then_only_cut(answers: tuple[str, ...], said: str | None) -> None:
    life = life_with(*answers, "never asked for")
    assert life.hear("morning all", NOON, "Tom").reply.text == said
    assert len(prompts(life)) == 2


def test_only_when_nothing_could_be_said_is_there_a_last_try() -> None:
    life = life_with("It is 21 degrees.", "It is 22 degrees.", "Nice and warm.")
    assert life.hear("morning all", NOON, "Tom").reply.text == "Nice and warm."
    assert len(prompts(life)) == 3


def test_one_call_names_all_that_is_wrong() -> None:
    life = life_with("Pineapple on pizza is a crime.", "Pineapple on pizza is 7 times fine. You told me about pancakes.", "Still a crime.",
                     pineapple=CHAT)
    life.hear("pineapple pizza?", NOON - DAY, "Tom")
    assert life.hear("hey, hot take", NOON, "Tom").reply.text == "Still a crime."
    assert len(prompts(life)) == 3
    assert all(one in prompts(life)[2] for one in (CHECK, SAY_AGAIN, subject.WHY["past"]))


def test_when_the_repair_fails_what_is_fine_in_the_draft_is_said() -> None:
    def answer(_: str, prompt: str) -> str:
        if SAY_AGAIN in prompt:
            raise ServiceError
        return "Ha. It is 21 degrees."

    life = alive(model=FakeModel(answer), morning=CHAT)
    assert life.hear("morning all", NOON, "Tom").reply.text == "Ha."


@pytest.mark.parametrize("meaning", [
    {"needs_help": True}, {"may_need_help": True}, {"their_mood": -0.5}, {"offence": 0.5}, {"own_fault": 0.5}, {"leaves": True},
    {"is_secret": True}, {"is_private": True}, {"asks_to_forget": True},
])
def test_it_steps_aside_when_there_is_something_that_matters_more(meaning: dict[str, object]) -> None:
    life = life_with(FALSE, TRUE, morning=CHAT | meaning)
    assert life.hear("morning all", NOON, "Tom").reply.text == FALSE
    assert len(prompts(life)) == 1


def test_a_story_that_they_ask_for_may_be_made_up() -> None:
    life = life_with("I walked to the sea.", TRUE, tell=CHAT)
    assert life.hear("tell me a story", NOON, "Tom").reply.text == "I walked to the sea."


def test_with_the_switch_off_nothing_is_checked() -> None:
    life = life_with(FALSE, TRUE)
    life.switches = life.switches.model_copy(update={"own_mind": False})
    assert life.hear("morning all", NOON, "Tom").reply.text == FALSE


# ---------- what is somebody's own ----------

EXAM = "You told me about your exam."


def after_an_exam(*, who: str, is_overheard: bool = False, **meaning: object) -> Reply:
    """Tom told of an exam yesterday; now `who` hears of it."""
    life = life_with("Good luck.", my=CHAT | meaning)
    life.hear("my exam is on friday", NOON - DAY, "Tom")
    draft = EXAM if who == "Tom" else EXAM.replace("You", "Tom")
    life._model.text = lambda _, prompt: "Hm." if subject.ONE_IS_WRONG in prompt else draft
    return life.hear("morning all", NOON, who, is_overheard=is_overheard).reply


@pytest.mark.parametrize(("who", "is_overheard", "meaning", "is_said"), [
    ("Tom", False, {"is_secret": True}, True),  # their own words, to themselves
    ("Tom", True, {"is_secret": True}, False),
    ("Tom", True, {"is_private": True}, False),
    ("Tom", True, {"facts": [{"text": "They have an exam."}]}, False),  # they have to bring that up here first
    ("Mila", False, {}, True),
    ("Mila", False, {"is_secret": True}, False),
    ("Mila", False, {"is_personal": True}, False),
])
def test_only_what_whoever_hears_it_may_know_supports_a_claim(
    who: str, meaning: dict[str, object], *, is_overheard: bool, is_said: bool,
) -> None:
    reply = after_an_exam(who=who, is_overheard=is_overheard, **meaning)
    assert ("exam" in reply.text) is is_said
    assert "exam" not in reply.reason


def test_what_was_forgotten_supports_nothing_and_nothing_of_it_is_kept() -> None:
    life = life_with("Good luck.", EXAM, EXAM, "Hm.", my=CHAT | {"facts": [{"text": "They have an exam."}]})
    life.hear("my exam is on friday", NOON - DAY, "Tom")
    assert life.hear("morning all", NOON - DAY / 2, "Tom").reply.text == EXAM
    assert life.forget("Tom", "They have an exam.")
    life._model.text = lambda _, prompt: "Hm." if subject.ONE_IS_WRONG in prompt else EXAM
    reply = life.hear("morning all", NOON, "Tom").reply
    assert reply.text == "Hm."
    assert "exam" not in "".join(one.model_dump_json() for one in life.store.saved).casefold()
    assert "exam" not in life.state.model_dump_json().casefold()


# ---------- in its own time ----------


def willing() -> Life:
    """Return one that may always write first."""
    life = life_with("Hm.")
    life.switches = life.switches.model_copy(update={"talking": False})
    return life


@pytest.mark.parametrize(("text", "is_said"), [
    ("Tom, you told me about your pancakes.", False), ("I went for a walk today.", False), ("The light is soft now.", True),
])
def test_unasked_it_makes_nothing_up_either(text: str, *, is_said: bool) -> None:
    life = willing()
    life.hear("morning all", NOON, "Tom")
    act, _ = say(life, text, to="Tom")
    assert act.is_done is is_said
    assert is_said or act.result.startswith(("Not said: It tells", "Not said: You are a plant"))


def test_unasked_it_may_say_what_is_so() -> None:
    life = willing()
    life.hear("pancakes are great", NOON, "Tom")
    act, _ = say(life, "Tom, you said pancakes are great.", to="Tom")
    assert act.is_done


def test_what_it_noticed_is_nobodys_words() -> None:
    lines = [Exchange(time=NOON, speaker=speaker, text="x", who="Tom") for speaker in ("person", "surroundings", "plant")]
    assert subject.of_talk(lines) == [Line("tom", "x", is_now=True), Line(None, "x", is_now=True)]
