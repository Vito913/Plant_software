"""Features that meet in one answer: games, the check of claims, jokes, photos and coming back later."""

from tests.inner_life import games_test, photos_test
from tests.inner_life.fakes import FakeModel


def test_a_move_in_a_game_is_not_held_against_what_was_said_before() -> None:
    model = FakeModel("Yes, you said it well. I walk to the next question.")
    life = games_test.alive(model)
    games_test.play(life, "20 questions")
    before = len(model.prompts)
    assert games_test.play(life, "is it an animal?", start=1) == model.text
    assert len(model.prompts) == before + 1


def test_laughing_in_a_game_makes_no_running_joke_and_a_move_leaves_nothing_open() -> None:
    life = games_test.alive(haha={"fun": 0.9})
    games_test.play(life, "20 questions", "is it an animal?", "haha is it a cat?")
    assert not life.state.jokes
    assert not life.state.later.left_open


def test_how_it_looked_on_an_old_photo_is_nothing_made_up() -> None:
    life = photos_test.alive()
    life.hear("this is you", photos_test.NOON, "Anna", seen="A potted plant with purple spots.")
    life._model.text = "You told me about purple spots last time, and now they are gone."
    later = photos_test.NOON + photos_test.timedelta(days=120)  # its talks of that time are not looked up any more
    reply = life.hear("look at you now", later, "Anna", seen="A potted plant with green leaves.").reply
    assert (reply.text, reply.reason) == (life._model.text, "")  # else the reason would tell of a claim
    life._model.text = "You told me about a red flower last time."
    reply = life.hear("look at you now", later + photos_test.timedelta(days=9), "Anna", seen="A potted plant.").reply
    assert "nothing shows" in reply.reason
