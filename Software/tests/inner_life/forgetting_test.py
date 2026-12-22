"""What somebody wants forgotten is gone from everything that waits to be said, and nobody without a name hears of others."""

from datetime import timedelta

import pytest

from src.inner_life.config import Settings
from src.inner_life.forgetting import Forgetting
from src.inner_life.talk import for_ears_of
from src.inner_life.types import NEUTRAL, Exchange, Known, LifeState, Opinion
from src.inner_life.wants import in_words, with_untold
from tests.inner_life.fakes import NOON

SETTINGS = Settings()


def test_what_is_forgotten_does_not_wait_to_be_told() -> None:
    fact = Known(text="they have an exam", learned=NOON)
    anna = Opinion(name="Anna", kind="person", first=NOON, last=NOON, known=(fact,))
    state = LifeState.newborn(NOON, NEUTRAL).model_copy(update={"opinions": (anna,)})
    state = with_untold(state, "You found out that Anna has an exam.", NOON)
    state = with_untold(state, "The lamp makes you warm.", NOON)
    gone = Forgetting.of("Anna", (fact,), state.opinions, lambda _start, _end: ())
    after = gone.state(state)
    assert [one.text for one in after.untold] == ["The lamp makes you warm."]
    assert "exam" not in " ".join(in_words(after, NOON + timedelta(days=1), SETTINGS))


@pytest.mark.parametrize("who", [None, "someone", " Someone "])
def test_nobody_without_a_name_hears_what_another_nameless_person_told(who: str | None) -> None:
    lines = (
        Exchange(time=NOON, speaker="person", who="someone", text="I am ill.", is_personal=True),
        Exchange(time=NOON, speaker="person", text="That is a secret.", is_private=True),
        Exchange(time=NOON, speaker="person", text="Hello."),
    )
    assert [line.text for line in for_ears_of(who, lines)] == ["Hello."]
