"""What the plant's own words do to its feeling, and what they cannot do."""

import pytest

from src.inner_life.config import Settings
from src.inner_life.ports import ServiceError
from src.inner_life.reflection import reflect
from src.inner_life.types import EventKind, Need, Reflection, Reply

from .fakes import FakeJudge, make_body, make_situation

SETTINGS = Settings()
REPLY = Reply(text="It will pass.")


def shifts(**answers: float) -> Reflection:
    judge = FakeJudge()
    judge.reply_answers = answers
    return reflect(make_situation(), REPLY, judge=judge, settings=SETTINGS)


def test_acceptance_calms() -> None:
    shift = shifts(acceptance=1)
    assert shift.arousal < 0 < shift.dominance


def test_worry_unsettles() -> None:
    shift = shifts(worry=1)
    assert shift.pleasure < 0 < shift.arousal
    assert shift.dominance < 0


def test_hope_lifts_and_blame_does_not() -> None:
    assert shifts(hope=1).pleasure > 0
    assert shifts(blame=1).pleasure < 0


@pytest.mark.parametrize("names", [("acceptance", "hope"), ("worry", "blame"), ("acceptance",), ("acceptance", "worry", "hope", "blame")])
def test_no_answer_passes_the_limits(names: tuple[str, ...]) -> None:
    shift = shifts(**dict.fromkeys(names, 1.0))
    assert abs(shift.pleasure) <= SETTINGS.reflection_limit_pleasure
    assert abs(shift.arousal) <= SETTINGS.reflection_limit_other
    assert abs(shift.dominance) <= SETTINGS.reflection_limit_other


def test_words_that_show_nothing_change_nothing() -> None:
    shift = shifts()
    assert (shift.pleasure, shift.arousal, shift.dominance) == (0, 0, 0)
    assert shift.judgement


@pytest.mark.parametrize("text", [None, "", "  "])
def test_silence_is_not_judged(text: str | None) -> None:
    judge = FakeJudge()
    assert reflect(make_situation(), Reply(text=text), judge=judge, settings=SETTINGS) == Reflection()
    assert not judge.asked


def test_the_judge_sees_facts_needs_message_and_reply() -> None:
    body = make_body(water=0.1, light=0.2)
    changes = {
        Need.WATER: {"unmet_hours": 5.0, "trend": "worsening"},
        Need.LIGHT: {"reliable": False},
        Need.REST: {"comfort": None},
    }
    body = body.model_copy(update={"needs": tuple(need.model_copy(update=changes.get(need.need, {})) for need in body.needs)})
    judge = FakeJudge()
    situation = make_situation(kind=EventKind.CHAT, message="All well?", body=body)
    reflect(situation, REPLY, judge=judge, settings=SETTINGS)
    given = judge.asked[0]
    assert given.facts == ("Soil moisture is 3%.",)
    assert (given.message, given.reply) == ("All well?", "It will pass.")
    assert "water: not met for about 5 hours, too little, worsening" in given.needs
    assert "warmth: met, steady" in given.needs
    assert not any(text.startswith(("light", "rest")) for text in given.needs)


def test_an_unreachable_judge_is_the_callers_to_note() -> None:
    judge = FakeJudge()
    judge.broken = True
    with pytest.raises(ServiceError):
        reflect(make_situation(), REPLY, judge=judge, settings=SETTINGS)
