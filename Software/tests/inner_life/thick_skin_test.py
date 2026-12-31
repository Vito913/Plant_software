"""How much of what people say gets to the living plant, how soon it is over that, and that nobody else pays for it."""

from datetime import timedelta

import pytest

from src.inner_life.config import EASYGOING, Settings
from src.inner_life.impulses import impulses
from src.inner_life.mood import current, faded, met_by
from src.inner_life.opinions import find, in_words, is_hurt_by, shrugged_off, soreness
from src.inner_life.types import NEUTRAL, Heard, LifeState, MoodState, Pad

from .fakes import NOON
from .people_test import Script, at, make_life

TOUCHY = Settings()
RUDE = {"offence": 0.4, "effect": -0.5, "regard": -0.3, "intent": "deliberate", "gist": "called you a weed"}
CRUEL = {"offence": 0.9, "effect": -0.9, "regard": -0.8, "intent": "deliberate", "gist": "said you deserve to rot"}
HELLO = {"interest": 0.2, "fun": 0.2}


def lived(settings, *lines, **heard):
    """Let people speak: each line is the minute, the name and the first word, which says how the listener hears it."""
    life = make_life(Script(**heard), settings=settings)
    moments = [life.hear(word, at(minutes=minute), who) for minute, who, word in lines]
    return life, moments


def pleasure(moment):
    return current(moment.mood_after).pleasure - current(moment.mood_before).pleasure


def test_only_the_harm_in_words_is_shrugged_off():
    heard = Heard(listener="test", **CRUEL, tease=0.3, trouble=0.7, needs_help=True, apology=0.4, own_fault=0.5, their_mood=-0.6)
    less = shrugged_off(heard, EASYGOING)
    assert (less.offence, less.effect, less.regard) == pytest.approx((0.36, -0.36, -0.32))
    same = {"offence", "effect", "regard"}
    assert less.model_dump(exclude=same) == heard.model_dump(exclude=same)


def test_kind_words_count_in_full():
    kind = Heard(listener="test", effect=0.8, regard=0.6)
    assert shrugged_off(kind, EASYGOING) == kind


def test_the_settings_of_the_lab_change_nothing():
    heard, now = Heard(listener="test", **CRUEL), at(minutes=30)
    assert shrugged_off(heard, TOUCHY) is heard
    mood = MoodState(updated=now, emotion=Pad(pleasure=-0.5, arousal=0.3, dominance=0), stung=Pad(pleasure=-0.5, arousal=0.3, dominance=0),
                     stung_by="anna", talk=Pad(pleasure=-0.2, arousal=0.1, dominance=0), talk_by="anna")
    assert met_by(mood, "ben", TOUCHY) is mood
    later = faded(mood, now + timedelta(hours=3), TOUCHY)
    assert later.emotion.pleasure == pytest.approx(-0.25)


def test_a_rude_remark_leaves_no_hurt():
    touchy, _ = lived(TOUCHY, (0, "Anna", "rude"), rude=RUDE)
    easy, _ = lived(EASYGOING, (0, "Anna", "rude"), rude=RUDE)
    assert is_hurt_by(find(touchy.state.opinions, "Anna"), at(minutes=1), touchy.settings)
    assert soreness(find(easy.state.opinions, "Anna"), at(minutes=1), EASYGOING) < 0.02


def test_cruelty_still_lands_but_is_over_within_days():
    easy, (moment,) = lived(EASYGOING, (0, "Anna", "cruel"), cruel=CRUEL)
    anna = find(easy.state.opinions, "Anna")
    assert pleasure(moment) < 0
    assert is_hurt_by(anna, at(minutes=1), EASYGOING)
    assert not is_hurt_by(anna, at(days=2), EASYGOING)


def test_harsh_words_move_it_less():
    (_, (touchy,)), (_, (easy,)) = (lived(one, (0, "Anna", "cruel"), cruel=CRUEL) for one in (TOUCHY, EASYGOING))
    assert pleasure(touchy) < 2 * pleasure(easy) < 0


def test_the_next_person_does_not_pay_for_it():
    insults = [(minute, "Anna", "cruel") for minute in range(4)]
    life, moments = lived(EASYGOING, *insults, (10, "Ben", "hello"), cruel=CRUEL, hello=HELLO)
    after_anna, with_ben = current(moments[3].mood_after), current(moments[4].mood_before)
    assert after_anna.pleasure < with_ben.pleasure
    fresh, alone = lived(EASYGOING, (10, "Ben", "hello"), hello=HELLO)
    assert with_ben.pleasure == pytest.approx(current(alone[0].mood_before).pleasure, abs=0.1)
    assert moments[4].impulses == alone[0].impulses
    assert soreness(find(life.state.opinions, "Ben"), at(minutes=11), EASYGOING) == 0
    assert fresh.state


def test_whoever_was_harsh_meets_the_mood_they_made():
    insults = [(minute, "Anna", "cruel") for minute in range(4)]
    _, to_ben = lived(EASYGOING, *insults, (10, "Ben", "hello"), cruel=CRUEL, hello=HELLO)
    _, to_anna = lived(EASYGOING, *insults, (10, "Anna", "hello"), cruel=CRUEL, hello=HELLO)
    assert current(to_anna[4].mood_before).pleasure < current(to_ben[4].mood_before).pleasure


def test_a_sting_passes_sooner_than_a_thirst():
    sting = Pad(pleasure=-0.4, arousal=0.2, dominance=-0.1)
    thirst = MoodState(updated=NOON, emotion=sting)
    words = thirst.model_copy(update={"stung": sting, "stung_by": "anna"})
    assert faded(thirst, at(hours=3), EASYGOING).emotion.pleasure == pytest.approx(-0.2)
    assert faded(words, at(hours=3), EASYGOING).emotion.pleasure == pytest.approx(-0.05)


def test_what_an_unmet_need_holds_stays_when_a_sting_goes():
    held = Pad(pleasure=-0.3, arousal=0, dominance=0)
    mood = MoodState(updated=NOON, emotion=Pad(pleasure=-0.5, arousal=0, dominance=0), held=held, held_until=at(hours=6),
                     stung=Pad(pleasure=-0.4, arousal=0, dominance=0), stung_by="anna")
    assert met_by(mood, "ben", EASYGOING).emotion.pleasure == pytest.approx(-0.3)
    assert faded(mood, at(hours=5), EASYGOING).emotion.pleasure <= -0.3


def test_fading_in_steps_is_the_same_as_at_once():
    sting = Pad(pleasure=-0.4, arousal=0.2, dominance=-0.1)
    mood = MoodState(updated=NOON, emotion=sting, stung=sting, stung_by="anna")
    steps = faded(faded(mood, at(hours=1), EASYGOING), at(hours=4), EASYGOING)
    assert steps.emotion.values == pytest.approx(faded(mood, at(hours=4), EASYGOING).emotion.values)


def test_pleasant_company_is_carried_on():
    mood = MoodState(updated=NOON, talk=Pad(pleasure=0.3, arousal=0.1, dominance=0), talk_by="anna")
    assert met_by(mood, "ben", EASYGOING) == mood


def test_an_old_hurt_that_no_longer_shows_is_not_told():
    life, _ = lived(TOUCHY, (0, "Anna", "cruel"), cruel=CRUEL)
    anna = find(life.state.opinions, "Anna")
    assert any("rot" in line for line in in_words(anna, at(hours=1), TOUCHY))
    later = in_words(anna, at(days=14), EASYGOING)
    assert not any("rot" in line or "grudge" in line or "offended" in line for line in later)


def test_it_still_teases_back():
    tease = Heard(listener="test", tease=0.7, fun=0.5)
    state = LifeState.newborn(NOON, NEUTRAL)
    assert impulses(tease, NEUTRAL, None, state, NOON, EASYGOING) == impulses(tease, NEUTRAL, None, state, NOON, TOUCHY)
    assert impulses(tease, NEUTRAL, None, state, NOON, EASYGOING)[0].name in {"tease back", "play along"}
