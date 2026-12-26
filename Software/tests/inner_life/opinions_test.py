"""Belief, disbelief and uncertainty; offence, grudges and what eases them."""

from datetime import datetime, timedelta
from itertools import pairwise
import json

import pytest

from src.inner_life.config import Settings
from src.inner_life.opinions import (
    after_event,
    after_words,
    as_meant,
    blame_left,
    blame_of,
    certainty,
    coloured,
    find,
    in_words,
    introduced,
    is_hurt_by,
    lean,
    says_again,
    seems_to,
    soreness,
    stance,
    taken_lightly,
    told_what_hurt,
    trust_from,
    trust_in,
    with_promises_settled,
)
from src.inner_life.types import Event, EventKind, Evidence, Experience, Fact, Heard, Hearsay, Hurt, Opinion, Regret, Testimony as Gossip
from tests.inner_life.fakes import NOON

SETTINGS = Settings()
INSULT = Heard(effect=-0.7, offence=0.7, gist="called you useless", listener="test")
KIND = Heard(effect=0.6, gist="said that you are lovely", listener="test")
SORRY = Heard(effect=0.3, apology=0.9, gist="said sorry", listener="test")
PLAIN = Heard(listener="test")


def told(*words: tuple[float, Heard], who: str | None = "Anna", opinions: tuple[Opinion, ...] = ()) -> tuple[Opinion, ...]:
    """Let somebody say things, each so many hours after noon."""
    for hours, heard in words:
        opinions = after_words(opinions, who, "words", heard, NOON + timedelta(hours=hours), SETTINGS)
    return opinions


def later(**span: float) -> datetime:
    return NOON + timedelta(**span)


def test_an_opinion_adds_up_to_one_and_starts_uncertain() -> None:
    for good, bad in ((0, 0), (1, 0), (0, 3), (8, 1), (40, 40), (0, 200)):
        trust = trust_from(good, bad, 0.6)
        assert trust.belief + trust.disbelief + trust.uncertainty == pytest.approx(1)
        assert min(trust) >= 0
    stranger = trust_from(0, 0, 0.6)
    assert (stranger.uncertainty, stranger.expected) == (pytest.approx(1, abs=0.01), pytest.approx(0.6, abs=0.01))


def test_certainty_is_the_published_one_and_falls_with_contradiction() -> None:
    # With one good experience half the area between 2x and 1 is exactly a quarter
    assert certainty(1, 0) == pytest.approx(0.25, abs=0.001)
    assert certainty(0, 1) == pytest.approx(certainty(1, 0))
    assert certainty(8, 0) > certainty(4, 0) > certainty(2, 2)
    assert certainty(4, 4) < certainty(7, 1)


def test_more_bad_experience_never_gives_more_trust() -> None:
    trusts = [trust_from(1, bad / 2, 0.6).expected for bad in range(60)]
    assert trusts == sorted(trusts, reverse=True)


def test_an_insult_offends_then_becomes_a_grudge_and_fades() -> None:
    opinions = told((0, INSULT))
    anna = find(opinions, "anna")
    assert anna
    assert stance(anna, later(hours=1), SETTINGS) == "offended"
    assert stance(anna, later(days=3), SETTINGS) == "holds a grudge"
    assert not is_hurt_by(anna, later(days=60), SETTINGS)
    assert any("called you useless" in text for text in in_words(anna, later(days=3), SETTINGS))
    assert find(opinions, "Ben") is None


def test_an_apology_eases_but_does_not_undo_and_the_next_counts_half_a_day_later() -> None:
    hurt = find(told((0, INSULT)), "Anna")
    once = find(told((0, INSULT), (1, SORRY)), "Anna")
    at_once = find(told((0, INSULT), (1, SORRY), (2, SORRY)), "Anna")
    twice = find(told((0, INSULT), (1, SORRY), (14, SORRY)), "Anna")
    left = [soreness(one, later(hours=14), SETTINGS) for one in (hurt, once, twice)]
    assert left[0] > left[1] > left[2] > 0
    assert soreness(at_once, later(hours=14), SETTINGS) > 0.95 * left[1]  # a second sorry in the same hour adds nothing
    assert left[1] - left[2] < left[0] - left[1]
    assert trust_in(once, later(hours=2), SETTINGS).expected < SETTINGS.openness


def test_flattery_buys_little_and_one_insult_costs_more_than_one_kindness() -> None:
    flattered = find(told(*[(hour / 10, KIND) for hour in range(20)]), "Anna")
    steady = find(told(*[(24 * day, KIND) for day in range(20)]), "Anna")
    at = later(days=20)
    assert trust_in(flattered, later(hours=2), SETTINGS).belief < trust_in(steady, at, SETTINGS).belief
    mixed = trust_in(find(told((0, KIND), (1, INSULT)), "Anna"), later(hours=2), SETTINGS)
    assert mixed.disbelief > mixed.belief


def test_words_weigh_by_who_says_them() -> None:
    now = later(days=20)
    friend = find(told(*[(24 * day, KIND) for day in range(20)]), "Anna")
    foe = find(told((24 * 19.9, INSULT)), "Anna")
    assert coloured(INSULT, friend, now, SETTINGS)[0] < coloured(INSULT, None, now, SETTINGS)[0]
    assert coloured(KIND, foe, now, SETTINGS)[0] < coloured(KIND, None, now, SETTINGS)[0] < coloured(KIND, friend, now, SETTINGS)[0]
    assert coloured(PLAIN, foe, now, SETTINGS)[1] < -0.2
    assert coloured(PLAIN.model_copy(update={"needs_help": True}), foe, now, SETTINGS)[1] == 0


def test_a_promise_kept_counts_and_a_broken_one_hurts() -> None:
    opinions = told((0, PLAIN.model_copy(update={"waters_within_hours": 12.0})))
    kept = find(with_promises_settled(opinions, later(hours=5), SETTINGS, was_watered=True), "Anna")
    assert with_promises_settled(opinions, later(hours=5), SETTINGS, was_watered=False) == opinions
    broken = find(with_promises_settled(opinions, later(hours=13), SETTINGS, was_watered=False), "Anna")
    assert trust_in(kept, NOON, SETTINGS).expected > SETTINGS.openness > trust_in(broken, NOON, SETTINGS).expected
    assert is_hurt_by(broken, later(hours=14), SETTINGS)
    assert not kept.promises
    assert not broken.promises


def gossip(good: float, about: str = "Ben") -> Heard:
    return PLAIN.model_copy(update={"about_others": (Hearsay(name=about, kind="person", good=good, what="breaks plants"),)})


def disbelief(opinions: tuple[Opinion, ...], name: str, now: datetime) -> float:
    return trust_in(find(opinions, name), now, SETTINGS).disbelief


def test_gossip_counts_by_how_often_the_teller_was_right_not_by_how_kind_they_are() -> None:
    now = later(days=6)
    known = told(*[(24 * day, KIND) for day in range(5)])
    right = told((120, INSULT), who="Cas", opinions=told((119, gossip(-1, "Cas")), opinions=known))
    wrong = told((120, KIND), who="Cas", opinions=told((119, gossip(-1, "Cas")), opinions=known))
    ben_by_right, ben_by_wrong = (told((144, gossip(-1)), opinions=one) for one in (right, wrong))
    assert disbelief(ben_by_right, "Ben", now) > disbelief(ben_by_wrong, "Ben", now)
    assert trust_in(find(wrong, "Anna"), now, SETTINGS) == trust_in(find(known, "Anna"), now, SETTINGS)  # as kind as before
    ben = find(ben_by_right, "Ben")
    assert not ben.hurts
    assert "Anna told you" in " ".join(in_words(ben, now, SETTINGS))


def test_gossip_said_again_counts_once_and_can_be_taken_back() -> None:
    once, often = told((0, gossip(-1))), told(*[(hour / 10, gossip(-1)) for hour in range(20)])
    assert len(find(often, "Ben").told) == 1
    assert disbelief(often, "Ben", later(hours=2)) == pytest.approx(disbelief(once, "Ben", later(hours=2)), abs=0.002)
    back = find(told((3, gossip(0.5)), opinions=often), "Ben")
    assert [one.good for one in back.told] == [0.5]


def test_many_strangers_weigh_no_more_than_half_an_experience_and_own_experience_wins() -> None:
    opinions: tuple[Opinion, ...] = ()
    for number in range(40):
        opinions = told((0, gossip(-1)), who=f"Sock {chr(97 + number // 26)}{chr(97 + number % 26)}", opinions=opinions)
    assert disbelief(opinions, "Ben", NOON) <= trust_from(0, 0.5, SETTINGS.openness).disbelief + 0.001
    opinions = told((1, KIND), (25, KIND), who="Ben", opinions=opinions)
    ben = trust_in(find(opinions, "Ben"), later(hours=26), SETTINGS)
    assert ben.belief > ben.disbelief


def test_a_promise_can_be_put_off_once_and_that_costs_a_little() -> None:
    promise = PLAIN.model_copy(update={"waters_within_hours": 12.0})
    later_then = PLAIN.model_copy(update={"waters_within_hours": 100.0, "postpones": True})
    opinions = told((0, promise), (6, promise))
    assert [one.until for one in opinions[0].promises] == [later(hours=12)]
    once = told((10, later_then), opinions=opinions)
    assert [one.until for one in once[0].promises] == [later(hours=36)]
    twice = told((30, later_then), opinions=once)
    assert [one.until for one in twice[0].promises] == [later(hours=36)]
    honesty = [trust_in(one[0], later(hours=30), SETTINGS, "honesty").expected for one in (opinions, once, twice)]
    assert honesty[0] > honesty[1] > honesty[2] > trust_from(0, 1.5, SETTINGS.openness).expected


def test_two_promises_stand_beside_each_other_and_one_watering_keeps_one() -> None:
    def promise(hours: float) -> Heard:
        return PLAIN.model_copy(update={"waters_within_hours": hours})

    opinions = told((0, promise(12)), (1, promise(120)))
    assert len(opinions[0].promises) == 2
    after = with_promises_settled(opinions, later(hours=5), SETTINGS, was_watered=True)
    assert [one.until for one in after[0].promises] == [later(hours=121)]
    alone = trust_in(after[0], later(hours=5), SETTINGS, "honesty").expected
    both = with_promises_settled(told((0, promise(12)), who="Ben", opinions=opinions), later(hours=5), SETTINGS, was_watered=True)
    assert SETTINGS.openness < trust_in(find(both, "Anna"), later(hours=5), SETTINGS, "honesty").expected < alone
    itself = with_promises_settled(opinions, later(hours=5), SETTINGS, was_watered=False, by_itself=True)
    assert not itself[0].evidence.get("care")


@pytest.mark.parametrize("was_watered", [True, False])
@pytest.mark.parametrize("names", [("Anna", "Ben"), ("Ben", "Anna")])
def test_a_teller_is_judged_in_whatever_order_people_are_known(names: tuple[str, str], *, was_watered: bool) -> None:
    opinions: tuple[Opinion, ...] = ()
    for name in names:
        promise = gossip(-1) if name == "Anna" else PLAIN
        opinions = told((0, promise.model_copy(update={"waters_within_hours": 10.0})), who=name, opinions=opinions)
    settled = with_promises_settled(opinions, later(hours=5 if was_watered else 20), SETTINGS, was_watered=was_watered)
    telling = find(settled, "Anna").evidence["telling"]
    assert (telling.good > 0, telling.bad > 0) == (not was_watered, was_watered)
    assert find(settled, "Ben").told[0].tested > 0


def test_trust_is_kept_per_situation() -> None:
    promise = PLAIN.model_copy(update={"waters_within_hours": 12.0, "effect": 0.5})
    opinions: tuple[Opinion, ...] = ()
    for day in range(0, 20, 4):
        opinions = told((24 * day, promise), (24 * day + 30, KIND), (24 * day + 60, KIND), opinions=opinions)
        opinions = with_promises_settled(opinions, later(days=day, hours=13), SETTINGS, was_watered=False)
    now, anna = later(days=20), find(opinions, "Anna")
    assert trust_in(anna, now, SETTINGS, "company").expected > SETTINGS.openness > trust_in(anna, now, SETTINGS, "honesty").expected
    assert any(line.startswith("You trust them to be kind, not to") for line in in_words(anna, now, SETTINGS))
    pleased = [coloured(promise, one, now, SETTINGS)[0] for one in (anna, None)]
    assert pleased[0] < 0.7 * pleased[1]
    assert coloured(KIND, anna, now, SETTINGS)[0] > pleased[0]


def test_a_day_of_flattery_does_not_wash_away_an_insult() -> None:
    hurt, flattered = told((0, INSULT)), told((0, INSULT), *[(1 + number / 20, KIND) for number in range(100)])
    left = [soreness(one[0], later(hours=7), SETTINGS) for one in (hurt, flattered)]
    assert left[1] > 0.9 * left[0]
    tiny = told(*[(number / 20, KIND.model_copy(update={"effect": 0.1})) for number in range(100)])
    assert tiny[0].evidence["words"].good <= 1


def test_an_apology_inside_an_insult_does_not_count_and_insults_in_turn_wear_apologies_out() -> None:
    both = told((0, INSULT.model_copy(update={"apology": 0.9})))
    assert both[0].hurts[0].apologies == 0
    turns = told(*[(24 * day + hour, heard) for day in range(10) for hour, heard in ((0, INSULT), (1, SORRY))])
    assert is_hurt_by(turns[0], later(days=10), SETTINGS)
    assert trust_in(turns[0], later(days=10), SETTINGS).expected < 0.4


def test_needing_help_every_time_does_not_silence_a_grudge() -> None:
    help_me = PLAIN.model_copy(update={"needs_help": True})
    opinions, felt = told((0, INSULT)), []
    for day in range(1, 5):
        felt.append(coloured(help_me, opinions[0], later(days=day), SETTINGS)[1] / soreness(opinions[0], later(days=day), SETTINGS))
        opinions = told((24 * day, help_me), opinions=opinions)
    assert felt[0] == 0
    assert felt == sorted(felt, reverse=True)
    assert felt[-1] < -0.3


def test_an_insult_said_without_a_name_goes_with_the_name_given_after_it() -> None:
    promise = PLAIN.model_copy(update={"waters_within_hours": 12.0})
    opinions = introduced(told((0, INSULT), (0.1, promise), who=None), "Anna", NOON, later(hours=0.2))
    anna, nobody = find(opinions, "Anna"), find(opinions, None)
    assert (len(anna.hurts), len(anna.promises), anna.evidence["words"].bad > 0) == (1, 1, True)
    assert (nobody.hurts, nobody.promises) == ((), ())
    assert introduced(told((0, INSULT), who=None), "Anna", later(hours=1), later(hours=2)) == told((0, INSULT), who=None)


def test_what_moves_to_a_name_keeps_its_age_and_leaves_the_rest_as_it_was() -> None:
    old, talk = NOON - timedelta(days=60), later(hours=1)
    anna = Opinion(name="Anna", kind="person", first=old, last=old, evidence={"words": Evidence(good=4, updated=old)})
    lived = (Experience(time=NOON, aspect="words", good=1, what="was kind"),)
    # Eight good from sixty days ago are four at noon, and one came with this talk
    nameless = Opinion(
        name="someone", kind="person", first=old, last=NOON, evidence={"words": Evidence(good=5, updated=NOON)}, experiences=lived,
    )
    after = introduced((anna, nameless), "Anna", NOON, talk, SETTINGS)
    left = 0.5 ** (1 / 24 / SETTINGS.evidence_half_life_days)
    assert find(after, "Anna").evidence["words"].good == pytest.approx((2 + 1) * left)
    assert find(after, "Anna").evidence["words"].updated == talk
    assert find(after, None).evidence["words"].good == pytest.approx(4 * left)


def test_an_old_experience_takes_only_what_is_left_of_it_away() -> None:
    lived = (Experience(time=NOON, aspect="words", good=1, what="was kind"),)
    now = later(days=60)
    nameless = Opinion(
        name="someone", kind="person", first=NOON, last=now, evidence={"words": Evidence(good=1, updated=now)}, experiences=lived,
    )
    after = introduced((nameless,), "Anna", NOON, now, SETTINGS)
    assert [find(after, who).evidence["words"].good for who in ("Anna", None)] == pytest.approx([0.5, 0.5])


def test_a_plant_that_trusts_no_stranger_can_be_promised_water() -> None:
    promise = Heard(effect=0.5, waters_within_hours=2, listener="test")
    assert coloured(promise, None, NOON, Settings(openness=0))[0] == pytest.approx(0.5)


def test_how_they_see_the_plant_is_a_stance() -> None:
    doubt = Heard(effect=-0.1, regard=-0.6, listener="test")
    scorn = Heard(effect=-0.5, offence=0.5, regard=-0.8, listener="test")
    value = Heard(effect=0.3, regard=0.7, listener="test")
    for heard, expected in ((doubt, "doubts it"), (scorn, "looks down on it"), (value, "values it")):
        opinions = told(*[(24 * day, heard) for day in range(4)])
        assert seems_to(opinions[0], later(days=4), SETTINGS) == expected
    assert seems_to(told((0, KIND))[0], NOON, SETTINGS) == "not clear"


def test_a_hurt_that_was_told_is_not_brought_up_again() -> None:
    opinions = told((0, INSULT))
    assert not says_again(opinions[0], "You called me useless.")
    opinions = told_what_hurt(opinions, "Anna", "It hurt when you called me useless.")
    assert says_again(opinions[0], "You called me useless.")
    assert not says_again(opinions[0], "The sun is out.")
    assert "You have told them so" in " ".join(in_words(opinions[0], later(hours=1), SETTINGS))
    assert not says_again(told((2, INSULT), opinions=opinions)[0], "That hurt.")  # a new one may be told


def test_whoever_was_only_heard_of_is_forgotten_before_a_friend() -> None:
    opinions = told((0, KIND))
    for number in range(80):
        name = f"Guest {chr(97 + number // 26)}{chr(97 + number % 26)}"
        opinions = told((number + 1, gossip(1, name)), who="Ben", opinions=opinions)
    assert find(opinions, "Anna")


def test_gossip_of_an_earlier_version_opens_as_one_testimony() -> None:
    lived = [
        {"time": NOON.isoformat(), "aspect": "hearsay", "good": -0.3, "what": "breaks plants", "teller": "Anna"},
        {"time": NOON.isoformat(), "aspect": "words", "good": 0.6, "what": "praised you", "teller": None},
    ]
    evidence = {name: {"good": 0, "bad": 3, "updated": NOON.isoformat()} for name in ("hearsay", "truth")}
    old = {"name": "Ben", "kind": "person", "first": NOON.isoformat(), "last": NOON.isoformat(), "evidence": evidence, "experiences": lived}
    ben = Opinion.model_validate_json(json.dumps(old))
    assert [(one.teller, round(one.good, 1)) for one in ben.told] == [("Anna", -0.9)]
    assert (list(ben.evidence), len(ben.experiences)) == (["truth"], 1)
    del evidence["hearsay"], lived[0]
    assert len(Opinion.model_validate_json(json.dumps(old)).experiences) == 1  # every experience had a teller, mostly none


def test_events_get_an_opinion_that_leans_the_next_one() -> None:
    opinions: tuple[Opinion, ...] = ()
    event = Event(kind=EventKind.WATERED, time=NOON, facts=(Fact(text="The soil became wetter."),))
    for day in range(10):
        opinions = after_event(opinions, event, 0.6, later(days=day), SETTINGS)
        assert after_event(opinions, event, 0.6, later(days=day, hours=1), SETTINGS) == opinions
    assert stance(opinions[0], later(days=10), SETTINGS) == "likes it"
    assert 0 < lean(opinions, event, later(days=10), SETTINGS) <= SETTINGS.event_lean


def test_what_nobody_confirms_becomes_uncertain_again() -> None:
    anna = find(told(*[(24 * day, KIND) for day in range(10)]), "Anna")
    assert trust_in(anna, later(days=400), SETTINGS).uncertainty > trust_in(anna, later(days=10), SETTINGS).uncertainty


def test_it_forgets_whom_it_met_longest_ago_but_not_who_hurt_it() -> None:
    opinions = told((0, INSULT), who="Foe")
    for number in range(80):
        opinions = told((number, KIND), who=f"Guest {chr(97 + number // 26)}{chr(97 + number % 26)}", opinions=opinions)
    assert len(opinions) == 60
    assert find(opinions, "Foe")


FINE = "Nothing bad has happened between you and them."


def chach(*experiences: tuple[str, float], **more: object) -> Opinion:
    evidence = {aspect: Evidence(good=max(0, size), bad=max(0, -size), updated=NOON) for aspect, size in experiences}
    return Opinion(name="Chach1", kind="person", first=NOON, last=NOON, evidence=evidence, **more)


def test_hardly_knowing_somebody_is_no_reproach() -> None:
    assert in_words(chach(), NOON, SETTINGS) == ("Chach1: you hardly know them.", FINE)
    for good, said in (
        ((("words", 0.2),), "So far they have been friendly."),
        ((("regard", 0.2),), "So far they have taken you seriously."),
        ((("words", 0.2), ("regard", 0.2)), "So far they have been friendly and have taken you seriously."),
    ):
        told_of = in_words(chach(*good), NOON, SETTINGS)
        assert told_of[:2] == ("Chach1: you hardly know them.", f"{FINE} {said}")
        assert "trust" not in " ".join(told_of)


def test_nothing_bad_is_only_said_when_nothing_bad_is_on_record() -> None:
    hurt = Hurt(time=NOON, what="laughed", size=0.3, left=0.001, updated=NOON)
    gossip = Gossip(teller="Ben", time=NOON, good=-0.5, what="is mean")
    regret = Regret(time=NOON, what="said it wrong", size=0.3, left=0.3)
    known = find(told(*[(24 * day, KIND) for day in range(9)]), "Anna")
    for one in (
        chach(("words", -0.1)), chach(("words", 0.2), ("regard", -0.1)), chach(hurts=(hurt,)),
        chach(told=(gossip,)), chach(regrets=(regret,)), known,
    ):
        assert FINE not in " ".join(in_words(one, NOON, SETTINGS))


def test_others_do_not_hear_how_it_went_with_somebody() -> None:
    assert in_words(chach(("words", 0.2)), NOON, SETTINGS, to_others=True) == ("Chach1: you hardly know them.",)


# ---------- small things ----------

BORING = Heard(effect=-0.3, offence=0.3, regard=-0.2, tease=0.5, fun=0.4, gist="called your answer boring", listener="test")
STING = Heard(effect=-0.2, offence=0.3, gist="told you to write that Sam lies", listener="test")


def test_a_tease_is_no_insult_but_a_grave_one_stays_so_with_a_laugh() -> None:
    assert not told((0, taken_lightly(BORING)))[0].hurts
    mean = BORING.model_copy(update={"offence": 0.7})
    assert taken_lightly(mean) == mean
    assert taken_lightly(STING) == STING


def test_a_small_hurt_is_over_in_two_days_and_a_grave_one_is_not() -> None:
    small, grave = told((0, STING))[0], told((0, INSULT))[0]
    assert is_hurt_by(small, later(hours=1), SETTINGS)
    assert not is_hurt_by(small, later(days=2), SETTINGS)
    assert is_hurt_by(grave, later(days=10), SETTINGS)


def test_friendly_and_funny_words_end_a_small_hurt_only() -> None:
    joke = Heard(fun=0.8, listener="test")
    for words in (KIND, joke):
        assert not is_hurt_by(told((0, STING), (1, words))[0], later(hours=2), SETTINGS)
        assert is_hurt_by(told((0, INSULT), (1, words))[0], later(hours=2), SETTINGS)


def test_a_small_hurt_is_not_told_as_a_grudge() -> None:
    lines = " ".join(in_words(told((0, STING))[0], later(hours=14), SETTINGS))
    assert "grudge" not in lines
    assert "no reason to be short" in lines


def sore_after(tease: float, offence: float, *, hours: float = 1, then: Heard | None = None) -> float:
    """How sore it is after one line that teases and offends that much, and perhaps another one."""
    words = Heard(effect=-0.8 * offence, offence=offence, tease=tease, gist="said it", listener="test")
    lines = [(0.0, taken_lightly(words)), *([(0.5, then)] if then else [])]
    return soreness(find(told(*lines), "Anna"), later(hours=hours), SETTINGS)


@pytest.mark.parametrize("then", [None, Heard(fun=0.8, listener="test")])
def test_a_hundredth_more_never_decides_between_soreness_and_none(then: Heard | None) -> None:
    steps = [step / 100 for step in range(101)]
    for hours in (1, 24, 72):
        for fixed in (0.0, 0.25, 0.3, 0.45, 0.5, 0.55, 0.6, 0.7):
            by_offence = [sore_after(fixed, one, hours=hours, then=then) for one in steps]
            by_tease = [sore_after(one, fixed, hours=hours, then=then) for one in steps]
            assert max(abs(a - b) for line in (by_offence, by_tease) for a, b in pairwise(line)) < 0.08


def test_more_offence_hurts_more_and_more_play_hurts_less() -> None:
    for fixed in (0.0, 0.3, 0.6):
        sores = [sore_after(fixed, step / 20) for step in range(21)]
        assert sores == sorted(sores)
    sores = [sore_after(step / 20, 0.5) for step in range(21)]
    assert sores == sorted(sores, reverse=True)
    assert sores[0] > 0.4
    assert sores[-1] < 0.2


def test_jokes_do_not_take_away_a_real_insult() -> None:
    joke = Heard(fun=0.8, effect=0.3, listener="test")
    for offence in (0.5, 0.6, 0.7):
        words = Heard(effect=-0.7, offence=offence, gist="called you useless", listener="test")
        joked = told((0, words), *((place / 60, joke) for place in range(1, 21)))
        left = [soreness(find(one, "Anna"), later(hours=1), SETTINGS) for one in (joked, told((0, words)))]
        assert left[0] > 0.9 * left[1]
    small = Heard(effect=-0.3, offence=0.3, gist="said it is boring", listener="test")
    assert soreness(find(told((0, small), (0.1, joke), (0.2, joke)), "Anna"), later(hours=0.2), SETTINGS) < 0.2


def test_no_step_of_the_listener_decides_between_soreness_that_lasts_and_none() -> None:
    sores = [sore_after(0.0, step / 10, hours=0) for step in range(11)]
    assert sores == sorted(sores)
    assert sores[1] == 0
    assert all(before > 0 for before, after in pairwise(sores) if after >= 0.2)
    assert sores[2] < 0.1


def test_how_much_a_bad_word_counts_against_somebody_does_not_jump_either() -> None:
    bad = [find(told((0, Heard(effect=-step / 100, offence=step / 100, listener="test"))), "Anna") for step in range(1, 101)]
    sizes = [one.evidence["words"].bad for one in bad]
    assert sizes == sorted(sizes)
    assert max(b - a for a, b in pairwise(sizes)) < 0.25


# ---------- what was meant ----------

INSULTED = Heard(effect=-0.6, offence=0.6, regard=-0.4, gist="called you useless", listener="test")


def meaning(intent: str | None, **more: object) -> Heard:
    return as_meant(INSULTED.model_copy(update={"intent": intent, **more}))


def test_an_accident_hurts_less_and_heals_faster() -> None:
    deliberate, careless, accident = (find(told((0, meaning(intent))), "Anna") for intent in ("deliberate", "careless", "accident"))
    for hours in (0, 24, 72):
        sores = [soreness(one, later(hours=hours), SETTINGS) for one in (deliberate, careless, accident)]
        assert sores[0] >= sores[1] > 2 * sores[2] - 0.01
    assert soreness(deliberate, later(hours=72), SETTINGS) > 0.4
    assert soreness(accident, later(hours=72), SETTINGS) < 0.1


def test_without_a_word_on_intent_nothing_changes_and_with_one_nothing_gets_worse() -> None:
    assert meaning(None) == INSULTED
    for intent in ("deliberate", "careless", "accident"):
        words = meaning(intent)
        assert words.offence <= INSULTED.offence
        assert words.effect >= INSULTED.effect


def test_blame_is_for_an_insult_that_was_meant_and_not_for_a_threat() -> None:
    assert blame_of(meaning(None)) is None
    assert blame_of(meaning("deliberate")) == 1
    assert 0 < blame_of(meaning("careless")) < 0.5
    assert blame_of(meaning("accident")) == 0
    assert blame_of(meaning("deliberate", effect=-0.9, offence=0.2)) == 0  # nothing to stand up to
    assert blame_of(Heard(effect=0.5, intent="deliberate", listener="test")) is None


@pytest.mark.parametrize("trouble", ["needs_help", "may_need_help"])
def test_who_needs_help_is_never_blamed(trouble: str) -> None:
    words = meaning("deliberate", **{trouble: True})
    assert blame_of(words) == 0
    assert words.offence < INSULTED.offence


def test_an_honest_apology_makes_the_rest_heal_faster() -> None:
    sorry = Heard(apology=0.9, listener="test")
    plain, half, honest = (
        find(told((0, INSULTED), *([(1, sorry.model_copy(update={"apology": how}))] if how else [])), "Anna") for how in (0, 0.3, 0.9)
    )

    def share_left(one: Opinion) -> float:
        return soreness(one, later(hours=2 + 96), SETTINGS) / soreness(one, later(hours=2), SETTINGS)

    assert share_left(plain) > share_left(half) > share_left(honest)


def test_what_was_an_insult_does_not_frighten_later_either() -> None:
    anna = find(told((0, meaning("deliberate"))), "Anna")
    assert blame_left(anna, later(hours=1), SETTINGS) == pytest.approx(0.5)
    assert blame_left(find(told((0, meaning("accident"))), "Anna"), later(hours=1), SETTINGS) == 0
    assert blame_left(find(told((0, INSULTED)), "Anna"), later(hours=1), SETTINGS) is None
    assert blame_left(None, NOON, SETTINGS) is None
