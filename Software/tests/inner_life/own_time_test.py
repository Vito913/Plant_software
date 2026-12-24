"""The plant's own time, and how opinions join a moment."""

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inner_life.config import Comfort, Settings, Switches
from src.inner_life.judges import RulesJudge
from src.inner_life.listening import ModelListener
from src.inner_life.moment import Life
from src.inner_life.opinions import find, is_hurt_by, trust_in
from src.inner_life.ports import ServiceError
from src.inner_life.store import SqliteStore
from tests.inner_life.fakes import NOON, FakeMind, FakeModel, FakeStore, FakeWorld, WordEmbedder, make_reading


def make_life(store: object = None, model: object = None, **options: object) -> Life:
    store = store or FakeStore([make_reading()])
    return Life(
        store,
        judge=RulesJudge(),
        model=model or FakeModel("Hm."),
        embedder=WordEmbedder(),
        comfort=Comfort.from_plant_config(),
        switches=Switches(judge="rules", **options),
    )


def act(action: str, **given: object) -> dict[str, object]:
    return {"action": action, **given}


def turn_of(life: Life, *acts: dict[str, object], minutes: float = 0, may_go_on: Callable[[], bool] = lambda: True) -> tuple:
    mind, world = FakeMind(*acts), FakeWorld()
    return life.own_turn(NOON + timedelta(minutes=minutes), mind=mind, world=world, may_go_on=may_go_on), mind, world


def test_it_does_several_things_and_decides_itself_when_to_wake() -> None:
    life = make_life()
    turn, mind, world = turn_of(
        life,
        act("look"),
        act("write", text="The light is kind."),
        act("use", to="Lamp", text="ON"),
        act("sleep", minutes=2, text="to see the lamp"),
    )
    assert [one.action for one in turn.acts] == ["look", "write", "use", "sleep"]
    assert all(one.is_done for one in turn.acts)
    assert world.lamp == "on"
    assert life.state.wakes_at == NOON + timedelta(minutes=2)
    assert life.state.wakes_because == "to see the lamp"
    assert life.state.diary[-1].text == "The light is kind."
    assert "The lamp is on." in mind.prompts[-1][1]  # it is told what came of it


def test_a_person_wakes_it_two_minutes_later() -> None:
    life = make_life()
    life.hear("hello", NOON)
    assert life.state.wakes_at == NOON + timedelta(minutes=2)


def test_it_stops_when_somebody_comes_and_after_enough_acts() -> None:
    called = iter([True, False])
    turn, *_ = turn_of(make_life(), act("look"), may_go_on=lambda: next(called))
    assert len(turn.acts) == 2
    turn, *_ = turn_of(make_life(), act("look"))
    assert len(turn.acts) == Settings().acts_most
    assert turn.wakes_at == NOON + timedelta(minutes=1)


def test_it_reaches_out_but_does_not_nag() -> None:
    life = make_life()
    turn, *_ = turn_of(life, *[act("say", text="Is anybody there?")] * 3, act("sleep"))
    assert [one.is_done for one in turn.acts] == [True, True, False, True]
    life.hear("yes", NOON + timedelta(minutes=5))
    turn, *_ = turn_of(life, act("say", text="Good."), act("sleep"), minutes=6)
    assert turn.acts[0].is_done
    assert life.state.talk[-1].text == "Good."


def test_it_does_not_wake_people_at_night() -> None:
    turn, *_ = turn_of(make_life(), act("say", text="Hello?"), act("sleep"), minutes=14 * 60)
    assert "night" in turn.acts[0].result


@pytest.mark.parametrize(
    "wish",
    [act("use", to="oven", text="on"), act("use", to="lamp", text="purple"), act("think_of"), act("make_up_mind", to="Zed", text="no")],
)
def test_what_is_not_possible_changes_nothing(wish: dict) -> None:
    life = make_life()
    turn, _, world = turn_of(life, wish, act("sleep"))
    assert not turn.acts[0].is_done
    assert world.lamp == "off"
    assert not life.state.opinions


def test_a_model_that_fails_leaves_the_life_as_it_was() -> None:
    life, mind = make_life(), FakeMind(act("sleep"))
    mind.broken = True
    with pytest.raises(ServiceError):
        life.own_turn(NOON, mind=mind, world=FakeWorld())
    assert not life.store.saved_turns


def test_turns_and_opinions_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "life.db"
    with SqliteStore(path, "fern") as store:
        store.add_reading(make_reading())
        life = make_life(store)
        life.hear("You are a stupid useless weed", NOON, "Anna")
        turn, *_ = turn_of(life, act("make_up_mind", to="anna", text="I will wait and see."), act("sleep", minutes=45), minutes=2)
        state = life.state
    with SqliteStore(path, "fern") as store:
        assert store.turns(5) == [turn]
        assert store.load_state() == state
        anna = find(store.load_state().opinions, "Anna")
        assert anna.view == "I will wait and see."


def test_an_insult_is_held_against_the_one_who_said_it() -> None:
    model = FakeModel("Hm.")
    life = make_life(model=model)
    life.hear("You are a stupid useless weed", NOON, "Anna")
    later = NOON + timedelta(days=2)
    life.store.readings.append(make_reading(time=later))
    from_anna = life.hear("hello", later, "Anna")
    from_ben = life.hear("hello", later + timedelta(hours=2), "Ben")
    assert any("still hurts" in reason for reason in from_anna.reasons)
    assert from_anna.judgement.helps < from_ben.judgement.helps
    assert not any("still hurts" in reason for reason in from_ben.reasons)
    anna, ben = (find(life.state.opinions, name) for name in ("Anna", "Ben"))
    assert is_hurt_by(anna, later, life.settings)
    assert trust_in(anna, later, life.settings).expected < trust_in(ben, later, life.settings).expected
    assert any("grudge against Anna" in text for text in from_anna.opinion)


def test_when_hurt_it_may_stay_silent_but_not_to_an_apology() -> None:
    life = make_life(model=FakeModel("(silence)"))
    insulted = life.hear("You are a stupid useless weed", NOON, "Anna")
    assert insulted.reply.text is None
    assert "chose not to answer" in insulted.reply.reason
    prompts = life._model.prompts
    life.hear("I am sorry", NOON + timedelta(minutes=1), "Anna")
    assert "(silence)" not in prompts[-1][0]


def test_a_name_given_in_the_words_counts_for_that_message_only() -> None:
    life = make_life()
    assert life.hear("hi, my name is Anna", NOON).situation.event.who == "Anna"
    assert life.state.talk[-1].who == "Anna"
    assert find(life.state.opinions, "Anna")
    assert life.hear("how are you", NOON + timedelta(minutes=1)).situation.event.who is None


def test_without_opinions_everybody_is_new() -> None:
    life = make_life(opinions=False)
    moment = life.hear("You are a stupid useless weed", NOON, "Anna")
    assert (moment.heard, moment.opinion, life.state.opinions) == (None, (), ())


def test_words_stay_with_the_one_who_said_them() -> None:
    mind = FakeMind(act("sleep"))
    life = make_life()
    life.hear("You are a stupid useless weed, my name is Anna", NOON)
    life.hear("hello there", NOON + timedelta(minutes=1), "Ben")
    life.own_turn(NOON + timedelta(minutes=3), mind=mind, world=FakeWorld())
    told = mind.prompts[0][1]
    assert 'Anna, to you: "You are a stupid' in told
    assert 'Ben, to you: "hello there"' in told
    listener = ModelListener(mind)
    listener.listen("and now?", life.state.talk, "Ben")
    assert 'Anna, to the plant: "You are a stupid' in mind.prompts[1][1]


def turn_in_channel(*acts: dict[str, object]) -> tuple:
    """Let it act where there is a group; return the turn, what it showed and what it asked."""
    life, shown, asked = make_life(), [], []
    group = SimpleNamespace(
        said=tuple, emoji=tuple, why_no_question=lambda: None, show=shown.append, ask=lambda *question: asked.append(question),
    )
    life.hear("hello there", NOON, "chach1")
    turn = life.own_turn(NOON + timedelta(minutes=5), mind=FakeMind(*acts, act("sleep")), world=FakeWorld(), group=group)
    return turn, shown, asked


def test_a_name_with_a_digit_may_be_said_shown_and_asked_about() -> None:
    turn, shown, asked = turn_in_channel(
        act("say", to="chach1", text="What was that song, Chach1?"),
        act("show", text="listening to chach1"),
        act("poll", text="Who sings best? | chach1 | nobody"),
    )
    assert [one.result for one in turn.acts if not one.is_done] == []
    assert shown == ["listening to chach1"]
    assert asked == [("Who sings best?", ("chach1", "nobody"))]


def test_a_measurement_beside_a_name_is_still_not_said() -> None:
    turn, shown, asked = turn_in_channel(
        act("say", to="chach1", text="chach1, it is 38% here."),
        act("show", text="chach1 at 20 degrees"),
        act("poll", text="How dry is it? | 38% | chach1"),
    )
    assert [one.is_done for one in turn.acts] == [False, False, False, True]
    assert all("number" in one.result for one in turn.acts[:3])
    assert not shown
    assert not asked
