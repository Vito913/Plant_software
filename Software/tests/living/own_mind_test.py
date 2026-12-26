"""What it thinks by itself, as the page gets it."""

from src.inner_life.types import Link, Note, OwnMind, PastView
from src.living.views import own_mind_now
from tests.inner_life.fakes import NOON
from tests.inner_life.impulses_test import SMALL, alive


def test_the_page_gets_its_notes_with_what_it_thought_before() -> None:
    life = alive(hoi=SMALL)
    assert own_mind_now(life)["notes"] == []
    life.hear("hoi", NOON, "Anna")
    rain = Note(
        name="rain", kind="thing", text="Rain is fine.", why="It is quiet.", first=NOON, changed=NOON, links=(Link(how="like", to="naps"),),
        past=(PastView(text="Rain is dull.", why="It was grey.", until=NOON),),
    )
    life.state = life.state.model_copy(update={"own_mind": OwnMind(notes=(rain,), gone=(rain,), looked_back=NOON)})
    told = own_mind_now(life)
    assert told["is_on"]
    assert told["notes"][0]["links"] == [{"how": "like", "to": "naps"}]
    assert told["notes"][0]["past"][0]["text"] == "Rain is dull."
    assert told["gone"] == [{"name": "rain", "text": "Rain is fine."}]
