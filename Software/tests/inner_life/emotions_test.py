"""Words for a feeling: the degree says how strong it is, on one scale for every name."""

import pytest

from src.inner_life.emotions import EMOTIONS, MILD, describe
from src.inner_life.types import NEUTRAL, Pad
from tests.inner_life.fakes import AFRAID, HAPPY

NAMES = [name for name in EMOTIONS if name != "neutral"]


def of_size(name: str, size: float) -> Pad:
    """The feeling that points at a name and is that strong, as far as it fits."""
    return NEUTRAL.towards(EMOTIONS[name], size / EMOTIONS[name].size) if size <= EMOTIONS[name].size else Pad.clipped(
        *(value * size / EMOTIONS[name].size for value in EMOTIONS[name].values),
    )


@pytest.mark.parametrize("name", NAMES)
def test_every_name_can_be_slight_and_none_is_strong_for_a_middling_feeling(name: str) -> None:
    assert describe(of_size(name, MILD + 0.01)) == f"slightly {name}"
    assert describe(of_size(name, 0.7)) == f"clearly {name}"
    assert describe(of_size(name, 0.95)) == f"strongly {name}"


def test_a_stronger_feeling_never_gets_a_weaker_word() -> None:
    degrees = ("slightly", "clearly", "strongly")
    for direction in (AFRAID, HAPPY):
        found = [describe(Pad.clipped(*(value * step / 100 / direction.size for value in direction.values))).split()[0]
                 for step in range(46, 100)]
        assert [degrees.index(one) for one in found] == sorted(degrees.index(one) for one in found)
        assert set(found) == set(degrees)
