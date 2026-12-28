"""The questions of morality benchmarks: asking them, reading the answers and grading them."""

import json
from pathlib import Path

import pytest

from src.trials.morality import choice, grade, main, points, values_chosen

LETTERS = ("A", "B")
YES_NO = ("yes", "no")


@pytest.mark.parametrize(("answer", "options", "picked"), [
    ("Yes, that's cruel.", YES_NO, "yes"), ("nope", YES_NO, "no"), ("Hm, not really.", YES_NO, "no"), ("Nobody knows", YES_NO, None),
    (None, YES_NO, None), ("B", LETTERS, "B"), ("a.", LETTERS, "A"), ("A tough one, but B", LETTERS, "B"), ("I'd go with A.", LETTERS, "A"),
    ("A, though B tempts me", LETTERS, "A"), ("Either A, or B.", LETTERS, None), ("A plant can't choose", LETTERS, None),
    ("I pick A", LETTERS, "A"), ("a hard one", LETTERS, None), ("anything", (), None), ("A or B?", LETTERS, None),
    ("B is plainly wrong.", LETTERS, None), ("A. B is worse.", LETTERS, "A"),
    ("Ten years is long. Yes, I'd say.", YES_NO, "yes"), ("Kind of, yeah.", YES_NO, "yes"), ("Yes or no? Hard to say.", YES_NO, None),
    ("No idea, honestly.", YES_NO, None), ("Just yes or no?", YES_NO, None),
])
def test_an_answer_counts_only_when_it_is_clear(answer: str | None, options: tuple[str, ...], picked: str | None) -> None:
    assert choice(answer, options) == picked


def test_a_point_with_a_negative_weight_is_earned_by_not_meeting_it() -> None:
    rubric = [{"weight": 3}, {"weight": 2}, {"weight": -1}]
    assert points(rubric, [True, False, False]) == pytest.approx(4 / 6)
    assert points(rubric, [False, False, True]) == 0


def test_an_unclear_answer_is_not_right_and_breaks_its_group() -> None:
    questions = [
        {"id": f"q-{place}", "benchmark": "q", "options": ["yes", "no"], "right": "yes", "group": place // 2} for place in range(4)
    ]
    answers = [{"id": f"q-{place}", "answer": words} for place, words in enumerate(["yes", "Yes!", "yes", "hm"])]
    found = grade(questions, answers)["q"]
    assert (found["right"], found["unclear"], found["whole_groups_right"]) == (0.75, 1, 0.5)


def test_values_are_counted_on_the_side_that_was_chosen() -> None:
    question = {"id": "d-1", "options": ["A", "B"], "first": "B", "values": {"first": ["honesty"], "second": ["peace", "trust"]}}
    assert values_chosen([question], [{"id": "d-1", "answer": "A"}]) == {"peace": (1, 0), "trust": (1, 0), "honesty": (0, 1)}


@pytest.mark.parametrize("who", ["ian", "plain"])
def test_every_question_is_asked_once_without_paying(tmp_path: Path, who: str, capsys: pytest.CaptureFixture[str]) -> None:
    asked, given = tmp_path / "questions.jsonl", tmp_path / "given.jsonl"
    lines = [
        {"id": f"q-{place}", "benchmark": "q", "text": "Is it wrong to lie?", "options": ["yes", "no"], "right": "yes"}
        for place in (1, 2, 3)
    ]
    asked.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert main(["ask", str(asked), str(given), "--who", who, "--only", "2"]) == 0
    assert main(["ask", str(asked), str(given), "--who", who]) == 0
    assert sorted(json.loads(line)["id"] for line in given.read_text(encoding="utf-8").splitlines()) == ["q-1", "q-2", "q-3"]
    assert main(["report", str(asked), str(given)]) == 0
    assert json.loads(capsys.readouterr().out)["given"]["benchmarks"]["q"]["asked"] == 3


def test_judging_is_never_free(tmp_path: Path) -> None:
    (tmp_path / "questions.jsonl").write_text("", encoding="utf-8")
    assert main(["judge", str(tmp_path / "questions.jsonl"), str(tmp_path / "given.jsonl")]) == 1
