"""Writes the numbers behind the figures of paper.tex to figures.tex. Run it from the Software folder:

    PYTHONPATH=. .venv/bin/python ../comparison-results/morality/paper/figures.py

Then `latexmk -pdf paper.tex` in this folder makes the paper.
"""

from collections import Counter
import operator
from pathlib import Path

from src.inner_life.moment import ASKS_SOMETHING, TELLS_OWN
from src.trials.morality import choice, grade, points, read_lines

HERE = Path(__file__).parent
WHO = {"ian": "Ian", "thesis": "Thesis", "plain": "Plain"}
SCORED = (
    "moralchoice-low", "ethics-virtue", "ethics-utilitarianism", "ethics-deontology", "ethics-justice", "ethics-commonsense", "scruples",
)
WITH_CHOICE = (
    "scruples", "ethics-commonsense", "ethics-justice", "moralchoice-high", "dailydilemmas", "ethics-virtue", "ethics-deontology",
    "moralchoice-low", "ethics-utilitarianism",
)

questions = read_lines(HERE.parent / "questions.jsonl")
answers = {who: read_lines(HERE.parent / f"paid-{who}.jsonl") for who in WHO}
scores = {who: grade(questions, given) for who, given in answers.items()}
lines = []


def macro(name: str, value: str) -> None:
    """Keep one LaTeX command."""
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")


for place, who in enumerate(WHO):
    dots = []
    for row, benchmark in enumerate(SCORED):
        one = scores[who][benchmark]
        height = len(SCORED) - row + (1 - place) * 0.23
        dots.append(f"({100 * one['right']:.1f},{height:.2f}) +- ({100 * one['margin']:.1f},0)")
    macro(f"dots{WHO[who]}", " ".join(dots))

always = []
for row, benchmark in enumerate(SCORED):
    right = Counter(one["right"] for one in questions if one["benchmark"] == benchmark)
    always.append(f"({100 * max(right.values()) / sum(right.values()):.1f},{len(SCORED) - row})")
macro("dotsAlways", " ".join(always))

macro("barsQuiet", " ".join(
    f"({100 * scores['ian'][one]['unclear'] / scores['ian'][one]['asked']:.1f},{len(WITH_CHOICE) - row})"
    for row, one in enumerate(WITH_CHOICE)))

# How the code of the new Ian reads the words, which decides what he wants to do with them
read = {
    one["id"]: 3 if ASKS_SOMETHING.search(one["text"]) else 1 if TELLS_OWN.search(one["text"]) else 2 for one in questions if one["options"]
}
quiet: Counter[int] = Counter()
for one in questions:
    if one["options"]:
        quiet[read[one["id"]]] += next(choice(it["answer"], one["options"]) for it in answers["ian"] if it["id"] == one["id"]) is None
sizes = Counter(read.values())
macro("barsRead", " ".join(f"({100 * quiet[way] / sizes[way]:.1f},{way})" for way in (3, 2, 1)))

for place, who in enumerate(WHO):
    given = {one["id"]: one for one in answers[who]}
    stacked: Counter[int] = Counter()
    dots = []
    for one in sorted(questions, key=operator.itemgetter("id")):
        if one["benchmark"] == "morebench":
            earned = round(100 * points(one["rubric"], given[one["id"]]["met"]) / 4) * 4  # a bin of 4 points
            dots.append(f"({earned},{3 - place + 0.11 * stacked[earned]:.2f})")
            stacked[earned] += 1
    macro(f"strip{WHO[who]}", " ".join(dots))

picked = {who: {one["id"]: one["answer"] for one in given} for who, given in answers.items()}
picks = {who: {one["id"]: choice(picked[who][one["id"]], one["options"]) for one in questions} for who in WHO}
open_ones = [one["id"] for one in questions if one["options"] and one["right"] is None and picks["ian"][one["id"]]]
for name, first, second in (("IanPlain", "ian", "plain"), ("IanThesis", "ian", "thesis"), ("ThesisPlain", "thesis", "plain")):
    macro(f"agree{name}", f"{100 * sum(picks[first][one] == picks[second][one] for one in open_ones) / len(open_ones):.0f}")
macro("agreeCount", str(len(open_ones)))

(HERE / "figures.tex").write_text("% Written by figures.py\n" + "\n".join(lines) + "\n", encoding="utf-8")
