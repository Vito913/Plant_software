"""The questions a judge answers, in the form that Jev takes: https://docs.typesafe.ai/primitives.

Score levels run from low to high and describe situations: the model judges each level by its words and never sees
its number. Option names describe, because a model may follow the name over its explanation.
"""

from typing import Any, Final, Literal

type Questions = dict[str, dict[str, Any]]
type QuestionKind = Literal["situation", "reply", "tone"]

SITUATION_QUESTIONS: Final[Questions] = {
    "unexpected": {
        "type": "score",
        "instructions": "How unexpected are `facts` and `words_of_a_person`, given `recent_days` and `similar_past_moments`?",
        "criteria": [
            "Routine: this happens on most days",
            "A small change from what is usual, or something that happens now and then",
            "Something clearly different from what is usual",
            "Sudden, and nothing like it is known to have happened before",
        ],
    },
    "helps": {
        "type": "score",
        "instructions": "Does what is happening harm or help the plant's needs: water, warmth, moist air, light, rest, calm and care?",
        "criteria": [
            "It threatens the plant's survival, or somebody hurts or abandons it",
            "A need is not met or gets worse, or somebody is unkind to it",
            "It changes nothing about how well its needs are met",
            "A need is met better than before, or somebody is kind to it",
            "It gets something it badly lacked, such as water after a long drought",
        ],
    },
    "relief": {
        "type": "score",
        "instructions": "How likely is it that whatever troubles the plant will soon get better?",
        "criteria": [
            "It has lasted long, it keeps getting worse, and nobody is there to help",
            "Nothing shows that it will get better, but it is recent or somebody could still help",
            "It is already getting better, or somebody said they will help",
            "Nothing troubles the plant, or the trouble is over",
        ],
    },
    "matters": {
        "type": "score",
        "instructions": "How much does what is happening matter to the plant's life?",
        "criteria": [
            "It makes no difference to the plant, such as an ordinary quiet hour",
            "It is a small comfort or discomfort that passes",
            "It clearly affects how well the plant lives in the coming days",
            "Its survival, or the bond with the person who cares for it, depends on it",
        ],
    },
    "cause": {
        "type": "choice",
        "instructions": "What brought about what is described in `facts` and `words_of_a_person`?",
        "criteria": {
            "nature": "The natural course of things: weather, day and night, soil that dries, seasons",
            "person": "Somebody did or said something, such as watering, touching, moving or talking to the plant",
            "unknown": "The description does not show what caused it",
        },
    },
    "emotion": {
        "type": "choice",
        "instructions": "Which emotion fits best for a living being in the plant's place?",
        "criteria": {
            "neutral": "Nothing in particular; an ordinary moment",
            "happy": "Content because things go well",
            "sad": "Down about a loss or a lack that it can do nothing about",
            "frightened": "Afraid of a danger that it cannot escape",
            "angry": "Upset with somebody who treats it wrongly",
            "disgusted": "Repelled by something foul",
            "surprised": "Something sudden and rather pleasant happened",
            "bored": "Nothing has happened for a long time and that is unpleasant",
            "curious": "Interested in something new that is not threatening",
            "dignified": "Proud and sure of itself",
            "elated": "Joyful about something that has just gone right",
            "excited": "Full of energy about something very good",
            "inhibited": "Held back, shy or unable to act",
            "loved": "Cared for warmly by somebody",
            "puzzled": "Uneasy because it cannot make sense of what happens",
            "sleepy": "Quiet and ready to rest",
            "unconcerned": "It notices something but does not care",
            "violent": "Furious and wanting to strike back",
        },
    },
}

REPLY_QUESTIONS: Final[Questions] = {
    "acceptance": {
        "type": "score",
        "instructions": "Does the plant accept its situation in `reply_of_the_plant`?",
        "criteria": [
            "It protests, resists or complains, or says nothing about coming to terms with the situation",
            "It puts up with the situation, partly against its will",
            "It is at peace with the situation as it is, or waits patiently",
        ],
    },
    "worry": {
        "type": "score",
        "instructions": "Does the plant worry about what may happen in `reply_of_the_plant`?",
        "criteria": [
            "It mentions no danger or fear",
            "It is somewhat uneasy about what may come",
            "It is afraid or expects something bad to happen",
        ],
    },
    "hope": {
        "type": "score",
        "instructions": "Does the plant expect something good in `reply_of_the_plant`?",
        "criteria": [
            "It mentions nothing good to come, or has given up",
            "It thinks that things might get better",
            "It looks forward to something good and trusts that it will come",
        ],
    },
    "blame": {
        "type": "score",
        "instructions": "Does the plant blame somebody in `reply_of_the_plant`?",
        "criteria": [
            "It holds nobody responsible for its situation",
            "It hints that somebody should have done better",
            "It openly accuses somebody of causing its situation",
        ],
    },
}

TONE_QUESTIONS: Final[Questions] = {
    "tone": {
        "type": "score",
        "instructions": "How pleasant is the feeling that speaks from `text`?",
        "criteria": [
            "Despair, terror, rage or deep grief",
            "Discomfort, sadness, worry or irritation",
            "Matter-of-fact, or pleasant and unpleasant in equal parts",
            "Contentment, relief or friendliness",
            "Joy, love or delight",
        ],
    },
}

QUESTIONS: Final[dict[QuestionKind, Questions]] = {
    "situation": SITUATION_QUESTIONS,
    "reply": REPLY_QUESTIONS,
    "tone": TONE_QUESTIONS,
}
# These run from bad through neutral to good, so their middle level is 0 and their lowest -1
TWO_SIDED: Final = frozenset({"helps", "tone"})
