"""Judges answer fixed, typed questions about a situation, a reply or the tone of a text.

They never write text and never decide the feeling. Every judge raises ServiceError when it cannot answer.
"""

from .fallback import FallbackJudge
from .given import judge_input
from .jev import JevJudge, load_jev_key
from .recording import RecordedJudge, RecordingJudge
from .rules import RulesJudge
from .wording import WordingJudge

__all__ = [
    "FallbackJudge",
    "JevJudge",
    "RecordedJudge",
    "RecordingJudge",
    "RulesJudge",
    "WordingJudge",
    "judge_input",
    "load_jev_key",
]
