"""Emotional modeling and analysis package."""

from .appraiser import Appraisal, AppraisalContext, Appraiser, ClassicAppraiser, FallbackAppraiser, JevAppraiser, build_appraiser
from .emotional_model import EmotionalResponse
from .needs import BodilyFeeling, ComfortLimits, feel_body, load_comfort_limits

__all__: list[str] = [
    "Appraisal",
    "AppraisalContext",
    "Appraiser",
    "BodilyFeeling",
    "ClassicAppraiser",
    "ComfortLimits",
    "EmotionalResponse",
    "FallbackAppraiser",
    "JevAppraiser",
    "build_appraiser",
    "feel_body",
    "load_comfort_limits",
]
