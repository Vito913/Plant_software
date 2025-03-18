"""Emotion-related conversion utilities.

This module provides functionality to work with emotions in different formats,
specifically focusing on conversions between Ekman's basic emotions and
the Pleasure-Arousal-Dominance (PAD) model of emotional states.

The module contains predefined PAD values for various emotions based on psychological research,
and functions to convert between different emotion representations.

Constants:
    EMOTION_PAD_VALUES: Dictionary mapping emotion names to their PAD values
    emo_mapping: Dictionary mapping Ekman's basic emotions to PAD values
"""

import math

import numpy as np

from src.used_types import PadValues

EMOTION_PAD_VALUES = {
    "angry": {"pleasure": -0.51, "arousal": 0.59, "dominance": 0.25},
    "disgusted": {"pleasure": -0.40, "arousal": 0.20, "dominance": 0.10},
    "frightened": {"pleasure": -0.64, "arousal": 0.60, "dominance": -0.42},
    "happy": {"pleasure": 0.46, "arousal": 0.20, "dominance": 0.15},
    "sad": {"pleasure": -0.4, "arousal": -0.2, "dominance": -0.5},
    "surprised": {"pleasure": 0.30, "arousal": 0.67, "dominance": 0.25},
    "bored": {"pleasure": -0.65, "arousal": -0.62, "dominance": -0.33},
    "curious": {"pleasure": 0.22, "arousal": 0.62, "dominance": -0.01},
    "dignified": {"pleasure": 0.55, "arousal": 0.22, "dominance": 0.61},
    "elated": {"pleasure": 0.50, "arousal": 0.42, "dominance": 0.23},
    "excited": {"pleasure": 0.76, "arousal": 0.67, "dominance": 0.35},
    "inhibited": {"pleasure": -0.54, "arousal": -0.04, "dominance": -0.41},
    "loved": {"pleasure": 0.87, "arousal": 0.54, "dominance": -0.18},
    "puzzled": {"pleasure": -0.41, "arousal": 0.48, "dominance": -0.33},
    "sleepy": {"pleasure": 0.20, "arousal": -0.70, "dominance": -0.44},
    "unconcerned": {"pleasure": -0.13, "arousal": -0.41, "dominance": 0.08},
    "violent": {"pleasure": -0.50, "arousal": 0.62, "dominance": 0.38},
    "neutral": {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0},
}
emo_mapping: dict[str, list[float]] = {
    "anger": [-0.51, 0.59, 0.25],
    "disgust": [-0.40, 0.20, 0.10],
    "fear": [-0.64, 0.60, -0.42],
    "joy": [0.46, 0.20, 0.15],
    "sadness": [-0.4, -0.2, -0.5],
    "surprise": [0.30, 0.67, 0.25],
}


def ekman_to_pad(emotions: list[dict[str, float | str]]) -> PadValues:
    """Convert a list of Ekman emotions to the Pleasure-Arousal-Dominance (PAD) model.

    This function takes a list of detected Ekman emotions (anger, disgust, fear, happiness, sadness, surprise)
    and maps them to the PAD emotional state model, calculating weighted averages for each PAD dimension.

    Args:
        emotions: List of dictionaries, each containing:
            - "label": String representing the emotion category
            - "score": Float representing the intensity/confidence of the emotion

    Returns:
        PadValues: A named tuple containing pleasure, arousal, and dominance values
        calculated from the weighted mapping of input emotions.
    """
    pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)

    for emotion in emotions:
        label = str(emotion["label"])
        score = float(emotion["score"])
        if label in emo_mapping:
            pad["pleasure"] += emo_mapping[label][0] * score
            pad["arousal"] += emo_mapping[label][1] * score
            pad["dominance"] += emo_mapping[label][2] * score
    return pad


def pad_to_text(pad: PadValues) -> str:
    """Convert PAD (Pleasure-Arousal-Dominance) values to emotion text.

    Args:
        pad: Dictionary containing pleasure, arousal and dominance values
            between -1 and 1

    Returns:
        str: Emotion description with optional intensity qualifier

    """
    pad_vector = np.array([pad["pleasure"], pad["arousal"], pad["dominance"]])

    # Early return for near-neutral state
    if np.all(np.abs(pad_vector) < 0.1):
        return "neutral"

    min_distance = float("inf")
    closest_emotion = "neutral"

    for emotion, values in EMOTION_PAD_VALUES.items():
        emotion_vector = np.array([values["pleasure"], values["arousal"], values["dominance"]])
        distance = np.linalg.norm(pad_vector - emotion_vector)
        if distance < min_distance:
            min_distance = float(distance)
            closest_emotion = emotion

    max_distance = math.sqrt(3)  # Maximum possible distance in 3D space
    intensity_score = math.exp(-4 * min_distance / max_distance)

    if intensity_score >= 0.9:
        intensity = "Very"
    elif intensity_score >= 0.75:
        intensity = "Moderately"
    elif intensity_score >= 0.5:
        intensity = ""
    elif intensity_score >= 0.2:
        intensity = "Slightly"
    else:
        intensity = ""

    # Use string join to combine intensity and emotion if present
    return " ".join(filter(None, [intensity, closest_emotion]))
