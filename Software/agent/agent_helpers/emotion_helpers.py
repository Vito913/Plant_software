from used_types import PadValues 
import math

def ekman_to_pad(emotions: list[dict[str, float | str]]) -> PadValues:
    emo_mapping: dict[str, list[float]] = {
        "anger": [-0.51, 0.59, 0.25],
        "disgust": [-0.40, 0.20, 0.10],
        "fear": [-0.64, 0.60, -0.42],
        "joy": [0.46, 0.20, 0.15],
        "sadness": [-0.4, -0.2, -0.5],
        "surprise": [0.30, 0.67, 0.25],
    }

    pad = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
    for emotion in emotions:
        label = emotion["label"]
        score = float(emotion["score"])
        if label in emo_mapping:
            pad["pleasure"] += emo_mapping[label][0] * score
            pad["arousal"] += emo_mapping[label][1] * score
            pad["dominance"] += emo_mapping[label][2] * score
    return pad

def pad_to_text(pad: PadValues) -> str:

    # Predefined emotions with their PAD values
    emotions = {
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


    max_distance = math.sqrt(12)  # Maximum possible distance in PAD space
    min_distance = float('inf')
    closest_emotion = "Neutral"

    for emotion, values in emotions.items():
        distance = math.sqrt(
            (pad["pleasure"] - values["pleasure"]) ** 2 +
            (pad["arousal"] - values["arousal"]) ** 2 +
            (pad["dominance"] - values["dominance"]) ** 2
        )
        if distance < min_distance:
            min_distance = distance
            closest_emotion = emotion

    # Determine intensity
    intensity_score = 1 - (min_distance / max_distance)
    if intensity_score >= 0.85:
        intensity = "Very"
    elif intensity_score >= 0.5:
        intensity = "Moderately"
    elif intensity_score >= 0.25:
        intensity = "Slightly"
    else:
        intensity = ""

    if intensity:
        return f"{intensity} {closest_emotion}"
    else:
        return closest_emotion