from used_types import PadValues 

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
    import math

    # Predefined emotions with their PAD values
    emotions = {
        "Angry": {"pleasure": -0.51, "arousal": 0.59, "dominance": 0.25},
        "Bored": {"pleasure": -0.65, "arousal": -0.62, "dominance": -0.33},
        "Curious": {"pleasure": 0.22, "arousal": 0.62, "dominance": -0.01},
        "Dignified": {"pleasure": 0.55, "arousal": 0.22, "dominance": 0.61},
        "Elated": {"pleasure": 0.50, "arousal": 0.42, "dominance": 0.23},
        "Hungry": {"pleasure": -0.44, "arousal": 0.14, "dominance": -0.21},
        "Inhibited": {"pleasure": -0.54, "arousal": -0.04, "dominance": -0.41},
        "Loved": {"pleasure": 0.87, "arousal": 0.54, "dominance": -0.18},
        "Puzzled": {"pleasure": -0.41, "arousal": 0.48, "dominance": -0.33},
        "Sleepy": {"pleasure": 0.20, "arousal": -0.70, "dominance": -0.44},
        "Unconcerned": {"pleasure": -0.13, "arousal": -0.41, "dominance": 0.08},
        "Violent": {"pleasure": -0.50, "arousal": 0.62, "dominance": 0.38},
        # Add more emotions as needed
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
    if intensity_score >= 0.75:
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