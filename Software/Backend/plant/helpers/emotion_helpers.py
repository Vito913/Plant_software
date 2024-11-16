from agent.agent_types import PadValues 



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
        label:str = str(object=emotion["label"])
        score = float(emotion["score"])
        if label in emo_mapping:
            pad["pleasure"] += emo_mapping[label][0] * score
            pad["arousal"] += emo_mapping[label][1] * score
            pad["dominance"] += emo_mapping[label][2] * score
    return pad

def pad_to_text(pad: PadValues) -> str:
    pleasure = pad["pleasure"]
    arousal = pad["arousal"]
    dominance = pad["dominance"]

    pleasure_text = "pleasant" if pleasure > 0 else "unpleasant"
    arousal_text = "aroused" if arousal > 0 else "calm"
    dominance_text = "dominant" if dominance > 0 else "submissive"

    return f"{pleasure_text}, {arousal_text}, and {dominance_text}"