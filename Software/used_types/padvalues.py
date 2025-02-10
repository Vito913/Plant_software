from typing import TypedDict

class PadValues(TypedDict):
    """
    PadValues is a TypedDict that represents the PAD (Pleasure-Arousal-Dominance) values.
    Attributes:

        pleasure (float): The pleasure value, typically ranging from -1.0 to 1.0.
        arousal (float): The arousal value, typically ranging from -1.0 to 1.0.
        dominance (float): The dominance value, typically ranging from -1.0 to 1.0.
    """
    pleasure: float
    arousal: float
    dominance: float
