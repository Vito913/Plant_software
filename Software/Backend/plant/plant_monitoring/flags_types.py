from typing import TypedDict

class Flags(TypedDict, total=False):
    """
    A TypedDict class representing a collection of flags.
    Attributes:
        flag (list[str]): A list of string flags.
        message (Optional[str]): An optional message.
    """
    flag: list[str]
    message: str | None
