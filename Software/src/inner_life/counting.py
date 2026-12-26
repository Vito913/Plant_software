"""Numbers in words, because the plant may not say digits and repeats what it is told."""

import re
from typing import Final

SMALL: Final = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
TENS: Final = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def in_letters(number: int) -> str:
    """Say a whole number from 0 in words; from a hundred on roughly."""
    if number >= 100:
        return "more than a hundred"
    if number < 20:
        return SMALL[max(0, number)]
    tens, rest = divmod(number, 10)
    return f"{TENS[tens]}{f'-{SMALL[rest]}' if rest else ''}"


def without_digits(text: str) -> str:
    """Put every whole number of a text in words: "about 3 days ago" becomes "about three days ago"."""
    return re.sub(r"\d+", lambda found: in_letters(int(found[0])), text)
