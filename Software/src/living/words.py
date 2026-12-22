"""Words from outside, made fit to keep and to show."""


def one_line(text: str, longest: int) -> str:
    """Return a text on one line, without letters that cannot be seen, such as joiners and control codes, and cut when it is long."""
    line = " ".join("".join(letter for letter in text if letter.isprintable() or letter.isspace()).split())
    return line if len(line) <= longest else f"{line[:longest].rstrip()}…"
