"""Used to manage time in the system."""

from datetime import datetime

_current_time_override: datetime | None = None
_last_time_check: datetime | None = None


def set_current_time(new_time: datetime) -> None:
    """Override the current time (e.g. for tests or experiments).

    Also tracks the last time update for consistency checks.
    """
    global _current_time_override, _last_time_check
    _current_time_override = new_time
    _last_time_check = datetime.now()


def get_time() -> datetime:
    """Return the overridden time if set; otherwise return the real current time.

    If using overridden time, applies time delta since last check.
    """
    global _current_time_override, _last_time_check

    if not _current_time_override:
        return datetime.now()

    if _last_time_check:
        # Calculate elapsed time since last check
        now = datetime.now()
        elapsed = now - _last_time_check
        _last_time_check = now
        # Add elapsed time to the override time
        _current_time_override += elapsed

    return _current_time_override


def reset_time_override() -> None:
    """Reset the current time override so that real time is used."""
    global _current_time_override, _last_time_check
    _current_time_override = None
    _last_time_check = None


def get_formatted_time() -> str:
    """Return a formatted representation of the current time."""
    return get_time().strftime("%H:%M:%S")


def get_time_of_day() -> str:
    """Return a descriptor for the current time period."""
    hour = get_time().hour
    if 6 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"
