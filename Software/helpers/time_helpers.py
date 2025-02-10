from datetime import datetime

_current_time_override: datetime | None = None

def set_current_time(new_time: datetime) -> None:
    """Override the current time (e.g. for tests or experiments)."""
    global _current_time_override
    _current_time_override = new_time

def get_time() -> datetime:
    """Return the overridden time if set; otherwise return the real current time."""
    if _current_time_override is not None:
        return _current_time_override
    return datetime.now()

def reset_time_override() -> None:
    """Reset the current time override so that real time is used."""
    global _current_time_override
    _current_time_override = None

def get_formatted_time() -> str:
    """Return a formatted representation of the current time."""
    return get_time().strftime("%H:%M:%S")

def get_time_of_day() -> str:
    """Return a descriptor for the current time period."""
    hour = get_time().hour
    if 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon"
    elif 17 <= hour < 22:
        return "evening"
    else:
        return "night"

