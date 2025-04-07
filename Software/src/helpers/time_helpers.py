"""Used to manage time in the system."""

from datetime import datetime

_current_time_override: datetime | None = None
_override_start_real_time: datetime | None = None


def set_current_time(new_time: datetime) -> None:
    """Override the current time and mark the reference real time.

    Instead of updating the override time at every call, we keep a fixed
    simulated base (new_time) and record when it was set. The effective
    simulated time is then computed by adding the elapsed real time.
    """
    global _current_time_override, _override_start_real_time
    _current_time_override = new_time
    _override_start_real_time = datetime.now()


def get_time() -> datetime:
    """Return the effective time based on the override, if set.

    Computes simulated time as:
      simulated_time = _current_time_override + (now - _override_start_real_time)
    If no override is set, returns the real current time.
    """
    if _current_time_override is None or _override_start_real_time is None:
        return datetime.now()
    return _current_time_override + (datetime.now() - _override_start_real_time)


def reset_time_override() -> None:
    """Reset the current time override so that real time is used."""
    global _current_time_override, _override_start_real_time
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
