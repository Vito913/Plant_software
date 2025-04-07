"""Used to manage time in the system."""

import datetime as dt

_current_time_override: dt.datetime | None = None
_override_start_real_time: dt.datetime | None = None


def set_current_time(new_time: dt.datetime) -> None:
    """Override the current time and mark the reference real time.

    Instead of updating the override time at every call, we keep a fixed
    simulated base (new_time) and record when it was set. The effective
    simulated time is then computed by adding the elapsed real time.

    Args:
        new_time: The datetime to use as the base for simulated time
    """
    global _current_time_override, _override_start_real_time

    # Ensure the override time is timezone-aware
    if new_time.tzinfo is None:
        new_time = new_time.replace(tzinfo=dt.UTC)

    _current_time_override = new_time
    # Ensure the start real time is timezone-aware
    _override_start_real_time = dt.datetime.now(tz=dt.UTC)


def get_time() -> dt.datetime:
    """Return the effective time based on the override, if set.

    Computes simulated time as:
      simulated_time = _current_time_override + (now - _override_start_real_time)
    If no override is set, returns the real current time.

    Returns:
        datetime: The current time (real or simulated), always timezone-aware
    """
    if _current_time_override is None or _override_start_real_time is None:
        return dt.datetime.now(tz=dt.UTC)

    # Both datetimes are now timezone-aware
    now = dt.datetime.now(tz=dt.UTC)
    elapsed = now - _override_start_real_time
    return _current_time_override + elapsed


def reset_time_override() -> None:
    """Reset the current time override so that real time is used."""
    global _current_time_override, _override_start_real_time
    _current_time_override = None
    _override_start_real_time = None


def get_formatted_time() -> str:
    """Return a formatted representation of the current time.

    Returns:
        str: Time formatted as HH:MM:SS
    """
    return get_time().strftime("%H:%M:%S")


def get_time_of_day() -> str:
    """Return a descriptor for the current time period.

    Returns:
        str: Description of the current time of day (morning, afternoon, evening, or night)
    """
    hour = get_time().hour
    if 6 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def ensure_timezone_aware(time: dt.datetime) -> dt.datetime:
    """Ensure a datetime object has timezone information.

    Args:
        time: The datetime object to check

    Returns:
        datetime: The original datetime if timezone-aware, or a timezone-aware version if not
    """
    if time.tzinfo is None:
        return time.replace(tzinfo=dt.UTC)
    return time
