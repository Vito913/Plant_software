from datetime import datetime

def get_time() -> datetime:
    """Get current time"""
    return datetime.now()

def get_formatted_time() -> str:
    """Get current time in formatted string"""
    return get_time().strftime("%Y-%m-%d %H:%M:%S")

def get_time_of_day() -> str:
    """Get current time of day period"""
    hour = get_time().hour
    if 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon" 
    elif 17 <= hour < 22:
        return "evening"
    elif 22 <= hour < 6:
        return "night"
    return "night"


