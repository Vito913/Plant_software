from datetime import datetime

def get_time() -> datetime:
    """Get current time"""
    return datetime.now()

def get_time_of_day() -> str:
    """Get current time of day period"""
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon" 
    elif 17 <= hour < 22:
        return "evening"
    return "night"

def check_if_night() -> bool:
    """Check if it's nighttime"""
    hour = datetime.now().hour
    return hour < 5 or hour >= 22