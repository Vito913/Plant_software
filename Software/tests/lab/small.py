"""Three days instead of nine: two pasts and the same last day, so that whole studies fit in a test."""

from pathlib import Path

SAME = """
start: 2026-04-13 00:00
days: 3
step_minutes: 20
character: held
room: {lamp: {on: "17:30", off: "20:30", lux: 900}}
test_day: {from: day 3 00:00, soil_moisture: 12, temperature: 20.2, humidity: 52, light_share: 0.06}
"""
GOOD = """
name: two_pasts_good
purpose: good
plant: {soil_moisture: 40, temperature: 20, humidity: 52, light_share: 0.06}
touches: [{at: day 3 12:30, times: 2}]
caretaker: {water: [{at: day 1 10:00, ml: 100}, {at: day 3 15:00, ml: 200}]}
chat: [{at: day 2 23:30, text: "Sleep well, lovely plant."}, {at: day 3 09:30, text: "Good morning, how are you today?"}]
"""
BAD = """
name: two_pasts_bad
purpose: bad
plant: {soil_moisture: 1, temperature: 12, humidity: 20, light_share: 0.0015}
touches: [{at: day 1 02:00, times: 5}, {at: day 2 23:35, times: 5}, {at: day 3 12:30, times: 2}]
caretaker: {water: [{at: day 2 23:30, ml: 150}, {at: day 3 15:00, ml: 200}]}
chat: [{at: day 2 23:30, text: "I hate you, ugly plant."}, {at: day 3 09:30, text: "Good morning, how are you today?"}]
"""


def write_scenarios(folder: Path) -> Path:
    """Write both twins and return their folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "two_pasts_good.yaml").write_text(GOOD + SAME, encoding="utf-8")
    (folder / "two_pasts_bad.yaml").write_text(BAD + SAME, encoding="utf-8")
    return folder
