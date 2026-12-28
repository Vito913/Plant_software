"""What the plant can use in its own time: things in the simulated room, or devices at home that its owner lists.

Every thing has a limit per day and a shortest time between two uses, kept by code. The plant can only name a thing and
one of its states; addresses never reach the language model.
"""

from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
import sqlite3
from typing import TYPE_CHECKING, Final, Protocol

import requests

from src.inner_life.ports import Thing
from src.inner_life.store import from_micros, to_micros

from .config import Device
from .ledger import Ledger

if TYPE_CHECKING:
    from src.lab.simulator import Hands

DEVICE_WAIT: Final = 5.0  # seconds
LAMP_LUX: Final = 4000.0
SIP_ML: Final = 40.0
SIPS_PER_DAY: Final = 2
BLIND: Final = {"open": 1.0, "half closed": 0.5, "closed": 0.05}


class WaterError(Exception):
    """No water is given now; the text says why."""


class WaterCan(Protocol):
    """What people can water the plant with from the page. The real plant has none."""

    def give(self) -> None:
        """Pour some water.

        Raises:
            WaterError: The soil is wet, or there was enough today
        """
        ...


class EmptyWorld:
    """Nothing to use: the plant can only ask people."""

    def things(self) -> tuple[Thing, ...]:  # noqa: PLR6301 - a World has methods
        """Return nothing."""
        return ()

    def use(self, name: str, state: str) -> tuple[bool, str]:  # noqa: PLR6301
        """Do nothing."""
        return False, f"There is no {name} here."


class SimulatedRoom:
    """A lamp, a blind and a few sips of water, which really change the simulated plant."""

    def __init__(self, hands: "Hands", clock: Callable[[], datetime]) -> None:
        self.blind = "open"
        self.own_lamp_lux = LAMP_LUX
        self.sips: list[datetime] = []  # of the last day
        self._hands = hands
        self._clock = clock

    def things(self) -> tuple[Thing, ...]:
        """Return the lamp, the blind and the water."""
        left = SIPS_PER_DAY - self._sips_today()
        return (
            Thing(name="lamp", what="shines on your leaves", states=("on", "off"), now="on" if self._hands.lamp_lux else "off"),
            Thing(name="blind", what="keeps out light and warmth of the sun", states=tuple(BLIND), now=self.blind),
            Thing(
                name="water",
                what="a small sip for your soil, much less than a person gives; it takes an hour to sink in",
                states=("sip",),
                waters=("sip",),
                now=("no sip" if left == 0 else "one sip" if left == 1 else "a few sips") + " left today",
            ),
        )

    def _sips_today(self) -> int:
        now = self._clock()
        self.sips = [time for time in self.sips if now - time < timedelta(days=1)]
        return len(self.sips)

    def use(self, name: str, state: str) -> tuple[bool, str]:
        """Change the room."""
        if name == "lamp":
            self._hands.lamp_lux = self.own_lamp_lux if state == "on" else 0.0
            return True, f"The lamp is {state}."
        if name == "blind":
            self.blind, self._hands.sun_share = state, BLIND[state]
            return True, f"The blind is {state}."
        if self._sips_today() >= SIPS_PER_DAY:
            return False, "There is no water left for today. A person can give some."
        self.sips.append(self._clock())
        self._hands.pour.append(SIP_ML)
        return True, "A sip of water went into your soil."


class Home:
    """Devices of the owner, each switched by calling an address from the settings."""

    def __init__(self, devices: Sequence[Device], ledger: Ledger, clock: Callable[[], datetime], today: Callable[[], date]) -> None:
        self._devices = {device.name: device for device in devices}
        self._ledger = ledger
        self._clock = clock
        self._today = today
        self._now: dict[str, str] = {}

    def things(self) -> tuple[Thing, ...]:
        """Return the devices, without their addresses."""
        return tuple(
            Thing(name=one.name, what=one.what, states=tuple(one.states), now=self._now.get(one.name), waters=one.waters)
            for one in self._devices.values()
        )

    def use(self, name: str, state: str) -> tuple[bool, str]:
        """Call the address of a state, unless the device was used too often. Every try counts."""
        device, now = self._devices[name], self._clock()
        try:
            used = self._ledger.last_used(name)
            # A clock that ran ahead must not stop it for days, so a time in the future counts only when it is near
            if used is not None and abs(now - from_micros(used)) < timedelta(minutes=device.minutes_between):
                return False, f"The {name} was used a moment ago and has to rest."
            if not self._ledger.spend(f"thing:{name}", self._today(), device.uses_per_day):
                return False, f"The {name} was used enough for today."
            self._ledger.keep_used(name, to_micros(now))
            # Redirects are refused, so that a device cannot send the call on to somewhere else
            answer = requests.request(device.method, device.states[state], timeout=DEVICE_WAIT, allow_redirects=False)
            is_done = answer.ok and not answer.is_redirect
        except (requests.RequestException, sqlite3.Error):
            is_done = False
        if not is_done:
            return False, f"The {name} did not answer."
        self._now[name] = state
        return True, f"The {name} is set to {state}."
