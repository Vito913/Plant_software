"""FlagList class for managing a list of flags and an optional message."""

from dataclasses import dataclass, field


@dataclass
class FlagList:
    """Represents a collection of flags with an optional message.

    Attributes:
        flags (List[str]): A list of string flags.
        message (str | None): An optional message.
    """

    flags: list[str] = field(default_factory=list)
    message: str | None = None

    def add_flag(self, flag: str) -> None:
        """Adds a flag to the list if it's not already present."""
        if flag not in self.flags:
            self.flags.append(flag)

    def has_flags(self) -> bool:
        """Checks if the list of flags is empty."""
        return bool(self.flags)

    def remove_specific_flag(self, flag: str) -> None:
        """Removes a specific flag from the list."""
        if flag in self.flags:
            self.flags.remove(flag)

    # check for specific flag and return boolean
    def has_flag(self, flag: str) -> bool:
        """Checks if a specific flag is present in the list."""
        return flag in self.flags

    def merge(self, other: "FlagList") -> None:
        """Merges another Flags object into this one."""
        for flag in other.flags:
            self.add_flag(flag)
        if other.message:
            if self.message:
                self.message += f"\n{other.message}"
            else:
                self.message = other.message
